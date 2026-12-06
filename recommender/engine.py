"""Fit sparse catalog models and rank with a session's current preferences."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .algorithms import divide, mmr, pearson, percentile
from .data import Movie, Rating, Tag, latest_profile

SIGNALS = ("bayesian", "content", "user_knn", "item_knn", "svd")
DEFAULT_WEIGHTS = dict(zip(SIGNALS, (.25, .15, .20, .20, .20)))
METHODS = ("popular", "bayesian", "historical_activity", "content", "user_knn",
           "item_knn", "svd", "hybrid", "legacy_genres", "legacy_pearson")


@dataclass(frozen=True)
class Profile:
    ratings: dict[int, float] = field(default_factory=dict)
    genres: tuple[str, ...] = ()
    favorites: tuple[int, ...] = ()


class Engine:
    def __init__(self, movies: list[Movie], ratings: list[Rating], tags: list[Tag],
                 *, seed: int = 42, factors: int = 24):
        self.movies = movies
        self.index = {movie.id: i for i, movie in enumerate(movies)}
        self.ids = np.array([movie.id for movie in movies])
        self.genres = sorted({genre for movie in movies for genre in movie.genres})
        genre_index = {name: i for i, name in enumerate(self.genres)}
        genre_rows, genre_cols = [], []
        for i, movie in enumerate(movies):
            for genre in movie.genres:
                genre_rows.append(i)
                genre_cols.append(genre_index[genre])
        self.genre_matrix = sparse.csr_matrix(
            (np.ones(len(genre_rows)), (genre_rows, genre_cols)),
            shape=(len(movies), len(self.genres)))
        if not ratings:
            raise ValueError("A model needs at least one rating")
        self.as_of = max(r.timestamp for r in ratings)
        profiles = latest_profile(ratings)
        self.user_index = {user: i for i, user in enumerate(sorted(profiles))}
        row, col, values = zip(*[(self.user_index[u], self.index[m], value)
                                for u, profile in profiles.items() for m, value in profile.items()])
        self.matrix = sparse.csr_matrix((values, (row, col)),
                                        shape=(len(profiles), len(movies)), dtype=float)
        self.mask = self.matrix.copy()
        self.mask.data[:] = 1
        self.counts = np.asarray(self.mask.sum(axis=0)).ravel()
        self.mean = float(self.matrix.data.mean())
        sums = np.asarray(self.matrix.sum(axis=0)).ravel()
        self.average = divide(sums, self.counts)
        self.bayesian = (sums + 20 * self.mean) / (self.counts + 20)
        self.activity = np.zeros(len(movies))
        for rating in ratings:
            age_days = (self.as_of - rating.timestamp) / 86400
            self.activity[self.index[rating.movie]] += 2 ** (-age_days / 90)
        keywords = defaultdict(set)
        for tag in tags:
            if tag.timestamp <= self.as_of:
                keywords[tag.movie].add(tag.text.lower())
        documents = [" ".join(sorted(keywords[movie.id])) for movie in movies]
        genre_vectors = self.genre_matrix
        if self.genres:
            genre_vectors = normalize(genre_vectors)
        self.vectorizer = None
        self.tag_vectors = None
        if any(doc.strip() for doc in documents):
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
            self.tag_vectors = vectorizer.fit_transform(documents)
            self.vectorizer = vectorizer
            genre_vectors = sparse.hstack([genre_vectors, .65 * self.tag_vectors], format="csr")
        self.content = normalize(genre_vectors, copy=False) if genre_vectors.shape[1] else genre_vectors
        row_avg = divide(np.asarray(self.matrix.sum(axis=1)).ravel(),
                         np.diff(self.matrix.indptr))
        centered = self.matrix.copy()
        centered.data -= np.repeat(row_avg, np.diff(centered.indptr))
        self.item_vectors = normalize(centered.T.tocsr(), copy=False)
        residual = self.matrix.copy()
        residual.data -= self.bayesian[residual.indices]
        if min(residual.shape) > 1:
            solver = TruncatedSVD(n_components=min(factors, min(residual.shape) - 1),
                                  random_state=seed, n_iter=7)
            solver.fit(residual)
            self.factors = solver.components_.T.copy()
        else:
            self.factors = np.zeros((len(movies), 1))

    def eligible(self, *, genre: str | None = None, year_min: int = 0,
                 year_max: int = 9999, min_rating: float = 0) -> np.ndarray:
        return np.array([(genre is None or genre in movie.genres)
                         and (year_min <= movie.year <= year_max if movie.year else
                              year_min == 0 and year_max == 9999)
                         and avg >= min_rating
                         for movie, avg in zip(self.movies, self.average)], dtype=bool)

    def scores(self, profile: Profile, methods: set[str], *, exclude_user: int | None = None):
        result = {"popular": self.counts, "bayesian": self.bayesian,
                  "historical_activity": self.activity}
        history = {m: v for m, v in profile.ratings.items() if m in self.index}
        for movie in profile.favorites:
            if movie in self.index:
                history.setdefault(movie, 5.)
        ids = np.array([self.index[m] for m in history], dtype=int)
        ratings = np.array(list(history.values()), dtype=float)
        if "content" in methods:
            raw = np.zeros(len(self.movies))
            if len(ids) and self.content.shape[1]:
                vector = self.content[ids].T @ (ratings - 3.)
                if np.linalg.norm(vector):
                    raw = self.content @ (vector / np.linalg.norm(vector))
            if profile.genres and self.genres:
                preferences = np.array([g in profile.genres for g in self.genres], dtype=float)
                raw += .25 * divide(self.genre_matrix @ preferences, np.maximum(
                    1, np.asarray(self.genre_matrix.sum(axis=1)).ravel()))
            result["content"] = np.where(raw != 0, raw, np.nan)
        if "legacy_genres" in methods:
            # Coursework baseline: raw rating-weighted counts of shared genres.
            raw = self.genre_matrix @ (self.genre_matrix[ids].T @ ratings)
            result["legacy_genres"] = np.where(raw > 0, raw, np.nan)
        if methods & {"user_knn", "legacy_pearson"}:
            sim, overlap = pearson(self.matrix, ids, ratings)
            if exclude_user in self.user_index:
                sim[self.user_index[exclude_user]] = 0
            for method in methods & {"user_knn", "legacy_pearson"}:
                if method == "legacy_pearson":
                    pool = np.argsort(-overlap, kind="stable")[:100]
                    weight = sim
                else:
                    pool = np.arange(len(sim))
                    weight = sim * divide(overlap, overlap + 8)
                pool = pool[weight[pool] > 0]
                neighbors = pool[np.argsort(-weight[pool], kind="stable")[:30]]
                importance = weight[neighbors]
                denominator = self.mask[neighbors].T @ importance
                prediction = divide(self.matrix[neighbors].T @ importance, denominator)
                support = np.asarray(self.mask[neighbors].sum(axis=0)).ravel()
                result[method] = np.where(support >= (3 if method == "legacy_pearson" else 1),
                                          prediction, np.nan)
        if "item_knn" in methods:
            raw = np.full(len(self.movies), np.nan)
            if len(ids):
                chosen = np.argsort(-np.abs(ratings - 3.), kind="stable")[:32]
                seeds = ids[chosen]
                similarity = (self.item_vectors @ self.item_vectors[seeds].T).tocoo()
                if similarity.nnz:
                    common = np.asarray((self.mask.T @ self.mask[:, seeds])[
                        similarity.row, similarity.col]).ravel()
                    weights = np.maximum(0, similarity.data) * divide(common, common + 10)
                    numerator = np.bincount(similarity.row, weights * (
                        ratings[chosen][similarity.col] - self.bayesian[seeds[similarity.col]]),
                        minlength=len(self.movies))
                    denominator = np.bincount(similarity.row, weights, minlength=len(self.movies))
                    raw = np.where(denominator > 0, np.clip(self.bayesian +
                                   divide(numerator, denominator), .5, 5), np.nan)
            result["item_knn"] = raw
        if "svd" in methods:
            raw = np.full(len(self.movies), np.nan)
            if len(ids):
                observed = self.factors[ids]
                regularizer = .15 * np.eye(observed.shape[1])
                embedding = np.linalg.solve(observed.T @ observed + regularizer,
                                            observed.T @ (ratings - self.bayesian[ids]))
                raw = np.where(self.counts > 0, np.clip(self.bayesian + self.factors @ embedding,
                                                       .5, 5), np.nan)
            result["svd"] = raw
        return result

    def rank(self, profile: Profile, algorithm: str = "hybrid", *, k: int = 20,
             eligible: np.ndarray | None = None, weights: dict[str, float] | None = None,
             diversity: float = 0., novelty: float = 0., scores=None) -> list[dict]:
        if algorithm not in METHODS or not (1 <= k <= 50):
            raise ValueError("Unknown algorithm or invalid recommendation count")
        if not (0 <= diversity <= 1 and 0 <= novelty <= 1):
            raise ValueError("Diversity and novelty must be between zero and one")
        mask = np.ones(len(self.movies), dtype=bool) if eligible is None else eligible.copy()
        for movie in set(profile.ratings) | set(profile.favorites):
            if movie in self.index:
                mask[self.index[movie]] = False
        if not mask.any():
            return []
        if algorithm == "hybrid":
            mix = DEFAULT_WEIGHTS if weights is None else weights
            if (not mix or set(mix) - set(SIGNALS) or
                    any(not np.isfinite(v) or v < 0 for v in mix.values()) or
                    not np.isfinite(sum(mix.values())) or sum(mix.values()) <= 0):
                raise ValueError("Hybrid weights must be finite, nonnegative and have positive sum")
        else:
            mix = {algorithm: 1.}
        raw = self.scores(profile, set(mix)) if scores is None else scores
        enabled = {m: w for m, w in mix.items() if w > 0 and np.isfinite(raw[m][mask]).any()}
        if not enabled:
            enabled = {"bayesian": 1.}
        total = sum(enabled.values())
        contributions = {m: percentile(raw[m], mask) * w / total
                         for m, w in enabled.items()}
        relevance = sum(contributions.values())
        novelty_bonus = percentile(-np.log1p(self.counts), mask) * novelty
        adjusted = relevance * (1 - novelty) + novelty_bonus
        indices = np.flatnonzero(mask)
        order = indices[np.lexsort((self.ids[indices], -self.bayesian[indices],
                                    -adjusted[indices]))]
        chosen = mmr(order[:max(100, k)], adjusted, self.content, k,
                     diversity) if diversity else order[:k]
        return [{"id": int(self.ids[i]), "score": float(adjusted[i]),
                 "signals": {m: float(v[i] * (1 - novelty)) for m, v in contributions.items()}
                 | ({"novelty": float(novelty_bonus[i])} if novelty else {})} for i in chosen]

    def similar(self, movie_id: int, k: int = 20) -> list[dict]:
        i = self.index[movie_id]
        similarity = (self.content @ self.content[i].T).toarray().ravel()
        order = np.lexsort((self.ids, -self.bayesian, -similarity))
        return [{"id": int(self.ids[j]), "score": float(similarity[j])}
                for j in order if j != i and similarity[j] > 0][:k]

    def tag_search(self, query: str):
        if self.vectorizer is None:
            return np.zeros(len(self.movies))
        vector = self.vectorizer.transform([query])
        return (self.tag_vectors @ vector.T).toarray().ravel()
