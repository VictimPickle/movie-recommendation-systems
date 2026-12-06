"""Reproduce a global chronological benchmark on all unseen catalog items."""
from __future__ import annotations

import argparse
import json
import math
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .data import Rating, fingerprints, latest_profile, load
from .engine import DEFAULT_WEIGHTS, METHODS, SIGNALS, Engine, Profile

K = 10
MODELS = METHODS + ("hybrid_mmr", "hybrid_without_collaborative",
                    "hybrid_without_content", "hybrid_popularity_heavy")
POPULARITY_HEAVY = dict(zip(SIGNALS, (.60, .10, .10, .10, .10)))


def temporal_split(ratings: list[Rating]):
    ordered = sorted(ratings, key=lambda row: row.timestamp)
    cut1, cut2 = (ordered[int(f * len(ordered))].timestamp for f in (.70, .85))
    if cut1 >= cut2:
        raise ValueError("Dataset must span distinct validation and test cutoffs")
    return ([r for r in ordered if r.timestamp < cut1],
            [r for r in ordered if cut1 <= r.timestamp < cut2],
            [r for r in ordered if r.timestamp >= cut2], (cut1, cut2))


def ranking_metrics(recommended: list[int], relevant: set[int], k: int) -> dict[str, float]:
    hits = [int(movie in relevant) for movie in recommended[:k]]
    total = sum(hits)
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    average_precision = sum(sum(hits[:i+1]) / (i+1) for i, hit in enumerate(hits) if hit)
    return dict(precision=total/k, recall=total/max(len(relevant), 1),
                ndcg=dcg/ideal if ideal else 0., map=average_precision/max(1,min(k,len(relevant))),
                hit_rate=float(total > 0))


def evaluate(engine: Engine, train: list[Rating], heldout: list[Rating], models: tuple[str, ...],
             hybrid_weights: dict[str, float]):
    profiles = latest_profile(train)
    truth = latest_profile(heldout)
    records = defaultdict(list)
    by_group = defaultdict(lambda: defaultdict(list))
    exposed = defaultdict(set)
    error = defaultdict(list)
    all_error = defaultdict(list)
    elapsed = defaultdict(list)
    features = engine.content
    for user, observed in sorted(truth.items()):
        history = profiles.get(user, {})
        observed = {item: value for item, value in observed.items() if item not in history}
        relevant = {item for item, value in observed.items() if value >= 4}
        if not relevant:
            continue
        profile = Profile(history)
        group = "0" if not history else "1-19" if len(history) < 20 else "20+"
        start = time.perf_counter()
        raw = engine.scores(profile, set(METHODS), exclude_user=user)
        for method in models:
            clock = time.perf_counter()
            options = {}
            if method == "hybrid_mmr":
                options["diversity"] = .35
            if method.startswith("hybrid"):
                weights = hybrid_weights
                if method == "hybrid_without_collaborative":
                    weights = {m: w for m, w in weights.items() if m not in {"user_knn", "item_knn", "svd"}}
                if method == "hybrid_without_content":
                    weights = {m: w for m, w in weights.items() if m != "content"}
                if method == "hybrid_popularity_heavy":
                    weights = POPULARITY_HEAVY
                options["weights"] = weights
            ranking = engine.rank(profile, "hybrid" if method.startswith("hybrid") else method,
                                  k=K, scores=raw, **options)
            elapsed[method].append((time.perf_counter() - clock) * 1000)
            ids = [row["id"] for row in ranking]
            indices = [engine.index[movie] for movie in ids]
            count = engine.counts[indices]
            diversity = 0.
            if len(ids) > 1:
                sim = (features[indices] @ features[indices].T).toarray()
                diversity = float((1 - sim[np.triu_indices(len(ids), 1)]).mean())
            values = ranking_metrics(ids, relevant, K) | {
                "diversity": diversity,
                "novelty_bits": float(-np.log2((count + 1) /
                                         (engine.counts.sum() + len(engine.movies))).mean()),
                "mean_train_count": float(count.mean()),
                "long_tail_share": float((count <= 5).mean())}
            records[method].append(values)
            by_group[method][group].append(values)
            exposed[method].update(ids)
            if method in {"bayesian", "user_knn", "item_knn", "svd", "legacy_pearson"}:
                for movie, value in observed.items():
                    i = engine.index[movie]
                    pred = raw[method][i]
                    if np.isfinite(pred):
                        error[method].append(float(pred - value))
                    all_error[method].append(float((pred if np.isfinite(pred)
                                                   else engine.bayesian[i]) - value))
        elapsed["shared_scoring"].append((clock - start) * 1000 - sum(
            elapsed[method][-1] for method in models[:-1]))
    def aggregate(items):
        return {key: float(np.mean([row[key] for row in items])) for key in items[0]}

    summary = {}
    for method, items in records.items():
        stats = aggregate(items) | {
            "users": len(items), "coverage": len(exposed[method])/len(engine.movies),
            "ranking_p50_ms": float(np.median(elapsed[method])),
            "ranking_p95_ms": float(np.percentile(elapsed[method], 95)),
            "cohorts": {name: aggregate(rows) | {"users": len(rows)}
                        for name, rows in by_group[method].items()}}
        if all_error[method]:
            errors = np.array(all_error[method])
            stats |= {"rmse_with_fallback": float(np.sqrt(np.mean(errors ** 2))),
                      "mae_with_fallback": float(np.abs(errors).mean()),
                      "explicit_support": len(error[method]) / len(errors)}
        summary[method] = stats
    if not summary:
        raise ValueError("No users with unseen relevant movies in the holdout window")
    return summary


def build(movies, ratings, tags):
    start = time.perf_counter()
    tracemalloc.start()
    try:
        model = Engine(movies, ratings, tags)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return model, {"training_seconds": time.perf_counter()-start,
                   "python_peak_mib": peak/2**20, "sparse_nnz": int(model.matrix.nnz)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("experiments/results.json"))
    args = parser.parse_args()
    movies, ratings, tags = load(args.data)
    train, validation, test, cutoffs = temporal_split(ratings)
    with threadpool_limits(limits=1):
        model, val_fit = build(movies, train, tags)
        val = evaluate(model, train, validation, ("hybrid", "hybrid_popularity_heavy"),
                       DEFAULT_WEIGHTS)
        winner = max(val, key=lambda key: val[key]["ndcg"])
        weights = POPULARITY_HEAVY if winner == "hybrid_popularity_heavy" else DEFAULT_WEIGHTS
        test_train = train + validation
        model, fit = build(movies, test_train, tags)
        report = evaluate(model, test_train, test, MODELS, weights)
        profile = Profile(max(latest_profile(test_train).values(), key=len))
        latencies = []
        for _ in range(20):
            start = time.perf_counter()
            model.rank(profile, "hybrid", k=K)
            latencies.append((time.perf_counter() - start)*1000)
    payload = {"protocol": "global chronological 70/15/15 by rating timestamp, all unseen items",
               "inputs_sha256": fingerprints(args.data), "random_seed": 42, "k": K,
               "relevance_threshold": 4, "cutoffs_utc_epoch": cutoffs,
               "split_sizes": list(map(len, (train, validation, test))),
               "catalog_items": len(movies), "tags_in_source": len(tags),
               "validation_fit": val_fit, "test_fit": fit, "validation": val,
               "selected_weights": weights, "test": report,
               "hybrid_full_request": {"history_items": len(profile.ratings),
                                       "p50_ms": float(np.median(latencies)),
                                       "p95_ms": float(np.percentile(latencies, 95))}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Evaluated {len(report)} methods and variants; report: {args.output}")


if __name__ == "__main__":
    main()
