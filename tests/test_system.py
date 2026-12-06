"""Deterministic mathematics, persistence and API checks."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

import joblib
import numpy as np
from scipy import sparse
from starlette.testclient import TestClient
from threadpoolctl import threadpool_limits

from backend.app import create_app
from backend.metadata import Metadata
from recommender.algorithms import mmr, pearson
from recommender.data import Movie, Rating, load
from recommender.engine import Engine, Profile
from recommender.evaluate import ranking_metrics, temporal_split
from recommender.train import ARTIFACT_VERSION


def engine_fixture():
    movies = [Movie(1, "Twilight", 2001, ("Drama",)), Movie(2, "Twilight", 2008, ("Action",)),
              Movie(3, "Orbit", 2006, ("Sci-Fi",)), Movie(4, "Frontier", 2007, ("Sci-Fi",)),
              Movie(5, "Lost", None, ()), Movie(6, "Return", 2010, ("Drama",))]
    rows = [(1, 1, 1), (1, 2, 3), (1, 3, 5), (1, 4, 5), (2, 1, 5), (2, 2, 3),
            (2, 3, 1), (2, 4, 1), (2, 6, 5), (3, 3, 4), (3, 4, 3), (3, 2, 4)]
    return Engine(movies, [Rating(*row, 100+i) for i, row in enumerate(rows)], [])


class RecommenderTests(unittest.TestCase):
    def test_pearson_uses_only_overlap_and_suppresses_flat_profiles(self):
        matrix = sparse.csr_matrix([[1., 2, 3, 5], [3., 2, 1, 0], [4., 4, 4, 0], [1., 2, 0, 5]])
        score, count = pearson(matrix, np.array([0,1,2]), np.array([1.,2,3]))
        np.testing.assert_allclose(score, [1,-1,0,0])
        np.testing.assert_equal(count,[3,3,3,2])

    def test_cold_start_favorites_filters_and_contribution_sum(self):
        engine = engine_fixture()
        cold = engine.rank(Profile(), "content", k=3)
        self.assertEqual(list(cold[0]["signals"]), ["bayesian"])
        profile = Profile({3: 5}, ("Sci-Fi",), (2,))
        rows = engine.rank(profile, "hybrid", eligible=engine.eligible(genre="Sci-Fi"), k=5)
        self.assertEqual([row["id"] for row in rows], [4])
        self.assertAlmostEqual(sum(rows[0]["signals"].values()), rows[0]["score"])
        self.assertEqual(engine.rank(Profile(), eligible=np.zeros(6,dtype=bool)), [])
        with self.assertRaises(ValueError):
            engine.rank(profile, weights={"content": float("nan")})
        with self.assertRaises(ValueError):
            engine.rank(profile, weights={"content": 0})
        for name in ("item_knn", "user_knn", "svd"):
            self.assertTrue(engine.rank(Profile(), name, k=2))
            self.assertTrue(engine.rank(Profile({5: 3}), name, k=2))

    def test_diversity_changes_order(self):
        order = np.array([0,1,2])
        features = sparse.csr_matrix([[1,0],[1,0],[0,1]])
        scores = np.array([1.,.9,.8])
        self.assertEqual(mmr(order,scores,features,2,0), [0,1])
        self.assertEqual(mmr(order,scores,features,2,.5), [0,2])

    def test_metric_and_timestamp_ties(self):
        result = ranking_metrics([5,1,2], {5,2,8},3)
        self.assertAlmostEqual(result["map"], (1+2/3)/3)
        self.assertAlmostEqual(result["recall"], 2/3)
        self.assertAlmostEqual(result["ndcg"],
                               (1+.5)/(1+1/np.log2(3)+.5))
        ratings = [Rating(1,i,4,i//2) for i in range(26)]
        train,val,test,_ = temporal_split(ratings)
        self.assertLess(max(r.timestamp for r in train),min(r.timestamp for r in val))
        self.assertLess(max(r.timestamp for r in val),min(r.timestamp for r in test))

    def test_mapping_preserves_remakes_and_missing_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"movies.csv").write_text("movieId,title,genres\n1,Name (1990),Drama\n2,Name (2000),(no genres listed)\n")
            (root/"ratings.csv").write_text("userId,movieId,rating,timestamp\n1,1,4,100\n")
            (root/"links.csv").write_text("movieId,imdbId,tmdbId\n2,1234,456\n")
            movies,_,_ = load(root)
            self.assertEqual([m.title for m in movies], ["Name","Name"])
            self.assertEqual((movies[1].year,movies[1].imdb,movies[1].tmdb,movies[1].genres),
                             (2000,"tt0001234",456,()))
            with (root/"movies.csv").open("a") as stream:
                stream.write("2,Duplicate,Drama\n")
            with self.assertRaises(ValueError):
                load(root)

    @patch("backend.metadata.urlopen", side_effect=URLError("unavailable"))
    def test_metadata_failure_is_cached_and_returns_fallback(self, request):
        api = Metadata("test-only")
        self.assertEqual(api.get(12), {})
        self.assertEqual(api.get(12), {})
        self.assertEqual(api.get(None), {})
        self.assertEqual(request.call_count, 1)


class ApiTests(unittest.TestCase):
    def test_journey_validation_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            model = path/"artifact.joblib"
            engine = engine_fixture()
            joblib.dump({"version": ARTIFACT_VERSION, "engine": engine, "inputs_sha256": {}},model)
            def app():
                return create_app(model,path/"profile.sqlite",path/"missing.json")
            with TestClient(app()) as client:
                self.assertEqual(client.get("/api/health").json()["movies"],6)
                self.assertEqual(client.get("/api/movies?q=twilight").json()["total"],2)
                self.assertEqual(client.get("/api/movies?year_min=2010&year_max=2009").status_code,422)
                self.assertEqual(client.get("/api/movies/99").status_code,404)
                self.assertEqual(client.get("/api/movies/3/similar").json()["items"][0]["id"],4)
                self.assertEqual(client.get("/api/evaluation").status_code,404)
                self.assertEqual(client.patch("/api/profile/movies/3",json={"rating":3.2}).status_code,422)
                self.assertEqual(client.patch("/api/profile/movies/3",json={"favorite":None}).status_code,422)
                self.assertEqual(client.put("/api/profile/preferences",json={"genres":["Sci-Fi"]}).status_code,200)
                for changes in ({"rating":5},{"watchlist":True},{"favorite":True}):
                    self.assertEqual(client.patch("/api/profile/movies/3",json=changes).status_code,200)
                response = client.post("/api/recommendations",json={"algorithm":"content","k":3})
                self.assertEqual(response.status_code,200)
                results = response.json()["items"]
                self.assertEqual(results[0]["id"],4)
                self.assertNotIn(3, [item["id"] for item in results])
                self.assertEqual(client.post("/api/recommendations",json={"weights":{"foo":1}}).status_code,422)
            with TestClient(app()) as restarted:
                payload = restarted.get("/api/profile").json()
                self.assertEqual(payload,{"ratings":{"3":5.0},"genres":["Sci-Fi"],
                                          "watchlist":[3],"favorites":[3]})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        unittest.main()
