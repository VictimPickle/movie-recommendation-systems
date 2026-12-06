"""ASGI routes for the local CineScope application."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

import joblib
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from threadpoolctl import threadpool_limits

from recommender.engine import DEFAULT_WEIGHTS, METHODS, SIGNALS, Profile
from recommender.train import ARTIFACT_VERSION

from .metadata import Metadata
from .profiles import Profiles

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_METHODS = tuple(method for method in METHODS if not method.startswith("legacy"))
Text = Annotated[str, Field(min_length=1, max_length=50)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Filters(Input):
    genre: Text | None = None
    year_min: int = Field(default=0, ge=0, le=9999)
    year_max: int = Field(default=9999, ge=0, le=9999)
    min_rating: float = Field(default=0, ge=0, le=5)

    @model_validator(mode="after")
    def year_range(self):
        if self.year_min > self.year_max:
            raise ValueError("Minimum year must precede maximum year")
        return self


class Search(Filters):
    q: str = Field(default="", max_length=120)
    sort: Literal["relevance", "popular", "rating", "year", "historical_activity"] = "relevance"
    page: int = Field(default=1, ge=1)
    limit: int = Field(default=24, ge=1, le=50)


class Recommendations(Filters):
    algorithm: str = "hybrid"
    k: int = Field(default=18, ge=1, le=50)
    weights: dict[str, Annotated[float, Field(ge=0, le=100)]] | None = None
    diversity: float = Field(default=0., ge=0, le=1)
    novelty: float = Field(default=0., ge=0, le=1)
    cold: bool = False

    @field_validator("algorithm")
    @classmethod
    def valid_algorithm(cls, value):
        if value not in PUBLIC_METHODS:
            raise ValueError("Unknown algorithm")
        return value


class Preferences(Input):
    genres: list[Text] = Field(max_length=25)


class Activity(Input):
    rating: float | None = Field(default=None, ge=.5, le=5, multiple_of=.5)
    favorite: bool = False
    watchlist: bool = False


def create_app(artifact: Path, database: Path, results: Path) -> Starlette:
    persisted = joblib.load(artifact)
    if persisted.get("version") != ARTIFACT_VERSION:
        raise RuntimeError("Model version mismatch. Re-run recommender.train.")
    engine = persisted["engine"]
    store = Profiles(database)
    metadata = Metadata(os.getenv("TMDB_READ_TOKEN", ""))
    benchmark = json.loads(results.read_text(encoding="utf-8")) if results.exists() else None
    compatible = benchmark and all(persisted["inputs_sha256"].get(name) == digest
                                   for name, digest in benchmark["inputs_sha256"].items())
    weights = benchmark["selected_weights"] if compatible else DEFAULT_WEIGHTS
    titles = [movie.title.casefold() for movie in engine.movies]
    years = np.array([movie.year or 0 for movie in engine.movies])

    def movie(i):
        item = asdict(engine.movies[i])
        return item | {"rating": round(float(engine.average[i]), 2) if engine.counts[i] else None,
                       "rating_count": int(engine.counts[i])}

    def index(request):
        key = request.path_params["movie_id"]
        if key not in engine.index:
            raise HTTPException(404, "Movie not found")
        return engine.index[key]

    def eligible(options):
        if options.genre and options.genre not in engine.genres:
            raise HTTPException(422, "Unknown genre")
        return engine.eligible(**options.model_dump(include=set(Filters.model_fields)))

    def home(_request):
        return FileResponse(ROOT / "frontend/index.html")

    def health(_request):
        return JSONResponse({"status": "ok", "movies": len(engine.movies),
                             "ratings": engine.matrix.nnz, "as_of": engine.as_of})

    def options(_request):
        return JSONResponse({"genres": engine.genres, "algorithms": PUBLIC_METHODS,
                             "weights": weights, "tag_search": engine.vectorizer is not None,
                             "metadata_enabled": bool(metadata.token)})

    def search(request):
        query = Search.model_validate(dict(request.query_params))
        full = query.q.casefold().strip()
        match = np.array([3 if value == full else 2 if value.startswith(full) else
                          1 if full in value else 0 for value in titles]) if full else np.ones(len(titles))
        tag_scores = engine.tag_search(full) if full else np.zeros(len(titles))
        mask = eligible(query) & ((match > 0) | (tag_scores > 0))
        values = {"relevance": match + tag_scores / 2 if full else engine.bayesian,
                  "popular": engine.counts, "rating": engine.bayesian, "year": years,
                  "historical_activity": engine.activity}[query.sort]
        ids = np.flatnonzero(mask)
        order = ids[np.lexsort((engine.ids[ids], -engine.counts[ids], -values[ids]))]
        offset = (query.page - 1) * query.limit
        return JSONResponse({"items": [movie(i) for i in order[offset:offset+query.limit]],
                             "total": len(order), "page": query.page, "limit": query.limit})

    def details(request):
        i = index(request)
        return JSONResponse(movie(i) | metadata.get(engine.movies[i].tmdb))

    def similar(request):
        i = index(request)
        return JSONResponse({"items": [entry | {"movie": movie(engine.index[entry["id"]])}
                             for entry in engine.similar(engine.movies[i].id, 12)]})

    def profile(_request):
        return JSONResponse(store.get())

    async def body(request, schema):
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
            raise HTTPException(415, "Send an application/json body")
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > 16_384:
                raise HTTPException(413, "Request body is too large")
            data.extend(chunk)
        try:
            return schema.model_validate_json(data)
        except ValidationError:
            raise HTTPException(422, "Invalid request fields or values") from None

    async def preferences(request):
        selection = await body(request, Preferences)
        if set(selection.genres) - set(engine.genres):
            raise HTTPException(422, "Unknown genre")
        await run_in_threadpool(store.set_genres, selection.genres)
        return JSONResponse(await run_in_threadpool(store.get))

    async def activity(request):
        i = index(request)
        update = await body(request, Activity)
        if not update.model_fields_set:
            raise HTTPException(422, "At least one activity field is required")
        await run_in_threadpool(store.set_activity, engine.movies[i].id,
                                update.model_dump(exclude_unset=True))
        return JSONResponse(await run_in_threadpool(store.get))

    def compute(query):
        saved = store.get()
        user = Profile(saved["ratings"], tuple(saved["genres"]), tuple(saved["favorites"]))
        if query.cold:
            user = Profile(genres=user.genres)
        start = time.perf_counter()
        entries = engine.rank(user, query.algorithm, k=query.k, eligible=eligible(query),
                              weights=weights if query.weights is None else query.weights,
                              diversity=query.diversity, novelty=query.novelty)
        elapsed = (time.perf_counter() - start) * 1000
        return JSONResponse({"items": [entry | {"movie": movie(engine.index[entry["id"]])}
                                       for entry in entries],
                             "algorithm": query.algorithm, "latency_ms": round(elapsed, 2),
                             "rated_movies": len(user.ratings), "cold": query.cold})

    async def recommend(request):
        query = await body(request, Recommendations)
        return await run_in_threadpool(compute, query)

    def evaluation(_request):
        if benchmark is None:
            raise HTTPException(404, "No benchmark artifact available")
        return JSONResponse(benchmark)

    def schema(_request):
        return JSONResponse({"title": "CineScope local API", "routes": [
            {"method": method, "path": path, "input": model.model_json_schema() if model else None}
            for method, path, model in routes]})

    async def error(_request, failure):
        if isinstance(failure, HTTPException):
            return JSONResponse({"error": failure.detail}, status_code=failure.status_code)
        return JSONResponse({"error": "Invalid request fields or values"}, status_code=422)

    routes = [
        ("GET", "/api/health", None), ("GET", "/api/options", None),
        ("GET", "/api/movies", Search), ("GET", "/api/movies/{movie_id}", None),
        ("GET", "/api/movies/{movie_id}/similar", None),
        ("GET", "/api/profile", None), ("PUT", "/api/profile/preferences", Preferences),
        ("PATCH", "/api/profile/movies/{movie_id}", Activity),
        ("POST", "/api/recommendations", Recommendations),
        ("GET", "/api/evaluation", None)]
    endpoints = [health, options, search, details, similar, profile, preferences, activity,
                 recommend, evaluation]
    api_routes = [Route(path.replace("{movie_id}", "{movie_id:int}"), endpoint, methods=[method])
                  for (method, path, _), endpoint in zip(routes, endpoints)]
    return Starlette(routes=api_routes + [
        Route("/api/schema", schema), Route("/", home),
        Mount("/static", app=StaticFiles(directory=ROOT / "frontend"))],
        exception_handlers={HTTPException: error, ValueError: error, ValidationError: error})


def app_factory():
    # Keep BLAS thread count bounded across ASGI worker threads.
    threadpool_limits(limits=1)
    return create_app(Path(os.getenv("MOVIE_MODEL", "artifacts/engine.joblib")),
                      Path(os.getenv("MOVIE_DB", "artifacts/profile.sqlite")),
                      Path(os.getenv("MOVIE_RESULTS", "experiments/results.json")))
