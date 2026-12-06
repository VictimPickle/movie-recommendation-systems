"""Load MovieLens and preserve stable catalog identifiers."""
from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Movie:
    id: int
    title: str
    year: int | None
    genres: tuple[str, ...]
    imdb: str | None = None
    tmdb: int | None = None


@dataclass(frozen=True)
class Rating:
    user: int
    movie: int
    value: float
    timestamp: int


@dataclass(frozen=True)
class Tag:
    movie: int
    text: str
    timestamp: int


def rows(root: Path, name: str):
    with (root / name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def load(root: Path) -> tuple[list[Movie], list[Rating], list[Tag]]:
    links = {}
    if (root / "links.csv").exists():
        for row in rows(root, "links.csv"):
            imdb, tmdb = row["imdbId"], row["tmdbId"]
            key = int(row["movieId"])
            if key in links:
                raise ValueError(f"Duplicate movie ID in links.csv: {key}")
            links[key] = (f"tt{imdb.zfill(7)}" if imdb.isdigit() else None,
                          int(tmdb) if tmdb.isdigit() else None)
    catalog = {}
    for row in rows(root, "movies.csv"):
        key = int(row["movieId"])
        if key in catalog:
            raise ValueError(f"Duplicate MovieLens ID: {key}")
        raw = row["title"].strip()
        match = re.search(r"\s*\((\d{4})\)$", raw)
        title = raw[:match.start()].strip() if match else raw
        title = re.sub(r"^(.+), (The|A|An)$", r"\2 \1", title)
        genres = tuple(g for g in row["genres"].split("|") if g and g != "(no genres listed)")
        catalog[key] = Movie(key, title, int(match[1]) if match else None,
                             genres, *links.get(key, (None, None)))
    ratings = []
    for row in rows(root, "ratings.csv"):
        record = Rating(int(row["userId"]), int(row["movieId"]),
                        float(row["rating"]), int(row["timestamp"]))
        if record.movie not in catalog or record.value not in {i / 2 for i in range(1, 11)}:
            raise ValueError("Invalid movie ID or rating in ratings.csv")
        ratings.append(record)
    tags = []
    if (root / "tags.csv").exists():
        tags = [Tag(int(r["movieId"]), r["tag"], int(r["timestamp"]))
                for r in rows(root, "tags.csv") if int(r["movieId"]) in catalog and r["tag"].strip()]
    if not catalog or not ratings:
        raise ValueError("MovieLens requires a nonempty catalog and ratings")
    return sorted(catalog.values(), key=lambda m: m.id), ratings, tags


def fingerprints(root: Path) -> dict[str, str]:
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("movies.csv", "ratings.csv", "tags.csv", "links.csv")
            if (root / name).is_file()}


def latest_profile(ratings: list[Rating]) -> dict[int, dict[int, float]]:
    profiles: dict[int, dict[int, float]] = defaultdict(dict)
    for record in sorted(ratings, key=lambda r: r.timestamp):
        profiles[record.user][record.movie] = record.value
    return dict(profiles)
