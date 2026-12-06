"""SQLite persistence for a single local installation."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class Profiles:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS preferences (
                    id INTEGER PRIMARY KEY CHECK(id=1), genres TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS activity (
                    movie INTEGER PRIMARY KEY, rating REAL CHECK(rating BETWEEN 0.5 AND 5),
                    favorite INTEGER NOT NULL DEFAULT 0 CHECK(favorite IN (0,1)),
                    watchlist INTEGER NOT NULL DEFAULT 0 CHECK(watchlist IN (0,1))
                );
                INSERT OR IGNORE INTO preferences VALUES (1, '[]');
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self) -> dict:
        with self.connect() as db:
            genres = json.loads(db.execute("SELECT genres FROM preferences WHERE id=1").fetchone()[0])
            rows = db.execute("SELECT movie, rating, favorite, watchlist FROM activity ORDER BY movie").fetchall()
        return dict(genres=genres, ratings={m: r for m, r, _, _ in rows if r is not None},
                    favorites=[m for m, _, f, _ in rows if f],
                    watchlist=[m for m, _, _, w in rows if w])

    def set_genres(self, genres: list[str]):
        with self.connect() as db:
            db.execute("UPDATE preferences SET genres=? WHERE id=1",
                       (json.dumps(list(dict.fromkeys(genres))),))

    def set_activity(self, movie: int, changes: dict):
        if set(changes) - {"rating", "favorite", "watchlist"}:
            raise ValueError("Invalid activity field")
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO activity (movie) VALUES (?)", (movie,))
            for field, value in changes.items():
                db.execute(f"UPDATE activity SET {field}=? WHERE movie=?", (value, movie))
