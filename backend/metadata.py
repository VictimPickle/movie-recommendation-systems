"""Optional TMDB enrichment by MovieLens link IDs."""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

log = logging.getLogger(__name__)


class Metadata:
    def __init__(self, token: str = ""):
        self.token = token
        self.cache: OrderedDict[int, tuple[float, dict]] = OrderedDict()
        self.lock = threading.Lock()
        self.retry_after = 0.

    def get(self, identifier: int | None) -> dict:
        if not self.token or not identifier:
            return {}
        now = time.monotonic()
        with self.lock:
            cached = self.cache.get(identifier)
            if cached and cached[0] > now:
                self.cache.move_to_end(identifier)
                return cached[1]
            if now < self.retry_after:
                return {}
        request = Request(f"https://api.themoviedb.org/3/movie/{identifier}?append_to_response=credits",
                          headers={"Authorization": f"Bearer {self.token}", "Accept": "application/json"})
        result = {}
        try:
            with urlopen(request, timeout=3) as response:
                data = json.loads(response.read(2_000_000))
            credits = data.get("credits", {})
            result = {"synopsis": data.get("overview"), "release_date": data.get("release_date"),
                      "cast": [row["name"] for row in credits.get("cast", [])[:8]],
                      "directors": [row["name"] for row in credits.get("crew", [])
                                    if row.get("job") == "Director"],
                      "poster": self.image(data.get("poster_path"), "w342"),
                      "backdrop": self.image(data.get("backdrop_path"), "w1280")}
        except HTTPError as error:
            if error.code == 429:
                wait = error.headers.get("Retry-After", "")
                with self.lock:
                    self.retry_after = time.monotonic() + (min(3600,int(wait)) if wait.isdigit() else 60)
            log.info("TMDB returned status %s", error.code)
        except (URLError, TimeoutError, ValueError, KeyError, TypeError):
            log.info("TMDB metadata unavailable")
        with self.lock:
            self.cache[identifier] = (now + (3600 if result else 60), result)
            self.cache.move_to_end(identifier)
            if len(self.cache) > 512:
                self.cache.popitem(last=False)
        return result

    @staticmethod
    def image(path: str | None, size: str) -> str | None:
        if path and path.startswith("/") and path[1:].replace(".", "").isalnum():
            return f"https://image.tmdb.org/t/p/{size}{path}"
        return None
