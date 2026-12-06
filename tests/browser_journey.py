"""Verify the real browser, API, trained engine and restart persistence."""
import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


@contextmanager
def serve(url: str, port: int, database: Path):
    env = os.environ | {"MOVIE_DB": str(database)}
    process = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app:app_factory",
                                "--factory", "--port", str(port), "--log-level", "warning"], env=env)
    try:
        for _ in range(100):
            if process.poll() is not None:
                raise RuntimeError(f"Uvicorn exited with code {process.returncode}")
            try:
                with urlopen(url + "/api/health", timeout=1):
                    break
            except (URLError, TimeoutError):
                time.sleep(.1)
        else:
            raise RuntimeError("Uvicorn did not become ready")
        yield
    finally:
        process.terminate()
        process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(dir="artifacts") as temp, sync_playwright() as playwright:
        database = Path(temp)/"profile.sqlite"
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width":1360,"height":920})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        with serve(url, port, database):
            page.goto(url)
            expect(page.get_by_role("link", name="Explore film")).to_be_visible()
            if args.screenshots:
                page.screenshot(path=str(args.screenshots/"discover.png"),animations="disabled")
            page.get_by_role("link",name="Set up your taste profile").click()
            page.get_by_role("button",name="Sci-Fi",exact=True).click()
            page.get_by_role("button",name="Save preferences").click()
            expect(page.get_by_text("Preferences saved.")).to_be_visible()
            page.get_by_role("link",name="Find films to rate or favorite").click()
            page.get_by_role("searchbox").fill("The Matrix")
            page.locator(".suggestions a").first.click()
            expect(page.get_by_role("heading",name="The Matrix",exact=True)).to_be_visible()
            page.get_by_label("Your rating").select_option("5")
            expect(page.get_by_text("Saved to your profile.")).to_be_visible()
            page.get_by_role("button",name="Add to watchlist").click()
            expect(page.get_by_role("button",name="Remove from watchlist")).to_be_visible()
            page.get_by_role("link",name="Recommendation Lab").click()
            expect(page.locator(".lab-side").first).to_contain_text("1 rated films")
            before = page.locator(".lab-side").first.locator(".rank-row a").all_text_contents()
            page.get_by_label("Content similarity weight").fill("50")
            page.get_by_role("button",name="Compare algorithms").click()
            expect(page.locator(".rank-row")).to_have_count(20)
            after = page.locator(".lab-side").first.locator(".rank-row a").all_text_contents()
            assert before != after, "Hybrid weighting did not change the ranked output"
            page.get_by_label("Algorithm B").select_option("svd")
            page.get_by_role("button",name="Compare algorithms").click()
            expect(page.locator(".lab-side").nth(1)).to_contain_text("Latent factors")
            expect(page.get_by_role("heading",name="Offline benchmark")).to_be_visible()
            if args.screenshots:
                page.screenshot(path=str(args.screenshots/"lab.png"),animations="disabled")
                page.set_viewport_size({"width":390,"height":844})
                page.goto(url+"/#discover")
                expect(page.get_by_role("link",name="Explore film")).to_be_visible()
                assert page.evaluate("document.documentElement.scrollWidth") <= 390
                page.screenshot(path=str(args.screenshots/"mobile.png"),animations="disabled")
        with serve(url, port, database):
            page.goto(url+"/#library")
            expect(page.get_by_role("button",name="Sci-Fi",exact=True)).to_have_attribute("aria-pressed","true")
            expect(page.get_by_role("heading",name="Watchlist")).to_be_visible()
            expect(page.get_by_role("link",name="The Matrix",exact=False).first).to_be_visible()
            assert page.request.get(url+"/api/profile").json()["ratings"] == {"2571":5.0}
            page.goto(url+"/#api")
            page.get_by_role("button",name="Send request").click()
            expect(page.get_by_role("status")).to_contain_text('"status": "ok"')
        assert not errors, errors
        browser.close()
    print("Browser journey and restart persistence passed.")


if __name__ == "__main__":
    main()
