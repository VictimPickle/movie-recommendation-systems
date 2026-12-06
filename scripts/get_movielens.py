"""Download or import only the expected files from MovieLens Small."""
import argparse
import io
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlopen

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
FILES = {"movies.csv", "ratings.csv", "tags.csv", "links.csv", "README.txt"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/ml-latest-small"))
    parser.add_argument("--archive", type=Path, help="Use a manually downloaded archive")
    args = parser.parse_args()
    if args.archive:
        source = args.archive.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            source = response.read(10_000_001)
    if len(source) > 10_000_000:
        raise ValueError("Unexpected archive size")
    with zipfile.ZipFile(io.BytesIO(source)) as archive:
        members = {Path(info.filename).name: info for info in archive.infolist()
                   if Path(info.filename).name in FILES and info.file_size < 15_000_000}
        if not {"movies.csv", "ratings.csv"} <= members.keys():
            raise ValueError("Archive is missing MovieLens CSVs")
        args.out.mkdir(parents=True, exist_ok=True)
        for name, info in members.items():
            dest = args.out / name
            temporary = dest.with_suffix(".tmp")
            with archive.open(info) as reader, temporary.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
            temporary.replace(dest)
    print(f"MovieLens inputs: {args.out}")


if __name__ == "__main__":
    main()
