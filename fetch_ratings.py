"""Download MovieLens 32M (239 MB) into data/raw and check that it arrived intact."""
import hashlib
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
MD5 = "d472be332d4daa821edc399621853b57"      # published beside the file
FOLDER = Path(__file__).resolve().parent / "data" / "raw"
RATINGS, MOVIES, LINKS = (FOLDER / "ml-32m" / name for name in ("ratings.csv", "movies.csv", "links.csv"))


def fetch():
    if all(path.exists() for path in (RATINGS, MOVIES, LINKS)):
        return
    FOLDER.mkdir(parents=True, exist_ok=True)
    archive = FOLDER / "ml-32m.zip"
    urllib.request.urlretrieve(URL, archive)
    with archive.open("rb") as handle:
        found = hashlib.file_digest(handle, "md5").hexdigest()
    if found != MD5:
        archive.unlink()
        raise SystemExit(f"The download is damaged (checksum {found}). Please run this again.")
    with zipfile.ZipFile(archive) as bundle:
        for name in ("ratings.csv", "movies.csv", "links.csv", "README.txt"):
            bundle.extract(f"ml-32m/{name}", FOLDER)
    archive.unlink()


if __name__ == "__main__":
    fetch()
    print(f"Ready: {RATINGS}")
