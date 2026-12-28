"""Train on everyone and write docs/data.js for the web page."""
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fetch_ratings
import film_model

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "docs" / "data.js"
STEP = 1 / 20000          # weights are saved as whole numbers of this size


def pack(links, count):
    """Two base64 texts: which films each film links to, and how strongly. Every film gets the same number."""
    to = np.sort(np.argpartition(-np.abs(links), count - 1, axis=1)[:, :count], axis=1)
    weight = np.round(np.take_along_axis(links, to, axis=1) / STEP).astype("<i2")
    return [base64.b64encode(part.tobytes()).decode() for part in (to.astype("<u2"), weight)]


def build():
    """The page learns from everyone. Its test results come from the earlier split in evaluate.py."""
    fetch_ratings.fetch()
    results = json.loads((BASE / "data" / "results.json").read_text(encoding="utf-8"))
    results.pop("settings_tried")
    films, likes = film_model.load_films(fetch_ratings.MOVIES), film_model.load_likes(fetch_ratings.RATINGS)
    model = film_model.FilmModel(likes, films, **results["settings"])
    imdb = pd.read_csv(fetch_ratings.LINKS, index_col="movieId").imdbId
    genres = sorted({g for f in model.ids for g in films[f].genres})
    rows = [[film.id, film.title, film.other_title, film.year, [genres.index(g) for g in film.genres],
             int(model.likes[i]), int(imdb[film.id])] for i, film in enumerate(films[f] for f in model.ids)]
    return {"genres": genres, "people": model.people, "likes": len(likes), "step": STEP, "blend": model.blend, "films": rows,
            "taste": pack(model.taste, film_model.LINKS), "neighbours": pack(model.neighbours, film_model.NEIGHBOURS), "results": results}


if __name__ == "__main__":
    text = json.dumps(build(), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    OUTPUT.write_text(f"const DATA = {text};\n", encoding="utf-8")
