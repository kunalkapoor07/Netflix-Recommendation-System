"""Train on everyone and write docs/data.js for the web page."""
import json
from pathlib import Path

import numpy as np

import film_model

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "docs" / "data.js"


def train_final():
    """The page uses all the data. Its test results come from the earlier split in evaluate.py."""
    results = json.loads((BASE / "data" / "results.json").read_text(encoding="utf-8"))
    films, likes = film_model.load_films(), film_model.load_likes()
    histories = {user: [film for _, film in history] for user, history in likes.items()}
    return film_model.FilmModel(histories, films, **results["settings"]), films, results


def build():
    model, films, results = train_final()
    rows = []
    for i, film_id in enumerate(model.ids):
        film = films[film_id]
        neighbours = []
        for j in np.flatnonzero(model.similar[i]):
            neighbours += [int(j), round(float(model.similar[i, j]) * 1000)]
        rows.append([film.id, film.title, film.other_title, film.year, [model.genre_names.index(g) for g in film.genres],
                     int(model.likes[i]), [round(float(v) * 1000) for v in model.item_factors[i]], neighbours])
    return {"genres": model.genre_names, "weight": model.weight, "penalty": model.penalty,
            "people": len(film_model.load_likes()), "films": rows, "results": results}


if __name__ == "__main__":
    text = json.dumps(build(), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    OUTPUT.write_text(f"const DATA = {text};\n", encoding="utf-8")
