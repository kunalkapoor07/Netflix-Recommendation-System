"""Test every method on later visitors the models never saw.

People are ordered by when they first rated a film. Models learn from the
earliest 80%. For each later person, the first half of their likes is shown to
the model and the second half is what it has to find. Settings were chosen on
the last eighth of the training people, never on the test people.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import film_model

TRAIN_SHARE = 0.8
K = 10
MIN_HISTORY = 10
OUTPUT = Path(__file__).resolve().parent / "data" / "results.json"
GRID = [dict(factors=f, weight=w, penalty=p) for f in (12, 24, 48) for w in (4.0, 15.0) for p in (5.0, 20.0)]
SHRINKS = (0.0, 10.0, 30.0)


def split(likes, share=TRAIN_SHARE):
    """Return (training histories, test cases). No training like is later than the first test person."""
    people = sorted(likes, key=lambda user: (likes[user][0][0], user))
    cut = int(len(people) * share)
    start = likes[people[cut]][0][0]
    train = {u: [film for time, film in likes[u] if time < start] for u in people[:cut]}
    cases = {}
    for user in people[cut:]:
        history = [film for _, film in likes[user]]
        if len(history) >= MIN_HISTORY:
            middle = len(history) // 2
            cases[user] = (history[:middle], set(history[middle:]))
    return train, cases


def measure(model, cases, method, lesser_known=0.0):
    """Per-person scores, so differences between methods can be checked."""
    ndcg, precision, shown = [], [], set()
    famous = set(np.array(model.ids)[np.argsort(-model.likes)[:100]])
    famous_shown = 0
    for liked, hidden in cases.values():
        picks = model.recommend(liked, method, K, lesser_known)
        hits = [film in hidden for film in picks]
        ideal = sum(1 / np.log2(i + 2) for i in range(min(K, len(hidden))))
        ndcg.append(sum(hit / np.log2(i + 2) for i, hit in enumerate(hits)) / ideal)
        precision.append(sum(hits) / K)
        shown.update(picks)
        famous_shown += sum(film in famous for film in picks)
    return {"ndcg": np.array(ndcg), "precision": np.array(precision), "coverage": len(shown) / len(model.ids),
            "famous": famous_shown / (K * len(cases))}


def choose_settings(train_histories, films, likes):
    """Pick settings by holding out the last eighth of the training people."""
    subset = {user: likes[user] for user in train_histories}
    fit, cases = split(subset, 0.875)
    best = max(GRID, key=lambda s: measure(film_model.FilmModel(fit, films, **s), cases, "factors")["ndcg"].mean())
    shrink = max(SHRINKS, key=lambda s: measure(film_model.FilmModel(fit, films, factors=2, rounds=1, shrink=s),
                                               cases, "neighbours")["ndcg"].mean())
    return {**best, "shrink": shrink}


def difference(a, b, seed=1, repeats=5000):
    """95% range for the average difference, by resampling people."""
    gaps = a - b
    draws = np.random.default_rng(seed).integers(0, len(gaps), (repeats, len(gaps)))
    return [round(float(v), 3) for v in np.quantile(gaps[draws].mean(axis=1), [0.025, 0.975])]


def run():
    films, likes = film_model.load_films(), film_model.load_likes()
    train, cases = split(likes)
    settings = choose_settings(train, films, likes)
    model = film_model.FilmModel(train, films, **settings)
    raw = {method: measure(model, cases, method) for method in film_model.FilmModel.METHODS}
    popular = raw["popular"]["ndcg"]
    methods = {name: {"ndcg": round(float(r["ndcg"].mean()), 3), "hits_in_10": round(float(r["precision"].mean() * K), 2),
                      "coverage": round(r["coverage"], 3), "from_top_100": round(r["famous"], 3),
                      "ndcg_gain_over_popular": difference(r["ndcg"], popular)} for name, r in raw.items()}
    slider = [{"lesser_known": level, "hits_in_10": round(float(r["precision"].mean() * K), 2),
               "from_top_100": round(r["famous"], 3)}
              for level in (0.0, 0.25, 0.5, 0.75, 1.0) for r in [measure(model, cases, "factors", level)]]
    return {"train_people": len(train), "test_people": len(cases), "films": len(model.ids), "settings": settings,
            "methods": methods, "lesser_known": slider}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="write data/results.json")
    text = json.dumps(run(), indent=2)
    if parser.parse_args().save:
        OUTPUT.write_text(text + "\n", encoding="utf-8")
    print(text)
