"""Test every method on people who joined after the model stopped learning.

Models learn from likes given before 2019. People who first rated a film in
2019 or later are the test: each method sees the first half of the films a
person liked and has to find the second half. Settings were chosen the same way
one year earlier, with people who joined in 2018.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fetch_ratings
import film_model
from film_model import FilmModel

K = 10
MIN_HISTORY = 10
TEST_PEOPLE = 5000
CAUTIONS = (100.0, 500.0, 2000.0)
BLENDS = (0.0, 1.0, 2.0, 4.0)
GIVEN = (1, 3, 5, None)       # films a visitor names. None means all of the first half
OUTPUT = Path(__file__).resolve().parent / "data" / "results.json"


def split(likes, start, end=None, people=TEST_PEOPLE, seed=1):
    """Likes given before start, and test cases from people who joined from start until end."""
    joined = likes.groupby("userId").timestamp.transform("min")
    start = pd.Timestamp(start).timestamp()
    end = pd.Timestamp(end).timestamp() if end else np.inf
    later = likes[(joined >= start) & (joined < end)].groupby("userId").movieId.apply(list)
    later = later[later.str.len() >= MIN_HISTORY]
    later = later.sample(min(people, len(later)), random_state=seed)
    return likes[likes.timestamp < start], [(h[:len(h) // 2], set(h[len(h) // 2:])) for h in later]


def measure(model, cases, method, lesser_known=0.0, shown_films=None):
    """Per-person results, so differences between methods can be checked."""
    lists = [liked[-shown_films:] if shown_films else liked for liked, _ in cases]
    skip = [set(liked) for liked, _ in cases]
    picks = model.recommend(lists, method, K + (0 if not shown_films else 200), lesser_known)
    famous = set(model.ids[np.argsort(-model.likes)[:100]].tolist())
    weights = 1 / np.log2(np.arange(K) + 2)
    ndcg, hits, from_famous, shown = [], [], 0, set()
    for row, seen, (_, hidden) in zip(picks.tolist(), skip, cases):
        row = [film for film in row if film not in seen][:K]
        found = np.array([film in hidden for film in row])
        ndcg.append((found * weights).sum() / weights[:min(K, len(hidden))].sum())
        hits.append(found.sum())
        from_famous += sum(film in famous for film in row)
        shown.update(row)
    return {"ndcg": np.array(ndcg), "hits": np.array(hits), "films_shown": len(shown), "famous": from_famous / K / len(cases)}


def gain(a, b, seed=1, repeats=2000):
    """95% range for the average difference, by resampling people."""
    gaps = a - b
    draws = np.random.default_rng(seed).integers(0, len(gaps), (repeats, len(gaps)))
    return [round(float(v), 3) for v in np.quantile(gaps[draws].mean(axis=1), [0.025, 0.975])]


def choose_settings(likes, films):
    """The settings with the best ranking score, averaged over short and long lists of liked films."""
    train, cases = split(likes, "2018-01-01", "2019-01-01", people=2500)
    model, tried = FilmModel(train, films), []
    for model.caution in CAUTIONS:
        model.__dict__.pop("taste", None)      # learn the links again
        for model.blend in BLENDS:
            scores = [measure(model, cases, "taste", shown_films=n)["ndcg"].mean() for n in GIVEN]
            tried.append({"caution": model.caution, "blend": model.blend, "ndcg": round(float(np.mean(scores)), 4)})
    best = max(tried, key=lambda t: t["ndcg"])
    return {"caution": best["caution"], "blend": best["blend"]}, tried


def run():
    fetch_ratings.fetch()
    films, likes = film_model.load_films(fetch_ratings.MOVIES), film_model.load_likes(fetch_ratings.RATINGS)
    settings, tried = choose_settings(likes, films)
    train, cases = split(likes, "2019-01-01")
    model = FilmModel(train, films, **settings)
    raw = {method: measure(model, cases, method) for method in film_model.METHODS}
    summary = lambda r: {"ndcg": round(float(r["ndcg"].mean()), 3), "hits_in_10": round(float(r["hits"].mean()), 2),
                         "from_top_100": round(float(r["famous"]), 3), "films_shown": r["films_shown"]}
    methods = {name: {**summary(r), "taste_gain": gain(raw["taste"]["ndcg"], r["ndcg"])} for name, r in raw.items()}
    slider = [{"lesser_known": level, **summary(measure(model, cases, "taste", level))} for level in (0.0, 0.25, 0.5, 0.75, 1.0)]
    few = [{"films_given": n, **{m: summary(measure(model, cases, m, shown_films=n)) for m in ("taste", "neighbours", "popular")}}
           for n in GIVEN[:3]]
    # The same method with fewer people to learn from, always scored on the same films.
    known, rng, learning = set(model.ids.tolist()), np.random.default_rng(1), []
    everyone = train.userId.unique()
    for size in (600, 6000, 60000):
        part = train[train.userId.isin(rng.choice(everyone, size, replace=False)) & train.movieId.isin(known)]
        smaller = FilmModel(part, films, max(5.0, settings["caution"] * size / len(everyone)),
                            settings["blend"], min_likes=5)
        learning.append({"people": size, "films": len(smaller.ids), **summary(measure(smaller, cases, "taste"))})
    learning.append({"people": len(everyone), "films": len(model.ids), **summary(raw["taste"])})
    return {"train_people": len(everyone), "train_likes": len(train), "test_people": len(cases), "films": len(model.ids),
            "settings": settings, "settings_tried": tried, "methods": methods, "lesser_known": slider,
            "few_films": few, "learning": learning}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="write data/results.json")
    save = parser.parse_args().save
    text = json.dumps(run(), indent=1)
    if save:
        OUTPUT.write_text(text + "\n", encoding="utf-8")
    print(text)
