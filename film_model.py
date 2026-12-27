"""Recommend films to a new visitor from a few films they liked.

Four methods share one interface: given a list of liked films, score every film.
All of them work for someone the model has never seen, because that is what the
web page needs. A "like" is a rating of 4 or 5 stars.
"""
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "ml-latest-small"
LIKE = 4.0
NEIGHBOURS = 30          # films kept per film, so the web page stays small
MIN_LIKES = 5            # films with fewer likes give no reliable signal


@dataclass(frozen=True)
class Film:
    id: int
    title: str
    other_title: str
    year: int
    genres: tuple


def tidy(title):
    """Turn "Matrix, The" into "The Matrix"."""
    moved = re.fullmatch(r"(.+), (The|A|An|Le|La|Les|Il|El|Das|Der|Die)", title)
    return f"{moved[2]} {moved[1]}" if moved else title


def load_films(path=DATA / "movies.csv"):
    films = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            match = re.fullmatch(r"(.*?)\s*\((\d{4})\)", row["title"].strip())
            if not match:
                continue
            title, _, rest = match[1].partition(" (")
            other = "; ".join(tidy(name.rstrip(")")) for name in rest.split(" (")) if rest else ""
            genres = tuple(g for g in row["genres"].split("|") if not g.startswith("("))
            films[int(row["movieId"])] = Film(int(row["movieId"]), tidy(title), other, int(match[2]), genres)
    return films


def load_likes(path=DATA / "ratings.csv"):
    """Return {user: [(time, film id), ...]} in time order, for likes only."""
    likes = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if float(row["rating"]) >= LIKE:
                likes.setdefault(int(row["userId"]), []).append((int(row["timestamp"]), int(row["movieId"])))
    return {user: sorted(history) for user, history in likes.items()}


class FilmModel:
    """Learns from {user: [film id, ...]}. Methods return one score per film in self.ids."""

    METHODS = ("factors", "neighbours", "genres", "popular")

    def __init__(self, histories, films, factors=24, weight=8.0, penalty=20.0, shrink=10.0, rounds=12, seed=7):
        counts = {}
        for history in histories.values():
            for film in set(history):
                counts[film] = counts.get(film, 0) + 1
        self.ids = sorted(f for f, n in counts.items() if n >= MIN_LIKES and f in films)
        self.index = {film: i for i, film in enumerate(self.ids)}
        self.likes = np.array([counts[f] for f in self.ids], dtype=float)
        self.weight, self.penalty = weight, penalty

        matrix = np.zeros((len(histories), len(self.ids)))
        for row, history in enumerate(histories.values()):
            matrix[row, [self.index[f] for f in history if f in self.index]] = 1
        self.similar = self._similarity(matrix, shrink)
        self.genre_vectors, self.genre_names = self._genres(films)
        self.item_factors = self._factorise(matrix, factors, rounds, seed)
        self.gram = self.item_factors.T @ self.item_factors

    def _similarity(self, matrix, shrink):
        """How often two films are liked by the same people. Shrink distrusts small counts."""
        together = matrix.T @ matrix
        similar = together / (np.sqrt(np.outer(self.likes, self.likes)) + shrink)
        np.fill_diagonal(similar, 0)
        weakest = np.sort(similar, axis=1)[:, -min(NEIGHBOURS, len(similar))][:, None]
        similar[similar < weakest] = 0
        return similar

    def _genres(self, films):
        names = sorted({g for f in self.ids for g in films[f].genres})
        vectors = np.array([[g in films[f].genres for g in names] for f in self.ids], dtype=float)
        length = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(length == 0, 1, length), names

    def _solve(self, fixed, gram, rows):
        """Least squares where a like counts (1 + weight) times and an unseen film once."""
        base = gram + self.penalty * np.eye(fixed.shape[1])
        solved = np.zeros((len(rows), fixed.shape[1]))
        for i, liked in enumerate(rows):
            if len(liked):
                chosen = fixed[liked]
                solved[i] = np.linalg.solve(base + self.weight * chosen.T @ chosen,
                                            (1 + self.weight) * chosen.sum(axis=0))
        return solved

    def _factorise(self, matrix, factors, rounds, seed):
        items = np.random.default_rng(seed).normal(0, 0.1, (matrix.shape[1], factors))
        by_user = [np.flatnonzero(row) for row in matrix]
        by_item = [np.flatnonzero(column) for column in matrix.T]
        for _ in range(rounds):
            users = self._solve(items, items.T @ items, by_user)
            items = self._solve(users, users.T @ users, by_item)
        return items

    def score(self, liked, method, lesser_known=0.0):
        """lesser_known from 0 to 1 moves well-known films down the list."""
        chosen = [self.index[f] for f in liked if f in self.index]
        if method == "popular" or not chosen:
            scores = np.log(self.likes)
        elif method == "neighbours":
            scores = self.similar[:, chosen].sum(axis=1)
        elif method == "genres":
            scores = self.genre_vectors @ self.genre_vectors[chosen].sum(axis=0)
        elif method == "factors":
            scores = self.item_factors @ self._solve(self.item_factors, self.gram, [chosen])[0]
        else:
            raise ValueError(f"Unknown method: {method}")
        spread = scores.std() or 1.0
        fame = np.log(self.likes)
        return scores / spread - lesser_known * fame / fame.std()

    def recommend(self, liked, method="factors", count=10, lesser_known=0.0):
        scores = self.score(liked, method, lesser_known)
        seen = set(liked)
        order = sorted(range(len(self.ids)), key=lambda i: (-scores[i], -self.likes[i], self.ids[i]))
        return [self.ids[i] for i in order if self.ids[i] not in seen][:count]
