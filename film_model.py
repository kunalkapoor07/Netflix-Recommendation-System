"""Recommend films to a new visitor from a few films they liked.

Every method scores films as a sum with one part per liked film, so it works for
someone the model has never seen and can say which liked film caused a pick.
A "like" is a rating of 4 or 5 stars.
"""
import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
import scipy.sparse as sparse

LIKE = 4.0
MIN_LIKES = 200          # films with fewer likes are left out
LINKS = 60               # taste links kept per film, so the web page stays small
NEIGHBOURS = 30          # and neighbour links
BLEND = 2.0              # how much neighbours help the taste model when few films are known
METHODS = ("taste", "neighbours", "genres", "popular")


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


def read_film(film_id, name, genres):
    """Split "City of Lost Children, The (Cité ..., La) (1995)" into its parts. None without a year."""
    match = re.fullmatch(r"(.*?)\s*\((\d{4})\)", name.strip())
    if not match:
        return None
    title, _, rest = match[1].partition(" (")
    other = "; ".join(tidy(part.rstrip(")")) for part in rest.split(" (")) if rest else ""
    kept = tuple(g for g in genres.split("|") if not g.startswith("("))
    return Film(int(film_id), tidy(title), other, int(match[2]), kept)


def load_films(path):
    rows = pd.read_csv(path).itertuples(index=False)
    return {film.id: film for film in (read_film(*row) for row in rows) if film}


def load_likes(path):
    """One row per like, oldest first for each person."""
    ratings = pd.read_csv(path, dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"})
    likes = ratings.loc[ratings.rating >= LIKE, ["userId", "movieId", "timestamp"]]
    return likes.sort_values(["userId", "timestamp", "movieId"], ignore_index=True)


def strongest(matrix, count):
    """Keep the largest links in each row, by size, and drop the rest."""
    if count >= matrix.shape[1]:
        return matrix.copy()
    size = np.abs(matrix)
    limit = np.partition(size, -count, axis=1)[:, -count][:, None]
    return np.where(size < limit, 0, matrix)


class FilmModel:
    """Learns from a table of likes. Row i, column j of a link table is what liking film i adds to film j."""

    def __init__(self, likes, films, caution=500.0, blend=BLEND, min_likes=MIN_LIKES):
        counts = likes.movieId.value_counts()
        self.ids = np.array(sorted(f for f, n in counts.items() if n >= min_likes and f in films))
        self.index = {int(film): i for i, film in enumerate(self.ids)}
        self.films, self.caution, self.blend = films, caution, blend
        kept = likes[likes.movieId.isin(self.index)]
        people, _ = pd.factorize(kept.userId)
        self.people = likes.userId.nunique()
        table = sparse.csr_matrix((np.ones(len(kept), "float32"), (people, np.searchsorted(self.ids, kept.movieId))),
                                  shape=(people.max() + 1, len(self.ids)))
        self.together = np.asarray((table.T @ table).todense(), dtype=float)   # people who liked both films
        self.likes = np.diag(self.together).copy()

    @cached_property
    def taste(self):
        """EASE (Steck, 2019): predict each film from all the others by least squares, solved exactly.

        A link is what a liked film adds once the other liked films are known, so
        two films by the same director do not count twice. A higher caution trusts
        small groups of people less. With only a few liked films there is little to
        untangle, so score() adds some of the plain neighbour links as well.
        """
        inverse = np.linalg.inv(self.together + self.caution * np.eye(len(self.ids)))
        links = inverse / -np.diag(inverse)
        np.fill_diagonal(links, 0)
        return strongest(links, LINKS)

    @cached_property
    def neighbours(self):
        """How often two films are liked by the same people."""
        links = self.together / np.sqrt(np.outer(self.likes, self.likes))
        np.fill_diagonal(links, 0)
        return strongest(links, NEIGHBOURS)

    @cached_property
    def genres(self):
        names = sorted({g for f in self.ids for g in self.films[f].genres})
        has = np.array([[g in self.films[f].genres for g in names] for f in self.ids], dtype=float)
        has /= np.maximum(np.linalg.norm(has, axis=1, keepdims=True), 1)
        links = has @ has.T
        np.fill_diagonal(links, 0)
        return links

    def score(self, liked, method="taste", lesser_known=0.0):
        """One row per list of liked films, one column per film. lesser_known moves famous films down."""
        chosen = np.zeros((len(liked), len(self.ids)), "float32")
        for row, history in enumerate(liked):
            chosen[row, [self.index[f] for f in history if f in self.index]] = 1
        fame = np.log(self.likes)
        if method == "popular":
            scores = np.tile(fame, (len(liked), 1))
        elif method in METHODS:
            scores = chosen @ getattr(self, method).astype("float32")
            if method == "taste":
                known = np.maximum(chosen.sum(axis=1, keepdims=True), 1)
                scores += self.blend / known ** 2 * (chosen @ self.neighbours.astype("float32"))
        else:
            raise ValueError(f"Unknown method: {method}")
        scores[~chosen.any(axis=1)] = fame
        spread = scores.std(axis=1, keepdims=True)
        scores = scores / np.where(spread == 0, 1, spread) - lesser_known * fame / fame.std()
        scores[chosen > 0] = -np.inf
        return scores

    def recommend(self, liked, method="taste", count=10, lesser_known=0.0):
        """Film ids for each list, best first. Ties go to the better-known film."""
        order = np.argsort(-self.likes, kind="stable")
        ranked = np.argsort(-self.score(liked, method, lesser_known)[:, order], axis=1, kind="stable")[:, :count]
        return self.ids[order][ranked]
