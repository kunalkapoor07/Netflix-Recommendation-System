import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate
import film_model
from film_model import Film, FilmModel, read_film, strongest, tidy

SMALL = Path(__file__).resolve().parents[1] / "data" / "ml-latest-small"
FILMS = {i: Film(i, f"Film {i}", "", 2000, ("Drama",) if i < 5 else ("Comedy",)) for i in range(1, 9)}
# Two groups of people with separate tastes: films 1 to 4 and films 5 to 8.
GROUPS = {**{u: [1, 2, 3, 4] for u in range(8)}, **{u: [5, 6, 7, 8] for u in range(8, 14)}}
LIKES = pd.DataFrame([(u, f, 0) for u, films in GROUPS.items() for f in films], columns=["userId", "movieId", "timestamp"])


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = FilmModel(LIKES, FILMS, caution=1.0, min_likes=1)

    def pick(self, liked, method, count):
        return self.model.recommend([liked], method, count)[0].tolist()

    def test_every_personal_method_finds_the_right_group(self):
        for method in ("taste", "neighbours", "genres"):
            with self.subTest(method=method):
                self.assertEqual(set(self.pick([5, 6], method, 2)), {7, 8})

    def test_popular_ignores_taste_and_liked_films_are_left_out(self):
        self.assertEqual(self.pick([1, 5], "popular", 3), [2, 3, 4])

    def test_new_visitor_and_unknown_film_fall_back_to_popular(self):
        popular = self.pick([], "popular", 4)
        self.assertEqual(self.pick([], "taste", 4), popular)
        self.assertEqual(self.pick([999], "taste", 4), popular)

    def test_taste_links_solve_the_least_squares_problem(self):
        """Each column must match ridge regression on all the other films, solved separately."""
        rng = np.random.default_rng(0)
        table = rng.random((40, 8)) < 0.5
        likes = pd.DataFrame([(u, f + 1, 0) for u, f in np.argwhere(table)], columns=["userId", "movieId", "timestamp"])
        model = FilmModel(likes, FILMS, caution=3.0, min_likes=1)
        x = table.astype(float)
        for j in range(8):
            others = [i for i in range(8) if i != j]
            a = x[:, others]
            expected = np.linalg.solve(a.T @ a + 3.0 * np.eye(7), a.T @ x[:, j])
            np.testing.assert_allclose(model.taste[others, j], expected, atol=1e-9)

    def test_strongest_keeps_large_negative_links(self):
        self.assertEqual(strongest(np.array([[0.1, -0.9, 0.5, 0.0]]), 2).tolist(), [[0, -0.9, 0.5, 0]])

    def test_titles(self):
        self.assertEqual(tidy("Matrix, The"), "The Matrix")
        self.assertEqual(tidy("Monsters, Inc."), "Monsters, Inc.")
        self.assertIsNone(read_film(1, "No year here", "Drama"))


class Split(unittest.TestCase):
    """The split and the scoring on MovieLens' small dataset, which is kept in the repository."""

    @classmethod
    def setUpClass(cls):
        cls.films, cls.likes = film_model.load_films(SMALL / "movies.csv"), film_model.load_likes(SMALL / "ratings.csv")
        cls.start = pd.Timestamp("2015-01-01").timestamp()
        cls.train, cls.cases = evaluate.split(cls.likes, "2015-01-01")

    def test_training_stops_before_the_test_people_join(self):
        self.assertLess(self.train.timestamp.max(), self.start)
        self.assertEqual(len(self.train), (self.likes.timestamp < self.start).sum())
        joined = self.likes.groupby("userId").timestamp.min()
        eligible = self.likes[self.likes.userId.isin(joined[joined >= self.start].index)].groupby("userId").size()
        self.assertEqual(len(self.cases), (eligible >= evaluate.MIN_HISTORY).sum())

    def test_shown_and_hidden_likes_do_not_overlap(self):
        self.assertTrue(self.cases and all(not set(shown) & hidden for shown, hidden in self.cases))

    def test_a_perfect_list_scores_one_and_already_seen_films_never_count(self):
        model = FilmModel(self.train, self.films, 20.0, min_likes=5)
        seen = [1, 260, 296]
        best = [f for f in model.recommend([seen], "taste", 10)[0].tolist()]
        found = evaluate.measure(model, [(seen, set(best))], "taste")
        self.assertAlmostEqual(found["ndcg"][0], 1.0)
        self.assertEqual(found["hits"][0], 10)
        short = evaluate.measure(model, [(seen, {260, 296})], "taste", shown_films=1)
        self.assertEqual(short["hits"][0], 0)


if __name__ == "__main__":
    unittest.main()
