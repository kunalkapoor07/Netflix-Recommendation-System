import unittest

import evaluate
import film_model
from film_model import Film, FilmModel, tidy

FILMS = {i: Film(i, f"Film {i}", "", 2000, ("Drama",) if i < 5 else ("Comedy",)) for i in range(1, 9)}
# Two groups of people with separate tastes: films 1 to 4 and films 5 to 8.
PEOPLE = {**{u: [1, 2, 3, 4] for u in range(8)}, **{u: [5, 6, 7, 8] for u in range(8, 14)}}


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = FilmModel(PEOPLE, FILMS, factors=2, penalty=1.0, shrink=0.0)

    def test_every_personal_method_finds_the_right_group(self):
        for method in ("factors", "neighbours", "genres"):
            with self.subTest(method=method):
                self.assertEqual(set(self.model.recommend([5, 6], method, 2)), {7, 8})

    def test_popular_ignores_taste_and_liked_films_are_left_out(self):
        self.assertEqual(self.model.recommend([1, 5], "popular", 3), [2, 3, 4])

    def test_new_visitor_and_unknown_film_fall_back_to_popular(self):
        popular = self.model.recommend([], "popular", 4)
        self.assertEqual(self.model.recommend([], "factors", 4), popular)
        self.assertEqual(self.model.recommend([999], "factors", 4), popular)

    def test_titles(self):
        self.assertEqual(tidy("Matrix, The"), "The Matrix")
        self.assertEqual(tidy("Monsters, Inc."), "Monsters, Inc.")


class Split(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.likes = film_model.load_likes()
        cls.train, cls.cases = evaluate.split(cls.likes)

    def test_nobody_is_in_both_sides(self):
        self.assertFalse(set(self.train) & set(self.cases))

    def test_no_training_like_is_later_than_the_test_start(self):
        people = sorted(self.likes, key=lambda u: (self.likes[u][0][0], u))
        start = self.likes[people[int(len(people) * evaluate.TRAIN_SHARE)]][0][0]
        kept = sum(len(films) for films in self.train.values())
        earlier = sum(time < start for u in self.train for time, _ in self.likes[u])
        self.assertEqual(kept, earlier)

    def test_shown_and_hidden_likes_do_not_overlap(self):
        self.assertTrue(all(not set(shown) & hidden for shown, hidden in self.cases.values()))


if __name__ == "__main__":
    unittest.main()
