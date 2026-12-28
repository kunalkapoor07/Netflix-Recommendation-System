"""Compare the page with the Python model in Chrome, and use it the way a visitor would."""
import base64
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

import film_model
from film_model import Film, FilmModel

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def saved_model():
    """A Python model that holds the film links saved in docs/data.js."""
    data = json.loads((DOCS / "data.js").read_text(encoding="utf-8").removeprefix("const DATA = ").rstrip(";\n"))
    model = FilmModel.__new__(FilmModel)
    model.films = {r[0]: Film(r[0], r[1], r[2], r[3], tuple(data["genres"][g] for g in r[4])) for r in data["films"]}
    model.ids, model.likes, model.blend = np.array(list(model.films)), np.array([r[5] for r in data["films"]], float), data["blend"]
    model.index = {film: i for i, film in enumerate(model.ids.tolist())}
    for name in ("taste", "neighbours"):
        to, weight = (np.frombuffer(base64.b64decode(text), kind).reshape(len(model.ids), -1)
                      for text, kind in zip(data[name], ("<u2", "<i2")))
        links = np.zeros((len(model.ids),) * 2)
        np.put_along_axis(links, to.astype(int), weight * data["step"], axis=1)
        setattr(model, name, links)
    return model, data


class Page(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.data = saved_model()
        cls.playwright = sync_playwright().start()
        cls.browser = cls.playwright.chromium.launch(channel="chrome")

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()

    def setUp(self):
        self.errors = []
        self.page = self.browser.new_page(viewport={"width": 390, "height": 800})
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.goto((DOCS / "index.html").as_uri())

    def tearDown(self):
        overflow = self.page.evaluate("document.documentElement.scrollWidth - innerWidth")
        self.page.close()
        self.assertEqual(self.errors, [])
        self.assertLessEqual(overflow, 0, "the page scrolls sideways on a phone")

    def upload(self, text):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.csv"
            path.write_text(text, encoding="utf-8")
            self.page.set_input_files("#file", str(path))
            self.page.wait_for_selector("#history[open]")

    def test_page_shows_the_saved_results(self):
        saved = json.loads((ROOT / "data" / "results.json").read_text(encoding="utf-8"))
        saved.pop("settings_tried")
        self.assertEqual(self.data["results"], saved)

    def test_scores_match_python(self):
        for liked in ([1, 4886, 4306], [1214], [], [1, 260, 296, 318, 356, 527, 593, 2571]):
            for method in film_model.METHODS:
                with self.subTest(liked=liked, method=method):
                    theirs = self.page.evaluate("([ids, m]) => scoreAll(ids.map(id => byId.get(id)), m, 0.5)", [liked, method])
                    ours = self.model.score([liked], method, 0.5)[0]
                    free = np.isfinite(ours)
                    self.assertLess(np.abs(np.array(theirs)[free] - ours[free]).max(), 1e-3)

    def test_the_reason_is_the_liked_film_that_added_most(self):
        liked = [1, 1214, 296]
        picks, named = self.page.evaluate("""ids => { const l = ids.map(id => byId.get(id)), p = recommend(l, 'taste');
            return [p.map(f => f.id), reasons(l, p).map(f => f && f.id)]; }""", liked)
        at = self.model.index
        for pick, reason in zip(picks, named):
            added = [self.model.taste[at[f], at[pick]] + self.model.blend / 9 * self.model.neighbours[at[f], at[pick]] for f in liked]
            self.assertEqual(reason, liked[int(np.argmax(added))])

    def test_search_add_and_share(self):
        self.page.fill("#search", "amelie")
        self.page.press("#search", "Enter")
        self.assertIn("Amelie", self.page.locator("#liked").inner_text())
        self.assertNotIn("Toy Story", self.page.locator("#liked").inner_text())
        self.assertEqual(self.page.locator("#results > li").count(), 10)
        self.assertIn("Because you like Amelie", self.page.locator("#results").inner_text())
        self.page.reload()
        self.assertIn("Amelie", self.page.locator("#liked").inner_text())

    def test_clear_hide_genre_and_year(self):
        self.page.click("#clear")
        self.assertEqual(self.page.locator("#picks-title").inner_text(), "Most popular films")
        first = self.page.locator("#results .title").first.inner_text()
        self.page.locator("#results .quiet").first.click()
        self.assertNotEqual(first, self.page.locator("#results .title").first.inner_text())
        self.page.reload()
        self.assertNotEqual(first, self.page.locator("#results .title").first.inner_text())
        self.page.select_option("#genre", label="Horror")
        self.page.select_option("#since", "2015")
        shown = self.page.evaluate("recommend([], 'taste', {genre: DATA.genres.indexOf('Horror'), since: 2015}).map(f => f.id)")
        self.assertEqual(len(shown), 10)
        self.assertTrue(all("Horror" in self.model.films[i].genres and self.model.films[i].year >= 2015 for i in shown))
        self.assertTrue(all(int(t.split(" ")[0]) >= 2015 for t in self.page.locator("#results p:not(.why)").all_inner_texts()))

    def test_compare_and_details(self):
        self.page.locator("#tab-picks").press("ArrowRight")
        self.assertEqual(self.page.locator("#columns section").count(), 4)
        self.page.locator("#columns .title").first.click()
        self.assertGreater(self.page.locator("#film-similar li").count(), 0)
        self.assertRegex(self.page.locator("#film-imdb").get_attribute("href"), r"^https://www\.imdb\.com/title/tt\d{7,}/$")

    def test_import_from_netflix_asks_which_were_liked(self):
        self.upload('Title,Date\n"The Matrix","1/2/24"\n"Stranger Things: Season 1: Chapter One","1/3/24"\n"Am\u00e9lie","1/4/24"\n')
        self.assertIn("2 of 3 rows from Netflix", self.page.locator("#import-note").inner_text())
        self.assertEqual(self.page.locator("#import-list input:checked").count(), 0)
        self.page.get_by_role("checkbox", name="The Matrix").check()
        self.page.click("#import-use")
        self.assertIn("The Matrix", self.page.locator("#liked").inner_text())
        self.assertNotIn("Toy Story", self.page.locator("#liked").inner_text())
        self.assertIn("1 film is hidden", self.page.locator("#hidden-note").inner_text())

    def test_import_uses_ratings_and_years(self):
        self.upload("Date,Name,Year,Letterboxd URI,Rating\n2024-01-01,Titanic,1953,x,4.5\n2024-01-01,Toy Story,1995,x,2\n")
        ticked = self.page.evaluate("found.map(f => [f.film.year, f.liked])")
        self.assertNotIn([1997, True], ticked)
        self.assertIn([1995, False], ticked)
        rows = self.page.evaluate("readHistory('Const,Your Rating,Title,Year\\ntt1,9,Alien,1979\\ntt2,5,Aliens,1986').films.map(f => [f.film.title, f.liked])")
        self.assertEqual(rows, [["Alien", True], ["Aliens", False]])

    def test_a_wrong_file_is_explained(self):
        self.upload("a,b\n1,2\n")
        self.assertIn("no Title or Name column", self.page.locator("#import-note").inner_text())
        self.assertFalse(self.page.locator("#import-use").is_visible())


if __name__ == "__main__":
    unittest.main()
