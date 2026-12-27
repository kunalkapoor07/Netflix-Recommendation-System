"""Check the saved page data and compare the page with the Python model in Chrome."""
import json
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

import evaluate
import generate_site_data

DOCS = Path(__file__).resolve().parents[1] / "docs"


class SavedNumbers(unittest.TestCase):
    def test_published_results_can_be_repeated(self):
        saved = json.loads(evaluate.OUTPUT.read_text(encoding="utf-8"))
        again = evaluate.run()
        self.assertEqual(again["settings"], saved["settings"])
        self.assertEqual(again["test_people"], saved["test_people"])
        for name, row in saved["methods"].items():
            self.assertAlmostEqual(again["methods"][name]["ndcg"], row["ndcg"], delta=0.005)
        low, _ = saved["methods"]["factors"]["ndcg_gain_over_popular"]
        self.assertGreater(low, 0, "the taste model no longer clearly beats popularity")


class Page(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.films, cls.results = generate_site_data.train_final()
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

    def test_page_holds_the_current_model(self):
        ids, results = self.page.evaluate("[FILMS.map(f => f.id), DATA.results]")
        self.assertEqual(ids, self.model.ids)
        self.assertEqual(results, self.results)

    def test_scores_match_python(self):
        for liked in ([1, 4886, 4306], [1214, 541]):
            for method in self.model.METHODS:
                with self.subTest(liked=liked, method=method):
                    theirs = self.page.evaluate(
                        "([ids, m]) => scoreAll(ids.map(id => byId.get(id)), m, 0.5)", [liked, method])
                    ours = self.model.score(liked, method, 0.5)
                    # The page stores three decimals, so allow a small gap on scores with a spread of 1.
                    self.assertLess(max(abs(a - b) for a, b in zip(theirs, ours)), 0.05)

    def test_search_add_and_share(self):
        self.page.fill("#search", "amelie")
        self.page.press("#search", "Enter")
        self.assertIn("Amelie", self.page.locator("#liked").inner_text())
        self.assertNotIn("Toy Story", self.page.locator("#liked").inner_text())
        self.assertEqual(self.page.locator("#results > li").count(), 10)
        self.assertIn("Because you like Amelie", self.page.locator("#results").inner_text())
        self.page.reload()
        self.assertIn("Amelie", self.page.locator("#liked").inner_text())

    def test_clear_hide_and_genre(self):
        self.page.click("#clear")
        self.assertEqual(self.page.locator("#picks-title").inner_text(), "Most popular films")
        first = self.page.locator("#results .title").first.inner_text()
        self.page.locator("#results .quiet").first.click()
        self.assertNotEqual(first, self.page.locator("#results .title").first.inner_text())
        self.page.select_option("#genre", label="Horror")
        self.assertTrue(all("Horror" in self.films[i].genres for i in self.page.evaluate(
            "recommend([], 'factors', {genre: DATA.genres.indexOf('Horror')}).map(f => f.id)")))

    def test_compare_and_details(self):
        self.page.locator("#tab-picks").press("ArrowRight")
        self.assertEqual(self.page.locator("#columns section").count(), 4)
        self.page.locator("#columns .title").first.click()
        self.assertGreater(self.page.locator("#film-similar li").count(), 0)


if __name__ == "__main__":
    unittest.main()
