"""Slow check, run by hand: repeat the published test and rebuild the page data.

Downloads 239 MB the first time and needs about 6 GB of memory.
    python -m unittest tests.check_published
"""
import json
import unittest

import evaluate
import generate_site_data


class Published(unittest.TestCase):
    def test_results_can_be_repeated(self):
        saved, again = json.loads(evaluate.OUTPUT.read_text(encoding="utf-8")), evaluate.run()
        self.assertEqual(again["settings"], saved["settings"])
        for name, row in saved["methods"].items():
            self.assertAlmostEqual(again["methods"][name]["ndcg"], row["ndcg"], delta=0.002)

    def test_page_data_is_current(self):
        text = generate_site_data.OUTPUT.read_text(encoding="utf-8")
        saved, again = json.loads(text.removeprefix("const DATA = ").rstrip(";\n")), generate_site_data.build()
        self.assertEqual(again["films"], saved["films"])
        self.assertEqual(again["results"], saved["results"])


if __name__ == "__main__":
    unittest.main()
