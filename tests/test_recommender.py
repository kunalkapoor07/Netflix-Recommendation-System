import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
import unittest
from recommender import Rating, Recommender, chronological_split, evaluate, ranking_metrics

ROWS=[Rating('a','1',5,'2024-01-01'),Rating('b','2',4,'2024-01-01'),
      Rating('a','2',4,'2024-01-02'),Rating('b','1',4,'2024-01-02'),
      Rating('a','3',5,'2024-01-03'),Rating('new','1',4,'2024-01-03')]
class Tests(unittest.TestCase):
    def test_split_no_future_rows(self):
        train,test,cutoff=chronological_split(ROWS)
        self.assertTrue(all(x.date<cutoff for x in train))
        self.assertTrue(all(x.date>=cutoff for x in test))
    def test_cold_start_and_seen_exclusion(self):
        model=Recommender(ROWS[:4],{'3':('Drama',)})
        self.assertEqual(model.recommend('a'),['3'])
        self.assertTrue(1<=model.predict('new','3')<=5)
    def test_ranking(self):
        metrics=ranking_metrics(['a','b'],{'b'},2)
        self.assertEqual(metrics['map'],.5)
        self.assertEqual(metrics['recall'],1)
    def test_common_holdout(self):
        report=evaluate(ROWS,{'3':('Drama',)},2)
        self.assertEqual(report['test_ratings'],2)
        self.assertEqual(set(report['models']),{'global','popularity','hybrid'})
        self.assertEqual(report['ranking_users'],2)
if __name__=='__main__': unittest.main()
