import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
import os, stat, tempfile,unittest
from pathlib import Path
from matrix_factorization import MatrixFactorization,compare
from recommender import Rating
ROWS=[Rating('a','m1',5,'2024-01-01'),Rating('a','m2',2,'2024-01-01'),Rating('b','m1',4,'2024-01-02'),Rating('b','m3',5,'2024-01-02'),Rating('a','m3',5,'2024-01-03'),Rating('new','m2',4,'2024-01-03')]
class MatrixTests(unittest.TestCase):
    def test_checkpoint_roundtrip_and_seed(self):
        a=MatrixFactorization(ROWS[:4],seed=7)
        b=MatrixFactorization(ROWS[:4],seed=7)
        self.assertAlmostEqual(a.predict('a','m2'),b.predict('a','m2'))
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'model.json';a.save(f);c=MatrixFactorization.load(f)
            if os.name=='posix': self.assertEqual(stat.S_IMODE(f.stat().st_mode),0o600)
            self.assertEqual(a.predict('a','m2'),c.predict('a','m2'))
            with self.assertRaises(FileExistsError):a.save(f)
    def test_cold_start_and_shared_holdout(self):
        report,model=compare(ROWS,k=2,epochs=4)
        self.assertEqual(report['test_ratings'],2)
        self.assertEqual(report['ranking_users'],2)
        self.assertEqual(set(report['models']),{'global','popularity','hybrid','matrix_factorization'})
        self.assertTrue(1<=model.predict('unknown','unknown')<=5)
if __name__=='__main__':unittest.main()
