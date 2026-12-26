import unittest
from src.audit import clean
from src.sample import members
from src.fetch import DIR, VIDEO, GT


class Rectified(unittest.TestCase):
    def test_one_based(self):
        self.assertEqual(clean([1, 1, 10, 20]), ([0, 0, 10, 20], ""))

    def test_intersection(self):
        self.assertEqual(clean([-1, 4, 5, 4], 10, 5), ([0, 3, 3, 5], "clipped"))
        self.assertEqual(clean([-10, 1, 1, 5])[1], "outside")

    def test_invalid(self):
        for w in [0, -1, float("inf"), float("nan")]:
            self.assertEqual(clean([1, 1, w, 1])[1], "invalid")

    @unittest.skipUnless(
        (DIR / VIDEO).exists() and (DIR / GT).exists(), "download metadata first"
    )
    def test_sampling(self):
        names = [m.filename for m in members()]
        self.assertEqual(len(set(names)), 504)
        self.assertTrue(all(n.endswith("L.jpg") for n in names))
