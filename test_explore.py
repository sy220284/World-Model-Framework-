import unittest
from ywm_explore import explore
from ywm_suite import Arena


class ExploreTests(unittest.TestCase):
    def test_probe(self):
        _, _, e = explore(Arena("wind", 2), 2)
        self.assertEqual(len(e["disagreement"]), 16)
        self.assertTrue(all(b >= a for a, b in e["disagreement"]))
        self.assertTrue(any(b > a for a, b in e["disagreement"]))
        self.assertLess(e["selection_mse"], 1e-8)
