import unittest
from ywm_arena import trials
from ywm_search import discover


class SearchTests(unittest.TestCase):
    def test_search_without_intermediate_targets(self):
        bank = {}
        duplicates = 0
        for name in ("forecast", "intercept", "occluded", "stop"):
            a = trials(name, 2)
            roots, stats = discover(
                a.obs,
                lambda *v: a.costs(*v).mean(),
                bank,
                {},
                1600,
                dual=name == "stop",
            )
            self.assertLessEqual(stats["cost"], 1600)
            self.assertLess(trials(name, 200, dimension=3).loss(roots), 1e-8)
            bank[name] = roots
            duplicates += stats["duplicates"]
        self.assertEqual(len(roots), 2)
        self.assertGreater(duplicates, 0)

    def test_budget(self):
        a = trials("intercept", 1)
        _, s = discover(a.obs, lambda *v: a.costs(*v).mean(), {}, {}, 4)
        self.assertEqual(s["evaluated"], 4)
        self.assertGreater(s["loss"], 0.01)
