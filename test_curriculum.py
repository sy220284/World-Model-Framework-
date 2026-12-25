import unittest
from ywm_arena import trials
from ywm_program import Expr
from ywm_curriculum import propose, objective, baseline
from ywm_search import discover


class CurriculumTests(unittest.TestCase):
    def test_gap(self):
        batch = trials("occluded", 5)
        gap = propose(batch, baseline(batch, {}))
        self.assertGreater(gap["contrast"], 0)
        self.assertGreaterEqual(gap["support"], 4)
        other = trials("forecast", 2)
        roots, _ = discover(other.obs, objective(other), {}, {})
        self.assertIsNone(propose(other, roots))
        self.assertGreater(
            objective(batch, gap)(Expr("position").compute(batch.obs, {})), 0
        )
