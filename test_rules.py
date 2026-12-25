import unittest
from ywm_rules import sample, search, loss
from ywm_suite import Arena


class RulesTests(unittest.TestCase):
    def test_identification(self):
        for name in ("normal", "wind", "local"):
            env = Arena(name, 1, strength=0.047)
            train, selection, test = [sample(env, i) for i in range(3)]
            rule, count = search([train], [selection])
            self.assertGreater(count, 1)
            self.assertLess(loss(rule, [test]), 1e-9)
            self.assertAlmostEqual(rule.weights[2], 0.047, places=5)
            with self.assertRaises(ValueError):
                search([train], [train])
