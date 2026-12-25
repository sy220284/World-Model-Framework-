import unittest
from ywm_skills import generate, restore
from ywm_rules import sample
from ywm_suite import Arena


class SkillTests(unittest.TestCase):
    def test_recompose(self):
        groups = [[sample(Arena("normal", i), i)] for i in range(4)]
        for j in (0, 1):
            labels = lambda e, s: e.states[:, j, :2] * (-1 if s else 1)
            recipe = generate(groups, labels)
            x = sample(Arena("wind", 8), 8).states
            self.assertTrue((restore(recipe)(x) == -x[:, j, :2]).all())
            self.assertEqual(recipe[-1]["depth"], 2)
            with self.assertRaises(ValueError):
                generate(groups, labels, budget=1)
