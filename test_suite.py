import unittest
import torch
from ywm_suite import Arena, REGIMES


class SuiteTests(unittest.TestCase):
    def test_reset(self):
        for regime in REGIMES:
            env = Arena(regime, 12)
            a = torch.zeros(8, 2)
            states = [env.step(a) for _ in range(4)]
            env.reset()
            for x in states:
                torch.testing.assert_close(env.step(a), x)

    def test_disk(self):
        e = Arena("obstacle", 0, 1)
        e.state[0] = torch.tensor([-0.3, 0.0, 0.6, 0.0])
        e.step(torch.zeros(1, 2))
        self.assertEqual(e.contacts, 1)
        self.assertLess(e.state[0, 2], 0)
