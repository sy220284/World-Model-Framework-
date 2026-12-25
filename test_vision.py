import torch
import unittest
from ywm_vision import Scene, Tracker
from ywm_rules import sample, search
from ywm_suite import Arena


class VisionTests(unittest.TestCase):
    def test_missing(self):
        env = Arena("wind", 0)
        rule, _ = search([sample(env, 0)], [sample(env, 1)])
        for d in (2, 3):
            scene = Scene(4, d)
            tracker = Tracker()
            for t in range(5):
                x = tracker.observe(*scene.frame(hide=t == 2))
                self.assertLess(float((x[:, :d] - scene.x[:, :d]).abs().max()), 0.04)
                a = torch.zeros(2, d)
                y = rule.model()(scene.x[None], a[None])[0]
                scene.step(a)
                torch.testing.assert_close(y[0], scene.x, atol=1e-5, rtol=1e-5)
            self.assertEqual(tracker.missed, 1)
