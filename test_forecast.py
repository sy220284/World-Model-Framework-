import unittest
import torch
from ywm_explore import explore
from ywm_forecast import branches, ensemble
from ywm_suite import Arena
from ywm_rules import sample, loss
from ywm_vision import Scene, Tracker
from ywm_multiscale import AdaptiveWorld
from ywm_system import System
from benchmark import base, GOAL


class ForecastTests(unittest.TestCase):
    def test_time(self):
        env = Arena("dynamic", 0)
        rule, seen, _ = explore(env, 77, temporal=True)
        self.assertAlmostEqual(rule.frequency, 0.6)
        e = sample(env, 800, steps=16)
        self.assertLess(loss(rule, [e]), 1e-8)
        hypotheses = ensemble(rule, seen[:-1], seen[-1:])
        self.assertEqual(len(hypotheses), 2)
        pred = branches(
            [r.model() for r in (rule, *hypotheses)], e.states[7], e.actions[7:], tick=7
        )
        torch.testing.assert_close(pred.paths[0], e.states[8:], atol=1e-5, rtol=1e-5)
        self.assertGreater(float(pred.variance.max()), 0)
        self.assertLess(
            branches(
                [rule.model()], e.states[0], e.actions, variance=torch.ones(8)
            ).effective,
            2,
        )

    def test_backends(self):
        w = AdaptiveWorld()
        for n, backend in [(8, "dense_distances"), (512, "grid")]:
            x = torch.rand(1, n, 4) * n**0.5
            w(x, torch.zeros(1, n, 2))
            self.assertEqual(w.backend, backend)

    def test_tracking(self):
        scene = Scene(4, 2)
        t = Tracker()
        t.observe(*scene.frame())
        scene.x[:, :2] = torch.tensor([[-0.04, 0.0], [0.04, 0.0]])
        t.observe(*scene.frame(noise=0), prior=torch.zeros(2, 4))
        self.assertFalse(t.belief.valid.any())
        self.assertEqual(t.missed, 2)
        scene.x[:, :2] = torch.tensor([[-0.4, 0.0], [0.4, 0.0]])
        t.observe(*scene.frame(noise=0), prior=scene.x)
        self.assertTrue(t.belief.valid.all())

    def test_swept_constraint(self):
        for seed in (2, 10):
            e = Arena("obstacle", seed)
            r = System(base(), e, seed).run(GOAL, 10)
            self.assertEqual(
                r["success"], r["final_distance"] <= 0.1 and not e.contacts
            )
            if seed == 2:
                self.assertFalse(e.contacts)
