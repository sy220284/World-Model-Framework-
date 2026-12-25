import unittest
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import numpy as np
from ywm_vision import Scene, CameraTracker
from ywm_store import Library
from ywm_transfer import signature
from ywm_program import Expr, encode, decode, execute
from ywm_rules import Rule, sample, search, loss
from ywm_kernel import PairEngine
from ywm_practice import ranking
from ywm_suite import Arena
from ywm_runtime import Runtime


class Shifted(Arena):
    def step(self, a):
        v = self.state[:, 2:]
        return super().step(
            a + 0.018 * torch.tanh(9 * v.flip(-1)) * math.cos(0.637 * self.t + 0.37)
        )


class Core(unittest.TestCase):
    def test_unknown_velocity_and_hidden_pixel(self):
        t = CameraTracker()
        s = Scene(310000, 2)
        t.observe(*s.frame())
        self.assertFalse(t.belief.velocity_valid.any())
        s.step(torch.zeros(2, 2))
        t.observe(*s.frame(hide=True), prior=s.x)
        self.assertFalse(t.belief.valid[1])
        self.assertFalse(t.belief.velocity_valid[1])
        self.assertTrue(t.belief.velocity_valid[0])

    def test_phase(self):
        e = Shifted("normal", 0)
        rows = [sample(e, i, steps=16) for i in range(5)]
        rule, _ = search(rows[:3], rows[3:4], temporal=True)
        self.assertAlmostEqual(rule.frequency, 0.637, places=4)
        self.assertLess(loss(rule, rows[4:]), 1e-9)

    def test_kernel_parity(self):
        rules = [
            Rule(8, 0, False, (0.98, 1, 0.025, 0)),
            Rule(4, 6, True, (0.96, 0.99, 0.04, 0.012, 0.02)),
            Rule(8, 9, False, (0.98, 1, 0.025, 0, 0.017, -0.004), 0.637),
        ]
        engine = PairEngine(rules)
        rng = torch.Generator().manual_seed(203)
        for d in (2, 3):
            x = torch.randn(43, 2, d * 2, generator=rng) * 0.25
            a = torch.randn(43, 5, 2, d, generator=rng) * 0.04
            result = engine.predict(x.numpy().astype(float), a.numpy(), tick=9)
            expected = np.stack(
                [r.model().rollout(x, a, tick=9)[0].numpy() for r in rules]
            )
            np.testing.assert_allclose(result, expected, atol=1e-6, rtol=1e-6)

    def test_identity(self):
        data = {"slots": {"象": {"active": {"象": "x"}}}}
        r = dict(seed=7, rule_id=1, active_weight=0.5, key="a", count=10, accepted=True)
        self.assertEqual(
            signature(data, r),
            signature(data, dict(r, seed=9, count=3, accepted=False)),
        )
        self.assertNotEqual(signature(data, r), signature(data, dict(r, key="b")))

    def test_nonlinear(self):
        x = Expr("position")
        root = Expr("select", (x, Expr("softsign", (x,)), Expr("neg", (x,))))
        code = decode(*encode((root,)))
        for array in (np.array([-2.0, 1.0]), torch.tensor([-2.0, 1.0])):
            np.testing.assert_allclose(execute(code, {"position": array})[0], [2, 0.5])
        self.assertEqual(
            ranking([dict(rewards={"mean": 1}, attempts={"mean": 2})]), ["mean"]
        )

    def test_incumbent_keeps_deployed_modules(self):
        from unittest.mock import patch
        from ywm_bridge import paired
        modules = object()
        with patch("ywm_bridge.trial", side_effect=lambda *a, **kw: kw["modules"]):
            pairs = paired(None, [], "dynamic", None, [1], incumbent_modules=modules)
        for rows in pairs.values():
            self.assertEqual(rows, [[modules, None]])

    def test_runtime_status(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory"
            runtime = Runtime(path)
            self.assertEqual(runtime.status()["level"], 0)
            self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                runtime.run(0, count=1)
            self.assertFalse(path.exists())
            Library(path).save()
            with self.assertRaises(ValueError):
                runtime.execute("deploy", seed=4000)
