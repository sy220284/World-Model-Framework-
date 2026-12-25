import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from benchmark import base, GOAL
from ywm_env import Perception, Environment
from ywm_system import System
from ywm_suite import Arena
from ywm_rules import Rule, sample
from ywm_store import Library


class Regressions(unittest.TestCase):
    def test_missing(self):
        p = Perception()
        e = Environment(n=1)
        for x in (2.0, 3.0, 5.0, 6.0):
            e.state[0, :2] = torch.tensor([x, 0.0])
            y = p.observe(e.render())
        self.assertGreater(float(y[0, 0]), 4)
        self.assertFalse(p.belief.valid.all())
        with self.assertRaises(ValueError):
            Perception().observe(torch.zeros(1, 32, 32))

    def test_quarantine(self):
        s = System(base(), Arena("wind", 0), 0)
        result = s.run(GOAL, 40)
        self.assertGreater(result["invalid_frames"], 0)
        self.assertFalse(s.replay.episodes)
        with self.assertRaises(ValueError):
            s.replay.sample(1)

    def test_lengths_and_exposure(self):
        s = System(base())
        for i in range(3):
            s.run(GOAL, i + 1, seed=i)
        self.assertIn("env:0", s.exposed)
        self.assertNotIn("env:0", s.replay.episodes)
        x, a = s.replay.sample(2)
        self.assertEqual(len(x), 2)
        self.assertEqual(x.size(1), a.size(1) + 1)

    def test_collision(self):
        e = Arena("obstacle", 0, 1)
        e.state.zero_()
        e.step(torch.full((1, 2), 0.05))
        self.assertGreaterEqual(float(e.state[0, :2].norm()), 0.22)
        e.state[0] = torch.tensor([-0.4, 0.15, 0.6, 0.0])
        e.step(torch.zeros(1, 2))
        self.assertGreater(e.state[0, 1], 0.4)
        self.assertAlmostEqual(float(e.state[0, 2:].norm()), 0.588, places=5)

    def test_local_alias_and_immutable(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory"
            lib = Library(path)
            b = lambda i: [sample(Arena("normal", i), i)]
            normal = Rule(8, 0, False, (0.98, 1, 0.025, 0))
            lib.promote("normal", normal, b(0), b(1), {}, ([1], [0]), [2])
            lib = Library(path)
            with self.assertRaises(TypeError):
                lib.get("normal").weights[0] = 99
            self.assertIsNone(lib.retrieve([sample(Arena("local", 6897), 6897)]))

    def test_incumbent_gate(self):
        with TemporaryDirectory() as tmp:
            lib = Library(Path(tmp) / "store")
            b = lambda i: [sample(Arena("wind", i), i)]
            old = Rule(8, 9, False, (0.98, 1, 0.025, 0, 0.0178))
            new = Rule(8, 9, False, (0.98, 1, 0.025, 0, 0.018))
            self.assertTrue(
                lib.promote("wind", old, b(1), b(0), {}, ([0.3], [0.2]), [2])[
                    "accepted"
                ]
            )
            args = (
                "wind",
                new,
                b(3),
                b(4),
                {"wind": b(5)},
                ([0.03358], [0.01156]),
                [6],
            )
            with self.assertRaises(ValueError):
                lib.promote(*args)
            self.assertFalse(
                lib.promote(*args, references={"0": [0.01039]})["accepted"]
            )
            self.assertEqual(lib.get("wind"), old)
