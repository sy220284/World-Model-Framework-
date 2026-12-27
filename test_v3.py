import tempfile
import unittest
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

from ywm_bridge import trial, gate
from ywm_learning import residual_data
from ywm_memory import Replay
from ywm_rules import sample, fit, loss, Rule
from ywm_store import Library
from ywm_suite import Arena
from ywm_v3 import build, deploy, iterate, current
from ywm_vision import Scene


class Bridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.source = Path(tmp.name) / "original"
        cls.report = build(cls.source)

    def setUp(self):
        self.path = self.source.with_name("working")
        copyfile(self.source, self.path)
        self.lib = Library(self.path)
        self.route = current(self.lib)
        self.rule = self.lib.get("dynamic")

    def test_time_offset(self):
        replay = Replay()
        e = sample(Arena("dynamic", 0), 10, steps=16)
        replay.add(e.states[None], e.actions[None], skip=7)
        rows = list(replay.episodes.values())
        self.assertEqual(rows[0].tick, 7)
        r = fit(rows, 8, 9, False, 0.6)
        self.assertLess(loss(r, rows), 1e-9)
        self.assertLess(abs(residual_data(r.model(), rows)[1]).max(), 1e-5)

    def test_gain_on_another_seed_cannot_hide_a_loss(self):
        def row(success, distance):
            return dict(status="executed", success=success,
                        mean_distance=distance, final_distance=distance)

        pairs = [[row(True, 2), row(False, 1)], [row(False, 2), row(True, 1)]]
        self.assertFalse(gate({"2": pairs, "3": pairs}))
        pairs[0][1]["success"] = True
        self.assertTrue(gate({"2": pairs, "3": pairs}))

    def test_gate_and_reuse(self):
        self.assertEqual(len(self.report["lineage"]), 4)
        self.assertEqual(self.route["accepted"], gate(self.report["audit"]))
        r = deploy(self.path, 60000)
        self.assertEqual(r["status"], "executed")
        self.assertEqual(r["weight"], self.route["active_weight"])
        self.assertEqual(len(r["frames"]), 12)
        with self.assertRaises(ValueError):
            deploy(self.path, 60500)
        with self.assertRaises(ValueError):
            iterate(self.path, 51000)
        Library(self.path).rollback()
        self.assertEqual(deploy(self.path, 61000)["reason"], "rule changed")

    def test_program_changes_action(self):
        program = self.lib.lineage.roots()[self.route["key"]]
        others = [Rule(**r) for r in self.route["alternatives"]]
        a, b = [
            trial(self.rule, others, "dynamic", 50700, 2, p, trace=True)
            for p in (None, program)
        ]
        self.assertNotEqual(
            [x["action"] for x in a["frames"]], [x["action"] for x in b["frames"]]
        )

    def test_drift(self):
        class Shift(Scene):
            def step(self, a):
                super().step(a)
                self.x[1, 0] += 0.12 * self.t

        r = trial(self.rule, [], "dynamic", 20, 2, scene=Shift(20, 2, "dynamic"))
        self.assertEqual(r.get("reason"), "drift")

    def test_persistent_fallback(self):
        gain = {
            d: [
                [
                    dict(
                        status="executed",
                        success=True,
                        mean_distance=x,
                        final_distance=x,
                    )
                    for x in (0.06, 0.04)
                ]
            ]
            for d in ("2", "3")
        }
        with patch("ywm_v3.paired", return_value=gain):
            iterate(self.path, 62000, 1)
        with patch("ywm_v3.trial", return_value=dict(status="executed", success=False)):
            self.assertFalse(deploy(self.path, 60000).get("fallback_next"))
            self.assertTrue(deploy(self.path, 61000)["fallback_next"])
        self.assertEqual(current(Library(self.path))["active_weight"], 0)

    def test_iteration_and_rollback(self):
        def row(x):
            return dict(
                status="executed", mean_distance=x, final_distance=x, success=True
            )

        gain = {d: [[row(0.08), row(0.05)]] for d in ("2", "3")}
        regression = dict(gain)
        regression["3"] = [[row(0.05), row(0.08)]]
        self.assertFalse(gate(regression))
        with patch("ywm_v3.paired", side_effect=[gain, regression, regression, gain]):
            promoted = iterate(self.path, 62000, 1)
            self.assertTrue(promoted["route"]["accepted"])
            denied = iterate(self.path, 63000, 1)
            self.assertFalse(denied["route"]["accepted"])
            self.assertEqual(denied["route"]["active_weight"], 0.5)
        self.assertEqual(deploy(self.path, 60000)["controller"], self.route["key"])
        for _ in range(2):
            Library(self.path).lineage.rollback()
        self.assertEqual(deploy(self.path, 64000)["controller"], "physics")
        self.assertEqual(iterate(self.path, 65000)["status"], "abstain")
