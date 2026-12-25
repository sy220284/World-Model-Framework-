import tempfile
import unittest
from pathlib import Path
from shutil import copyfile
from ywm_v4 import grow, deploy, rollback, slots, STAGES
from ywm_store import Library
from ywm_transfer import signature, enabled
from ywm_bridge import trial
from ywm_rules import Rule


class Six(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name) / "six"
        cls.first = grow(cls.path, 100000)
        cls.second = grow(cls.path, 101000)

    def setUp(self):
        self.work = self.path.with_name("copy")
        copyfile(self.path, self.work)

    def test_two_generations_and_ablation(self):
        for report in (self.first, self.second):
            self.assertEqual(report["event"], "promote")
            self.assertTrue(all(row["passed"] for row in report["checks"]))
        for name in STAGES:
            r = self.second["modules"][name]
            self.assertIn(self.first["modules"][name]["key"], r["parents"])
            self.assertTrue(all(x["passed"] for x in r["audit"]))
            self.assertLessEqual(r["search"]["cost"], 2400)
        for row in deploy(self.work, 103000)["test"]:
            self.assertEqual(row["active"]["success"], 1)
            self.assertTrue(all(v["success"] < 1 for v in row["without"].values()))

    def test_atomic_rejection_and_rollback(self):
        self.assertEqual(rollback(self.work)["level"], 1)
        lib = Library(self.work)
        before = slots(lib)[1]
        policies = {k: v["policy"] for k, v in slots(lib)[0]["slots"].items()}
        r = grow(self.work, 104000, 10)
        self.assertEqual(r["event"], "reject")
        data, after = slots(Library(self.work))
        self.assertEqual(before, after)
        self.assertEqual(policies, {k: v["policy"] for k, v in data["slots"].items()})
        with self.assertRaises(ValueError):
            grow(self.work, 104001)
        self.assertEqual(grow(self.work, 106000)["event"], "promote")

    def test_restart_reuse(self):
        r = grow(self.work, 102000)
        self.assertEqual(r["event"], "reuse")
        self.assertTrue(all(m["event"] == "reuse" for m in r["modules"].values()))
        with self.assertRaises(ValueError):
            deploy(self.work, 100002)
        self.assertEqual(len(slots(Library(self.work))[0]["versions"]), 2)

    def test_unusable_dependency(self):
        lib = Library(self.work)
        data, _ = slots(lib)
        data["slots"]["变"]["active"].clear()
        lib.save()
        with self.assertRaises(ValueError):
            deploy(self.work, 110000)

    def test_camera_separate_gate(self):
        lib = Library(self.work)
        data, bank = slots(lib)
        route = dict(active_weight=0, rule_id=1)
        self.assertIsNone(enabled(lib, route, None))
        data["camera"] = dict(accepted=True, signature=signature(data, route))
        self.assertEqual(enabled(lib, route, None), bank)
        self.assertIsNone(enabled(lib, dict(route, rule_id=2), None))
        lib.save()
        rollback(self.work)
        self.assertIsNone(enabled(Library(self.work), route, None))

    def test_camera_action(self):
        bank = slots(Library(self.work))[1]
        rule = Rule(8, 9, False, (0.98, 1, 0.025, 0, 0.018), 0.6)
        a, b = [
            trial(rule, [], "dynamic", 104000, 2, trace=True, modules=branch)
            for branch in (None, bank)
        ]
        self.assertGreater(b["proposals"], 0)
        self.assertIsNone(b["frames"][3]["proposal"])
        self.assertNotEqual(
            [x["action"] for x in a["frames"]], [x["action"] for x in b["frames"]]
        )
