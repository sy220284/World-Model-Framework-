import tempfile
import unittest
from pathlib import Path
from ywm_cycle import cycle
from ywm_store import Library
from ywm_evolution import FAMILIES, arm, evaluate


class EvolutionTests(unittest.TestCase):
    def test_restart_and_ablation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.json"
            parent = None
            for i, name in enumerate(FAMILIES):
                event = cycle(path, name, 2000 + 100 * i)
                self.assertEqual(event["event"], "generated")
                self.assertLess(event["replay"]["error"], 1e-7)
                if i:
                    self.assertIn(parent, event["parents"])
                parent = event["key"]
            self.assertLess(event["replay"]["terminal_speed"], 1e-8)
            self.assertEqual(cycle(path, "stop", 3000)["event"], "reuse")
            with self.assertRaises(ValueError):
                cycle(path, "stop", 3010)
            lin = Library(path).lineage
            self.assertFalse(lin.roots([lin.data["active"]["forecast"]]))
            cycle(path, "rollback", 0)
            self.assertNotIn("stop", Library(path).lineage.data["active"])
            self.assertEqual(cycle(path, "stop", 4000, 10)["event"], "abstain")
            self.assertNotIn("stop", Library(path).lineage.data["active"])

    def test_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.json"
            rows, snapshots = arm(path, 8000, "A", {}, 30)
            self.assertTrue(all(not snapshot for snapshot in snapshots))
            self.assertEqual(len(evaluate(rows)), 4)
            self.assertFalse(Library(path).lineage.roots())
