import tempfile
import unittest
from pathlib import Path
from ywm_v1 import run, Library, vision_trial, deploy


class EndToEnd(unittest.TestCase):
    def test_restart_reuse_and_fresh_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            report = run(path)
            self.assertEqual(report["status"], "evaluated")
            self.assertTrue(report["rollback_verified"])
            self.assertEqual(report["events"][-1]["event"], "reuse")
            self.assertEqual(report["events"][2]["event"], "reject")
            self.assertEqual(len(report["tasks"]), 8)
            lib = Library(path)
            for d in (2, 3):
                rows = report["tasks"][f"{d}D/follow/camera"]
                self.assertTrue(all(r["misses"] >= 1 for r in rows))
                self.assertLess(sum(r["final"] for r in rows) / len(rows), 0.1)
                new = vision_trial(lib, "跟踪右侧物体的镜像", d, 99817, lib.get("wind"))
                self.assertLess(new["final"], 0.1)
            deployment = deploy(path, "follow the right object", "wind", 100000, 3)
            self.assertEqual(deployment["event"]["event"], "reuse")
            self.assertEqual(len(Library(path).data["audit"][-1]["trace"]), 12)
            for seed in (40000, 46100, 100000):
                with self.assertRaises(ValueError):
                    deploy(path, "跟踪右侧物体", "wind", seed, 2)
            with self.assertRaises(FileExistsError):
                run(path)
