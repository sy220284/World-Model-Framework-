"""End-to-end public research entry point, inventory observations only."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class RuntimeTests(unittest.TestCase):
    def invoke(self, *args):
        result = subprocess.run(
            [sys.executable, "-m", "ywm_research", *args],
            text=True, capture_output=True, check=True,
        )
        return json.loads(result.stdout)

    def test_observe_discover_publish_restore(self):
        with tempfile.TemporaryDirectory() as root:
            store = str(Path(root) / "research.sqlite")
            first = self.invoke("demo", "--store", store)
            self.assertEqual(first["domain"], "inventory")
            self.assertGreaterEqual(first["gap"]["observations"], 3)
            self.assertTrue(first["published"])
            self.assertLess(first["validation_mse"], first["baseline_mse"])
            self.assertTrue(first["retention"]["passed"])
            self.assertTrue(first["transfer"]["reused_previous"])
            self.assertEqual(first["transfer"]["dependency_release_ids"], [first["capability_id"]])
            self.assertTrue(first["transfer"]["retention_passed"])
            reopened = self.invoke("status", "--store", store)
            self.assertIn(first["capability_id"], reopened["active_ids"])
            self.assertIn(first["transfer"]["release_id"], reopened["active_ids"])
            second = self.invoke("demo", "--store", store)
            self.assertEqual(first["capability_id"], second["capability_id"])
            self.assertTrue(second["reused"])


if __name__ == "__main__":
    unittest.main()
