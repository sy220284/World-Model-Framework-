"""End-to-end public research entry point, inventory observations only."""
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path


class RuntimeTests(unittest.TestCase):
    def test_search_defaults_and_opt_in_boundaries(self):
        from inspect import signature
        from ywm_research import birth, routing, runtime, stage_tasks

        for entry in (birth.fit, runtime.learn, stage_tasks.learn_stage_task):
            self.assertEqual(signature(entry).parameters["schedule"].default, "fixed")
        for entry in (routing.fit_route, routing.Route):
            self.assertEqual(signature(entry).parameters["symbolic_schedule"].default, "fixed")
        self.assertEqual(routing.SCHEDULES, ("fixed", "adaptive"))
        for command, flag, choices in (
            ("learn", "--schedule", "fixed,adaptive,bounded,joint,nested,deep"),
            ("route", "--symbolic-schedule", "fixed,adaptive"),
        ):
            help_text = subprocess.check_output(
                [sys.executable, "-m", "ywm_research", command, "--help"], text=True)
            self.assertIn(flag + " {" + choices + "}", " ".join(help_text.split()))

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
            self.assertEqual(first["six_stages"]["数"]["signature"], first["backends"]["signature"])
            self.assertEqual(first["backends"]["mode"], "default_symbolic")
            self.assertEqual(first["backends"]["learned_status"], "not_run")
            self.assertIsNone(first["backends"]["learned_holdout_mse"])
            self.assertIsNone(first["backends"]["learned_feature_dimension"])
            self.assertLess(first["backends"]["symbolic_holdout_mse"], first["baseline_mse"])
            self.assertEqual(first["six_stages"]["用"]["selected_replenishment"], 4)
            self.assertTrue(first["transfer"]["reused_previous"])
            self.assertEqual(first["transfer"]["dependency_release_ids"], [first["capability_id"]])
            self.assertTrue(first["transfer"]["retention_passed"])
            reopened = self.invoke("status", "--store", store)
            self.assertIn(first["capability_id"], reopened["active_ids"])
            self.assertIn(first["transfer"]["release_id"], reopened["active_ids"])
            second = self.invoke("demo", "--store", store)
            self.assertEqual(first["capability_id"], second["capability_id"])
            self.assertTrue(second["reused"])
            self.assertEqual(second["backends"]["learned_status"], "not_run")

    def test_default_never_trains_research_backend_and_reuses_fixed_symbolic(self):
        from ywm_research import runtime
        from ywm_research.backends import LearnedBackend
        with tempfile.TemporaryDirectory() as root:
            store = str(Path(root) / "research.sqlite")
            with (patch.object(LearnedBackend, "fit", side_effect=AssertionError("no default neural training")),
                  patch.object(runtime, "fit", wraps=runtime.fit) as symbolic):
                first = runtime.demo(store)
                self.assertTrue(first["published"])
                self.assertEqual(symbolic.call_count, 2)
                self.assertTrue(all(c.kwargs.get("schedule") == "fixed" for c in symbolic.call_args_list))
                symbolic.reset_mock()
                second = runtime.demo(store)
                self.assertTrue(second["reused"])
                symbolic.assert_not_called()
            self.assertEqual(first["capability_id"], second["capability_id"])
            self.assertEqual(first["transfer"]["release_id"], second["transfer"]["release_id"])
            with self.assertRaises(ValueError):
                runtime.demo(store, compare_backends=1)

    def test_explicit_research_comparison_keeps_released_symbolic_model(self):
        with tempfile.TemporaryDirectory() as root:
            store = str(Path(root) / "research.sqlite")
            first = self.invoke("demo", "--store", store)
            before = self.invoke("status", "--store", store)
            comparison = self.invoke("demo", "--store", store, "--compare-backends")
            self.assertEqual(comparison["capability_id"], first["capability_id"])
            self.assertEqual(comparison["transfer"]["release_id"], first["transfer"]["release_id"])
            self.assertEqual(comparison["backends"]["mode"], "explicit_research_comparison")
            self.assertEqual(comparison["backends"]["learned_status"], "evaluated")
            self.assertLess(comparison["backends"]["learned_holdout_mse"], first["baseline_mse"])
            self.assertGreater(comparison["backends"]["learned_feature_dimension"], 0)
            self.assertEqual(comparison["six_stages"], first["six_stages"])
            self.assertEqual(self.invoke("status", "--store", store)["active_ids"], before["active_ids"])
            self.assertEqual(self.invoke("demo", "--store", store)["backends"]["learned_status"], "not_run")

    def test_retired_publication_receipt_cannot_claim_active(self):
        from ywm_research.memory import Memory
        from ywm_research.runtime import demo, status
        with tempfile.TemporaryDirectory() as root:
            store = str(Path(root) / "research.sqlite")
            first = demo(store)
            with Memory(store) as memory:
                memory.retire(first["transfer"]["release_id"], "retire-transfer")
                memory.retire(first["capability_id"], "retire-base")
            self.assertEqual(status(store)["active_ids"], [])
            with self.assertRaisesRegex(ValueError, "not active"):
                demo(store)
            self.assertEqual(status(store)["active_ids"], [])


if __name__ == "__main__":
    unittest.main()
