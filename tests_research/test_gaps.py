"""Develop and falsify gap hypotheses with invented inventory and table feedback."""
import json
import unittest

from ywm_research.birth import PredictionTracker
from ywm_research.gaps import GapDetector


def pair(detector, i, prediction, target, *, row=None, episode=None,
         context="inventory", model="baseline", role="train"):
    detector.predict(str(i), context, {"stock": 10} if row is None else row,
                     prediction, model_id=model, episode=episode, role=role)
    return detector.observe(str(i), target)


class GapTests(unittest.TestCase):
    def test_pairing_and_role_boundaries(self):
        d = GapDetector()
        with self.assertRaises(ValueError):
            d.predict("v", "inventory", {"stock": 1}, 1, role="validation")
        with self.assertRaises(ValueError):
            d.predict("b", "inventory", {"stock": 1}, 1, role="blind")
        with self.assertRaises(ValueError):
            d.observe("missing", 1)
        p = PredictionTracker().predict("t", "inventory", {"stock": 1}, 1)
        d.register(p, role="learning", episode="independent-count")
        with self.assertRaises(ValueError):
            d.register(p)
        result = d.observe("t", 3)
        self.assertEqual(result["classification"], "insufficient")
        with self.assertRaises(ValueError):
            d.observe("t", 3)
        self.assertEqual(d.status()["pending"], 0)

    def test_independent_support_not_repeated_rows(self):
        d = GapDetector(abs_tol=0.5)
        result = None
        for i in range(12):
            result = pair(d, i, 10, 14, episode="one-stock-count")
            self.assertNotEqual(result["action"], "open")
        self.assertEqual(result["classification"], "insufficient")
        self.assertEqual(result["evidence"]["episodes"], 1)
        # Four independent votes still provide weak support even after many rows.
        for i in range(12, 15):
            result = pair(d, i, 10, 14, episode=f"count-{i}")
        self.assertEqual(result["classification"], "insufficient")
        self.assertEqual(result["evidence"]["episodes"], 4)
        for i in range(15, 19):
            result = pair(d, i, 10, 14, episode=f"count-{i}")
        self.assertEqual(result["classification"], "systematic_bias")
        self.assertEqual(result["action"], "open")
        self.assertEqual(result["evidence"]["episodes"], 8)

    def test_merge_persistent_bias_and_reopen_only_after_recovery(self):
        d = GapDetector(abs_tol=.5)
        for i in range(8):
            result = pair(d, i, 10, 14)
        self.assertEqual(result["action"], "open")
        key = result["gap_id"]
        for i in range(8, 12):
            update = pair(d, i, 10, 14)
            self.assertEqual(update["action"], "update")
            self.assertEqual(update["gap_id"], key)
        for i in range(12, 16):
            result = pair(d, i, 10, 10)
        self.assertEqual(result["action"], "resolve")
        self.assertEqual(result["gap_id"], key)
        self.assertEqual(pair(d, 16, 10, 10)["action"], "none")
        for i in range(17, 21):
            result = pair(d, i, 10, 3)
        self.assertEqual(result["action"], "open")
        self.assertNotEqual(result["gap_id"], key)

    def test_mixed_residual_noise_and_single_outlier_do_not_open(self):
        noisy = GapDetector(abs_tol=.5)
        for i in range(24):
            result = pair(noisy, i, 10, 10+(3 if i%2 else -3))
            self.assertNotEqual(result["action"], "open")
        self.assertEqual(result["classification"], "unstable_noise")
        self.assertEqual(result["action"], "wait")
        quiet = GapDetector(abs_tol=.5)
        for i in range(12):
            result = pair(quiet, i, 10, 50 if i==5 else 10)
            self.assertNotEqual(result["action"], "open")
        self.assertEqual(result["classification"], "within_tolerance")

    def test_small_imbalanced_noise_sample_does_not_trigger_bias(self):
        d = GapDetector(abs_tol=.5)
        for i in range(8):
            result = pair(d, i, 10, 13 if i < 7 else 7)
        self.assertEqual(result["classification"], "insufficient")
        self.assertEqual(result["action"], "wait")
        self.assertGreater(result["evidence"]["sign_tail"], .01)
        for i in range(8, 24):
            result = pair(d, i, 10, 13 if i%2 else 7)
            self.assertNotEqual(result["action"], "open")

    def test_many_feature_trials_require_more_independent_support(self):
        d = GapDetector(abs_tol=.5)
        values = [-3,-2,2,3] * 6
        for i,x in enumerate(values[:8]):
            result = pair(d, i, 10, 10+x, row={f"f{j}":x+j for j in range(32)})
        self.assertEqual(result["action"], "wait")
        self.assertGreater(result["evidence"]["pattern_required_episodes"], 8)
        actions = []
        for i,x in enumerate(values[8:], 8):
            result = pair(d, i, 10, 10+x, row={f"f{j}":x+j for j in range(32)})
            actions.append(result["action"])
        self.assertIn("open", actions)

    def test_interleaved_old_episode_cannot_be_ignored_on_recovery(self):
        d = GapDetector(abs_tol=.5)
        for i in range(8):
            result = pair(d,i,10,14,episode=f"old-{i}")
        self.assertEqual(result["action"],"open")
        for i in range(8,11):
            pair(d,i,10,10,episode=f"clean-{i}")
        pair(d,11,10,14,episode="old-0")
        result = pair(d,12,10,10,episode="clean-12")
        self.assertNotEqual(result["action"],"resolve")
        self.assertEqual(d.status()["active_gaps"],1)

    def test_persistent_change_from_normal_stock_counts(self):
        d = GapDetector(abs_tol=.5)
        for i in range(8):
            self.assertNotEqual(pair(d, i, 10, 10)["action"], "open")
        for i in range(8, 12):
            result = pair(d, i, 10, 15)
        self.assertEqual(result["classification"], "persistent_change")
        self.assertEqual(result["action"], "open")
        self.assertEqual(result["event_ids"], ["8", "9", "10", "11"])
        self.assertEqual(result["evidence"]["change"]["prior_episodes"], 8)
        self.assertEqual(result["evidence"]["change"]["recent_episodes"], 4)

    def test_repeated_table_feature_relation_not_just_absolute_error(self):
        d = GapDetector(abs_tol=.5)
        values = [-3, -2, 2, 3] * 2
        for i, x in enumerate(values):
            result = pair(d, i, 10, 10+x, row={"difference":x},
                          context="table-adjustment")
        self.assertEqual(result["classification"], "structural_pattern")
        self.assertEqual(result["action"], "open")
        self.assertEqual(result["evidence"]["pattern"]["feature"], "difference")
        self.assertGreater(result["evidence"]["pattern"]["correlation_first"], .9)
        self.assertGreater(result["evidence"]["pattern"]["correlation_second"], .9)
        self.assertEqual(len(result["targets"]), 8)

    def test_relative_and_absolute_threshold_change_behavior(self):
        relative = GapDetector(abs_tol=.1, rel_tol=.01)
        absolute = GapDetector(abs_tol=.1)
        for i in range(8):
            r = pair(relative, i, 1000, 1002)
            a = pair(absolute, i, 1000, 1002)
        self.assertEqual(r["classification"], "within_tolerance")
        self.assertEqual(a["classification"], "systematic_bias")
        exact = GapDetector(abs_tol=.5)
        for i in range(8):
            result = pair(exact, i, 10, 10.5)
        self.assertEqual(result["classification"], "within_tolerance")

    def test_unknown_values_wait_and_are_not_imputed_or_fit(self):
        d = GapDetector(abs_tol=.5)
        unknown = pair(d, 0, 10, None)
        self.assertEqual(unknown["classification"], "unknown")
        self.assertEqual(unknown["action"], "wait")
        unknown = pair(d, 1, 10, 15, row={"stock":None})
        self.assertEqual(unknown["classification"], "unknown")
        unknown = pair(d, 2, None, 15)
        self.assertEqual(unknown["classification"], "unknown")
        for i in range(3, 12):
            result = pair(d, i, 10, 15)
        self.assertEqual(result["evidence"]["unknown"], 3)
        self.assertEqual(result["action"], "open")
        self.assertEqual(result["event_ids"], [str(i) for i in range(3,12)])
        self.assertTrue(all(r["stock"] == 10 for r in result["rows"]))
        self.assertEqual(result["targets"], [15.0]*9)

    def test_nonfinite_and_arithmetic_overflow_do_not_pollute_pending(self):
        d = GapDetector()
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                d.predict("bad", "table", {"x":1}, value)
            with self.assertRaises(ValueError):
                d.predict("bad", "table", {"x":value}, 1)
        d.predict("valid", "table", {"x":1}, -1e308)
        with self.assertRaises(ValueError):
            d.observe("valid", 1e308)
        with self.assertRaises(ValueError):
            d.observe("valid", float("nan"))
        self.assertEqual(d.status()["pending"], 1)
        result = d.observe("valid", -1e308)
        json.dumps(result, allow_nan=False)
        self.assertEqual(d.status()["pending"], 0)

    def test_model_and_feature_contracts_separate_evidence(self):
        d = GapDetector()
        for i in range(15):
            result = pair(d, i, 10, 15, model=str(i%3))
            self.assertEqual(result["classification"], "insufficient")
        self.assertEqual(d.status()["streams"], 3)
        for i in range(15,20):
            result = pair(d, i, 10, 15, model="0", row={"other":1})
            self.assertEqual(result["classification"], "insufficient")
        self.assertEqual(d.status()["streams"], 4)

    def test_capacity_bound_and_no_reuse(self):
        d = GapDetector(min_samples=4,min_episodes=2,window=4,max_events=8,max_contexts=1,
                        recovery_episodes=2)
        for i in range(8):
            pair(d, i, 10, 10)
        self.assertEqual(d.status()["retained"], 4)
        with self.assertRaises(ValueError):
            d.predict("0", "inventory", {"stock":10}, 10)
        with self.assertRaises(ValueError):
            d.predict("new", "inventory", {"stock":10}, 10)
        self.assertEqual(d.status()["issued"], 8)
        small = GapDetector(max_contexts=1)
        pair(small, 0, 10, 10)
        with self.assertRaises(ValueError):
            pair(small, 1, 10, 10, context="different")
        self.assertEqual(small.status()["issued"], 1)

    def test_delayed_feedback_order_is_prediction_order(self):
        d = GapDetector(abs_tol=.5)
        for i in range(8):
            d.predict(str(i), "inventory", {"stock":i}, 10)
        for i in reversed(range(8)):
            result = d.observe(str(i), 14)
        self.assertEqual(result["action"], "open")
        self.assertEqual(result["event_ids"], [str(i) for i in range(8)])


if __name__ == "__main__":
    unittest.main()
