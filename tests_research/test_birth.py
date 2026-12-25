import math
import unittest

from ywm_research.birth import EvidenceLedger, PredictionTracker, fit
from ywm_research.structure import Capability, Expr


class PredictionTests(unittest.TestCase):
    def test_repeated_residuals_form_a_gap_only_after_paired_observations(self):
        t = PredictionTracker(min_repeats=3, threshold=0.25)
        row = {"opening": 10, "received": 2}
        t.predict("e1", "inventory", row, 10, model_id="old")
        row["opening"] = 999
        self.assertIsNone(t.observe("e1", 12))
        t.predict("e2", "inventory", {"opening": 8, "received": 1}, 8, model_id="old")
        self.assertIsNone(t.observe("e2", 9))
        t.predict("e3", "inventory", {"opening": 5, "received": -2}, 5, model_id="old")
        gap = t.observe("e3", 3)
        self.assertEqual(gap.event_ids, ("e1", "e2", "e3"))
        self.assertEqual(gap.rows[0]["opening"], 10)
        self.assertEqual(gap.residuals, (2.0, 1.0, -2.0))
        self.assertEqual(gap.baseline_mean_squared_error, 3.0)
        self.assertEqual(gap.model_id, "old")
        self.assertEqual(gap.context, "inventory")

    def test_duplicate_missing_and_blind_events_are_rejected(self):
        t = PredictionTracker()
        with self.assertRaises(ValueError):
            t.observe("unknown", 1)
        with self.assertRaises(ValueError):
            t.predict("b", "c", {"x": 1}, 1, role="blind")
        t.predict("a", "c", {"x": 2}, 1)
        with self.assertRaises(ValueError):
            t.predict("a", "c", {"x": 2}, 1)
        self.assertIsNone(t.observe("a", 1))
        with self.assertRaises(ValueError):
            t.observe("a", 2)
        with self.assertRaises(ValueError):
            t.predict("a", "c", {"x": 2}, 1)

    def test_good_prediction_and_model_revision_reset_residual_sequence(self):
        t = PredictionTracker(min_repeats=2, threshold=0.2)
        for i, (m, error) in enumerate([("old", 1), ("old", 0), ("old", 1), ("new", 1)]):
            t.predict(str(i), "c", {"x": i}, 0, model_id=m)
            self.assertIsNone(t.observe(str(i), error))
        t.predict("4", "c", {"x": 4}, 0, model_id="new")
        self.assertEqual(t.observe("4", -1).event_ids, ("3", "4"))


class FitTests(unittest.TestCase):
    def fit(self, rows, y, vr, vy, **kw):
        return fit(rows, y, validation_rows=vr, validation_targets=vy, **kw)

    def test_learned_coefficients_fit_an_unseen_linear_combination(self):
        rows = [{"stock": float(i), "delta": float((i % 5) - 2)} for i in range(10)]
        validation = [{"stock": float(i), "delta": float((i % 7) - 3)} for i in range(20, 26)]
        target = lambda r: 2.75 * r["stock"] - 0.4 * r["delta"] + 0.8
        result = self.fit(rows, list(map(target, rows)), validation, list(map(target, validation)), budget=100)
        self.assertEqual(result.status, "admitted")
        self.assertLess(result.validation_loss, 1e-8)
        self.assertLessEqual(result.trials, 100)
        self.assertEqual(result.spent, result.trials)
        self.assertGreater(result.coefficient_fits, 0)
        self.assertGreater(result.row_evaluations, 0)
        self.assertGreaterEqual(result.elapsed_seconds, 0)
        self.assertEqual(result.validation_evaluations, len(validation))
        self.assertAlmostEqual(result.capability.evaluate(tuple(validation[0][p] for p in result.capability.params)), target(validation[0]))

    def test_learned_nonlinear_feature_is_executable_and_validated(self):
        rows = [{"x": i / 4} for i in range(-10, 11)]
        validation = [{"x": i / 7} for i in range(-13, 14) if (i / 7) not in {r["x"] for r in rows}]
        target = lambda r: 2.7 * math.tanh(r["x"]) - 0.3
        result = self.fit(rows, list(map(target, rows)), validation, list(map(target, validation)), budget=100)
        self.assertEqual(result.status, "admitted")
        self.assertLess(result.validation_loss, 1e-8)

    def test_symbolic_product_is_recovered_under_budget(self):
        rows = [{"a": a, "b": b} for a in (-2, 1, 3) for b in (-3, 2, 4)]
        validation = [{"a": a, "b": b} for a in (5, -7) for b in (-6, 8)]
        target = lambda r: r["a"] * r["b"]
        result = self.fit(rows, list(map(target, rows)), validation, list(map(target, validation)), budget=120)
        self.assertEqual(result.status, "admitted")
        self.assertLess(result.validation_loss, 1e-8)

    def test_existing_learned_capability_can_be_referenced_under_new_names(self):
        old = Capability(("x", "y"), Expr.call("mul", Expr.var("x"), Expr.var("y")))
        lib = {old.id: old}
        rows = [{"a": a, "b": b} for a in (-2, 1, 3) for b in (-3, 2, 4)]
        validation = [{"a": 5, "b": 6}, {"a": -8, "b": 7}]
        target = lambda r: r["a"] * r["b"]
        result = self.fit(rows, list(map(target, rows)), validation, list(map(target, validation)), budget=12, library=lib)
        self.assertEqual(result.status, "admitted")
        self.assertIn(old.id, str(result.capability.expr.to_json()))
        self.assertAlmostEqual(result.capability.evaluate((5, 6), lib), 30.0)

    def test_validation_does_not_choose_alternative_candidate(self):
        rows = [{"x": i} for i in range(1, 8)]
        yr = [r["x"] ** 2 for r in rows]
        validation = [{"x": i} for i in range(20, 24)]
        good = self.fit(rows, yr, validation, [r["x"] ** 2 for r in validation], budget=80)
        bad = self.fit(rows, yr, validation, [r["x"] + 1 for r in validation], budget=80)
        self.assertEqual(good.status, "admitted")
        self.assertEqual(bad.status, "rejected")
        self.assertEqual(good.capability.id, bad.capability.id)
        self.assertEqual(good.trials, bad.trials)
        self.assertEqual(good.operator_trials, bad.operator_trials)

    def test_cross_run_evidence_ledger_blocks_validation_reuse(self):
        evidence = EvidenceLedger()
        rows = [{"x": 1}, {"x": 2}, {"x": 3}]
        vr = [{"x": 4}, {"x": 5}]
        args = dict(budget=30, evidence=evidence, train_ids=["t1", "t2", "t3"], validation_ids=["v1", "v2"])
        self.fit(rows, [2, 4, 6], vr, [8, 10], **args)
        with self.assertRaises(ValueError):
            self.fit(rows, [2, 4, 6], vr, [8, 10], **args)
        with self.assertRaises(ValueError):
            fit(vr, [8, 10], budget=30, evidence=evidence, train_ids=["v1", "v2"])

    def test_exact_duplicate_validation_input_and_nonfinite_data_rejected(self):
        with self.assertRaises(ValueError):
            self.fit([{"x": 0.0}], [1], [{"x": -0.0}], [1], budget=4)
        for bad in [math.inf, math.nan, True]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fit([{"x": bad}], [1], budget=5)
        with self.assertRaises(ValueError):
            fit([{"x": 1}], [1], budget=0)

    def test_adaptive_composition_prior_proposes_a_real_nested_program(self):
        from ywm_research.structure import GeneratorPolicy, GenerationEvidence
        rows = [{"x": a, "y": b} for a in (-3, -1, 2, 4) for b in (-2, 3)]
        vr = [{"x": 5, "y": -4}, {"x": -6, "y": 2}]
        target = lambda r: r["x"] ** 2 + r["y"]
        policy = GeneratorPolicy.fixed().adapted([
            GenerationEvidence("add", 3, 3, ("add", "mul"), 15)
        ])
        result = self.fit(rows, list(map(target, rows)), vr, list(map(target, vr)),
                          budget=16, policy=policy)
        self.assertEqual(result.status, "admitted")
        self.assertGreater(result.prior_trials, 0)
        nested = [e for e in result.generation_evidence if e.pattern == ("add", "mul")]
        self.assertTrue(nested)
        self.assertGreater(sum(e.attempts for e in nested), 0)
        self.assertGreater(sum(e.successes for e in nested), 0)
        self.assertLessEqual(sum(e.attempts for e in result.generation_evidence), result.trials)

    def test_numeric_identity_and_schema_whitespace_are_not_silently_changed(self):
        with self.assertRaises(ValueError):
            fit([{"x": 2**53 + 1}], [0], budget=1)
        with self.assertRaises(ValueError):
            PredictionTracker().predict("a", " c ", {"x": 1}, 0)
        with self.assertRaises(ValueError):
            fit([{" x": 1}], [0], budget=1)

    def test_training_only_never_admits_and_small_budget_is_enforced(self):
        result = fit([{"x": 1}, {"x": 2}], [3, 6], budget=1)
        self.assertEqual(result.status, "proposed")
        self.assertIsNone(result.validation_loss)
        self.assertEqual(result.trials, 1)


    def test_adaptive_schedule_prefers_exact_small_expression_and_accounts_work(self):
        rows = [{"x": a, "y": b} for a in (-3, -1, 2, 4) for b in (-2, 3)]
        vr = [{"x": 5, "y": -4}, {"x": -6, "y": 2}]
        target = lambda r: r["x"] + r["y"]
        result = self.fit(rows, list(map(target, rows)), vr, list(map(target, vr)),
                          budget=60, schedule="adaptive")
        self.assertEqual(result.status, "admitted")
        self.assertLessEqual(result.capability.expr.size(), 3)
        self.assertEqual(result.trials, sum(result.operator_trials.values()))
        self.assertEqual(result.row_evaluations, result.trials * len(rows))
        self.assertLessEqual(result.execution_node_rows, result.node_row_cost)
        self.assertGreater(result.cache_hits, 0)
        self.assertEqual(result.stop_reason, "fitted")

    def test_adaptive_residual_composition_recovers_two_term_law(self):
        rows = [{"x": a, "offset": b} for a in (-3, -1, 2, 4) for b in (-2, 3)]
        vr = [{"x": 5, "offset": -4}, {"x": -6, "offset": 2}]
        target = lambda r: r["x"] ** 2 + r["offset"]
        result = self.fit(rows, list(map(target, rows)), vr, list(map(target, vr)),
                          budget=40, schedule="adaptive")
        self.assertEqual(result.status, "admitted")
        self.assertGreater(result.residual_probes, 0)
        self.assertLessEqual(result.trials, 40)

    def test_explicit_fixed_schedule_preserves_default_search(self):
        rows = [{"x": i} for i in (-4, -2, 1, 3)]
        vr = [{"x": -6}, {"x": 7}]
        y = [r["x"] ** 2 + 1 for r in rows]
        vy = [r["x"] ** 2 + 1 for r in vr]
        default = self.fit(rows, y, vr, vy, budget=50)
        fixed = self.fit(rows, y, vr, vy, budget=50, schedule="fixed")
        self.assertEqual(default.capability.id, fixed.capability.id)
        self.assertEqual(default.trials, fixed.trials)
        self.assertEqual(default.train_loss, fixed.train_loss)
        self.assertEqual(default.validation_loss, fixed.validation_loss)
        self.assertEqual(default.generation_evidence, fixed.generation_evidence)
        with self.assertRaises(ValueError):
            fit(rows, y, budget=5, schedule="unknown")

    def test_adaptive_budgeted_library_reuses_exact_named_interface(self):
        old = Capability(("y", "x"),
                         Expr.call("sin", Expr.call("mul", Expr.var("x"), Expr.var("y"))))
        lib = {old.id: old}
        rows = [{"x": a, "y": b} for a in (-3, -1, 2, 4) for b in (-2, 3)]
        vr = [{"x": 5, "y": -4}, {"x": -6, "y": 2}]
        target = lambda r: math.sin(r["x"] * r["y"])
        good = self.fit(rows, list(map(target, rows)), vr, list(map(target, vr)),
                        budget=60, schedule="adaptive", library=lib)
        bad = self.fit(rows, list(map(target, rows)), vr, [0, 0],
                       budget=60, schedule="adaptive", library=lib)
        self.assertEqual(good.status, "admitted")
        self.assertIn(old.id, str(good.capability.expr.to_json()))
        self.assertEqual(good.capability.id, bad.capability.id)
        self.assertEqual(good.trials, bad.trials)
        self.assertEqual(good.generation_evidence, bad.generation_evidence)

    def test_training_column_cache_preserves_call_binding_and_nonfinite_rejection(self):
        from ywm_research.birth import _TrainingColumns
        capability = Capability(("x", "y"), Expr.call("sub", Expr.var("x"), Expr.var("y")))
        lib = {capability.id: capability}
        rows = ({"a": 3.0, "b": 0.0}, {"a": 2.0, "b": -1.0})
        a, b = Expr.var("a"), Expr.var("b")
        left = Expr.ref(capability.id, a, b)
        right = Expr.ref(capability.id, b, a)
        tree = Expr.call("add", left, Expr.call("mul", right, left))
        cache = _TrainingColumns(rows, lib)
        self.assertEqual(cache.predict(tree), tuple(tree.evaluate(row, lib) for row in rows))
        self.assertGreater(cache.hits, 0)
        with self.assertRaises(ValueError):
            cache.predict(Expr.call("div", a, b))
        self.assertEqual(cache.predict(tree), tuple(tree.evaluate(row, lib) for row in rows))

    def test_adaptive_prior_allowance_is_bounded_when_pattern_mismatches(self):
        from ywm_research.structure import GeneratorPolicy, GenerationEvidence
        policy = GeneratorPolicy.fixed().adapted([
            GenerationEvidence("cos", 10, 10, ("cos", "cos", "sin"), 20)
        ])
        rows = [{"x": i} for i in range(-5, 6)]
        vr = [{"x": -8}, {"x": 7}]
        result = self.fit(rows, [math.tanh(r["x"]) for r in rows], vr,
                          [math.tanh(r["x"]) for r in vr], budget=60,
                          schedule="adaptive", policy=policy)
        self.assertEqual(result.status, "admitted")
        self.assertLessEqual(result.prior_trials, max(1, 60 // 8))



if __name__ == "__main__":
    unittest.main()
