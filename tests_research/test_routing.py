"""Development-only tests of independent, evidence-based predictor routing."""
import json
import math
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ywm_research.backends import LearnedBackend, SymbolicBackend
import ywm_research.routing as routing
from ywm_research.routing import RoutingCriteria, Route, fit_route, _measure
from ywm_research.world import Observation, Value, World


def inventory(pairs, split, *, unit="items", labelled=True):
    rows = []
    for i, (opening, received) in enumerate(pairs):
        attrs = {"opening": Value("number", opening, unit),
                 "received": Value("number", received, unit)}
        if labelled:
            attrs["closing"] = Value("number", opening + received, unit)
        rows.append(Observation(f"{split}:{i}", split, "inventory", "stationery-A", i, attrs))
    return World("inventory", rows)


FEATURES = ("opening", "received")
TARGET = "closing"
EXACT = RoutingCriteria(max_mse=1e-10, max_abs_error=1e-4)
RELAXED = RoutingCriteria(max_mse=0.05, max_abs_error=0.5, expected_predictions=100)


def nonlinear(seed, n, split, *, noise=False):
    # Separate development family, not the benchmark's sealed test mechanisms.
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        x = [rng.uniform(-2, 2) for _ in range(4)]
        score = math.tanh(0.7*x[0] - 0.8*x[1] + 0.6*x[2] + 0.2*x[3])
        if noise:
            score += 1.0 if i % 2 else -1.0
        attrs = {chr(97+j): Value("number", value) for j,value in enumerate(x)}
        attrs["score"] = Value("number", score)
        rows.append(Observation(f"{split}:{i}", split, "numeric","response-table",i,attrs))
    return World("numeric", rows)


class TestRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train=inventory([(a,b) for a in range(2,12,2) for b in range(1,9,2)],"fit")
        cls.selection=inventory([(3,2),(9,6),(7,4),(5,8)],"selection")
        cls.holdout=inventory([(3,4),(7,6),(5,2),(9,8)],"sealed")
        cls.exact=fit_route(cls.train,cls.selection,FEATURES,TARGET,criteria=EXACT,
                            symbolic_budget=96,learned_options={"seed":7,"hidden":6,"epochs":250})
        cls.relaxed=fit_route(cls.train,cls.selection,FEATURES,TARGET,criteria=RELAXED,
                              symbolic_budget=96,learned_options={"seed":7,"hidden":6,"epochs":400})

    def test_exact_symbolic_selected_by_evidence(self):
        route=self.exact
        self.assertEqual(route.status,"selected")
        self.assertEqual(route.selected_backend,"symbolic")
        self.assertIsInstance(route.model,SymbolicBackend)
        self.assertEqual({e.kind for e in route.candidates},{"symbolic","learned"})
        self.assertLessEqual(route.evaluate(self.holdout)["mse"],EXACT.max_mse)
        self.assertTrue(all(e.fit_wall_seconds>=0 for e in route.candidates))
        self.assertGreaterEqual(route.total_wall_seconds,sum(e.fit_wall_seconds for e in route.candidates))

    def test_staged_exact_route_avoids_unnecessary_training(self):
        criteria=RoutingCriteria(max_mse=1e-10,max_abs_error=1e-4,
                                 max_inference_seconds_per_row=0.1)
        with (patch.object(LearnedBackend,"fit",side_effect=AssertionError("unexpected neural fit")),
              patch.object(routing,"symbolic_fit",wraps=routing.symbolic_fit) as symbolic_fit):
            route=fit_route(self.train,self.selection,FEATURES,TARGET,criteria=criteria,
                             symbolic_budget=96,strategy="staged",symbolic_schedule="adaptive")
        self.assertEqual(symbolic_fit.call_args.kwargs["schedule"],"adaptive")
        self.assertEqual(route.symbolic_schedule,"adaptive")
        self.assertEqual(route.status,"selected")
        self.assertEqual(route.selected_backend,"symbolic")
        self.assertEqual(route.strategy,"staged")
        self.assertEqual(route.reason,"exact_symbolic_satisfies_cost_gate")
        evidence={e.kind:e for e in route.candidates}
        skipped=evidence["learned"]
        self.assertIn("skipped_exact_symbolic_under_cost_limit",skipped.reasons)
        self.assertEqual(skipped.fit_wall_seconds,0)
        self.assertEqual(skipped.selection_wall_seconds,0)
        self.assertIsNone(skipped.model_digest)
        self.assertLessEqual(evidence["symbolic"].selection_max_abs_error,route.shortcut_error_limit)
        restored=Route.from_record(json.loads(json.dumps(route.to_record())))
        self.assertEqual(restored.to_record(),route.to_record())
        self.assertEqual(restored.evaluate(self.holdout)["status"],"passed")

    def test_staged_without_cost_gate_still_compares_both_candidates(self):
        route=fit_route(self.train,self.selection,FEATURES,TARGET,criteria=EXACT,
                         strategy="staged",learned_options={"hidden":2,"epochs":2})
        self.assertEqual(route.strategy,"staged")
        learned=next(e for e in route.candidates if e.kind=="learned")
        self.assertIsNotNone(learned.model_digest)
        self.assertGreater(learned.fit_wall_seconds,0)
        old=self.exact.to_record()
        self.assertEqual(old.pop("strategy"),"eager")
        old.pop("shortcut_error_limit")
        old.pop("symbolic_schedule")
        self.assertEqual(Route.from_record(old).strategy,"eager")

    def test_cost_ranking_applies_only_to_eligible_candidates(self):
        route=self.relaxed
        eligible=[c for c in route.candidates if c.eligible]
        self.assertEqual(len(eligible),2)
        self.assertEqual(route.selected_backend,min(eligible,key=lambda c:(
            c.projected_wall_seconds,c.selection_mse,c.kind)).kind)
        for c in eligible:
            self.assertAlmostEqual(c.projected_wall_seconds,c.fit_wall_seconds+
                c.selection_wall_seconds+RELAXED.expected_predictions*c.inference_seconds_per_row)

    def test_holdout_never_changes_frozen_route_or_accepts_exposed_samples(self):
        frozen=self.exact.to_record()
        result=self.exact.evaluate(self.holdout)
        self.assertEqual(result["status"],"passed")
        self.assertEqual(self.exact.to_record(),frozen)
        for world in (self.train,self.selection,
                      inventory([(2,1),(8,7),(6,3),(10,5)],"renamed-fit")):
            with self.assertRaises(ValueError):
                self.exact.evaluate(world)
        # New IDs do not make a repeated input independent.
        with self.assertRaises(ValueError):
            fit_route(self.train,inventory([(2,1),(9,6),(7,4),(5,8)],"alias"),
                      FEATURES,TARGET,criteria=EXACT)

    def test_holdout_failure_only_reports_failure(self):
        rows=[]
        for o in self.holdout.observations:
            attrs={**o.attributes,TARGET:Value("number",o.attributes[TARGET].value+20,"items")}
            rows.append(Observation(o.id,o.episode,o.domain,o.entity,o.time,attrs))
        changed=World("inventory",rows)
        before=self.exact.to_record()
        outcome=self.exact.evaluate(changed)
        self.assertEqual(outcome["status"],"failed")
        self.assertGreater(outcome["mse"],EXACT.max_mse)
        self.assertEqual(self.exact.to_record(),before)

    def test_model_serialization_reproduces_predictions_and_decision(self):
        record=json.loads(json.dumps(self.exact.to_record(),allow_nan=False))
        restored=Route.from_record(record)
        self.assertEqual(restored.to_record(),record)
        self.assertEqual(restored.evaluate(self.holdout)["mse"],self.exact.evaluate(self.holdout)["mse"])
        unlabelled=inventory([(3,4),(7,6)],"prediction",labelled=False)
        self.assertEqual(restored.predict_world(unlabelled),self.exact.predict_world(unlabelled))
        wrong=inventory([(3,4)],"prediction",unit="kg",labelled=False)
        with self.assertRaises(ValueError):
            restored.predict_world(wrong)
        with self.assertRaises(ValueError):
            restored.predict({"opening":2,"received":3,"closing":5})
        record["selected_backend"]="learned"
        with self.assertRaises(ValueError):
            Route.from_record(record)

    def test_inconsistent_serialized_cost_evidence_is_rejected(self):
        record=self.exact.to_record()
        record["total_wall_seconds"]=0.0
        with self.assertRaises(ValueError):
            Route.from_record(record)
        record=self.exact.to_record()
        rejected=next(e for e in record["candidates"] if e["kind"]=="learned")
        rejected["eligible"]=False
        rejected["reasons"]=["unverified"]
        rejected["inference_seconds_per_row"]=None
        with self.assertRaises(ValueError):
            Route.from_record(record)

    def test_inference_timing_excludes_label_scoring_feedback(self):
        # Simulated clock isolates measurement semantics from hardware jitter.
        elapsed=[0]
        class Backend:
            def predict(self, features):
                elapsed[0]+=2
                return 5.0
        class ExpensiveLabel:
            def __rsub__(self, value):
                elapsed[0]+=10
                return value-5.0
        fixture=SimpleNamespace(features={"opening":5},target=ExpensiveLabel())
        with patch("ywm_research.routing.perf_counter",side_effect=lambda:elapsed[0]):
            mse, _, evaluated,failed,total,rate=_measure(Backend(),(fixture,),3)
        self.assertEqual((mse,evaluated,failed),(0,1,0))
        self.assertEqual(rate,2)
        self.assertEqual(total,16)

    def test_unknown_selection_and_insufficient_evidence_refuse(self):
        o=self.selection.observations[0]
        bad=Observation(o.id,o.episode,o.domain,o.entity,o.time,
                        {**o.attributes,"received":Value("unknown",unit="items")})
        unknown=World("inventory",(bad,*self.selection.observations[1:]))
        r=fit_route(self.train,unknown,FEATURES,TARGET,criteria=EXACT)
        self.assertEqual(r.status,"abstain")
        self.assertIsNone(r.model)
        with self.assertRaises(ValueError):
            r.predict({"opening":3,"received":2})
        r=fit_route(self.train,World("inventory",self.selection.observations[:1]),
                    FEATURES,TARGET,criteria=EXACT)
        self.assertEqual(r.status,"abstain")
        self.assertIsNone(r.model)

    def test_no_quality_relaxation_when_cost_limit_is_exceeded(self):
        criteria=RoutingCriteria(max_mse=1e20,max_abs_error=1e10,max_total_seconds=1e-12)
        r=fit_route(self.train,self.selection,FEATURES,TARGET,criteria=criteria,
                    symbolic_budget=16,learned_options={"hidden":2,"epochs":2})
        self.assertEqual(r.status,"abstain")
        self.assertIsNone(r.model)
        self.assertEqual(r.reason,"total_cost_budget")


class TestNonlinearAndNoisy(unittest.TestCase):
    def test_learned_route_when_symbolic_cannot_meet_required_accuracy(self):
        train=nonlinear(721,80,"nl-fit")
        selection=nonlinear(729,24,"nl-selection")
        holdout=nonlinear(733,24,"nl-sealed")
        criteria=RoutingCriteria(max_mse=0.003,max_abs_error=0.15)
        route=fit_route(train,selection,("a","b","c","d"),"score",criteria=criteria,
                         symbolic_budget=96,learned_options={"seed":7,"hidden":12,"epochs":900})
        self.assertEqual(route.status,"selected")
        self.assertEqual(route.selected_backend,"learned")
        self.assertIsInstance(route.model,LearnedBackend)
        evidence={e.kind:e for e in route.candidates}
        self.assertFalse(evidence["symbolic"].eligible)
        self.assertTrue(evidence["learned"].eligible)
        self.assertEqual(route.evaluate(holdout)["status"],"passed")
        restored=Route.from_record(json.loads(json.dumps(route.to_record())))
        self.assertEqual(restored.predict_world(holdout),route.predict_world(holdout))

    def test_noisy_selection_is_abstention_not_forced_learning(self):
        train=nonlinear(801,24,"noise-fit",noise=True)
        selection=nonlinear(815,12,"noise-selection",noise=True)
        holdout=nonlinear(821,12,"noise-sealed",noise=True)
        route=fit_route(train,selection,("a","b","c","d"),"score",
                         criteria=RoutingCriteria(max_mse=1e-4,max_abs_error=0.05,
                                                  max_inference_seconds_per_row=0.1),
                         symbolic_budget=96,learned_options={"seed":7,"hidden":6,"epochs":120},
                         strategy="staged")
        self.assertEqual(route.status,"abstain")
        self.assertTrue(all(not e.eligible for e in route.candidates))
        self.assertTrue(all(e.model_digest is not None for e in route.candidates))
        self.assertEqual(route.evaluate(holdout)["status"],"abstain")


if __name__=="__main__":
    unittest.main()
