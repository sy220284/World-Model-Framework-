"""Public invented developer tasks; deliberately independent of all prior experiments."""
import math
import random
import unittest

from ywm_research.birth import EvidenceLedger, fit
from ywm_research.bounded_structure import fit_structure


# These task families are fixed development fixtures, not loaded by the searcher.
_FAMILIES = (
    ("inventory","net-balance",("opening","received","shipped"),lambda a,b,c:a+b-c,(0.0,8.0)),
    ("inventory","unmet-demand",("stock","inbound","demand"),lambda a,b,c:max(c-(a+b),0),(0.0,8.0)),
    ("inventory","available-plus-reserve",("stock","request","reserve"),lambda a,b,c:min(a,b)+c,(0.0,8.0)),
    ("inventory","reconciliation",("ledger","observed","correction"),lambda a,b,c:.7*abs(a-b)+1.3*c+.4,(0.0,8.0)),
    ("knowledge","group-score",("first","second","shared"),lambda a,b,c:a*b+max(a,c),(0.0,5.0)),
    ("knowledge","imbalance-weight",("incoming","outgoing","branches"),lambda a,b,c:abs(a-b)*c,(0.0,5.0)),
    ("knowledge","nested-order",("left","right","third"),lambda a,b,c:max(min(a,b),c),(0.0,5.0)),
    ("knowledge","normalized-distance",("first","second","links"),lambda a,b,c:abs(a-b)/(1+c),(0.0,5.0)),
    ("puzzle","nested-periodic",("x","y","z"),lambda a,b,c:math.sin(a*b)+c,(-2.0,2.0)),
    ("puzzle","learned-saturation",("x","y"),lambda a,b:math.tanh(.8*a-1.2*b+.3),(-1.5,1.5)),
    ("puzzle","two-factors",("a","b","c","d"),lambda a,b,c,d:(a+b)*(c-d),(-3.0,3.0)),
    ("puzzle","learned-principal-branch",("x",),lambda a:math.sin(.6*a+.2),(-1.4,1.4)),
)


def task(case, seed, n=24, v=16):
    family,name,fields,fn,(lo,hi)=_FAMILIES[case]
    rng=random.Random(seed)
    train=[{key:rng.uniform(lo,hi) for key in fields} for _ in range(n)]
    validation=[{key:rng.uniform(lo-(hi-lo)*.10,hi+(hi-lo)*.10) for key in fields}
                for _ in range(v)]
    values=lambda table:[fn(*(r[key] for key in fields)) for r in table]
    return family,name,train,values(train),validation,values(validation)


def run_task(index, seed=101, budget=240, **kwargs):
    _,_,rows,y,vr,vy=task(index,seed)
    return fit_structure(rows,y,validation_rows=vr,validation_targets=vy,budget=budget,**kwargs)


class BoundedStructureTests(unittest.TestCase):
    def test_bottom_up_nested_periodic_and_independent_validation(self):
        r=run_task(8,budget=160)
        self.assertEqual(r.status,"admitted")
        self.assertLessEqual(r.validation_loss,1e-8)
        self.assertEqual(r.validation_evaluations,16)
        self.assertLessEqual(r.trials,160)
        self.assertGreater(r.residual_probes,0)
        self.assertNotIn("call",str(r.capability.expr.to_json()))

    def test_partial_coverage_can_propose_a_clipped_difference(self):
        rows=[{"x":a,"y":b} for a in (-2.,1.,3.) for b in (-1.,0.,4.)]
        vr=[{"x":a,"y":b} for a in (-5.,6.) for b in (-4.,7.)]
        fn=lambda r:max(r["x"]-r["y"],0)
        r=fit_structure(rows,list(map(fn,rows)),validation_rows=vr,
                        validation_targets=list(map(fn,vr)),budget=90)
        self.assertEqual(r.status,"admitted")
        self.assertLessEqual(r.validation_loss,1e-8)
        self.assertGreater(r.coverage_probes,0)

    def test_inverse_projection_learns_coefficients_without_known_target_formula(self):
        r=run_task(9,budget=40)
        self.assertEqual(r.status,"admitted")
        self.assertLessEqual(r.validation_loss,1e-8)
        self.assertGreater(r.inverse_proposals,0)
        self.assertGreater(r.coefficient_fits,0)

    def test_intermediate_feature_may_have_poor_standalone_error(self):
        r=run_task(3,budget=200)
        self.assertEqual(r.status,"admitted")
        self.assertLessEqual(r.validation_loss,1e-8)

    def test_independent_validation_only_vetoes_frozen_training_winner(self):
        _,_,rows,targets,vr,vy=task(9,101)
        a=fit_structure(rows,targets,validation_rows=vr,validation_targets=vy,budget=80)
        b=fit_structure(rows,targets,validation_rows=vr,validation_targets=[x+2 for x in vy],budget=80)
        self.assertEqual(a.status,"admitted")
        self.assertEqual(b.status,"rejected")
        self.assertEqual(a.capability.id,b.capability.id)
        self.assertEqual(a.trials,b.trials)
        self.assertEqual(a.operator_trials,b.operator_trials)
        self.assertEqual(a.expanded_nodes,b.expanded_nodes)

    def test_candidate_and_expanded_node_budgets_are_hard_limits(self):
        _,_,rows,targets,vr,vy=task(8,101)
        result=fit_structure(rows,targets,validation_rows=vr,validation_targets=vy,
                             budget=180,max_nodes=20,expanded_node_budget=11)
        self.assertLessEqual(result.expanded_nodes,11)
        self.assertLessEqual(result.trials,180)
        self.assertEqual(result.trials,sum(result.operator_trials.values()))
        self.assertEqual(result.row_evaluations,result.trials*len(rows))
        self.assertLessEqual(result.execution_node_rows,result.node_row_cost)
        self.assertIn(result.stop_reason,("node_budget","exhausted","fitted"))
        self.assertGreaterEqual(result.cpu_seconds,0)
        self.assertGreaterEqual(result.wall_seconds,0)

    def test_behavior_duplicates_are_only_training_search_pruning(self):
        rows=[{"x":i,"y":i} for i in (-4.,-2.,.5,1.7,3.)]
        target=[r["x"]**2+.5 for r in rows]
        a=fit_structure(rows,target,budget=100)
        self.assertGreater(a.behavior_duplicates,0)
        self.assertEqual(a.status,"proposed")
        self.assertIsNone(a.validation_loss)

    def test_unary_cover_keeps_every_operation_for_each_paid_feature(self):
        from ywm_research.birth import _Candidate
        from ywm_research.structure import Expr, OP_ARITY
        from ywm_research.bounded_structure import _unary_wrappers
        x,y=Expr.var("x"),Expr.var("y")
        features=[_Candidate(Expr.call("add",x,y),(2.,3.),1.,3),
                  _Candidate(Expr.call("sub",x,y),(0.,1.),2.,3)]
        proposed={(e.name,e.args[0].digest()) for e in _unary_wrappers(features)}
        expected={(op,f.expr.digest()) for op in OP_ARITY if OP_ARITY[op]==1 for f in features}
        self.assertEqual(proposed,expected)

    def test_extreme_train_columns_cannot_bypass_memory_bound(self):
        rows=[{"x":float(i)} for i in range(1001)]
        with self.assertRaises(ValueError):
            fit_structure(rows,[r["x"] for r in rows],budget=4096)

    def test_bad_data_and_cross_round_validation_exposure(self):
        with self.assertRaises(ValueError):
            fit_structure([{"x":1},{"x":2}],[2,4],validation_rows=[{"x":1},{"x":3}],
                          validation_targets=[2,6],budget=8)
        for value in (math.nan,math.inf,True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                fit_structure([{"x":value},{"x":1}],[0,1],budget=4)
        ledger=EvidenceLedger()
        args=dict(budget=8,evidence=ledger,train_ids=["t1","t2"],validation_ids=["v1","v2"],
                  validation_rows=[{"x":3},{"x":4}],validation_targets=[6,8])
        fit_structure([{"x":1},{"x":2}],[2,4],**args)
        with self.assertRaises(ValueError):
            fit_structure([{"x":1},{"x":2}],[2,4],**args)


if __name__=="__main__":
    unittest.main()
