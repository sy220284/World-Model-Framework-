import math
import random
import unittest
from ywm_research.birth import EvidenceLedger
from ywm_research.partial_inverse import fit_decomposed, _outer_target, _Decomposed
from ywm_research.structure import Expr


def sample(seed, count, fn):
    r=random.Random(seed)
    rows=[{k:r.uniform(-3.,3.) for k in "abcd"} for _ in range(count)]
    return rows,[fn(*(row[k] for k in "abcd")) for row in rows]


class PartialInverseTests(unittest.TestCase):
    def test_clipped_outer_goal_retains_only_informative_rows(self):
        self.assertEqual(_outer_target("max",(0.,0.,0.,0.),(0.,3.,0.,2.)),
                         ((1,3),(3.,2.)))
        self.assertEqual(_outer_target("min",(4.,4.,4.,4.),(4.,3.,4.,2.)),
                         ((1,3),(3.,2.)))
        self.assertIsNone(_outer_target("max",(2.,2.),(1.,3.)))
        self.assertIsNone(_outer_target("min",(2.,2.),(2.,2.)))

    def test_arithmetic_inverse_respects_undefined_and_ambiguous_rows(self):
        self.assertEqual(_outer_target("mul",(0.,2.,-2.),(0.,6.,8.)),
                         ((1,2),(3.,-4.)))
        self.assertIsNone(_outer_target("mul",(0.,2.),(1.,4.)))
        self.assertIsNone(_outer_target("div",(0.,1.),(1.,2.)))
        self.assertIsNone(_outer_target("reverse_div",(1.,2.),(0.,3.)))
        self.assertIsNone(_outer_target("reverse_div",(0.,2.),(1.,3.)))

    def test_projection_index_charges_its_row_passes(self):
        rows=tuple({"x":float(i)} for i in range(1,5))
        y=(10.,13.,16.,19.)
        search=_Decomposed(rows,y,("x",),64,64,4096,1e-8)
        search.score(Expr.var("x"))
        search.score(Expr.const(1.))
        pool=tuple(search.behaviors.values())
        search.decomposition_limit=64
        search.solve_goal(pool,(0,1,2,3),y,lambda child:Expr.call("neg",child))
        # One extraction plus the two passes of _key (finite check, rounding)
        # for the goal and every paid projected column, even on misses.
        self.assertEqual(search.projection_rows,3*4*(1+len(pool)))

    def test_nested_clamp_reconstructed_with_real_train_and_validation(self):
        fn=lambda a,b,c,d:max(0.,(a+b)-(c+d))
        rows,y=sample(24081,96,fn)
        vr,vy=sample(30031,32,fn)
        result=fit_decomposed(rows,y,budget=256,validation_rows=vr,validation_targets=vy)
        self.assertEqual(result.status,"admitted")
        self.assertLessEqual(result.validation_loss,1e-8)
        self.assertGreater(result.decomposition_trials,0)
        self.assertGreater(result.inverse_goal_rows,0)
        self.assertGreater(result.projection_rows,0)
        self.assertGreater(result.match_rows,0)

    def test_combined_node_row_budget_and_candidate_budget(self):
        fn=lambda a,b,c,d:math.sin(a*b)+c*d
        rows,y=sample(24151,30,fn)
        for budget,nodes in ((1,1),(16,30),(128,1024),(256,16384)):
            with self.subTest(budget=budget,nodes=nodes):
                result=fit_decomposed(rows,y,budget=budget,expanded_node_budget=nodes)
                self.assertLessEqual(result.trials,budget)
                self.assertLessEqual(result.node_row_cost+result.auxiliary_rows,nodes*len(rows))
                self.assertEqual(result.auxiliary_rows,result.inverse_goal_rows+result.projection_rows+result.match_rows)
                self.assertEqual(result.trials,sum(result.operator_trials.values()))
                self.assertLessEqual(result.decomposition_trials,result.trials)
                self.assertEqual(result.validation_evaluations,0)
                self.assertGreaterEqual(result.cpu_seconds,0)

    def test_validation_only_vetoes_frozen_training_winner(self):
        fn=lambda a,b,c,d:max(0.,(a+b)-(c+d))
        rows,y=sample(24081,96,fn)
        vr,vy=sample(30031,32,fn)
        a=fit_decomposed(rows,y,budget=256,validation_rows=vr,validation_targets=vy)
        b=fit_decomposed(rows,y,budget=256,validation_rows=vr,validation_targets=[v+1 for v in vy])
        self.assertEqual(a.capability.id,b.capability.id)
        self.assertEqual(a.trials,b.trials)
        self.assertEqual(a.auxiliary_rows,b.auxiliary_rows)
        self.assertEqual(a.status,"admitted")
        self.assertEqual(b.status,"rejected")

    def test_evidence_and_invalid_data(self):
        rows=[{"x":1.},{"x":2.}]
        vr=[{"x":3.},{"x":4.}]
        with self.assertRaises(ValueError):
            fit_decomposed(rows,[2.,4.],budget=16,validation_rows=rows,validation_targets=[2.,4.])
        for value in (math.nan,math.inf,True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                fit_decomposed([{"x":value},{"x":2.}],[0.,1.],budget=16)
        ledger=EvidenceLedger()
        args=dict(budget=16,validation_rows=vr,validation_targets=[6.,8.],
                  evidence=ledger,train_ids=("t1","t2"),validation_ids=("v1","v2"))
        fit_decomposed(rows,[2.,4.],**args)
        with self.assertRaises(ValueError):
            fit_decomposed(rows,[2.,4.],**args)


if __name__=="__main__":
    unittest.main()
