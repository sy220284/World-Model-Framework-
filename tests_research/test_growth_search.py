"""Independent numeric capability growth; no legacy experiments or control inputs."""
from dataclasses import replace
import json
import math
import unittest

from ywm_research.birth import EvidenceLedger
from ywm_research.growth_search import search_with_reuse
from ywm_research.structure import (
    Capability, Expr, ModuleRecord, ModuleStore, ProgramWitness,
    ValidationExample, mine_abstractions,
)


def witness(source, family, expr, rows, target):
    return ProgramWitness(source,family,expr,tuple(
        ValidationExample.from_row(row,target(row)) for row in rows))


def learned_module():
    x,y,z=map(Expr.var,("x","y","z"))
    motif=Expr.call("sin",Expr.call("mul",x,y))
    a=Expr.call("add",motif,z)
    b=Expr.call("sub",motif,z)
    w1=witness("prior-1","abstract-family-a",a,
               [{"x":10,"y":2,"z":9},{"x":11,"y":3,"z":8}],
               lambda r:math.sin(r["x"]*r["y"])+r["z"])
    w2=witness("prior-2","abstract-family-b",b,
               [{"x":12,"y":4,"z":7},{"x":13,"y":5,"z":6}],
               lambda r:math.sin(r["x"]*r["y"])-r["z"])
    abstract=next(x for x in mine_abstractions((w1,w2))
                  if x.capability.expr.name=="sin")
    return ModuleStore().publish_abstraction(abstract),abstract.capability


def data():
    tr=[{"a":a,"b":b,"c":c}
        for a in (-2.,-.6,1.7) for b in (-1.1,2.3) for c in (.2,1.4)]
    va=[{"a":a,"b":b,"c":c}
        for a in (4.2,-3.7) for b in (1.2,-2.3) for c in (6.1,-7.2)]
    return tr,va


class GrowthSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store, cls.module=learned_module()

    def compare(self,fn,**kwargs):
        rows,validation=data()
        args=dict(validation_rows=validation,validation_targets=[fn(r) for r in validation],
                  budget=30,store=self.store,bindings={self.module.id:("a","b")})
        args.update(kwargs)
        return search_with_reuse(rows,[fn(r) for r in rows],**args)

    def test_error_driven_reference_compound_is_independent_and_budgeted(self):
        fn=lambda r:math.sin(r["a"]*r["b"])+r["c"]
        result=self.compare(fn,budget=24)
        self.assertEqual(result.reuse.status,"admitted")
        self.assertLess(result.reuse.validation_loss,1e-8)
        self.assertEqual(result.reuse.reference_ids,(self.module.id,))
        self.assertIn(self.module.id,str(result.reuse.capability.expr.to_json()))
        self.assertGreater(result.reuse.residual_probes,0)
        self.assertEqual(result.reuse.attempted_root_ids,(self.module.id,))
        for arm in (result.cold,result.reuse):
            self.assertLessEqual(arm.trials,24)
            self.assertGreaterEqual(arm.cpu_seconds,0)
            self.assertGreaterEqual(arm.wall_seconds,0)
            self.assertEqual(arm.trials,sum(stage["trials"] for stage in arm.stages))
            self.assertEqual(arm.validation_evaluations,len(data()[1]))
        self.assertAlmostEqual(result.reuse.capability.evaluate(
            tuple(data()[1][0][p] for p in result.reuse.capability.params),
            self.store.active_library),fn(data()[1][0]))
        json.dumps(result.to_record(),allow_nan=False)

    def test_solved_plain_baseline_never_forces_reference(self):
        result=self.compare(lambda r:r["a"]+r["b"])
        self.assertEqual(result.cold.status,"admitted")
        self.assertEqual(result.reuse.status,"admitted")
        self.assertEqual(result.reuse.reference_ids,())
        self.assertEqual(result.reuse.attempted_root_ids,())
        self.assertEqual(result.reuse.reference_trials,0)

    def test_validation_only_veto_never_changes_train_winner(self):
        fn=lambda r:math.sin(r["a"]*r["b"])+r["c"]
        rows,validation=data()
        good=self.compare(fn,budget=24)
        bad=self.compare(fn,budget=24,validation_targets=[fn(r)+4 for r in validation])
        self.assertEqual(good.reuse.status,"admitted")
        self.assertEqual(bad.reuse.status,"rejected")
        self.assertEqual(good.reuse.capability.id,bad.reuse.capability.id)
        self.assertEqual(good.reuse.trials,bad.reuse.trials)
        self.assertEqual(good.reuse.candidate_records,bad.reuse.candidate_records)

    def test_explicit_root_only_not_dependency_enumeration(self):
        p,q=Expr.var("u"),Expr.var("v")
        dep=Capability(("u","v"),Expr.call("mul",p,q))
        dw=witness("dep-support","dependency",dep.expr,
                   [{"u":21,"v":4},{"u":22,"v":7}],lambda r:r["u"]*r["v"])
        root=Capability(("u","v"),Expr.call("sin",Expr.ref(dep.id,p,q)))
        rw=witness("root-support","root",root.expr,
                   [{"u":31,"v":2},{"u":32,"v":3}],lambda r:math.sin(r["u"]*r["v"]))
        store=ModuleStore((ModuleRecord(dep,(dw,)),ModuleRecord(root,(rw,),(dep.id,))))
        result=self.compare(lambda r:math.sin(r["a"]*r["b"])+r["c"],
                            budget=24,store=store,bindings={root.id:("a","b")})
        self.assertEqual(result.reuse.status,"admitted")
        self.assertEqual(result.reuse.reference_ids,(root.id,))
        self.assertEqual(set(result.reuse.transitive_reference_ids),{root.id,dep.id})
        self.assertEqual(result.reuse.attempted_root_ids,(root.id,))

    def test_unverified_module_record_and_implicit_bindings_rejected(self):
        forged=Capability(("a",),Expr.call("neg",Expr.var("a")))
        store=ModuleStore((ModuleRecord(forged,self.store.records[0].evidence),))
        with self.assertRaises(ValueError):
            self.compare(lambda r:r["a"],store=store,bindings={forged.id:("a",)})
        with self.assertRaises(ValueError):
            self.compare(lambda r:r["a"],store=None,library=self.store.active_library,bindings=None)
        with self.assertRaises(ValueError):
            self.compare(lambda r:r["a"],bindings={self.module.id:("missing","a")})

    def test_old_validation_and_current_overlap_are_rejected(self):
        rows,va=data()
        old=self.store.records[0].evidence[0].examples[0].row
        renamed=dict(zip(("a","b","c"),old.values()))
        with self.assertRaises(ValueError):
            self.compare(lambda r:r["a"],validation_rows=[renamed,va[0]],
                         validation_targets=[renamed["a"],va[0]["a"]])
        switched={"a":rows[0]["b"],"b":rows[0]["a"],"c":rows[0]["c"]}
        with self.assertRaises(ValueError):
            self.compare(lambda r:r["a"],validation_rows=[switched,va[0]],
                         validation_targets=[switched["a"],va[0]["a"]])

    def test_local_evidence_ledger_consumes_comparison_once(self):
        rows,va=data()
        ledger=EvidenceLedger()
        kwargs=dict(evidence=ledger,train_ids=[f"t{i}" for i in range(len(rows))],
                    validation_ids=[f"v{i}" for i in range(len(va))])
        self.compare(lambda r:r["a"],**kwargs)
        with self.assertRaises(ValueError):
            self.compare(lambda r:r["a"],**kwargs)

    def test_measured_arm_cpu_and_wall_never_include_other_arm_work(self):
        result=self.compare(lambda r:math.sin(r["a"]*r["b"])+r["c"],budget=24)
        self.assertLessEqual(result.cold.cpu_seconds+result.reuse.cpu_seconds+
                             result.library_verification_cpu_seconds,
                             result.cpu_seconds+1e-6)
        self.assertLessEqual(result.cold.wall_seconds+result.reuse.wall_seconds+
                             result.library_verification_wall_seconds,
                             result.wall_seconds+1e-6)

    def test_declared_numeric_contract_matches_table_and_is_reported(self):
        from ywm_research.backends import NumericContract
        contract=NumericContract("inventory",(("a","items"),("b","items"),("c","items")),
                                 "estimate","items")
        result=self.compare(lambda r:r["a"]+r["b"],contract=contract)
        self.assertEqual(result.contract_signature,contract.signature())
        self.assertEqual(result.to_record()["contract"],contract.to_record())
        missing=NumericContract("inventory",(("a","items"),("b","items")),"estimate","items")
        with self.assertRaises(ValueError):
            self.compare(lambda r:r["a"],contract=missing)

    def test_single_arm_search_matches_reuse_arm_without_cold_trials(self):
        from ywm_research.growth_search import search_reuse_only
        rows,validation=data()
        fn=lambda r:math.sin(r["a"]*r["b"])+r["c"]
        pair=self.compare(fn,budget=24)
        single=search_reuse_only(rows,[fn(r) for r in rows],validation_rows=validation,
          validation_targets=[fn(r) for r in validation],budget=24,store=self.store,
          bindings={self.module.id:("a","b")})
        a,b=pair.reuse,single.reuse
        self.assertEqual(a.capability.id,b.capability.id)
        self.assertEqual(a.candidate_records,b.candidate_records)
        self.assertEqual(a.trials,b.trials)
        self.assertEqual(a.validation_loss,b.validation_loss)
        self.assertEqual(a.reference_ids,b.reference_ids)
        self.assertNotIn("cold",single.to_record())
        self.assertLessEqual(b.cpu_seconds+single.library_verification_cpu_seconds,
                             single.cpu_seconds+1e-6)

    def test_no_authorized_roots_equals_fixed_search_without_hidden_work(self):
        result=self.compare(lambda r:r["a"]*r["b"],bindings={})
        self.assertEqual(result.cold.capability.id,result.reuse.capability.id)
        self.assertEqual(result.cold.trials,result.reuse.trials)
        self.assertFalse(result.reuse.reference_ids)
        self.assertEqual(result.reuse.reference_trials,0)

    def test_nonfinite_and_boolean_tables_are_rejected(self):
        for invalid in (math.inf,math.nan,True):
            with self.assertRaises(ValueError):
                search_with_reuse([{"a":invalid},{"a":1}],[0,1],
                                  validation_rows=[{"a":2},{"a":3}],validation_targets=[2,3],
                                  budget=5)
        with self.assertRaises(ValueError):
            self.compare(lambda r:r["a"],budget=0)


if __name__=="__main__":
    unittest.main()

