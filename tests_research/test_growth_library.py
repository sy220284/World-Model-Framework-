"""Growth tests on public, independent arithmetic/knowledge-table examples."""
import json
import unittest
from dataclasses import replace

from ywm_research.birth import fit
from ywm_research.growth_library import grow_library
from ywm_research.structure import (
    Expr, ModuleStore, ProgramWitness, ValidationExample, compress, mine_abstractions,
)


def v(name):
    return Expr.var(name)


def o(name,*args):
    return Expr.call(name,*args)


def const(value):
    return Expr.const(value)


def first(a,b):
    return o("add",o("mul",o("add",a,b),o("sub",a,b)),o("abs",o("add",a,b)))


def second(a,b):
    return o("max",o("abs",o("sub",a,b)),o("mul",o("add",a,const(3)),o("add",b,const(5))))


def witness(source,family,expr,names,start,target=None,library=None):
    rows = [dict(zip(names,(start+i,start+2*i+1))) for i in range(3)]
    # Targets in these fixtures come from independently specified mathematical
    # functions. No algorithm synthesizes missing validation labels.
    values = [target(*row.values()) if target is not None else expr.evaluate(row,library) for row in rows]
    heldout = tuple(ValidationExample.from_row(row,value) for row,value in zip(rows,values))
    # Hand-specified public algebra fixtures have no fabricated training receipt.
    # The separate real-fit test below supplies actual training signatures.
    return ProgramWitness(source,family,expr,heldout)


def first_target(a,b):
    return (a+b)*(a-b)+abs(a+b)


def second_target(a,b):
    return max(abs(a-b),(a+3)*(b+5))


def simple_sources():
    a,b=v("opening"),v("flow")
    x,y=v("count"),v("change")
    left, right = first(a,b),first(x,y)
    a_expr = o("add",left,o("abs",left))
    b_expr = o("sub",right,o("neg",right))
    return (
        witness("inventory-p1","inventory-table",a_expr,("opening","flow"),20,
                lambda a,b:first_target(a,b)+abs(first_target(a,b))),
        witness("knowledge-p2","document-table",b_expr,("count","change"),200,
                lambda a,b:first_target(a,b)-(-first_target(a,b))),
    )


def multi_sources():
    a,b=v("opening"),v("flow")
    x,y=v("count"),v("change")
    s,t = first(a,b),second(a,b)
    u,w = first(x,y),second(x,y)
    left = o("add",o("add",s,s),o("add",t,o("abs",t)))
    right = o("sub",o("sub",u,o("neg",u)),o("sub",w,o("neg",w)))
    return (
        witness("inventory-m","inventory-table",left,("opening","flow"),30,
                lambda a,b:2*first_target(a,b)+second_target(a,b)+abs(second_target(a,b))),
        witness("knowledge-m","document-table",right,("count","change"),300,
                lambda a,b:2*first_target(a,b)-2*second_target(a,b)),
    )


class GrowthLibraryTests(unittest.TestCase):
    def test_actual_maximum_saving_then_multiple_positive_rounds(self):
        sources=multi_sources()
        proposals=[compress(sources,cap) for cap in mine_abstractions(sources)]
        valid=[r.after_representation for r in proposals if r.accepted]
        self.assertTrue(valid)
        result=grow_library(sources,max_rounds=8,candidate_budget=128)
        self.assertGreaterEqual(len(result.rounds),2)
        self.assertEqual(result.rounds[0].after_representation,min(valid))
        self.assertEqual(result.original_witnesses,sources)
        self.assertLess(result.representation_after,result.representation_before)
        self.assertEqual(result.rounds[-1].after_representation,result.representation_after)
        self.assertEqual(result.candidates_examined,len(result.checks))
        for step in result.rounds:
            self.assertLess(step.after_representation,step.before_representation)
            self.assertGreater(step.validated_rows,0)
            self.assertIn(step.action,("publish","reuse"))
            self.assertEqual(set(step.sources),{"inventory-m","knowledge-m"})
        for old,new in zip(sources,result.witnesses):
            self.assertEqual(old.examples,new.examples)
            self.assertEqual(old.training_signatures,new.training_signatures)
            for case in old.examples:
                self.assertEqual(old.expr.evaluate(case.row),new.expr.evaluate(case.row,result.store.active_library))
            row={name:13+i for i,name in enumerate(old.examples[0].row)}
            self.assertEqual(old.expr.evaluate(row),new.expr.evaluate(row,result.store.active_library))
        record=json.loads(json.dumps(result.to_record()))
        self.assertEqual(record["representation_after"],result.representation_after)
        self.assertEqual(record,grow_library(sources,max_rounds=8,candidate_budget=128).to_record())

    def test_existing_active_module_reused_without_duplicate_publication(self):
        sources=simple_sources()
        first_result=grow_library(sources,max_rounds=1)
        self.assertEqual(len(first_result.store.records),1)
        again=grow_library(sources,store=first_result.store,max_rounds=1)
        self.assertEqual(again.rounds[0].action,"reuse")
        self.assertEqual(again.rounds[0].capability_id,first_result.rounds[0].capability_id)
        self.assertEqual(again.store.records,first_result.store.records)
        self.assertLess(again.representation_after,again.representation_before)

    def test_later_generation_retains_actual_module_dependency(self):
        previous=grow_library(simple_sources(),max_rounds=1)
        base_id=previous.rounds[0].capability_id
        def compose(a,b):
            reuse=Expr.ref(base_id,a,b)
            return o("add",o("mul",reuse,reuse),o("abs",reuse))
        a,b=v("goods"),v("changes")
        x,y=v("paragraphs"),v("edits")
        p,q=compose(a,b),compose(x,y)
        expr_a=o("add",p,o("abs",p))
        expr_b=o("sub",q,o("neg",q))
        def composed(a,b):
            value=first_target(a,b)
            return value*value+abs(value)
        witnesses=(
            witness("inventory-g2","inventory-table",expr_a,("goods","changes"),500,
                    lambda a,b:composed(a,b)+abs(composed(a,b)),previous.store.active_library),
            witness("knowledge-g2","document-table",expr_b,("paragraphs","edits"),700,
                    lambda a,b:composed(a,b)-(-composed(a,b)),previous.store.active_library),
        )
        result=grow_library(witnesses,store=previous.store,max_rounds=1)
        step=result.rounds[0]
        self.assertEqual(step.action,"publish")
        self.assertIn(base_id,step.dependencies)
        self.assertIn(base_id,result.store.active_library)
        self.assertIn(step.capability_id,result.store.active_library)
        self.assertIn(base_id,result.store.records[-1].dependencies)
        with self.assertRaises(ValueError):
            result.store.retire(base_id)

    def test_no_gain_single_family_and_budget_never_publish(self):
        a,b=v("x"),v("y")
        x,y=v("u"),v("v")
        p=o("add",a,b)
        q=o("add",x,y)
        small=(witness("one","inventory",p,("x","y"),10,lambda a,b:a+b),
               witness("two","puzzle",q,("u","v"),100,lambda a,b:a+b))
        result=grow_library(small)
        self.assertFalse(result.rounds)
        self.assertEqual(result.stop_reason,"no_positive_savings")
        self.assertEqual(result.representation_before,result.representation_after)
        self.assertFalse(result.store.records)
        result=grow_library((small[0],replace(small[1],family="inventory")))
        self.assertEqual(result.stop_reason,"no_supported_abstractions")
        self.assertFalse(result.store.records)
        for kwargs,stop in (({"max_rounds":0},"round_budget_exhausted"),
                            ({"candidate_budget":0},"candidate_budget_exhausted")):
            result=grow_library(simple_sources(),**kwargs)
            self.assertEqual(result.stop_reason,stop)
            self.assertFalse(result.store.records)
        limited=grow_library(multi_sources(),candidate_budget=1,max_rounds=10)
        self.assertLessEqual(limited.candidates_examined,1)
        self.assertEqual(limited.stop_reason,"candidate_budget_exhausted")

    def test_retired_duplicate_is_not_republished(self):
        previous=grow_library(simple_sources(),max_rounds=1)
        cap=previous.rounds[0].capability_id
        retired=previous.store.retire(cap)
        result=grow_library(simple_sources(),store=retired,max_rounds=1)
        self.assertNotIn(cap,result.store.active_library)
        self.assertTrue(any(check.capability_id==cap and check.status=="retired_duplicate"
                            for check in result.checks))
        self.assertTrue(all(step.capability_id!=cap for step in result.rounds))

    def test_bad_validation_overlap_and_duplicate_source_fail_atomically(self):
        original=ModuleStore()
        first_w,second_w=simple_sources()
        cases=list(second_w.examples)
        cases[0]=replace(cases[0],target=cases[0].target+10)
        invalid=replace(second_w,examples=tuple(cases))
        for bad in (invalid,replace(second_w,source_id=first_w.source_id),
                    replace(second_w,training_signatures=(second_w.examples[0].signature,))):
            with self.subTest(source=bad.source_id):
                with self.assertRaises(ValueError):
                    grow_library((first_w,bad),store=original)
            self.assertFalse(original.records)
        # Even when the growth budget is zero, invalid seed evidence is rejected.
        with self.assertRaises(ValueError):
            grow_library((first_w,invalid),max_rounds=0)

    def test_evidence_only_dependency_can_retire_but_archive_must_survive_prune(self):
        from ywm_research.growth_search import search_with_reuse
        previous=grow_library(simple_sources(), max_rounds=1)
        mother=previous.rounds[0].capability_id
        a,b=v("goods"),v("changes")
        x,y=v("paragraphs"),v("edits")
        t,u=second(a,b),second(x,y)
        # The first module appears in the source witness's outer context,
        # but the new, independently supported local motif does not call it.
        first_expr=o("add",o("add",t,t),Expr.ref(mother,a,b))
        second_expr=o("sub",o("sub",u,o("neg",u)),Expr.ref(mother,x,y))
        new=(
            witness("inv-evidence","inventory-table",first_expr,("goods","changes"),500,
                    lambda a,b:2*second_target(a,b)+first_target(a,b),previous.store.active_library),
            witness("doc-evidence","document-table",second_expr,("paragraphs","edits"),700,
                    lambda a,b:2*second_target(a,b)-first_target(a,b),previous.store.active_library),
        )
        grown=grow_library(new,store=previous.store,max_rounds=1)
        child=grown.rounds[0].capability_id
        record=grown.store.records[-1]
        self.assertEqual(record.capability.id,child)
        self.assertNotIn(mother,record.dependencies)
        self.assertNotIn(mother,record.execution_dependencies)
        retired=grown.store.retire(mother)
        self.assertNotIn(mother,retired.active_library)
        archived=retired.prune()
        self.assertIn(mother,archived.library)
        self.assertIn(child,archived.active_library)
        self.assertIn(mother,record.evidence_dependencies)
        self.assertIn(mother,record.retention_dependencies)
        # Historical witness validation succeeds while retired modules are
        # unavailable as new search roots. Validate through the actual search.
        rows=[{"x":2000+i,"y":3000+i*2} for i in range(3)]
        held=[{"x":4000+i,"y":5000+i*2} for i in range(2)]
        targets=[second_target(r["x"],r["y"]) for r in rows]
        labels=[second_target(r["x"],r["y"]) for r in held]
        result=search_with_reuse(rows,targets,validation_rows=held,
                                 validation_targets=labels,budget=12,store=archived,
                                 bindings={child:("x","y")})
        self.assertIn(child,result.eligible_roots)
        with self.assertRaises(ValueError):
            search_with_reuse(rows,targets,validation_rows=held,validation_targets=labels,
                              budget=12,store=archived,bindings={mother:("x","y")})
        # Transitive proof closure: a third motif needs the child's context,
        # while the child's historical proof still needs the archived mother.
        def third(a,b):
            return o("add",o("mul",o("abs",a),o("abs",b)),o("max",o("sub",a,b),const(2)))
        def third_target(a,b):
            return abs(a)*abs(b)+max(a-b,2)
        ta,tb=third(a,b),third(x,y)
        next_left=o("add",o("add",ta,ta),Expr.ref(child,a,b))
        next_right=o("sub",o("sub",tb,o("neg",tb)),Expr.ref(child,x,y))
        third_inputs=(
            witness("inv-proof3","inventory-table",next_left,("goods","changes"),900,
                    lambda a,b:2*third_target(a,b)+second_target(a,b),archived.active_library),
            witness("doc-proof3","document-table",next_right,("paragraphs","edits"),1200,
                    lambda a,b:2*third_target(a,b)-second_target(a,b),archived.active_library),
        )
        third_generation=grow_library(third_inputs,store=archived,max_rounds=1)
        descendant=third_generation.rounds[0].capability_id
        self.assertNotIn(child,third_generation.store.records[-1].dependencies)
        self.assertIn(child,third_generation.store.records[-1].evidence_dependencies)
        kept=third_generation.store.retire(child).prune()
        self.assertEqual(set(kept.library),{mother,child,descendant})
        self.assertEqual(set(kept.active_library),{descendant})
        self.assertEqual(ModuleStore(kept.records).records,kept.records)
        # When no active root/evidence uses the archive, all may be pruned.
        self.assertFalse(kept.retire(descendant).prune().records)
        # Restoration must reject a historical proof whose referenced module is absent.
        with self.assertRaises(ValueError):
            ModuleStore((record,))

    def test_real_fit_witnesses_with_no_net_gain_do_not_manufacture_growth(self):
        trained=[]
        for names,start,family in ((("a","b"),10,"inventory"),(("u","v"),100,"knowledge")):
            rows=[{names[0]:start+i,names[1]:i%3+start+2} for i in range(8)]
            held=[{names[0]:start+17+i,names[1]:start+25+i*2} for i in range(3)]
            labels=[sum(row.values()) for row in rows]
            truth=[sum(row.values()) for row in held]
            learned=fit(rows,labels,budget=50,validation_rows=held,validation_targets=truth)
            self.assertEqual(learned.status,"admitted")
            trained.append(ProgramWitness(
                family,family,learned.capability.expr,
                tuple(ValidationExample.from_row(row,y) for row,y in zip(held,truth)),
                tuple(ValidationExample.from_row(row,y).signature for row,y in zip(rows,labels)),
            ))
        result=grow_library(trained)
        self.assertFalse(result.rounds)
        self.assertFalse(result.store.records)
        self.assertEqual(result.representation_after,result.representation_before)


if __name__ == "__main__":
    unittest.main()
