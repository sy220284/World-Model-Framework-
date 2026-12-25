"""Verified persistent capability reuse on independent typed inventory tables."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from ywm_research.backends import NumericContract
from ywm_research.growth_memory import SemanticBinding, retrieve_library
from ywm_research.memory import Memory
from ywm_research.structure import Capability, Expr, canonical


BASE=NumericContract('inventory',(('opening','items'),('received','items')),'closing','items')
RENAMED=NumericContract('inventory',(('stock','items'),('delivery','items')),'total','items')
CAP=Capability(('opening','received'),Expr.call('add',Expr.var('opening'),Expr.var('received')))


def binding(record,target_context='renamed',target=RENAMED):
    return SemanticBinding(record['id'],target_context,(('opening','stock'),('received','delivery')),
                           ('closing',target.target))


def publish(memory,tag,context,contract=BASE,cap=CAP,*,dependencies=(),bindings=None,
            stage=None,passed=True,signature=None):
    row={'source':'invented-validation','episode':'validation-'+tag,'sample_id':tag,
         'payload':{'observed_target':3}}
    memory.record_samples([row],'validation','data-'+tag)
    evidence={'passed':passed,'validation':[{k:row[k] for k in ('source','episode','sample_id')}],
              'mse':0.0 if passed else 10.0}
    if bindings is not None:evidence['reuse_bindings']=bindings
    sig=signature if signature is not None else {'numeric_contract':contract.to_record(),**({'stage':stage} if stage is not None else {})}
    return memory.publish(context,sig,{'params':list(cap.params),'expr':canonical(cap.expr)},
                          dependencies,evidence,'publish-'+tag)


class GrowthMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'research.sqlite'
        self.memory=Memory(self.path);self.addCleanup(self.memory.close)

    def test_verified_same_contract_reloads_and_direct_reference_is_bound(self):
        record=publish(self.memory,'base','stock')
        self.memory.close();self.memory=Memory(self.path);self.addCleanup(self.memory.close)
        before=self.memory.status()
        growth=retrieve_library(self.memory,BASE,context='stock')
        self.assertEqual(growth.bindings[CAP.id],('opening','received'))
        self.assertEqual(growth.release_ids[CAP.id],record['id'])
        self.assertEqual(growth.library[CAP.id].evaluate((3,4),growth.library),7)
        with self.assertRaises(TypeError):growth.library[CAP.id]=CAP
        call=Expr.ref(CAP.id,Expr.var('opening'),Expr.var('received'))
        self.assertEqual(growth.dependency_release_ids(call),(record['id'],))
        self.assertEqual(growth.dependency_release_ids(CAP),())
        self.assertEqual(growth.binding_records(call)[0]['release_id'],record['id'])
        self.assertTrue(growth.recheck(self.memory,call))
        with self.assertRaises(ValueError):growth.dependency_release_ids(Expr.ref(CAP.id,Expr.var('received'),Expr.var('opening')))
        self.assertEqual(before,self.memory.status())

    def test_default_never_reuses_by_names_or_units_across_context(self):
        record=publish(self.memory,'base','stock')
        self.assertFalse(retrieve_library(self.memory,BASE,context='different-mechanism').bindings)
        same_names_wrong_unit=NumericContract('inventory',(('opening','kg'),('received','kg')),'closing','kg')
        self.assertFalse(retrieve_library(self.memory,same_names_wrong_unit,context='stock').bindings)
        same_name_wrong_domain=NumericContract('knowledge',BASE.features,BASE.target,BASE.target_unit)
        self.assertFalse(retrieve_library(self.memory,same_name_wrong_domain,context='stock').bindings)
        self.assertEqual(self.memory.get(record['id'])['status'],'active')

    def test_explicit_semantic_rebinding_and_typed_output_gate(self):
        record=publish(self.memory,'base','stock')
        bound=binding(record)
        self.assertEqual(SemanticBinding.from_record(bound.to_record()),bound)
        growth=retrieve_library(self.memory,RENAMED,context='renamed',mappings=(bound,))
        self.assertEqual(growth.bindings[CAP.id],('stock','delivery'))
        self.assertNotIn('opening',growth.bindings[CAP.id])
        direct=Expr.call('add',Expr.ref(CAP.id,Expr.var('stock'),Expr.var('delivery')),Expr.const(0))
        self.assertEqual(growth.dependency_release_ids(direct),(record['id'],))
        self.assertEqual(growth.binding_records(direct),[bound.to_record()])
        for wrong in (NumericContract('inventory',(('stock','kg'),('delivery','items')),'total','items'),
                      NumericContract('inventory',RENAMED.features,'different-target','items'),
                      NumericContract('inventory',RENAMED.features,'total','kg'),
                      NumericContract('knowledge',RENAMED.features,'total','items')):
            with self.subTest(wrong=wrong):
                self.assertFalse(retrieve_library(self.memory,wrong,context='renamed',mappings=(bound,)).bindings)

    def test_stage_roles_must_match_even_with_explicit_map(self):
        record=publish(self.memory,'base','stock',stage='理')
        self.assertFalse(retrieve_library(self.memory,BASE,context='stock').bindings)
        self.assertFalse(retrieve_library(self.memory,RENAMED,context='renamed',stage='变',mappings=(binding(record),)).bindings)
        ok=retrieve_library(self.memory,RENAMED,context='renamed',stage='理',mappings=(binding(record),))
        self.assertIn(CAP.id,ok.bindings)

    def test_dependency_closure_only_for_evaluation_and_recheck_exit(self):
        parent=publish(self.memory,'parent','stock')
        growth=retrieve_library(self.memory,RENAMED,context='renamed',mappings=(binding(parent),))
        child=Capability(('delivery','stock'),Expr.ref(CAP.id,Expr.var('stock'),Expr.var('delivery')))
        child_record=publish(self.memory,'child','renamed',RENAMED,child,
                             dependencies=growth.dependency_release_ids(child),bindings=growth.binding_records(child))
        # Old immutable parent remains part of the existing child's closure, not
        # an authorized root when it is no longer active.
        self.memory.retire(parent['id'],'retire-parent')
        self.memory.close();self.memory=Memory(self.path);self.addCleanup(self.memory.close)
        live=retrieve_library(self.memory,RENAMED,context='renamed')
        self.assertEqual(set(live.library),{CAP.id,child.id})
        self.assertEqual(set(live.bindings),{child.id})
        self.assertEqual(live.library[child.id].evaluate((4,3),live.library),7)
        call=Expr.ref(child.id,Expr.var('delivery'),Expr.var('stock'))
        self.assertEqual(live.dependency_release_ids(call),(child_record['id'],))
        with self.assertRaises(ValueError):live.dependency_release_ids(Expr.ref(CAP.id,Expr.var('stock'),Expr.var('delivery')))
        self.assertTrue(live.recheck(self.memory,call))
        self.memory.quarantine(child_record['id'],'invalidate-child')
        with self.assertRaises(ValueError):live.recheck(self.memory,call)
        self.assertFalse(retrieve_library(self.memory,RENAMED,context='renamed').bindings)

    def test_dependency_provenance_cannot_be_guessed_from_positional_call(self):
        parent=publish(self.memory,'parent','stock')
        child=Capability(('delivery','stock'),Expr.ref(CAP.id,Expr.var('stock'),Expr.var('delivery')))
        missing=publish(self.memory,'missing','renamed',RENAMED,child,dependencies=(parent['id'],))
        result=retrieve_library(self.memory,RENAMED,context='renamed')
        self.assertFalse(result.bindings)
        self.assertTrue(any(r['release_id']==missing['id'] for r in result.report()['rejected']))
        # A declared map cannot justify swapped actual expression slots.
        swapped=Capability(('delivery','stock'),Expr.ref(CAP.id,Expr.var('delivery'),Expr.var('stock')))
        bad=publish(self.memory,'swapped','renamed',RENAMED,swapped,dependencies=(parent['id'],),bindings=[binding(parent).to_record()])
        result=retrieve_library(self.memory,RENAMED,context='renamed')
        self.assertFalse(result.bindings)
        self.assertTrue(any(r['release_id']==bad['id'] for r in result.report()['rejected']))

    def test_same_content_multiple_independent_release_ids_is_ambiguous(self):
        a=publish(self.memory,'a','first');b=publish(self.memory,'b','second')
        result=retrieve_library(self.memory,RENAMED,context='renamed',mappings=(binding(a),binding(b)))
        self.assertFalse(result.bindings)
        self.assertFalse(result.release_ids)
        self.assertEqual({x['release_id'] for x in result.report()['rejected'] if x['reason']=='ambiguous_content'},
                         {a['id'],b['id']})

    def test_unvalidated_legacy_or_disabled_versions_not_roots(self):
        record=publish(self.memory,'old','stock');self.memory.retire(record['id'],'retire')
        self.assertFalse(retrieve_library(self.memory,RENAMED,context='renamed',mappings=(binding(record),)).bindings)
        candidate=self.memory.stage('pending',{'numeric_contract':BASE.to_record()},CAP.to_json(),receipt='candidate')
        self.assertFalse(retrieve_library(self.memory,RENAMED,context='renamed',mappings=(binding(candidate),)).bindings)
        publish(self.memory,'legacy','stock',signature={'world':'not-a-numeric-contract'})
        self.assertFalse(retrieve_library(self.memory,BASE,context='stock').bindings)
        self.assertFalse(retrieve_library(self.memory,NumericContract('numeric',BASE.features,BASE.target,BASE.target_unit),context='stock').bindings)

    def test_lookup_uses_exact_context_and_only_explicit_cross_context_ids(self):
        chosen=publish(self.memory,'chosen','stock')
        unrelated=publish(self.memory,'unrelated','elsewhere')
        class ReadTrace:
            def __init__(self,memory):self.memory=memory;self.contexts=[];self.reads=[]
            def active(self,context=None,signature=None):
                self.contexts.append(context)
                return self.memory.active(context,signature)
            def get(self,release_id):
                self.reads.append(release_id)
                return self.memory.get(release_id)
            def verify_validation_claims(self,release_id,evidence):
                return self.memory.verify_validation_claims(release_id,evidence)
        trace=ReadTrace(self.memory)
        growth=retrieve_library(trace,RENAMED,context='renamed',mappings=(binding(chosen),))
        self.assertEqual(trace.contexts,['renamed'])
        self.assertIn(chosen['id'],trace.reads)
        self.assertNotIn(unrelated['id'],trace.reads)
        self.assertEqual(growth.bindings[CAP.id],('stock','delivery'))
        expr=Expr.ref(CAP.id,Expr.var('stock'),Expr.var('delivery'))
        self.assertEqual(growth.binding_records(expr),[binding(chosen).to_record()])
        self.assertNotIn(unrelated['id'],{x['release_id'] for x in growth.report()['rejected']})

    def test_tampered_content_and_dependency_cycle_are_rejected_after_reopen(self):
        first=publish(self.memory,'first','stock')
        second=publish(self.memory,'second','different')
        third=publish(self.memory,'third','unverified')
        self.memory.close()
        # Public Memory publication cannot create a self-dependency; simulate an
        # externally corrupted checkpoint on this test's disposable SQLite file.
        with sqlite3.connect(self.path) as connection:
            connection.execute('INSERT INTO dependencies VALUES (?,?,?)',(first['id'],first['id'],0))
            connection.execute('UPDATE capabilities SET program=? WHERE id=?',
                               ('{"params":["opening","received"],"expr":{"var":"opening"}}',second['id']))
            connection.execute('UPDATE capabilities SET evidence=? WHERE id=?',
                               ('{"passed":false,"validation":[]}',third['id']))
        self.memory=Memory(self.path);self.addCleanup(self.memory.close)
        before=self.memory.status()
        for name,reason,rid in [('stock','invalid_release',first['id']),
                                ('different','invalid_release',second['id']),
                                ('unverified','unverified_release',third['id'])]:
            result=retrieve_library(self.memory,BASE,context=name)
            self.assertFalse(result.library)
            self.assertIn((rid,reason),{(row['release_id'],row['reason']) for row in result.report()['rejected']})
        self.assertEqual(self.memory.status(),before)

    def test_invalid_executable_dependency_set_and_capacity_fail_closed(self):
        parent=publish(self.memory,'parent','stock')
        child=Capability(('delivery','stock'),Expr.ref(CAP.id,Expr.var('stock'),Expr.var('delivery')))
        broken=publish(self.memory,'broken','renamed',RENAMED,child)
        self.assertFalse(retrieve_library(self.memory,RENAMED,context='renamed').bindings)
        good=publish(self.memory,'good','renamed',RENAMED,child,dependencies=(parent['id'],),bindings=[binding(parent).to_record()])
        limited=retrieve_library(self.memory,RENAMED,context='renamed',max_releases=1)
        self.assertFalse(limited.bindings)
        self.assertFalse(limited.library)
        self.assertTrue(any(x['release_id']==good['id'] for x in limited.report()['rejected']))


if __name__=='__main__':unittest.main()
