"""Verified, version-bound task semantics for independent inventory arithmetic."""
import tempfile
import json
import sqlite3
import subprocess
import sys
import unittest
from pathlib import Path

from ywm_research.backends import NumericContract
from ywm_research.memory import Memory, canonical_hash
from ywm_research.stage_runtime import StageStep, run_stages
from ywm_research.stage_tasks import (
    InputBinding, ProducerRef, TaskContract, TaskGoal, learn_stage_task, suggest_plan,
)
from ywm_research.world import Observation, Value, World


def dataset(tag, values, *, target, law, horizon=0, offset=0, wrong_entity=False):
    queries, outcomes = [], []
    for i,(a,b,c) in enumerate(values):
        episode=f"{tag}:ep:{i}"
        entity=f"Shelf-{i}"
        q=Observation(f"{tag}:q:{i}",episode,"inventory",entity,i,
            {"opening":Value("number",a,"items"),"reserved":Value("number",b,"items"),
             "inbound":Value("number",c,"items")})
        o=Observation(f"{tag}:o:{i}",episode,"inventory",entity+"-different" if wrong_entity else entity,
            i+horizon, {target:Value("number",law(a,b,c)+offset,"items")})
        queries.append(q); outcomes.append(o)
    return World("inventory",tuple(queries)), World("inventory",tuple(outcomes))


TRAIN=((18,2,3),(12,4,5),(25,7,4),(30,6,7))
VALID=((19,3,4),(22,2,8),(31,5,2))
EVAL=((40,5,4),(42,6,9))


class StageTaskTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"ledger.db"
        self.source="public-inventory-task"
        self.producer=StageStep("数","inventory.available",
            NumericContract("inventory",(("opening","items"),("reserved","items")),"available","items"),
            TaskContract("available-stock",(
                InputBinding("opening","observed"),InputBinding("reserved","observed")),0))

    def learn_producer(self, memory, tag="producer", bias=0):
        t=dataset(tag+"-t",TRAIN,target="available",law=lambda a,b,c:a-b,offset=bias)
        v=dataset(tag+"-v",VALID,target="available",law=lambda a,b,c:a-b,offset=bias)
        result=learn_stage_task(memory,self.producer,*t,*v,source=self.source,budget=100)
        self.assertTrue(result["published"],result)
        return result["release_id"]

    def consumer(self, release, *, horizon=0):
        return StageStep("变","inventory.projected",
            NumericContract("inventory",(("available","items"),("inbound","items")),"projected","items"),
            TaskContract("projected-stock",(
                InputBinding("available","derived",ProducerRef(
                    self.producer.context,self.producer.stage.value,
                    canonical_hash(self.producer.signature()),release)),
                InputBinding("inbound","observed")),horizon))

    def learn_consumer(self, memory, consumer, tag="consumer", *, horizon=0):
        t=dataset(tag+"-t",TRAIN,target="projected",law=lambda a,b,c:a-b+c,horizon=horizon)
        v=dataset(tag+"-v",VALID,target="projected",law=lambda a,b,c:a-b+c,horizon=horizon)
        return learn_stage_task(memory,consumer,*t,*v,source=self.source,budget=100,
            producer_steps=(self.producer,),train_receipt=run_stages(memory,(self.producer,),t[0]),
            validation_receipt=run_stages(memory,(self.producer,),v[0]))

    def test_ambiguous_replacement_cannot_displace_verified_subtraction(self):
        with Memory(self.path) as m:
            original = self.learn_producer(m)
            for tag, pairs in (("constant", [(16+b,b,3) for b in range(1,97)]),
                               ("collinear", [(2*b,b,3) for b in range(1,97)])):
                args = [world for name,rows in (("t",pairs[:64]),("v",pairs[64:]))
                        for world in dataset(tag+name,rows,target="available",law=lambda a,b,c:a-b)]
                result = learn_stage_task(m,self.producer,*args,source=self.source)
                self.assertFalse(result["published"],result)
                self.assertEqual(result["blocked_reason"],"insufficient_input_variation")
                before = m.status()
                self.assertEqual(result,learn_stage_task(m,self.producer,*args,source=self.source))
                self.assertEqual(m.status(),before)
                self.assertEqual([r["id"] for r in m.active()],[original])
            query,_ = dataset("fresh",EVAL,target="available",law=lambda a,b,c:a-b)
            outputs = run_stages(m,[self.producer],query)["executions"]
            self.assertEqual([r["output"]["value"] for r in outputs],[35,36])
            self.assertTrue(self.learn_consumer(m,self.consumer(original))["published"])
            updated = self.learn_producer(m,"shifted",bias=1)
            self.assertNotEqual(updated,original)
            self.assertEqual(m.get(original)["status"],"retired")

    def test_one_example_cannot_establish_a_new_law(self):
        with Memory(self.path) as m:
            for train,valid in ((TRAIN[:1],VALID),(TRAIN,VALID[:1])):
                args = [world for tag,rows in (("t",train),("v",valid))
                        for world in dataset(tag,rows,target="available",law=lambda a,b,c:a-b)]
                before = m.status()
                with self.assertRaisesRegex(ValueError,"two distinct inputs"):
                    learn_stage_task(m,self.producer,*args,source=self.source)
                self.assertEqual(m.status(),before)

    def test_old_validation_replay_blocks_structural_regression(self):
        with Memory(self.path) as m:
            original = self.learn_producer(m)
            args = [world for tag,rows in (("t",TRAIN),("v",VALID))
                    for world in dataset("sum"+tag,rows,target="available",law=lambda a,b,c:a+b)]
            result = learn_stage_task(m,self.producer,*args,source=self.source)
            self.assertFalse(result["published"])
            self.assertEqual(result["blocked_reason"],"historical_prediction_changed")
            self.assertEqual(m.get(original)["status"],"active")

    def test_cross_contract_conflict_is_atomic_and_matching_facts_can_be_shared(self):
        other = StageStep("数","inventory.other",
            NumericContract("inventory",self.producer.contract.features,"other","items"),
            TaskContract("other",self.producer.task_contract.inputs))
        def attempt(m,delta):
            args = [world for tag,rows in (("producer-t",TRAIN),("producer-v",VALID))
                    for world in dataset(tag,[(a+delta,b,c) for a,b,c in rows],
                                         target="other",law=lambda a,b,c:a+b)]
            return learn_stage_task(m,other,*args,source=self.source)
        with Memory(self.path) as m:
            self.learn_producer(m)
        with Memory(self.path) as m:
            before = m.status()
            with self.assertRaisesRegex(ValueError,"inconsistent observed fact"):
                attempt(m,1000)
            self.assertEqual(m.status(),before)
            self.assertTrue(attempt(m,0)["published"])

    def test_bound_derived_training_and_forecast(self):
        with Memory(self.path) as m:
            release=self.learn_producer(m)
            task=self.consumer(release,horizon=2)
            trained=self.learn_consumer(m,task,horizon=2)
            self.assertTrue(trained["published"],trained)
            query,actual=dataset("eval",EVAL,target="projected",law=lambda a,b,c:a-b+c,horizon=2)
            before=m.status()
            result=suggest_plan(m, query, TaskGoal.from_step(task))
            self.assertEqual(result["status"],"ready")
            self.assertEqual(result["release_ids"],[release,trained["release_id"]])
            self.assertEqual(result["plan"]["steps"],[self.producer.to_record(),task.to_record()])
            self.assertEqual(m.status(),before)
            receipt=run_stages(m,result["plan"],query)
            second=receipt["executions"][len(query.observations):]
            self.assertEqual([r["output"]["value"] for r in second],[39,45])
            self.assertEqual([r["target_time"] for r in second],[2,3])
            self.assertEqual(second[0]["input_sources"]["available"]["release_id"],release)
            self.assertEqual(m.status(),before)
            self.assertEqual(m.get(trained["release_id"])["signature"],task.signature())
            self.assertNotIn("available",query.observations[0].attributes)

    def test_wrong_time_entity_and_missing_training_replay_fail_atomic(self):
        with Memory(self.path) as m:
            release=self.learn_producer(m)
            task=self.consumer(release,horizon=2)
            t=dataset("bad-t",TRAIN,target="projected",law=lambda a,b,c:a-b+c,horizon=0)
            v=dataset("good-v",VALID,target="projected",law=lambda a,b,c:a-b+c,horizon=2)
            before=m.status()
            opts=dict(source=self.source,budget=100,producer_steps=(self.producer,),
                      train_receipt=run_stages(m,(self.producer,),t[0]),
                      validation_receipt=run_stages(m,(self.producer,),v[0]))
            with self.assertRaises(ValueError):
                learn_stage_task(m,task,*t,*v,**opts)
            good=dataset("good-t",TRAIN,target="projected",law=lambda a,b,c:a-b+c,horizon=2)
            wrong=dataset("good-t",TRAIN,target="projected",law=lambda a,b,c:a-b+c,horizon=2,wrong_entity=True)
            opts["train_receipt"]=run_stages(m,(self.producer,),good[0])
            with self.assertRaises(ValueError):
                learn_stage_task(m,task,*wrong,*v,**opts)
            with self.assertRaises(ValueError):
                learn_stage_task(m,task,*good,*v,source=self.source,budget=100)
            bad_receipt={**opts["train_receipt"],"receipt_id":"bad"}
            with self.assertRaises(ValueError):
                learn_stage_task(m,task,*good,*v,**{**opts,"train_receipt":bad_receipt})
            self.assertEqual(m.status(),before)

    def test_upstream_replacement_invalidates_old_task_not_same_named_fact(self):
        with Memory(self.path) as m:
            old=self.learn_producer(m)
            task=self.consumer(old)
            result=self.learn_consumer(m,task)
            self.assertTrue(result["published"])
            query,_=dataset("test",EVAL,target="projected",law=lambda a,b,c:a-b+c)
            self.assertEqual(suggest_plan(m,query,TaskGoal.from_step(task))["status"],"ready")
            fresh=self.learn_producer(m,"producer2",bias=1)
            self.assertNotEqual(fresh,old)
            before=m.status()
            self.assertEqual(suggest_plan(m,query,TaskGoal.from_step(task))["status"],"unresolved")
            with self.assertRaises(ValueError):
                run_stages(m,(self.producer,task),query)
            # Manually provided same name/unit is not an approved derived input.
            fake=World("inventory",tuple(Observation(q.id,q.episode,q.domain,q.entity,q.time,
                {**q.attributes,"available":Value("number",1,"items")}) for q in query.observations))
            self.assertEqual(suggest_plan(m,fake,TaskGoal.from_step(task))["status"],"unresolved")
            with self.assertRaises(ValueError):
                run_stages(m,(task,),fake)
            self.assertEqual(m.status(),before)

    def test_unverified_handwritten_task_signature_and_unreachable_goal(self):
        from ywm_research.structure import Capability, Expr
        with Memory(self.path) as m:
            cap=Capability(("opening","reserved"),Expr.var("opening"))
            sample={"source":"manual","sample_id":"manual","episode":"manual","payload":{"a":1}}
            m.record_samples([sample],"validation","manual-samples")
            evidence={"passed":True,"validation":[{k:sample[k] for k in ("source","sample_id","episode")}]}
            with self.assertRaises(ValueError):
                m.publish(self.producer.context,self.producer.signature(),cap.to_json(),
                          evidence=evidence,receipt="manual-task")
            with self.assertRaises(ValueError):
                m.stage(self.producer.context,self.producer.signature(),cap.to_json(),receipt="manual-stage")
            # Even a row injected using unsupported private storage paths,
            # with valid generic claims, must not become a verified task.
            with m._transaction():
                manual=m._publish_content(m._content(self.producer.context,self.producer.signature(),
                                             cap.to_json(),()),evidence,())
            self.assertEqual(manual["status"],"active")
            query,_=dataset("test",EVAL,target="available",law=lambda a,b,c:a-b)
            before=m.status()
            report=suggest_plan(m,query,TaskGoal.from_step(self.producer))
            self.assertEqual(report["status"],"unresolved")
            self.assertTrue(report["blockers"])
            with self.assertRaises(ValueError):
                run_stages(m,(self.producer,),query)
            unknown=TaskGoal("inventory","unknown.context","unknown","items","unknown-meaning",0)
            self.assertEqual(suggest_plan(m,query,unknown)["status"],"unresolved")
            self.assertEqual(before,m.status())

    def test_shortest_verified_path_is_deterministic_and_not_stage_label_guess(self):
        with Memory(self.path) as m:
            release=self.learn_producer(m)
            task=self.consumer(release)
            self.assertTrue(self.learn_consumer(m,task)["published"])
            # Same explicitly declared target meaning, alternative observed
            # inputs: one stage instead of the two-stage producer path.
            direct=StageStep("用",task.context,NumericContract("inventory",(("direct","items"),),"projected","items"),
                            TaskContract(task.task_contract.meaning,(InputBinding("direct","observed"),),0))
            def direct_data(tag, values):
                q,o=dataset(tag,values,target="projected",law=lambda a,b,c:a-b+c)
                return World("inventory",tuple(Observation(row.id,row.episode,row.domain,row.entity,row.time,
                    {"direct":Value("number",row.attributes["opening"].value-row.attributes["reserved"].value+
                                    row.attributes["inbound"].value,"items")}) for row in q.observations)),o
            t=direct_data("direct-t",TRAIN); v=direct_data("direct-v",VALID)
            d=learn_stage_task(m,direct,*t,*v,source=self.source,budget=100)
            self.assertTrue(d["published"])
            query,_=dataset("eval",EVAL,target="projected",law=lambda a,b,c:a-b+c)
            richer=World("inventory",tuple(Observation(q.id,q.episode,q.domain,q.entity,q.time,
                {**q.attributes,"direct":Value("number",q.attributes["opening"].value-
                    q.attributes["reserved"].value+q.attributes["inbound"].value,"items")})
                    for q in query.observations))
            a=suggest_plan(m,richer,TaskGoal.from_step(task))
            self.assertEqual(a["release_ids"],[d["release_id"]])
            self.assertEqual(a,suggest_plan(m,richer,TaskGoal.from_step(task)))
            b=suggest_plan(m,query,TaskGoal.from_step(task))
            self.assertEqual(len(b["release_ids"]),2)
            mismatch=TaskGoal("inventory",task.context,"projected","items","different-meaning",0)
            self.assertEqual(suggest_plan(m,richer,mismatch)["status"],"unresolved")

    def test_future_projection_cannot_become_current_or_legacy_input(self):
        with Memory(self.path) as m:
            release=self.learn_producer(m)
            future=self.consumer(release,horizon=2)
            result=self.learn_consumer(m,future,horizon=2)
            self.assertTrue(result["published"])
            query,_=dataset("future-test",EVAL,target="projected",law=lambda a,b,c:a-b+c,horizon=2)
            mu=NumericContract("inventory",(("projected","items"),),"surplus","items")
            invalid=StageStep("用","inventory.surplus",mu,
                  TaskContract("current-stock-surplus",(InputBinding("projected","derived",
                           ProducerRef(future.context,future.stage.value,canonical_hash(future.signature()),
                                       result["release_id"])),),0))
            q,o=dataset("surplus-t",TRAIN,target="surplus",law=lambda a,b,c:a-b+c)
            v,w=dataset("surplus-v",VALID,target="surplus",law=lambda a,b,c:a-b+c)
            with self.assertRaisesRegex(ValueError,"future-as-current"):
                learn_stage_task(m,invalid,q,o,v,w,source=self.source)
            legacy=StageStep("用","inventory.legacy",mu)
            with self.assertRaisesRegex(ValueError,"legacy"):
                run_stages(m,(self.producer,future,legacy),query)

    def test_role_conflict_rolls_back_both_splits_and_exact_retry(self):
        with Memory(self.path) as m:
            t=dataset("t",TRAIN,target="available",law=lambda a,b,c:a-b)
            v=dataset("v",VALID,target="available",law=lambda a,b,c:a-b)
            # A held-out episode is never allowed into a versioned task's
            # validation/training intake, even when the train batch is fresh.
            m.record_samples([{"source":self.source,"episode":v[0].observations[0].episode,
                               "sample_id":"sealed","payload":{"x":1}}],"blind","sealed")
            before=m.status()
            with self.assertRaises(ValueError):
                learn_stage_task(m,self.producer,*t,*v,source=self.source)
            self.assertEqual(before,m.status())
            clean=dataset("clean-v",VALID,target="available",law=lambda a,b,c:a-b)
            a=learn_stage_task(m,self.producer,*t,*clean,source=self.source)
            before=m.status()
            b=learn_stage_task(m,self.producer,*t,*clean,source=self.source)
            self.assertEqual(a,b)
            self.assertTrue(a["published"])
            self.assertEqual(before,m.status())

    def test_suggested_plan_pins_every_release_and_legacy_array_remains_dynamic(self):
        with Memory(self.path) as m:
            original=self.learn_producer(m)
            q,_=dataset("pinned-test",EVAL,target="available",law=lambda a,b,c:a-b)
            report=suggest_plan(m,q,TaskGoal.from_step(self.producer))
            self.assertIsInstance(report["plan"],dict)
            envelope=report["plan"]
            self.assertEqual(envelope["release_ids"],[original])
            self.assertEqual(run_stages(m,envelope,q)["executions"][0]["output"]["value"],35)
            with self.assertRaisesRegex(ValueError,"stale|selected release"):
                run_stages(m,{**envelope,"release_ids":["a"*64]},q)
            with self.assertRaises(ValueError):
                run_stages(m,{**envelope,"release_ids":[]},q)
            replacement=self.learn_producer(m,"replacement",bias=1)
            self.assertNotEqual(original,replacement)
            before=m.status()
            with self.assertRaisesRegex(ValueError,"stale|selected release"):
                run_stages(m,envelope,q)
            self.assertEqual(before,m.status())
            # An old explicitly authored array opts into current routing; it
            # never represented a frozen release decision.
            fresh=run_stages(m,envelope["steps"],q)
            self.assertEqual(fresh["executions"][0]["release_id"],replacement)
            self.assertEqual(fresh["executions"][0]["output"]["value"],36)

    def test_concurrent_release_change_during_execution_rejects_entire_receipt(self):
        from unittest.mock import patch
        from ywm_research.structure import Capability
        with Memory(self.path) as m:
            rid=self.learn_producer(m)
            q,_=dataset("concurrent-eval",EVAL,target="available",law=lambda a,b,c:a-b)
            plan=suggest_plan(m,q,TaskGoal.from_step(self.producer))["plan"]
            original=Capability.evaluate
            completed=[]
            def evaluate(cap,*args,**kwargs):
                result=original(cap,*args,**kwargs)
                completed.append(result)
                if len(completed)==1:
                    with Memory(self.path) as writer:
                        writer.retire(rid,"retire-during-stage-execution")
                return result
            with patch.object(Capability,"evaluate",evaluate):
                with self.assertRaisesRegex(ValueError,"ledger changed|stale stage plan"):
                    run_stages(m,plan,q)
            self.assertTrue(completed)
            self.assertEqual(m.get(rid)["status"],"retired")
            self.assertEqual(m.status()["validation_claims"],len(VALID))

    def test_original_record_id_cannot_cross_train_validation_after_identity_upgrade(self):
        with Memory(self.path) as m:
            t=dataset("raw-id-t",TRAIN,target="available",law=lambda a,b,c:a-b)
            q,o=dataset("raw-id-v",VALID,target="available",law=lambda a,b,c:a-b)
            q=World(q.domain,tuple(Observation(old.id,r.episode,r.domain,r.entity,r.time,r.attributes,r.relations)
                   for old,r in zip(t[0].observations,q.observations)))
            before=m.status()
            with self.assertRaisesRegex(ValueError,"not independent"):
                learn_stage_task(m,self.producer,*t,q,o,source=self.source)
            self.assertEqual(before,m.status())

    @staticmethod
    def _remap(world, *, prefix="", dt=0, entity_suffix=""):
        return World(world.domain,tuple(Observation(prefix+q.id,q.episode,q.domain,
            q.entity+entity_suffix,q.time+dt,q.attributes,q.relations) for q in world.observations))

    def test_same_logical_target_label_cannot_be_consumed_by_renaming_or_rerouting(self):
        with Memory(self.path) as m:
            t=dataset("same-t",TRAIN,target="available",law=lambda a,b,c:a-b)
            v=dataset("same-v",VALID,target="available",law=lambda a,b,c:a-b)
            v=tuple(self._remap(w,dt=5) for w in v)
            first=learn_stage_task(m,self.producer,*t,*v,source=self.source)
            self.assertTrue(first["published"])
            before=m.status()
            self.assertEqual(first,learn_stage_task(m,self.producer,*t,*v,source=self.source))
            # Renaming both world IDs does not renew the same observed label.
            renamed=tuple(self._remap(w,prefix="renamed:") for w in v)
            fresh=dataset("fresh-t",TRAIN,target="available",law=lambda a,b,c:a-b)
            with self.assertRaises(ValueError):
                learn_stage_task(m,self.producer,*fresh,*renamed,source=self.source)
            self.assertEqual(before,m.status())
            # Altering the actual label and fitting a changed formula cannot
            # silently turn this same logical observation into new evidence.
            changed=World("inventory",tuple(Observation(r.id,r.episode,r.domain,r.entity,r.time,
                {"available":Value("number",r.attributes["available"].value+1,"items")}) for r in v[1].observations))
            with self.assertRaises(ValueError):
                learn_stage_task(m,self.producer,*dataset("changed-t",TRAIN,target="available",
                    law=lambda a,b,c:a-b,offset=1),renamed[0],changed,source=self.source)
            self.assertEqual(before,m.status())
            # A distinct prediction horizon/route for precisely the same
            # observed target value still is not fresh validation evidence.
            forecast=StageStep("理","inventory.alternate-available",self.producer.contract,
                TaskContract(self.producer.task_contract.meaning,self.producer.task_contract.inputs,2))
            fresh=dataset("horizon-t",TRAIN,target="available",law=lambda a,b,c:a-b,horizon=2)
            shifted=self._remap(v[0],prefix="forecast:",dt=-2)
            with self.assertRaises(ValueError):
                learn_stage_task(m,forecast,*fresh,shifted,v[1],source=self.source)
            self.assertEqual(before,m.status())
            # Genuinely different target times at the same entity are fresh.
            new_v=tuple(self._remap(w,dt=10) for w in v)
            second=learn_stage_task(m,self.producer,*dataset("time-t",TRAIN,target="available",
                law=lambda a,b,c:a-b),*new_v,source=self.source)
            self.assertTrue(second["published"])
            self.assertEqual(m.status()["validation_claims"],before["validation_claims"]+len(VALID))

    def test_distinct_task_targets_can_share_train_facts_but_not_upstream_validation_episodes(self):
        with Memory(self.path) as m:
            t=dataset("shared-t",TRAIN,target="available",law=lambda a,b,c:a-b)
            v=dataset("shared-v",VALID,target="available",law=lambda a,b,c:a-b)
            rid=learn_stage_task(m,self.producer,*t,*v,source=self.source)["release_id"]
            task=self.consumer(rid)
            same_t=dataset("shared-t",TRAIN,target="projected",law=lambda a,b,c:a-b+c)
            same_v=dataset("shared-v",VALID,target="projected",law=lambda a,b,c:a-b+c)
            before=m.status()
            producer_plan=suggest_plan(m,same_t[0],TaskGoal.from_step(self.producer))["plan"]
            opts=dict(source=self.source,producer_steps=producer_plan,
                      train_receipt=run_stages(m,producer_plan,same_t[0]),
                      validation_receipt=run_stages(m,producer_plan,same_v[0]))
            self.assertEqual(same_t[0],t[0])
            with self.assertRaisesRegex(ValueError,"upstream|producer.*episode"):
                learn_stage_task(m,task,*same_t,*same_v,**opts)
            self.assertEqual(before,m.status())
            fresh_v=dataset("fresh-v",VALID,target="projected",law=lambda a,b,c:a-b+c)
            opts["validation_receipt"]=run_stages(m,(self.producer,),fresh_v[0])
            self.assertTrue(learn_stage_task(m,task,*same_t,*fresh_v,**opts)["published"])

    def test_legacy_admission_replays_without_inventing_label_identities(self):
        from ywm_research.birth import fit
        from ywm_research.runtime import _content, _mse
        from ywm_research.stage_tasks import _project
        t=dataset("legacy-t",TRAIN,target="available",law=lambda a,b,c:a-b)
        v=dataset("legacy-v",VALID,target="available",law=lambda a,b,c:a-b)
        # Recreate the actual pre-upgrade event shape, using real fitted
        # candidates and raw input/outcome projections, not invented metadata.
        with Memory(self.path) as m:
            def old_project(pair,role):
                x,y,samples,proof=_project(m,self.producer,*pair,self.source,(),None,role)
                refs=m._sample_request([{**r,"sample_id":r["payload"]["query_id"]} for r in samples],role)
                old={k:v for k,v in proof.items() if k!="labels"}
                old["projection_digest"]=canonical_hash(refs)
                return x,y,refs,old
            x,y,train,tproof=old_project(t,"train")
            vx,vy,validation,vproof=old_project(v,"validation")
            candidate=fit(x,y,budget=100,schedule="fixed")
            losses={"mse":_mse(candidate.capability,vx,vy),"train_mse":candidate.train_loss}
            content=m._content(self.producer.context,self.producer.signature(),_content(candidate.capability),())
            proof={"version":1,"source":self.source,"step_hash":canonical_hash(self.producer.to_record()),
                   "producer_release_ids":[],"train":tproof,"validation":vproof}
            req={"content":content,"train":train,"validation":validation,"proof":proof,
                 "passed":True,"losses":losses,"require_active":[]}
            receipt="stage-task:"+canonical_hash(req)
            def write():
                m._insert_samples(train,"train");m._insert_samples(validation,"validation")
                ev={"passed":True,"validation":[{k:r[k] for k in ("source","episode","sample_id")} for r in validation],
                    "stage_task_receipt":receipt,**losses}
                return {"release":m._publish_content(content,ev,()),"request":req}
            rid=m._mutate("stage_task_publish",receipt,req,write)["release"]["id"]
        with Memory(self.path) as m:
            before=m.status()
            q,_=dataset("legacy-test",EVAL,target="available",law=lambda a,b,c:a-b)
            plan=suggest_plan(m,q,TaskGoal.from_step(self.producer))
            self.assertEqual(plan["release_ids"],[rid])
            self.assertEqual(run_stages(m,plan["plan"],q)["executions"][0]["output"]["value"],35)
            self.assertEqual(learn_stage_task(m,self.producer,*t,*v,source=self.source)["release_id"],rid)
            self.assertEqual(before,m.status())
            with self.assertRaisesRegex(ValueError,"legacy stage evidence"):
                learn_stage_task(m,self.producer,*tuple(self._remap(w,prefix="renamed:") for w in t),
                    *tuple(self._remap(w,prefix="renamed:") for w in v),source=self.source)
            self.assertEqual(before,m.status())
            self.assertNotIn("label_identity_version",m.receipt(receipt)["request"]["proof"])

    def test_renamed_duplicate_concurrent_admissions_have_one_winner(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        with Memory(self.path):
            pass
        barrier=Barrier(2)
        def attempt(prefix):
            t=tuple(self._remap(w,prefix=prefix) for w in dataset("concurrent-t",TRAIN,
                target="available",law=lambda a,b,c:a-b))
            v=tuple(self._remap(w,prefix=prefix) for w in dataset("concurrent-v",VALID,
                target="available",law=lambda a,b,c:a-b))
            with Memory(self.path) as m:
                barrier.wait(timeout=5)
                try:
                    return learn_stage_task(m,self.producer,*t,*v,source=self.source)["published"]
                except ValueError:
                    return False
        with ThreadPoolExecutor(max_workers=2) as workers:
            self.assertCountEqual(list(workers.map(attempt,("first:","second:"))),[True,False])
        with Memory(self.path) as m:
            self.assertEqual(m.status()["validation_claims"],len(VALID))

    def test_actual_knowledge_and_puzzle_tasks_and_unsupported_domain(self):
        with Memory(self.path) as m:
            for domain in ("knowledge","puzzle"):
                contract=NumericContract(domain,(("a","count"),("b","count")),"total","count")
                step=StageStep("理",domain+".total",contract,TaskContract(domain+".declared-total",
                                    (InputBinding("a","observed"),InputBinding("b","observed")),0))
                def pairs(tag, values):
                    q,o=[],[]
                    for i,(a,b) in enumerate(values):
                        ep=domain+":"+tag+":"+str(i)
                        q.append(Observation(ep+":q",ep,domain,"entity",i,
                            {"a":Value("number",a,"count"),"b":Value("number",b,"count")}))
                        o.append(Observation(ep+":o",ep,domain,"entity",i,
                            {"total":Value("number",a+b,"count")}))
                    return World(domain,tuple(q)),World(domain,tuple(o))
                t=pairs("t",[(1,2),(3,4),(10,8),(9,2)])
                v=pairs("v",[(2,3),(6,2),(8,9)])
                result=learn_stage_task(m,step,*t,*v,source=self.source)
                self.assertTrue(result["published"])
                query,_=pairs("q",[(12,3)])
                plan=suggest_plan(m,query,TaskGoal.from_step(step))
                self.assertEqual(plan["status"],"ready")
                self.assertAlmostEqual(run_stages(m,plan["plan"],query)["executions"][0]["output"]["value"],15,places=10)
            with self.assertRaises(ValueError):
                StageStep("数","numeric.other",NumericContract("numeric",(("a",None),),"b",None),
                          TaskContract("other",(InputBinding("a","observed"),),0))

    def test_task_admission_record_tampering_is_not_executable(self):
        with Memory(self.path) as m:
            rid=self.learn_producer(m)
            receipt=m.get(rid)["evidence"]["stage_task_receipt"]
        with sqlite3.connect(self.path) as db:
            event=json.loads(db.execute("SELECT result FROM events WHERE receipt=?",(receipt,)).fetchone()[0])
            event["request"]["proof"]["train"]["projection_digest"]="a"*64
            db.execute("UPDATE events SET result=? WHERE receipt=?",(json.dumps(event),receipt))
        query,_=dataset("corruption",EVAL,target="available",law=lambda a,b,c:a-b)
        with Memory(self.path) as m:
            self.assertEqual(suggest_plan(m,query,TaskGoal.from_step(self.producer))["status"],"unresolved")
            with self.assertRaises(ValueError):
                run_stages(m,(self.producer,),query)

    def test_cli_observed_and_derived_task_learning_preview_and_execution(self):
        root=Path(self.tmp.name)
        def worldfile(name,world):
            path=root/(name+".jsonl"); path.write_text(world.to_jsonl()); return path
        def jsonfile(name,obj):
            path=root/(name+".json"); path.write_text(json.dumps(obj,ensure_ascii=False)); return path
        def call(*args):
            return json.loads(subprocess.check_output([sys.executable,"-B","-m","ywm_research",*map(str,args)],
                                                     text=True))
        def learn_cli(step,t,v,*extra):
            return call("stage-task-learn","--store",self.path,"--step",jsonfile(step.stage.value+"-step",step.to_record()),
                "--source",self.source,"--train-query",worldfile(step.stage.value+"-tq",t[0]),
                "--train-outcomes",worldfile(step.stage.value+"-to",t[1]),
                "--validation-query",worldfile(step.stage.value+"-vq",v[0]),
                "--validation-outcomes",worldfile(step.stage.value+"-vo",v[1]),*extra)
        t=dataset("cli-producer-t",TRAIN,target="available",law=lambda a,b,c:a-b)
        v=dataset("cli-producer-v",VALID,target="available",law=lambda a,b,c:a-b)
        trained=learn_cli(self.producer,t,v)
        self.assertTrue(trained["published"])
        task=self.consumer(trained["release_id"],horizon=2)
        t=dataset("cli-consumer-t",TRAIN,target="projected",law=lambda a,b,c:a-b+c,horizon=2)
        v=dataset("cli-consumer-v",VALID,target="projected",law=lambda a,b,c:a-b+c,horizon=2)
        source_plan=jsonfile("producer-plan",[self.producer.to_record()])
        receipts=[]
        for name,world in (("tr",t[0]),("vr",v[0])):
            dest=root/(name+".json")
            call("stage-run","--store",self.path,"--plan",source_plan,
                 "--observations",worldfile(name+"-query",world),"--output",dest)
            receipts.append(dest)
        trained=learn_cli(task,t,v,"--producer-plan",source_plan,
                          "--train-receipt",receipts[0],"--validation-receipt",receipts[1])
        self.assertTrue(trained["published"])
        query,_=dataset("cli-eval",EVAL,target="projected",law=lambda a,b,c:a-b+c,horizon=2)
        query_path=worldfile("eval",query); suggested=root/"suggested.json"
        report=call("stage-suggest","--store",self.path,"--goal",jsonfile("goal",TaskGoal.from_step(task).to_record()),
                    "--observations",query_path,"--output",suggested)
        self.assertEqual(report["status"],"ready")
        self.assertEqual(json.loads(suggested.read_text()),report["plan"])
        self.assertEqual(report["plan"]["release_ids"],report["release_ids"])
        result=call("stage-run","--store",self.path,"--plan",suggested,"--observations",query_path)
        self.assertEqual(result["scope"],"offline_versioned_task_estimates")
        self.assertEqual([r["output"]["value"] for r in result["executions"][-2:]],[39,45])
        self.assertEqual([r["target_time"] for r in result["executions"][-2:]],[2,3])
        with Memory(self.path) as m:
            m.retire(trained["release_id"],"retire-cli-target")
        rejected=root/"stale-receipt.json"
        proc=subprocess.run([sys.executable,"-B","-m","ywm_research","stage-run","--store",str(self.path),
            "--plan",str(suggested),"--observations",str(query_path),"--output",str(rejected)],
            text=True,capture_output=True)
        self.assertNotEqual(proc.returncode,0)
        self.assertFalse(rejected.exists())
