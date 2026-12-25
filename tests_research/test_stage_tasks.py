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
            self.assertEqual(result["plan"],[self.producer.to_record(),task.to_record()])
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
        result=call("stage-run","--store",self.path,"--plan",suggested,"--observations",query_path)
        self.assertEqual(result["scope"],"offline_versioned_task_estimates")
        self.assertEqual([r["output"]["value"] for r in result["executions"][-2:]],[39,45])
        self.assertEqual([r["target_time"] for r in result["executions"][-2:]],[2,3])
