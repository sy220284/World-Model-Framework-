import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ywm_research.backends import NumericContract
from ywm_research.memory import Memory, CapacityError, canonical_hash
from ywm_research.runtime import learn
from ywm_research.stage_runtime import StageStep, run_stages
from ywm_research.stage_feedback import review_stage_feedback
from ywm_research.world import World


def make_world(tag, xs, *, labeled=False, bias=0):
    data=[]
    for i,x in enumerate(xs):
        row={"id":f"{tag}:{i}", "episode":f"{tag}:ep:{i}",
             "domain":"inventory","entity":f"shelf:{i}","time":i,
             "attributes":{"opening":{"kind":"number","unit":"items","value":x}}}
        if labeled:
            row["attributes"]["closing"]={"kind":"number","unit":"items","value":x+bias}
        data.append(row)
    return World.from_jsonl("\n".join(json.dumps(row) for row in data))


class StageFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.db=self.root/"memory.db"
        self.source="inventory:test"
        self.context="inventory.closing"
        self.contract=NumericContract("inventory",(("opening","items"),),"closing","items")
        self.steps=[StageStep("变",self.context,self.contract)]
        train=make_world("train",[1,2,3,4],labeled=True)
        validation=make_world("validation",[5,6,7],labeled=True)
        self.learn(train,validation)
        self.query=make_world("next",range(10,22))
        self.actual=make_world("next",range(10,22),labeled=True,bias=4)
        with Memory(self.db) as memory:
            self.receipt=run_stages(memory,self.steps,self.query)

    def learn(self,train,validation):
        trainfile=self.root/"train.jsonl"; valfile=self.root/"validation.jsonl"
        trainfile.write_text(train.to_jsonl()); valfile.write_text(validation.to_jsonl())
        return learn(store=self.db,train_path=trainfile,validation_path=valfile,features=["opening"],
                     target="closing",source=self.source,context=self.context,budget=50,stage="变")

    def feedback(self, **kwargs):
        with Memory(self.db) as memory:
            return review_stage_feedback(memory,self.steps,self.query,self.receipt,self.actual,
                source=self.source,context=self.context,stage="变",abs_tol=.1,**kwargs)

    def test_feedback_facts_are_checked_by_later_intake(self):
        self.feedback()
        with Memory(self.db) as m:
            row = self.actual.observations[0].to_record()
            row["id"] = "other-source-record-id"
            row["attributes"]["opening"]["value"] += 100
            sample = dict(source=self.source,episode=row["episode"],sample_id=row["id"],payload=row)
            before = m.status()
            with self.assertRaisesRegex(ValueError,"inconsistent observed fact"):
                m.record_samples([sample],"train","conflicting-feedback")
            self.assertEqual(m.status(),before)

    def test_feedback_replay_and_independent_relearn(self):
        result=self.feedback()
        self.assertEqual(result["training_count"],12)
        self.assertTrue(result["gap_detected"])
        again=self.feedback()
        self.assertEqual(again["training_jsonl"],result["training_jsonl"])
        trained=World.from_jsonl(result["training_jsonl"])
        new_validation=make_world("new-val",[25,26,27],labeled=True,bias=4)
        new=self.learn(trained,new_validation)
        self.assertTrue(new["published"])
        with Memory(self.db) as m:
            r=run_stages(m,self.steps,make_world("fresh",[31]))
        self.assertEqual(r["executions"][0]["output"]["value"],35)

    def test_blind_feedback_rejected(self):
        with self.assertRaises(ValueError):
            self.feedback(role="blind")

    def test_tampered_prediction_rejected(self):
        self.receipt["executions"][0]["output"]["value"]=999
        with self.assertRaises(ValueError):
            self.feedback()

    def test_feedback_on_validation_episode_rejected(self):
        with Memory(self.db) as m:
            m.record_samples([{"source":self.source,"episode":"next:ep:0","sample_id":"already-val","payload":{"x":1}}],"validation","reserved")
        with self.assertRaises(ValueError):
            self.feedback()


    def test_cli_execution_feedback_and_training_export(self):
        p=self.root
        (p/"plan.json").write_text(json.dumps([step.to_record() for step in self.steps],ensure_ascii=False))
        (p/"query.jsonl").write_text(self.query.to_jsonl())
        (p/"outcome.jsonl").write_text(self.actual.to_jsonl())
        def call(*argv):
            out=subprocess.check_output([sys.executable,"-B","-m","ywm_research",*map(str,argv)],text=True)
            return json.loads(out)
        shared=["--store",self.db,"--plan",p/"plan.json","--observations",p/"query.jsonl"]
        r=call("stage-run",*shared,"--output",p/"receipt.json")
        self.assertEqual(r["receipt_id"],self.receipt["receipt_id"])
        r=call("stage-feedback",*shared,"--receipt",p/"receipt.json","--outcomes",p/"outcome.jsonl",
               "--source",self.source,"--context",self.context,"--stage","变","--role","learning",
               "--train-output",p/"feedback-train.jsonl")
        self.assertEqual(r["training_count"],12)
        self.assertEqual((p/"feedback-train.jsonl").read_text(),r["training_jsonl"])
        self.assertTrue(r["requires_independent_validation"])

    def test_independent_calls_accumulate_and_reopen_for_real_learning(self):
        initial = None
        for i, (q, o) in enumerate(zip(self.query.observations, self.actual.observations, strict=True)):
            with Memory(self.db) as m:
                if initial is None:
                    initial = m.status()["samples"]
                query, actual = World("inventory", (q,)), World("inventory", (o,))
                issued = run_stages(m, self.steps, query)
                result = review_stage_feedback(m, self.steps, query, issued, actual,
                    source=self.source, context=self.context, stage="变")
                self.assertEqual(result["training_count"], i + 1)
                self.assertEqual(m.status()["samples"], initial + i + 1)
                if i == 0:
                    self.assertFalse(result["gap_detected"])
                if i == 11:
                    saved_revision = m.status()["revision"]
            if i == 11:
                with Memory(self.db) as m:
                    again = review_stage_feedback(m, self.steps, query, issued, actual,
                        source=self.source, context=self.context, stage="变")
                    self.assertEqual(again["training_jsonl"], result["training_jsonl"])
                    self.assertEqual(m.status()["revision"], saved_revision)
        self.assertTrue(result["gap_detected"])
        rows = World.from_jsonl(result["training_jsonl"])
        self.assertEqual(len(rows.observations), 12)
        self.assertTrue(self.learn(rows, make_world("relearn-val", [25,26,27],
                                                     labeled=True, bias=4))["published"])
        with Memory(self.db) as m:
            self.assertEqual(m.status()["splits"]["train"], initial - 3 + 12)
            self.assertEqual(run_stages(m, self.steps, make_world("future", [40]))
                             ["executions"][0]["output"]["value"], 44)
            self.assertRaises(ValueError, review_stage_feedback, m, self.steps, query,
                issued, actual, source=self.source, context=self.context, stage="变")
            same_event_new_version=run_stages(m,self.steps,query)
            before=m.status()
            with self.assertRaisesRegex(ValueError,"already exposed"):
                review_stage_feedback(m,self.steps,query,same_event_new_version,actual,
                    source=self.source,context=self.context,stage="变")
            self.assertEqual(before,m.status())

    def test_unknown_can_be_observed_later_without_zero_training(self):
        q, o = self.query.observations[0], self.actual.observations[0]
        query, actual = World("inventory", (q,)), World("inventory", (o,))
        with Memory(self.db) as m:
            issued = run_stages(m, self.steps, query)
            result = review_stage_feedback(m, self.steps, query, issued, query,
                source=self.source, context=self.context, stage="变")
            self.assertEqual(result["unknown_outcomes"], 1)
            self.assertEqual(result["training_count"], 0)
            r = review_stage_feedback(m, self.steps, query, issued, actual,
                source=self.source, context=self.context, stage="变")
            self.assertEqual(r["training_count"], 1)
            # A different batch sharing one previously recorded original event
            # must not count it again or partially register the remaining rows.
            before = m.status()
            self.assertRaises(ValueError, review_stage_feedback, m, self.steps,
                self.query, self.receipt, self.actual, source=self.source,
                context=self.context, stage="变")
            self.assertEqual(before, m.status())

    def test_late_target_feedback_ignores_unrelated_suffix_change(self):
        from ywm_research.world import Observation, Value
        def suffix_data(tag, xs, bias):
            return World("inventory", tuple(
                Observation(f"{tag}:{i}", f"{tag}:ep:{i}", "inventory", f"shelf:{i}", i,
                    {"closing": Value("number", x, "items"),
                     "reserve": Value("number", x+bias, "items")})
                for i,x in enumerate(xs)))
        suffix = StageStep("势", "inventory.reserve",
                           NumericContract("inventory", (("closing","items"),), "reserve","items"))
        def suffix_learn(tag, bias):
            t, v = self.root/"suffix-train.jsonl", self.root/"suffix-val.jsonl"
            t.write_text(suffix_data(tag+"-t", [1,2,3,4], bias).to_jsonl())
            v.write_text(suffix_data(tag+"-v", [5,6,7], bias).to_jsonl())
            self.assertTrue(learn(store=self.db, train_path=t, validation_path=v, features=["closing"],
                   target="reserve", source=self.source, context=suffix.context, budget=50,
                   stage="势")["published"])
        plan = self.steps + [suffix]
        suffix_learn("old", 1)
        with Memory(self.db) as m:
            issued = run_stages(m, plan, self.query)
        suffix_learn("new", 2)
        with Memory(self.db) as m:
            current = run_stages(m, plan, self.query)
            self.assertNotEqual(issued["receipt_id"], current["receipt_id"])
            r = review_stage_feedback(m, plan, self.query, issued, self.actual,
                source=self.source, context=self.context, stage="变")
            self.assertEqual(r["receipt_id"], issued["receipt_id"])
            self.assertEqual(r["training_count"], 12)
            self.assertTrue(r["gap_detected"])
            self.assertNotEqual(r["verified_prefix_receipt_id"], issued["receipt_id"])
            # A change of the target itself is not an unrelated suffix change.
            with self.assertRaises(ValueError):
                review_stage_feedback(m, plan, self.query, issued, self.actual,
                    source=self.source, context=suffix.context, stage="势")
        # A downstream target may be unchanged while its actual upstream
        # producer changes. Historical inputs cannot be relabelled as current.
        downstream_outcome=World("inventory",tuple(
            Observation(q.id,q.episode,q.domain,q.entity,q.time,
                        {"reserve":Value("number",q.attributes["opening"].value+2,"items")})
            for q in self.query.observations))
        self.learn(make_world("changed-upstream-t",[30,31,32,33],labeled=True,bias=5),
                   make_world("changed-upstream-v",[35,36,37],labeled=True,bias=5))
        with Memory(self.db) as m:
            before=m.status()
            self.assertRaises(ValueError,review_stage_feedback,m,plan,self.query,current,
                downstream_outcome,source=self.source,context=suffix.context,stage="势")
            self.assertEqual(before,m.status())

    def test_train_composition_checks_exact_registered_rows_without_counting_again(self):
        with Memory(self.db) as m:
            item = {"source":"registered", "episode":"train", "sample_id":"one", "payload":{"x":1}}
            m.record_samples([item], "train", "item")
            other = {**item, "episode":"validation", "sample_id":"two"}
            m.record_samples([other], "validation", "other")
            status = m.status()
            for bad in ({**item, "payload":{"x":2}}, other, {**item,"sample_id":"unseen"}):
                with self.assertRaises(ValueError):
                    m.compose_training_samples([item,bad], "rejected")
                self.assertEqual(status, m.status())
            composed = m.compose_training_samples([item], "combined")
            self.assertEqual(m.status()["samples"], status["samples"])
            self.assertEqual(m.record_samples([item], "train", "combined"), composed)
            self.assertIsNone(m.receipt("rejected"))

    def test_two_connections_same_feedback_is_idempotent(self):
        barrier = Barrier(2)
        def worker():
            with Memory(self.db) as m:
                barrier.wait(timeout=10)
                # A concurrent ledger change is a documented retry, not partial intake.
                for i in range(4):
                    try:
                        return review_stage_feedback(m, self.steps, self.query, self.receipt,
                            self.actual, source=self.source, context=self.context, stage="变")
                    except ValueError as exc:
                        if "ledger changed" not in str(exc):
                            raise
                raise AssertionError("feedback replay did not settle")
        with Memory(self.db) as m:
            before = m.status()["samples"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: worker(), range(2)))
        self.assertEqual([x["training_count"] for x in results], [12,12])
        self.assertEqual(results[0]["training_jsonl"], results[1]["training_jsonl"])
        with Memory(self.db) as m:
            self.assertEqual(m.status()["samples"], before+12)
            self.assertEqual(sum(e["kind"]=="stage_feedback" for e in m.events()),1)

    def test_feedback_manifest_cannot_retrain_another_contract_or_later_active_version(self):
        result=self.feedback()
        rows=World.from_jsonl(result["training_jsonl"])
        trainfile=self.root/"manifest.jsonl"; valfile=self.root/"manifest-val.jsonl"
        trainfile.write_text(rows.to_jsonl())
        valfile.write_text(make_world("wrong-context-val",[50,51,52],labeled=True,bias=4).to_jsonl())
        with Memory(self.db) as m:
            before=m.status()
        with self.assertRaisesRegex(ValueError, "another stage contract"):
            learn(store=self.db,train_path=trainfile,validation_path=valfile,features=["opening"],
                  target="closing",source=self.source,context="inventory.other",budget=50,stage="变")
        with Memory(self.db) as m:
            self.assertEqual(before,m.status())
        # A genuinely different release arrives before this old projection
        # is acted on. Its old feedback cannot update the current release.
        new_train=make_world("external-train",[60,61,62,63],labeled=True,bias=2)
        new_val=make_world("external-val",[65,66,67],labeled=True,bias=2)
        active=self.learn(new_train,new_val)
        with Memory(self.db) as m:
            before=m.status()
        with self.assertRaisesRegex(ValueError,"stale target or prefix"):
            self.learn(rows,make_world("old-feedback-val",[70,71,72],labeled=True,bias=4))
        with Memory(self.db) as m:
            self.assertEqual(before,m.status())
            self.assertEqual(m.active(self.context)[0]["id"],active["release_id"])
            samples=[{"source":self.source,"episode":r.episode,"sample_id":r.id,"payload":r.to_record()}
                     for r in rows.observations]
            self.assertRaises(ValueError,m.compose_training_samples,samples,"new-unbound-manifest")

    def test_capacity_refuses_entire_feedback_batch(self):
        self.db=self.root/"limited.db"
        with Memory(self.db,max_samples=10):
            pass
        self.learn(make_world("train",[1,2,3,4],labeled=True),
                   make_world("val",[5,6,7],labeled=True))
        with Memory(self.db) as m:
            self.receipt=run_stages(m,self.steps,self.query)
            before=m.status()
        with self.assertRaises(CapacityError):
            self.feedback()
        with Memory(self.db) as m:
            self.assertEqual(before,m.status())
            self.assertFalse(any(e["kind"]=="stage_feedback" for e in m.events()))

    def test_legacy_feedback_hash_receipt_is_not_reinvented_as_versioned_evidence(self):
        from ywm_research.world import Observation, Value
        rows=[]
        for q,o in zip(self.query.observations,self.actual.observations,strict=True):
            event="stage-feedback:"+canonical_hash({"stage":"变","context":self.context,
                "query_id":q.id,"domain":q.domain,"episode":q.episode})
            rows.append(Observation(event,q.episode,q.domain,q.entity,q.time,
                       {"opening":q.attributes["opening"],"closing":o.attributes["closing"]}))
        legacy=World("inventory",tuple(rows))
        samples=[{"source":self.source,"episode":r.episode,"sample_id":r.id,"payload":r.to_record()}
                 for r in legacy.observations]
        key="external:"+canonical_hash({"source":self.source,"split":"train","world":legacy.digest()})
        with Memory(self.db) as m:
            old=m.record_samples(samples,"train",key)
        with Memory(self.db) as m:
            self.assertEqual(m.status()["schema"],1)
            self.assertEqual(m.record_samples(samples,"train",key),old)
            before=m.status()
        with self.assertRaisesRegex(ValueError,"already exposed"):
            self.feedback()
        with Memory(self.db) as m:
            self.assertEqual(before,m.status())
        # Old prepared training manifests remain usable. There is simply no
        # versioned prediction history to manufacture from those old hashes.
        self.assertTrue(self.learn(legacy,make_world("old-import-val",[80,81,82],
                                                     labeled=True,bias=4))["published"])

    def test_feedback_manifest_cannot_be_rebound_by_changing_cached_receipt_metadata(self):
        result=self.feedback()
        rows=World.from_jsonl(result["training_jsonl"])
        fresh=self.learn(make_world("external-t",[60,61,62,63],labeled=True,bias=2),
                         make_world("external-v",[65,66,67],labeled=True,bias=2))
        key="external:"+result["training_exposure"]
        with sqlite3.connect(self.db) as db:
            cached=json.loads(db.execute("SELECT result FROM events WHERE receipt=?",(key,)).fetchone()[0])
            cached["feedback"]["required_active"]=[fresh["release_id"]]
            db.execute("UPDATE events SET result=? WHERE receipt=?",(json.dumps(cached),key))
        with Memory(self.db) as m:
            before=m.status()
        with self.assertRaises(ValueError):
            self.learn(rows,make_world("rebound-val",[70,71,72],labeled=True,bias=4))
        with Memory(self.db) as m:
            self.assertEqual(before,m.status())
            self.assertEqual(m.active(self.context)[0]["id"],fresh["release_id"])
