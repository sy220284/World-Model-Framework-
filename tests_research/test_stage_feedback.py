import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ywm_research.backends import NumericContract
from ywm_research.memory import Memory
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
