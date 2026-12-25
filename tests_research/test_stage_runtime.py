"""Actual, independently validated offline stage execution on inventory facts."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ywm_research.backends import NumericContract
from ywm_research.memory import Memory
from ywm_research.runtime import learn
from ywm_research.stage_runtime import StageStep, run_stages
from ywm_research.structure import Capability, Expr
from ywm_research.world import Observation, SixStage, Value, World


CASES = (
    ("象", "scanned_qty", None, "observed_qty", lambda a,b:a, "items"),
    ("数", "observed_qty", "reserved_qty", "available_qty", lambda a,b:a-b, "items"),
    ("理", "available_qty", "delivered_qty", "stock_rule_estimate", lambda a,b:a+b, "items"),
    ("变", "stock_rule_estimate", "planned_sale", "projected_after_sale", lambda a,b:a-b, "items"),
    ("势", "projected_after_sale", "future_receipt", "projected_tomorrow", lambda a,b:a+b, "items"),
    ("用", "projected_tomorrow", "desired_qty", "surplus_score", lambda a,b:a-b, "points"),
)


def dataset(path, episode, case, pairs, *, offset=0):
    stage,first,second,target,law,unit=case
    rows=[]
    for i,(a,b) in enumerate(pairs):
        attrs={first:Value("number",a,"items")}
        if second:
            attrs[second]=Value("number",b,"items")
        attrs[target]=Value("number",law(a,b)+offset,unit)
        rows.append(Observation(f"{episode}:{i}",episode,"inventory","SKU-A",i,attrs))
    path.write_text(World("inventory",rows).to_jsonl(),encoding="utf-8")


def step(case):
    stage,first,second,target,_,unit=case
    features=((first,"items"),)+(((second,"items"),) if second else ())
    return StageStep(stage,"inventory.stage."+stage,NumericContract("inventory",features,target,unit))


def learn_case(root,store,case,*,version="first",offset=0,publish_stage=True):
    stage,first,second,target,_,unit=case
    key=stage+"-"+version
    train=root/(key+"-train.jsonl"); valid=root/(key+"-validation.jsonl")
    dataset(train,key+"-train",case,[(12,3),(7,2),(20,5),(15,4)],offset=offset)
    dataset(valid,key+"-validation",case,[(11,6),(22,8),(17,3)],offset=offset)
    return learn(store=store,train_path=train,validation_path=valid,features=step(case).contract.feature_names,
                 target=target,source="public-invented-stage-development",context=step(case).context,
                 budget=80,stage=stage if publish_stage else None)


def inquiry():
    rows=[]
    fields=("scanned_qty","reserved_qty","delivered_qty","planned_sale","future_receipt","desired_qty")
    for i,values in enumerate(((20,3,4,5,2,18),(12,2,5,3,6,15))):
        attrs={name:Value("number",value,"items") for name,value in zip(fields,values)}
        rows.append(Observation(f"query:{i}","query","inventory",f"SKU-{i}",0,attrs))
    return World("inventory",rows)


class StageRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.store=self.root/"research.sqlite"
        self.world=inquiry()
        self.steps=tuple(step(case) for case in CASES)

    def publish_chain(self):
        releases=[]
        for case in CASES:
            result=learn_case(self.root,self.store,case)
            self.assertTrue(result["published"],result)
            self.assertEqual(result["stage"],case[0])
            releases.append(result["release_id"])
        return releases

    def test_six_real_learned_stages_execute_and_never_replace_facts(self):
        releases=self.publish_chain()
        original=self.world.digest()
        with Memory(self.store) as memory:
            before=memory.status()
            report=run_stages(memory,[s.to_record() for s in self.steps],self.world)
            self.assertEqual(memory.status(),before)  # Execution is read-only.
        self.assertEqual(report["status"],"completed")
        self.assertEqual(report["scope"],"offline_derived_numeric_facts")
        self.assertEqual(report["world_digest"],original)
        self.assertEqual(self.world.digest(),original)
        self.assertEqual(len(report["executions"]),12)
        for i,stage in enumerate(SixStage):
            chain=report["executions"][2*i:2*i+2]
            for entry in chain:
                self.assertEqual(entry["stage"],stage.value)
                self.assertEqual(entry["release_id"],releases[i])
                self.assertTrue(entry["content_id"])
                self.assertEqual(entry["episode"],"query")
                self.assertEqual(entry["output"]["kind"],"derived")
        last=report["derived_values"]
        self.assertAlmostEqual(last["query:0"]["surplus_score"]["value"],0)
        self.assertAlmostEqual(last["query:1"]["surplus_score"]["value"],3)
        self.assertEqual(last["query:1"]["surplus_score"]["unit"],"points")
        derived_entry=report["executions"][2]["input_sources"]["observed_qty"]
        self.assertEqual(derived_entry["kind"],"derived")
        self.assertEqual(derived_entry["stage"],"象")
        self.assertEqual(derived_entry["release_id"], releases[0])
        with Memory(self.store) as memory:
            repeated=run_stages(memory,self.steps,self.world)
        self.assertEqual(repeated["receipt_id"],report["receipt_id"])

    def test_wrong_stage_or_ordinary_release_is_not_a_stage_capability(self):
        ordinary=learn_case(self.root,self.store,CASES[0],publish_stage=False)
        self.assertTrue(ordinary["published"])
        with Memory(self.store) as memory:
            with self.assertRaises(ValueError):
                run_stages(memory,self.steps[:1],self.world)
        stage_result=learn_case(self.root,self.store,CASES[0],version="stage")
        with Memory(self.store) as memory:
            report=run_stages(memory,self.steps[:1],self.world)
            self.assertEqual(report["executions"][0]["release_id"],stage_result["release_id"])
            with self.assertRaises(ValueError):
                run_stages(memory,(StageStep("数",self.steps[0].context,self.steps[0].contract),),self.world)
        with self.assertRaises(ValueError):
            StageStep("invalid","inventory.observe",self.steps[0].contract)

    def test_invalid_order_missing_unit_and_collision_fail_whole_batch(self):
        self.publish_chain()
        row=self.world.observations[0]
        for bad_attrs in (
            {k:v for k,v in row.attributes.items() if k!="future_receipt"},
            {**row.attributes,"future_receipt":Value("number",2,"kg")},
            {**row.attributes,"future_receipt":Value("unknown",unit="items")},
            {**row.attributes,"available_qty":Value("unknown",unit="items")},
        ):
            bad=World("inventory",(Observation(row.id,row.episode,row.domain,row.entity,row.time,bad_attrs),))
            with Memory(self.store) as memory:
                before=memory.status()
                with self.assertRaises(ValueError):
                    run_stages(memory,self.steps,bad)
                self.assertEqual(memory.status(),before)
        with Memory(self.store) as memory:
            for invalid in ((self.steps[1],self.steps[0]),(self.steps[0],self.steps[0])):
                with self.assertRaises(ValueError):
                    run_stages(memory,invalid,self.world)

    def test_rollback_recovers_previous_verified_stage_release(self):
        releases=self.publish_chain()
        newer=learn_case(self.root,self.store,CASES[3],version="correction",offset=2)
        self.assertNotEqual(newer["release_id"],releases[3])
        with Memory(self.store) as memory:
            changed=run_stages(memory,self.steps,self.world)
            self.assertAlmostEqual(changed["derived_values"]["query:0"]["surplus_score"]["value"],2)
            self.assertEqual(changed["executions"][6]["release_id"],newer["release_id"])
            memory.rollback(self.steps[3].context,self.steps[3].signature(),"rollback-exact-stage")
            restored=run_stages(memory,self.steps,self.world)
            self.assertEqual(restored["executions"][6]["release_id"],releases[3])
            self.assertAlmostEqual(restored["derived_values"]["query:0"]["surplus_score"]["value"],0)
            memory.retire(releases[4],"retire-future-stage")
            with self.assertRaises(ValueError):
                run_stages(memory,self.steps,self.world)

    def test_unverified_and_broken_dependency_release_not_executed(self):
        case=self.steps[0]
        cap=Capability(("scanned_qty",),Expr.var("scanned_qty"))
        with Memory(self.store) as memory:
            memory.stage(case.context,case.signature(),cap.to_json(),receipt="unverified")
            with self.assertRaises(ValueError):
                run_stages(memory,(case,),self.world)
            # An independently named active release whose program claims an
            # undeclared reference cannot execute even with a passed receipt.
            broken=StageStep("象","inventory.broken",case.contract)
            broken_cap=Capability(("scanned_qty",),Expr.ref("missing-dependency",Expr.var("scanned_qty")))
            sample={"source":"fixture","episode":"validate","sample_id":"proof","payload":{"x":3,"y":3}}
            memory.record_samples([sample],"validation","evidence-record")
            ref={key:sample[key] for key in ("source","episode","sample_id")}
            memory.publish(broken.context,broken.signature(),broken_cap.to_json(),
                           evidence={"passed":True,"validation":[ref],"mse":0},receipt="broken-proof")
            before=memory.status()
            with self.assertRaises(ValueError):
                run_stages(memory,(broken,),self.world)
            self.assertEqual(memory.status(),before)

    def test_revision_change_fails_without_partial_receipt(self):
        learn_case(self.root,self.store,CASES[0])
        with Memory(self.store) as memory:
            baseline=memory.status()
            with patch.object(memory,"status",side_effect=[baseline,{**baseline,"revision":baseline["revision"]+1}]):
                with self.assertRaises(ValueError):
                    run_stages(memory,self.steps[:1],self.world)

    def test_public_cli_stage_publication_and_prior_compatibility(self):
        case=CASES[0]; train=self.root/"cli-train.jsonl"; valid=self.root/"cli-val.jsonl"
        dataset(train,"cli-train",case,[(3,0),(6,0),(9,0)])
        dataset(valid,"cli-val",case,[(7,0),(11,0)])
        completed=subprocess.run([sys.executable,"-B","-m","ywm_research","learn",
            "--store",str(self.store),"--train",str(train),"--validation",str(valid),
            "--source","public-cli-example","--context",self.steps[0].context,
            "--features","scanned_qty","--target","observed_qty","--stage","象"],
            capture_output=True,text=True,check=True)
        response=json.loads(completed.stdout)
        self.assertEqual(response["stage"],"象")
        with Memory(self.store) as memory:
            report=run_stages(memory,self.steps[:1],self.world)
            self.assertEqual(report["executions"][0]["release_id"],response["release_id"])
            self.assertEqual(memory.get(response["release_id"])["signature"],self.steps[0].signature())


if __name__=="__main__":
    unittest.main()
