"""Shared release integrity at the actual prediction and stage boundaries."""
import json
from pathlib import Path
import tempfile
import unittest

from ywm_research.backends import NumericContract
from ywm_research.growth_memory import SemanticBinding, retrieve_library
from ywm_research.memory import Memory
from ywm_research.runtime import predict
from ywm_research.stage_runtime import StageStep, run_stages
from ywm_research.structure import Capability, Expr
from ywm_research.world import Observation, Value, World


CONTRACT = NumericContract("inventory", (("raw", "items"),), "estimate", "items")
CAP = Capability(("raw",), Expr.var("raw"))


def query():
    return World("inventory", (Observation("query", "query", "inventory", "SKU", 0,
                                           {"raw": Value("number", 5, "items")}),))


def publish(memory, tag, context, *, stage=None, cap=CAP, dependencies=(), bindings=None):
    event = {"source":"audit-fixture", "episode":"validation:"+tag, "sample_id":tag,
             "payload":{"observed_input":5,"observed_label":5}}
    memory.record_samples([event], "validation", tag+":data")
    evidence = {"passed":True,"validation":[{k:event[k] for k in ("source","episode","sample_id")}],
                "mse":0.0}
    if bindings is not None:
        evidence["reuse_bindings"] = bindings
    signature = {"numeric_contract":CONTRACT.to_record(), **({"stage":stage} if stage else {})}
    return memory.publish(context,signature,cap.to_json(),dependencies,
                          evidence,tag+":publish")


class ReleaseIntegrityTests(unittest.TestCase):
    def test_stage_run_rejects_corrupt_immutable_program(self):
        stage=StageStep("象","inventory.observe",CONTRACT)
        with Memory(":memory:") as memory:
            release=publish(memory,"source",stage.context,stage=stage.stage.value)
            self.assertEqual(run_stages(memory,[stage],query())["executions"][0]["output"]["value"],5)
            changed=Capability(("raw",),Expr.call("add",Expr.var("raw"),Expr.const(100)))
            memory._db.execute("UPDATE capabilities SET program=? WHERE id=?",
                               (json.dumps(changed.to_json()),release["id"]))
            with self.assertRaises(ValueError):
                run_stages(memory,[stage],query())
            self.assertFalse(retrieve_library(memory,CONTRACT,context=stage.context,stage=stage.stage.value).bindings)

    def test_old_numeric_release_predicts_but_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            store=Path(root)/"ledger.sqlite"; observations=Path(root)/"query.jsonl"
            observations.write_text(query().to_jsonl())
            with Memory(store) as memory:
                release=publish(memory,"legacy","inventory.estimate")
            self.assertEqual(predict(store=store,release_id=release["id"],
                                     observations_path=observations)["predictions"],{"query":5.0})
            with Memory(store) as memory:
                changed=Capability(("raw",),Expr.call("neg",Expr.var("raw")))
                memory._db.execute("UPDATE capabilities SET program=? WHERE id=?",
                                   (json.dumps(changed.to_json()),release["id"]))
            with self.assertRaises(ValueError):
                predict(store=store,release_id=release["id"],observations_path=observations)

    def test_evidence_claim_must_belong_to_actual_release(self):
        stage=StageStep("象","inventory.observe",CONTRACT)
        with Memory(":memory:") as memory:
            a=publish(memory,"source",stage.context,stage=stage.stage.value)
            b=publish(memory,"other","inventory.other",stage=stage.stage.value)
            memory._db.execute("UPDATE capabilities SET evidence=? WHERE id=?",
                               (json.dumps(b["evidence"]),a["id"]))
            with self.assertRaises(ValueError):
                run_stages(memory,[stage],query())
            self.assertFalse(retrieve_library(memory,CONTRACT,context=stage.context,stage=stage.stage.value).bindings)

    def test_retired_verified_dependency_is_legal_quarantined_is_not(self):
        stage=StageStep("变","inventory.child",CONTRACT)
        with Memory(":memory:") as memory:
            parent=publish(memory,"parent","inventory.parent",stage=stage.stage.value)
            binding=SemanticBinding(parent["id"],stage.context,(("raw","raw"),),("estimate","estimate"))
            child=Capability(("raw",),Expr.ref(CAP.id,Expr.var("raw")))
            release=publish(memory,"child",stage.context,stage=stage.stage.value,cap=child,
                            dependencies=(parent["id"],),bindings=[binding.to_record()])
            memory.retire(parent["id"],"retire-parent")
            report=run_stages(memory,[stage],query())
            self.assertEqual(report["executions"][0]["dependency_release_ids"],[parent["id"]])
            self.assertEqual(report["executions"][0]["release_id"],release["id"])
            # Corruption simulation only, not a supported Memory mutation:
            # public quarantine protects the dependency before this can occur.
            memory._db.execute("UPDATE capabilities SET status='quarantined' WHERE id=?",(parent["id"],))
            with self.assertRaises(ValueError):
                run_stages(memory,[stage],query())

    def test_dependency_semantic_binding_cannot_be_guessed_at_execution(self):
        stage=StageStep("变","inventory.second",CONTRACT)
        with Memory(":memory:") as memory:
            parent=publish(memory,"parent","inventory.first",stage=stage.stage.value)
            child=Capability(("raw",),Expr.ref(CAP.id,Expr.var("raw")))
            publish(memory,"child",stage.context,stage=stage.stage.value,cap=child,
                    dependencies=(parent["id"],))
            with self.assertRaises(ValueError):
                run_stages(memory,[stage],query())


if __name__=="__main__":
    unittest.main()
