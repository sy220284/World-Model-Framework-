"""Rebuild the synthetic data and verify frozen report accounting offline.

No implementation modules or trained models are loaded by this verification.
An actual rerun is provided separately; this verifies archived metrics,
input-only worker bindings, counters, failure penalties and preregistered gates.
"""
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import pstdev

from corpus import make_corpus,canonical,assert_isolated
from evaluator import growth_payload,stage_payload,summarize

ROOT=Path(__file__).resolve().parent
REPORT_SHA="8a421b46390a70608f625db223bc89f42c9188d7b93bc2df04cf255dbbe67810"
MANIFEST_SHA="8712f9c008a20b3061e49a2844f8dc9093e9d63d20abc8ba5b478a6d429a7e7f"

def sha(data):return hashlib.sha256(data).hexdigest()

def category(task):
    if task["blind_score"]["passed"]:return "passed"
    if task.get("status")=="worker_failed":return "worker_failure"
    if task.get("status")=="error" or task.get("error"):return "execution_or_contract_error"
    if task.get("content_id") is None:return "no_candidate"
    if task.get("train_loss") is None or task["train_loss"]>1e-8:return "training_underfit"
    if task.get("validation_loss") is None or task["validation_loss"]>1e-8:return "independent_validation_rejected"
    return "blind_or_delivery_rejected"

def verify():
    manifest_bytes=(ROOT/"frozen_manifest.json").read_bytes()
    assert sha(manifest_bytes)==MANIFEST_SHA
    manifest=json.loads(manifest_bytes)
    corpus=make_corpus()
    for name,expected in manifest["files"].items():
        raw=(canonical(corpus)+"\n").encode() if name=="corpus.json" else (ROOT/name).read_bytes()
        assert sha(raw)==expected, f"frozen artifact mismatch: {name}"
    raw=gzip.decompress((ROOT/"sealed-report.json.gz").read_bytes())
    assert sha(raw)==REPORT_SHA
    report=json.loads(raw)
    assert report["implementation_head"]==manifest["implementation_head"]
    assert report["implementation_tree"]==manifest["implementation_tree"]
    assert report["frozen_files"]==manifest["files"]
    assert report["corpus_counts"]==assert_isolated(corpus)
    assert len(report["worker_results"])==6 and len(report["stage_results"])==3
    data={b["id"]:b for b in corpus["batches"]}
    failures={}
    all_tasks=[]
    for b in report["worker_results"]:
        expected=data[b["batch_id"]]
        payload=growth_payload(expected,b["arm"])
        assert sha(canonical(payload).encode())==b["input_only_worker_payload_sha256"]
        assert all(set(r)=={"sample_id","episode","features"} for g in payload["batch"]["generations"]
                   for t in g for r in t["splits"]["blind"])
        orig={t["task_id"]:t for g in expected["generations"] for t in g}
        assert set(orig)=={t["task_id"] for t in b["tasks"]}
        for task in b["tasks"]:
            src=orig[task["task_id"]];metrics=task["blind_score"]
            assert metrics["observable_targets"]==len(src["splits"]["blind"])==32
            scale=pstdev(r["target"] for r in src["splits"]["train"])
            scale=scale if scale>=1e-9 else 1.
            assert math.isclose(metrics["train_label_scale"],scale,rel_tol=1e-12,abs_tol=1e-12)
            assert (task.get("trials") or 0)<=240
            if not task.get("execution_admitted"):
                assert metrics["failed_targets"]==32 and metrics["nrmse"]==10 and not metrics["passed"]
            if metrics["passed"]:
                assert task["status"]=="admitted" and task["execution_admitted"]
                assert metrics["failed_targets"]==0 and metrics["nrmse"]<=1e-6
                assert metrics["max_abs_error"]<=1e-6*max(1.,scale)
            all_tasks.append((b["arm"],task))
    for arm in ("fixed-cold","fixed-reuse"):
        subset=[task for a,task in all_tasks if a==arm]
        c=Counter(category(t) for t in subset)
        assert c=={"training_underfit":81,"passed":3}
        failures[arm]={"categories":dict(c),"underfit_also_failed_independent_validation":
            sum(category(t)=="training_underfit" and (t.get("validation_loss") is None or t["validation_loss"]>1e-8) for t in subset),
            "full_candidate_cap":sum(t["trials"]==240 for t in subset)}
    stage_data={b["stage_chain"]["id"]:b["stage_chain"] for b in corpus["batches"]}
    for stage in report["stage_results"]:
        source=stage_data[stage["chain_id"]];payload=stage_payload(source)
        assert sha(canonical(payload).encode())==stage["input_only_worker_payload_sha256"]
        assert all(set(r)=={"sample_id","episode","features"} for r in payload["chains"]["blind"])
        assert all(set(r)=={"sample_id","episode","features"} for t in payload["steps"] for r in t["splits"]["blind"])
        assert all(set(r)=={"sample_id","episode","features","observed_final"} for r in payload["chains"]["feedback"])
        assert len(stage["phases"])==6 and all(p["blind_score"]["passed"] for p in stage["phases"])
        assert all(p["blind_score"]["observable_targets"]==16 for p in stage["phases"])
        assert len(stage["whole_chain_scores"])==6
        assert all(x["passed"] and x["observable_targets"]==16 for x in stage["whole_chain_scores"].values())
        assert len(stage["negative_cases"])==7 and all(x["refused"] for x in stage["negative_cases"])
        assert stage["feedback"]["training_count"]==8 and stage["feedback"]["release_updated"] is False
        assert stage["closed_loop_gate"]
    computed=summarize(report["worker_results"],report["stage_results"])
    # Serialized tuples become lists; compare canonical JSON, not Python types.
    assert canonical(computed)==canonical(report["summary"])
    assert computed["overall_growth_gate"] is False
    assert computed["stage_closed_loop_gate"] is True
    keys=set()
    def walk(x):
        if isinstance(x,dict):
            for k,v in x.items():keys.add(k);walk(v)
        elif isinstance(x,list):
            for v in x:walk(v)
    walk(report)
    assert not keys & {"predictions","chain_predictions","raw_labels","features","target_values","expected","training_jsonl","program","capability"}
    return {"verified":True,"report_sha256":REPORT_SHA,"counts":report["corpus_counts"],
            "failure_categories":failures,"overall_growth_gate":computed["overall_growth_gate"],
            "stage_closed_loop_gate":computed["stage_closed_loop_gate"],
            "worker_count":len(report["worker_results"])+len(report["stage_results"])}

if __name__=="__main__":print(json.dumps(verify(),ensure_ascii=False,sort_keys=True,indent=2))
