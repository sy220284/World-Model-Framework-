"""Offline verification of the exact C historical report; no model execution."""
import gzip,hashlib,json,math,random
from collections import Counter
from pathlib import Path
from corpus_c import PLAN,make_corpus,canonical,assert_isolated
from scoring_c import training_scale,summarize
from evaluator_c import payload_for,accounting
ROOT=Path(__file__).resolve().parent
REPORT_SHA="c1102dbfa8a39e0d4daebbea539058361c2a6ac96b4e6d0cceea8c8ac6be5794"
MANIFEST_SHA="1666cfabce073228cd241f0e7fd503230492b8fc73cca1e7ad0b079fe9a91c67"
def sha(data):return hashlib.sha256(data).hexdigest()
def verify():
    manifest_bytes=(ROOT/"frozen-manifest-c.json").read_bytes()
    assert sha(manifest_bytes)==MANIFEST_SHA
    manifest=json.loads(manifest_bytes);corpus=make_corpus()
    for name,expected in manifest["files"].items():
        data=(canonical(corpus)+"\n").encode() if name=="corpus-c.json" else (ROOT/name).read_bytes()
        assert sha(data)==expected,f"frozen input mismatch: {name}"
    for line in (ROOT/"pre-frozen-c.sha256").read_text().splitlines():
        expected,name=line.split();assert manifest["files"][name]==expected
    data=gzip.decompress((ROOT/"sealed-report-c.json.gz").read_bytes());assert sha(data)==REPORT_SHA
    report=json.loads(data)
    assert report["frozen_files"]==manifest["files"] and report["corpus_counts"]==assert_isolated(corpus)
    assert report["implementation_head"]==manifest["implementation_head"] and report["implementation_tree"]==manifest["implementation_tree"]
    jobs=[(t,a) for t in corpus["tasks"] for a in PLAN["arms"]];random.Random(902631).shuffle(jobs)
    records=report["worker_results"];assert len(records)==len(jobs)==162
    q=PLAN["candidate_budget"]
    for r,(task,arm) in zip(records,jobs,strict=True):
        assert (r["task_id"],r["arm"],r["domain"],r["complexity"],r["mechanism_family"],r["seed"])==(
            task["id"],arm,task["domain"],task["complexity"],task["mechanism_family"],task["seed"])
        payload=payload_for(task,arm)
        assert sha(canonical(payload).encode())==r["payload_sha256"]
        assert all(set(x)=={"id","episode","features"} for x in payload["blind"])
        scale=training_scale([x["target"] for x in task["splits"]["train"]])
        assert math.isclose(scale,r["train_scale"],rel_tol=1e-12)
        # Exact recorded result: all finite candidates, no worker errors.
        # Independent replay is required to reproduce actual prediction values.
        assert r["worker_status"]=="completed" and r["candidate_exists"] and r["blind_inputs_only"]
        assert r["trials"]<=q["budget"] and r["candidate_expanded_size"]<=q["max_nodes"]
        if arm!="fixed":assert r["expanded_nodes"]<=q["expanded_node_budget"]
        else:assert r["expanded_nodes"] is None
        nodes=max(r["node_row_cost"],r["execution_node_rows"])
        assert nodes==r["candidate_node_row_proxy"]
        if arm=="decomposed":
            assert r["auxiliary_rows"]==sum(r[k] for k in ("inverse_goal_rows","projection_rows","match_rows"))
            assert r["combined_node_rows"]==r["node_row_cost"]+r["auxiliary_rows"]
            assert r["auxiliary_rows"]<=r["auxiliary_row_limit"]
            assert r["reported_train_work_row_proxy"]==nodes+r["auxiliary_rows"]
        else:
            assert r["reported_train_work_row_proxy"]==nodes
            assert all(r[k] is None for k in ("auxiliary_rows","inverse_goal_rows","projection_rows","match_rows","combined_node_rows"))
        assert r["reported_train_work_row_proxy"]<=q["max_train_candidate_row_equivalent"]
        assert not r["budget_violation"] and not r["auxiliary_work_measurement_complete"]
        admitted=(r["status"]=="admitted" and r["train_loss"]<=q["fit_tolerance"] and r["independent_validation_mse"]<=q["fit_tolerance"])
        assert r["admitted"]==admitted
        s,t=r["admission_score"],r["candidate_score"]
        assert s["targets"]==t["targets"]==32
        assert t["failed_targets"]==0
        assert t["passes"]==(t["nrmse"]<=1e-6 and t["max_abs_error"]<=1e-6*max(1.,scale))
        if admitted:assert s==t and r["blind_passed"] and r["failure_category"]=="passed"
        else:
            assert s["nrmse"]==10 and s["failed_targets"]==32 and not s["passes"] and not r["blind_passed"]
            assert r["train_loss"]>q["fit_tolerance"] and r["failure_category"]=="train_underfit"
    assert canonical(summarize(records))==canonical(report["summary"])
    assert canonical(accounting(records))==canonical(report["resource_accounting"])
    primary={r["task_id"]:r for r in records if r["arm"]=="bounded"}
    decomp={r["task_id"]:r for r in records if r["arm"]=="decomposed"}
    unchanged=sum(primary[k]["content_id"]==decomp[k]["content_id"] for k in primary)
    assert unchanged==54
    s=report["summary"];a=report["resource_accounting"];native=a["decomposed"]["native_counters"]
    assert native["decomposition_trials"]["sum"]==native["decomposition_matches"]["sum"]==0
    assert native["decomposition_goals"]["sum"]==126
    assert native["auxiliary_rows"]["sum"]==2064302
    assert s["budget_gate"] and s["primary_quality_gate"] and s["retention_gate"]
    assert not s["primary_family_gain_gate"] and not s["resource_gate"] and not s["net_gain_gate"]
    return {"verified":True,"report_sha256":REPORT_SHA,"counts":report["corpus_counts"],"worker_tasks":162,
            "passed":{k:v["overall"]["passes"] for k,v in s["arms"].items()},
            "failures":{k:v["failure_categories"] for k,v in a.items()},
            "content_ids_unchanged":unchanged,"extra_auxiliary_rows":native["auxiliary_rows"]["sum"],
            "net_gain_gate":s["net_gain_gate"],"resource_gate":s["resource_gate"]}
if __name__=="__main__":print(json.dumps(verify(),ensure_ascii=False,sort_keys=True,indent=2))
