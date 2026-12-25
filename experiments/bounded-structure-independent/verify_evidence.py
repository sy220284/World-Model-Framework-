"""Offline verification of A's archived evidence, without model execution."""
import gzip,hashlib,json,math
from pathlib import Path
from corpus_a import make_corpus,canonical,assert_isolated
from scoring import scale_of
from evaluator_a import payload_for,summarize

ROOT=Path(__file__).resolve().parent
REPORT_SHA="2b1a342f482cbefe2e4b594bd317479c6e4c63a8d8fcd9af5eac36d615dd649d"
MANIFEST_SHA="f8973228a9726864aa26169a76ea69df3fdea6787fadbb7092d516bfd3729e9b"
def sha(data):return hashlib.sha256(data).hexdigest()

def verify():
    raw=(ROOT/"frozen-manifest-a.json").read_bytes()
    assert sha(raw)==MANIFEST_SHA
    manifest=json.loads(raw);corpus=make_corpus()
    for name,expected in manifest["files"].items():
        data=(canonical(corpus)+"\n").encode() if name=="corpus-a.json" else (ROOT/name).read_bytes()
        assert sha(data)==expected, f"frozen artifact mismatch: {name}"
    raw=gzip.decompress((ROOT/"sealed-report-a.json.gz").read_bytes());assert sha(raw)==REPORT_SHA
    result=json.loads(raw)
    assert result["implementation_head"]==manifest["implementation_head"]
    assert result["implementation_tree"]==manifest["implementation_tree"]
    assert result["frozen_files"]==manifest["files"] and result["corpus_counts"]==assert_isolated(corpus)
    blocks={x["id"]:x for x in corpus["batches"]}
    assert len(result["worker_results"])==40
    seen=set()
    for batch in result["worker_results"]:
        source=blocks[batch["batch_id"]]
        assert (batch["batch_id"],batch["arm"]) not in seen
        seen.add((batch["batch_id"],batch["arm"]))
        payload=payload_for(source,batch["arm"])
        assert sha(canonical(payload).encode())==batch["blind_input_payload_sha256"]
        assert all(set(r)=={"id","episode","features"} for t in payload["batch"]["tasks"] for r in t["splits"]["blind"])
        tasks={t["id"]:t for t in source["tasks"]}
        assert set(tasks)=={t["id"] for t in batch["tasks"]}
        for r in batch["tasks"]:
            task=tasks[r["id"]];scale=scale_of([x["target"] for x in task["splits"]["train"]])
            assert math.isclose(scale,r["train_scale"],rel_tol=1e-12,abs_tol=1e-12)
            a,c=r["admission_penalized_score"],r["descriptive_candidate_score"]
            assert a["targets"]==c["targets"]==len(task["splits"]["blind"])
            if not r["admitted"]:
                assert a["nrmse"]==10 and a["failed_targets"]==32 and not r["blind_passed"]
            else:
                assert r["validation_loss"]<=1e-8 and r["train_loss"]<=1e-8 and a==c
            if r["blind_passed"]:
                assert a["nrmse"]<=1e-6 and a["max_abs_error"]<=1e-6*max(1.,scale)
            if batch["arm"] in ("fixed","bounded-structure"):
                assert r["trials"]<=256 and r["candidate_expanded_size"]<=64
                if batch["arm"]=="bounded-structure":assert r["expanded_nodes"]<=16384
                assert r["node_row_cost"]<=16384*len(task["splits"]["train"])
    summary=summarize(result["worker_results"])
    assert canonical(summary)==canonical(result["summary"])
    assert summary["net_gain_gate"] is False
    assert summary["budget_gate"] and summary["cost_gate"]
    assert summary["noninferiority_violations"]==[{"group":"by_domain","key":"puzzle"}]
    return {"verified":True,"report_sha256":REPORT_SHA,"counts":result["corpus_counts"],"batches":40,
            "fixed_passed":summary["arms"]["fixed"]["overall"]["passes"],
            "bounded_passed":summary["arms"]["bounded-structure"]["overall"]["passes"],
            "failure_categories":{a:m["overall"]["failure_categories"] for a,m in summary["arms"].items()},
            "net_gain_gate":summary["net_gain_gate"],"noninferiority_violations":summary["noninferiority_violations"]}
if __name__=="__main__":print(json.dumps(verify(),ensure_ascii=False,sort_keys=True,indent=2))
