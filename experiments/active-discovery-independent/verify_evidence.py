"""Verify archived B metrics, exact paid oracle usage, and integrity without fitting models."""
import gzip,hashlib,json,math,random
from collections import Counter
from pathlib import Path
from corpus_b import PLAN,make_corpus,canonical,assert_isolated
from evaluator_b import learning_payload,evaluation_payload,check_ready,confirm_result,summarize

ROOT=Path(__file__).resolve().parent
REPORT_SHA="4aadadf8345689908e0a4c3495ddcf6b13c08c865ee15e5e9deb194fb3e0751a"
MANIFEST_SHA="65366d9d9a0f2427ba5b928609d8461a5834ebfb45e361b33e9e1b334c034b17"

def sha(data):return hashlib.sha256(data).hexdigest()
def close(x,y):
    return (x is None and y is None) or (x is not None and y is not None and math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12))
def mean(values):return math.fsum(values)/len(values) if values else None
def penalty(score,scale):
    normalized=score["selected_normalized_mse"]
    complete=(score["sufficient_observations"] and score["selected_predictions"]==score["observed"])
    return math.sqrt(normalized) if complete and type(normalized) in (float,int) and math.isfinite(normalized) and normalized>=0 else 10.

def verify():
    manifest_bytes=(ROOT/"frozen-manifest-b.json").read_bytes()
    assert sha(manifest_bytes)==MANIFEST_SHA
    manifest=json.loads(manifest_bytes);corpus=make_corpus()
    for name,expected in manifest["files"].items():
        data=(canonical(corpus)+"\n").encode() if name=="corpus-b.json" else (ROOT/name).read_bytes()
        assert sha(data)==expected, f"frozen artifact mismatch: {name}"
    raw=gzip.decompress((ROOT/"sealed-report-b.json.gz").read_bytes())
    assert sha(raw)==REPORT_SHA
    result=json.loads(raw)
    assert result["implementation_head"]==manifest["implementation_head"]
    assert result["implementation_tree"]==manifest["implementation_tree"]
    assert result["frozen_files"]==manifest["files"] and result["corpus_counts"]==assert_isolated(corpus)
    jobs=[(b,arm) for b in corpus["blocks"] for arm in PLAN["arms"]]
    random.Random(37109).shuffle(jobs)
    records=result["worker_results"];assert len(records)==len(jobs)==96
    for worker,(block,arm) in zip(records,jobs,strict=True):
        assert (worker["block_id"],worker["arm"],worker["domain"],worker["seed"])==(block["id"],arm,block["domain"],block["seed"])
        # Historical report contained no worker errors. Replays retain errors, but
        # this offline archival check binds the exact original outcome.
        assert worker["status"]=="completed"
        ready=worker["freeze"];evaluation=worker["evaluation"]
        assert worker["frozen_digest"]==ready["frozen_digest"]==evaluation["frozen_digest"]
        assert worker["unchanged_after_evaluation"]
        assert sha(canonical(learning_payload(block,arm)).encode())==worker["initial_payload_sha256"]
        assert sha(canonical(evaluation_payload(block,ready["frozen_digest"])).encode())==worker["evaluation_after_freeze_sha256"]
        check_ready(block,{**ready,"phase":"frozen"})
        log=worker["actual_callback_log"]
        counts=confirm_result(block,ready,worker,log)
        assert counts==worker["actual_label_counts"]
        assert worker["actual_oracle_callbacks"]==len(log)==len(ready["receipts"])
        assert worker["actual_known_callbacks"]==sum(x["status"]=="observed" for x in log)
        assert worker["actual_unknown_callbacks"]==sum(x["status"]=="unknown" for x in log)
        assert worker["actual_paid_cost"]==sum(x["cost"] for x in log)==ready["spent"]==64
        assert evaluation["validation_labels"]==counts["validation_labels"]
        assert evaluation["validation_known_labels"]==counts["validation_known"]
        assert evaluation["final_labels"]==counts["final_labels"]==144
        assert evaluation["final_known_labels"]==counts["final_known"]
        resources=ready["resources"]
        assert not resources["budget_violations"]
        assert resources["per_fit_candidate_ceiling"]==PLAN["query_budget"]["fit_budget_per_fit"]
        for used,ceiling in (("candidate_evaluations","candidate_ceiling"),("candidate_row_evaluations","candidate_row_evaluation_ceiling"),
                             ("training_fits","training_fit_ceiling"),("prediction_evaluations","prediction_evaluation_ceiling"),
                             ("cpu_seconds","cpu_time_ceiling_seconds")):
            assert 0<=resources[used]<=resources[ceiling]
        offers={o["id"]:o for o in block["offers"]};fields={f["name"]:f for f in block["fields"]}
        for task in worker["tasks"]:
            target,horizon=task["target"],task["horizon"];key=f"{target}@{horizon}"
            observed_receipts=[r for r in ready["receipts"] if offers[r["offer_id"]]["target"]==target and
                offers[r["offer_id"]]["target_time"]-offers[r["offer_id"]]["anchor_time"]==horizon]
            labels=[block["oracle"][r["offer_id"]] for r in observed_receipts if r["status"]=="observed"]
            assert task["training_attempts"]==len(observed_receipts)
            assert task["training_known"]==len(labels)==task["same_paid_linear"]["training_known_labels"]
            mu=mean(labels);variance=mean([(v-mu)**2 for v in labels]) if labels else 0.
            scale=max(fields[target]["resolution"],math.sqrt(variance))
            assert close(scale,task["train_scale"])
            # Validation is nomination-only and a veto, never a new selection.
            nominated=task["contract_id"] in ready["nominations"];val=task["validation"]
            assert nominated==(val is not None)
            chosen=bool(nominated and val["beats_baselines"])
            assert task["admission"]==("admitted" if chosen else "rejected" if nominated else "not_nominated")
            for split,score in (("validation",val),("final",task["final"])):
                if score is None:continue
                cases=block[split][key];visible=[c for c in cases if c["target_value"] is not None]
                n=len(visible);assert score["cases"]==len(cases) and score["observed"]==n and score["missing"]==len(cases)-n
                sufficient=n>=max(2,math.ceil(.75*len(cases)))
                assert score["sufficient_observations"]==sufficient
                expected_mean=mean([(c["target_value"]-mu)**2 for c in visible]) if mu is not None else None
                assert close(score["mean_mse"],expected_mean)
                if score["persistence_mse"] is not None:
                    assert horizon==1
                    # Matching prior same-variable field is selected by the
                    # implementation's explicit alias contract. Its actual
                    # comparator error must agree with one eligible field.
                    names=set(dict(visible[0]["features"])) if visible else set()
                    aliases=[name for name in names if name==target or (
                        fields[target]["alias_group"] is not None and fields[name]["alias_group"]==fields[target]["alias_group"])]
                    assert any(close(score["persistence_mse"],mean([(c["target_value"]-dict(c["features"])[name])**2 for c in visible])) for name in aliases)
                comparators=[v for v in (score["mean_mse"],score["persistence_mse"]) if v is not None]
                best=min(comparators) if comparators else None
                assert close(score["best_comparator_mse"],best)
                beats=bool(sufficient and score["model_mse"] is not None and best is not None and best>0 and score["model_mse"]<=.8*best)
                assert score["beats_baselines"]==beats
                expected_status="insufficient_observations" if not sufficient else ("prediction_failed" if score["selected_mse"] is None else "sufficient")
                assert score["coverage_status"]==expected_status
                if not sufficient:assert score["selected_mse"] is None and score["selected_normalized_mse"] is None
                if score["selected_mse"] is not None:
                    assert close(score["selected_normalized_mse"],score["selected_mse"]/scale**2)
                    assert score["selected_predictions"]==n
                    assert close(score["observed_selected_mse"],score["selected_mse"])
                if split=="final" and not chosen:
                    assert score["model_mse"] is None and score["model_predictions"]==0
            final=task["final"]
            assert task["effective_discovery"]==bool(chosen and final["beats_baselines"])
            assert close(task["selected_nrmse_or_penalty"],penalty(final,scale))
            assert close(task["discovery_nrmse_or_penalty"],math.sqrt(final["model_mse"])/scale if task["effective_discovery"] else 10.)
            linear=task["same_paid_linear"]
            assert linear["final_observed"]==final["observed"] and linear["coverage_sufficient"]==final["sufficient_observations"]
            expected_linear=linear["descriptive_observed_subset_nrmse"] if (linear["coverage_sufficient"] and
                linear["actual_predictions"]==linear["final_observed"] and linear["descriptive_observed_subset_nrmse"] is not None) else 10.
            assert close(linear["nrmse_or_penalty"],expected_linear)
        tasks=worker["tasks"]
        assert evaluation["effective_discoveries"]==sum(t["effective_discovery"] for t in tasks)
        assert evaluation["admitted_contracts"]==sum(t["admission"]=="admitted" for t in tasks)
        assert evaluation["nominated_contracts"]==len(ready["nominations"])
        assert evaluation["insufficient_coverage_contracts"]==sum(t["final"]["coverage_status"]=="insufficient_observations" for t in tasks)
        assert evaluation["prediction_failure_contracts"]==sum(t["final"]["coverage_status"]=="prediction_failed" for t in tasks)
        losses=[t["final"]["selected_normalized_mse"] for t in tasks if t["final"]["selected_normalized_mse"] is not None]
        assert len(losses)==evaluation["nonabstained_contracts"]
        assert len(tasks)-len(losses)==evaluation["abstained_contracts"]
        assert close(evaluation["normalized_mse_on_nonabstained_contracts"],mean(losses))
    summary=summarize(records)
    assert canonical(summary)==canonical(result["summary"])
    assert summary["net_gain_gate"] is False and summary["prediction_gate"] is False and summary["discovery_gate"] is False
    assert summary["budget_gate"] and summary["resource_gate"]
    assert summary["domain_noninferiority_violations"]==PLAN["domains"]
    return {"verified":True,"report_sha256":REPORT_SHA,"counts":result["corpus_counts"],"sessions":len(records),
            "scored_contracts":sum(len(w["tasks"]) for w in records),
            "actual_paid_cost":sum(w["actual_paid_cost"] for w in records),
            "actual_final_cases":sum(w["actual_label_counts"]["final_labels"] for w in records),
            "effective_discoveries":{a:m["overall"]["effective_discoveries"] for a,m in summary["arms"].items()},
            "admission_counts":dict(Counter(t["admission"] for w in records for t in w["tasks"])),
            "final_coverage_counts":dict(Counter(t["final"]["coverage_status"] for w in records for t in w["tasks"])),
            "net_gain_gate":summary["net_gain_gate"],"domain_noninferiority_violations":summary["domain_noninferiority_violations"]}
if __name__=="__main__":print(json.dumps(verify(),ensure_ascii=False,sort_keys=True,indent=2))
