"""Check the archived report, frozen inputs and decision accounting without YWM.

Uses only the standard library and synthetic corpus generator. This validates
reproducibility and reported counts/metrics, not new model performance. To
repeat training and forecasts, use evaluator.py against the frozen source.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from corpus import make_corpus, canonical, assert_isolated, window_samples
from evaluator import ARMS, arm_summary, decisions, secondary_summary

ROOT=Path(__file__).resolve().parent
ORIGINAL_REPORT="06db432441ef98c54e5d8d797e6dc98046c7f12398cf124a53af9f20f57c8cde"

def sha(value):
    return hashlib.sha256(value).hexdigest()

def verify():
    manifest=json.loads((ROOT/"frozen_manifest.json").read_text())
    corpus=make_corpus()
    for name,expected in manifest["files"].items():
        payload=(canonical(corpus)+"\n").encode() if name=="corpus.json" else (ROOT/name).read_bytes()
        assert sha(payload)==expected, f"frozen file checksum mismatch: {name}"
    report_bytes=gzip.decompress((ROOT/"sealed-report.json.gz").read_bytes())
    assert sha(report_bytes)==ORIGINAL_REPORT,"original report checksum mismatch"
    report=json.loads(report_bytes)
    assert report["implementation_head"]==manifest["implementation_head"]
    assert report["frozen_files"]==manifest["files"]
    assert report["corpus_counts"]==assert_isolated(corpus)
    assert report["batch_count"]==len(corpus["batches"])==len(report["results"])==6
    assert report["worker_failures"]==0
    assert all(b["model_unchanged_after_evaluation"] for b in report["results"])
    by_id={b["batch_id"]:b for b in corpus["batches"]}
    def metric(m,episodes,penalty_only=False):
        rows=window_samples(episodes,"blind")
        visible=sum(sum(r["future_mask"]) for r in rows)
        assert m["observable_targets"]==visible
        assert m["episode_count"]==len(episodes)==len(m["episode_nrmse"])
        assert math.isclose(m["nrmse"],fmean(m["episode_nrmse"].values()),abs_tol=1e-12)
        assert m["passed_episodes"]==sum(n<=.65 for n in m["episode_nrmse"].values())
        assert 0<=m["failed_targets"]<=visible
        if penalty_only:
            assert m["nrmse"]==10 and m["failed_targets"]==visible
            assert all(v==10 for v in m["episode_nrmse"].values())
    for b in report["results"]:
        source=by_id[b["batch_id"]]
        unavailable=b["pretrain"]["status"]!="accepted"
        for arm,a in b["arms"].items():
            failure=unavailable and arm in ("latent","raw+latent","encoder-direct")
            for k in ("clean_test","missing_test"):
                metric(a["source"][k],source["source"][k],failure)
            for i,shift in enumerate(a["shift"]):
                for outcome in shift.values():
                    metric(outcome["metrics"],source["shift"][i]["test"],failure)
        # The actual API evaluates a designated visible scalar target.
        target_name="on_hand" if b["domain"]=="inventory" else "edges"
        target_idx=source["fields"].index(target_name)
        for result in b["secondary_transfer"]:
            rows=window_samples(source["shift"][result["shift"]]["test"],"blind")
            observed=sum(r["future_mask"][target_idx] for r in rows)
            assert result["observed_test"]==observed
            for a in result["arms"].values():
                assert a["metrics"]["observable_targets"]==observed
                if unavailable:
                    assert a["metrics"]["failed_targets"]==observed
                    assert a["metrics"]["nrmse"]==10
    recomputed={arm:arm_summary(report["results"],arm) for arm in ARMS}
    assert recomputed==report["arms"]
    assert decisions(report["results"],recomputed)==report["primary_decisions"]
    assert secondary_summary(report["results"])==report["secondary_summary"]
    assert report["primary_decisions"]["latent"]["net_gain_gate"] is False
    assert report["primary_decisions"]["raw+latent"]["net_gain_gate"] is False
    keys=set()
    def walk(value):
        if isinstance(value,dict):
            for key,other in value.items():
                keys.add(key);walk(other)
        elif isinstance(value,list):
            for other in value:walk(other)
    walk(report)
    assert not keys & {"context","future","target_values","predictions","latent_vectors",
                       "encoder_weights","predictor_weights","raw_labels","observation_values","readout"}
    return {"verified":True,"frozen_head":manifest["implementation_head"],
            "report_sha256":ORIGINAL_REPORT,"counts":report["corpus_counts"],
            "worker_failures":report["worker_failures"],
            "representation_admitted":sum(x=="accepted" for x in report["actual_training_admission"].values()),
            "net_gain":False,
            "source_nrmse":{arm:m["source_nrmse"] for arm,m in recomputed.items()},
            "shift_early_nrmse":{arm:m["early_transfer_nrmse"] for arm,m in recomputed.items() if "early_transfer_nrmse" in m}}

if __name__=="__main__":
    print(json.dumps(verify(),sort_keys=True,ensure_ascii=False,indent=2))
