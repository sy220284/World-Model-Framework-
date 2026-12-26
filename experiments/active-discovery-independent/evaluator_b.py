"""Independent B two-message orchestration and all-contract scoring."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import select
import shutil
from statistics import fmean
import subprocess
import sys
import tempfile
from time import perf_counter

from corpus_b import PLAN,canonical,assert_isolated,advertised_measurements

ROOT=Path(__file__).resolve().parent
FILES=("protocol-b.json","corpus_b.py","corpus-b.json","b-reseal-note.json","binding-rules.json",
       "scoring.py","worker_b.py","evaluator_b.py")
WORKER_FILES=("protocol-b.json","scoring.py","worker_b.py")
UNCHANGED={"protocol-b.json":"874445673e46d314d3ce89c27666be5151db930f00fe569618dbd1015a0ac1e3",
 "corpus_b.py":"4bce65e768976a8e7a291484ba078f420c0dd9790eda1377ba71aa75f282364e",
 "corpus-b.json":"826e1280c562add1b5724ebe1d32d556d51e90b61bc5081bf068988fdd071427",
 "b-reseal-note.json":"115672c73edb52d39b565b49595f39f305f16003ae6c4d46985c475c3b3414a1"}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def digest_text(s):return hashlib.sha256(s.encode()).hexdigest()

def learning_payload(block,arm):
    return {k:block[k] for k in ("id","seed","domain","fields","offers","oracle")}|{"arm":arm}

def evaluation_payload(block,frozen_digest):
    return {"expected_digest":frozen_digest,"expected_fields":block["fields"],"expected_offers":block["offers"],
            "validation":block["validation"],"final":block["final"]}

def check_ready(block,ready):
    if ready.get("phase")!="frozen":raise ValueError(ready.get("error","worker did not freeze"))
    expected={(c["target"],c["horizon"]) for c in advertised_measurements(block["fields"])}
    actual={(c["target"],c["horizon"]) for c in ready["eligible_contracts"]}
    if actual!=expected or len(ready["eligible_contracts"])!=len(expected):raise ValueError("contracts not derived from declared metadata")
    ids={c["id"] for c in ready["eligible_contracts"]}
    if len(set(ready["nominations"]))!=len(ready["nominations"]) or len(ready["nominations"])>2 or not set(ready["nominations"])<=ids:
        raise ValueError("invalid frozen nomination set")
    offers={o["id"]:o for o in block["offers"]};seen=set();spent=0
    for r in ready["receipts"]:
        key=r["offer_id"]
        if key in seen or key not in offers:raise ValueError("unknown/repeated paid offer")
        seen.add(key)
        expected_status="unknown" if block["oracle"][key] is None else "observed"
        if r["status"]!=expected_status or r["cost"]!=offers[key]["cost"] or r["episode"]!=offers[key]["episode"]:
            raise ValueError("query receipt differs from independent observed oracle")
        spent+=r["cost"]
    if spent!=ready["spent"] or spent>64 or ready["budget"]!=64:raise ValueError("query budget/receipt mismatch")
    if len(ready["frozen_digest"])!=64:raise ValueError("invalid frozen digest length")
    return True

def confirm_result(block,ready,result,log):
    if result["frozen_digest"]!=ready["frozen_digest"] or not result["unchanged_after_evaluation"]:
        raise ValueError("actual evaluation changed frozen state")
    expected={c["id"]:(c["target"],c["horizon"]) for c in ready["eligible_contracts"]}
    found={t["contract_id"]:(t["target"],t["horizon"]) for t in result["tasks"]}
    if expected!=found or len(result["tasks"])!=len(expected):raise ValueError("missing/duplicate final contract result")
    before=ready["receipts"]
    log_tuples=[(x["offer_id"],x["cost"],x["status"]) for x in log]
    receipt_tuples=[(x["offer_id"],x["cost"],x["status"]) for x in before]
    if log_tuples!=receipt_tuples:raise ValueError("charged callback log differs from immutable receipt")
    labels=result["label_requests"]
    if set(labels["validation"])!=set(ready["nominations"]) or set(labels["final"])!=set(expected):
        raise ValueError("label providers did not follow frozen nomination and all-contract rules")
    counts={}
    for split,maximum in (("validation",8),("final",24)):
        used=0;known=0
        for cid,v in labels[split].items():
            name,horizon=expected[cid];rows=block[split][f"{name}@{horizon}"]
            if v["cases"]!=maximum or v["observed"]!=sum(r["target_value"] is not None for r in rows):
                raise ValueError("actual evaluated label count differs from independent split")
            used+=v["cases"];known+=v["observed"]
        counts[split+"_labels"]=used;counts[split+"_known"]=known
    if counts["validation_labels"]>16 or counts["final_labels"]!=24*len(expected):
        raise ValueError("validation reservation/final budget failed")
    return counts

def read_log(path):
    if not path.exists():return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def worker(bundle,repo,block,arm,log):
    payload=canonical(learning_payload(block,arm))
    env=os.environ.copy();env["PYTHONPATH"]=str(repo);env["PYTHONDONTWRITEBYTECODE"]="1"
    started=perf_counter();usage0=resource.getrusage(resource.RUSAGE_CHILDREN)
    ready=None;result=None;reason=None;evaluation_sha=None;label_counts={}
    process=subprocess.Popen([sys.executable,"-B",str(bundle/"worker_b.py"),str(log)],cwd=bundle,env=env,
                             stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        process.stdin.write(payload+"\n");process.stdin.flush()
        # Read only the first public immutable-freeze message. The parent has
        # not sent any eval payload bytes at this point.
        if not select.select([process.stdout],[],[],120)[0]:
            raise subprocess.TimeoutExpired("learning freeze",120)
        line=process.stdout.readline()
        ready=json.loads(line)
        check_ready(block,ready)
        eval_data=canonical(evaluation_payload(block,ready["frozen_digest"]))
        evaluation_sha=digest_text(eval_data)
        process.stdin.write(eval_data+"\n");process.stdin.flush()
        process.stdin.close();process.stdin=None
        output,errors=process.communicate(timeout=max(.1,120-(perf_counter()-started)))
        message=json.loads(output.strip())
        if process.returncode!=0 or message.get("phase")!="evaluated":
            raise ValueError(message.get("error","worker evaluation failed"))
        result=message["result"]
        label_counts=confirm_result(block,ready,result,read_log(log))
    except (ValueError,TypeError,KeyError,subprocess.TimeoutExpired,BrokenPipeError) as exc:
        reason=f"{type(exc).__name__}: {exc}"
        if process.poll() is None:process.kill()
        process.communicate()
        result=None
    usage1=resource.getrusage(resource.RUSAGE_CHILDREN)
    observed={"cpu_seconds":(usage1.ru_utime-usage0.ru_utime)+(usage1.ru_stime-usage0.ru_stime),
              "wall_seconds":perf_counter()-started,"observed_children_peak_rss_kib":usage1.ru_maxrss}
    if result is None:
        contracts=advertised_measurements(block["fields"])
        result={"status":"worker_failed","worker_error":reason,"freeze":ready or {},
            "tasks":[{"target":c["target"],"horizon":c["horizon"],"admission":"worker_failed",
                "effective_discovery":False,"selected_nrmse_or_penalty":10.,"discovery_nrmse_or_penalty":10.,
                "same_paid_linear":{"nrmse_or_penalty":10.},"final":{}} for c in contracts]}
    else:result["status"]="completed"
    log_rows=read_log(log)
    result.update({"block_id":block["id"],"domain":block["domain"],"seed":block["seed"],"arm":arm,
          "observed_resources":observed,"actual_oracle_callbacks":len(log_rows),
          "actual_paid_cost":sum(x["cost"] for x in log_rows),
          "actual_unknown_callbacks":sum(x["status"]=="unknown" for x in log_rows),
          "actual_known_callbacks":sum(x["status"]=="observed" for x in log_rows),
          "actual_callback_log":log_rows,"actual_label_counts":label_counts,
          "initial_payload_sha256":digest_text(payload),"evaluation_after_freeze_sha256":evaluation_sha})
    return result

def aggregate(sessions):
    tasks=[t for s in sessions for t in s["tasks"]]
    requested=[s for s in sessions if s["status"]=="completed"]
    return {"sessions":len(sessions),"completed":len(requested),"worker_failures":len(sessions)-len(requested),
          "eligible_contracts":len(tasks),"effective_discoveries":sum(t["effective_discovery"] for t in tasks),
          "effective_rate":fmean(bool(t["effective_discovery"]) for t in tasks),
          "admitted":sum(t["admission"]=="admitted" for t in tasks),
          "nominated":sum(t["admission"] in ("admitted","rejected") for t in tasks),
          "all_contract_selected_penalty_nrmse":fmean(t["selected_nrmse_or_penalty"] for t in tasks),
          "discovery_penalty_nrmse":fmean(t["discovery_nrmse_or_penalty"] for t in tasks),
          "same_paid_linear_penalty_nrmse":fmean(t["same_paid_linear"]["nrmse_or_penalty"] for t in tasks),
          "covered_complete_prediction_contracts":sum(t["selected_nrmse_or_penalty"]!=10. or (
              t.get("final",{}).get("sufficient_observations") and t.get("final",{}).get("selected_predictions")==t.get("final",{}).get("observed")) for t in tasks),
          "actual_learning_cost":sum(x["actual_paid_cost"] for x in sessions),
          "actual_learning_observations":sum(x["actual_oracle_callbacks"] for x in sessions),
          "actual_unknown_queries":sum(x["actual_unknown_callbacks"] for x in sessions),
          "actual_known_queries":sum(x["actual_known_callbacks"] for x in sessions),
          "reserved_learning_capacity":64*len(sessions),"reserved_validation_capacity":16*len(sessions),
          "actual_validation_labels":sum(x["actual_label_counts"].get("validation_labels",0) for x in sessions),
          "actual_validation_known":sum(x["actual_label_counts"].get("validation_known",0) for x in sessions),
          "actual_final_cases":sum(x["actual_label_counts"].get("final_labels",0) for x in sessions),
          "actual_final_known":sum(x["actual_label_counts"].get("final_known",0) for x in sessions),
          "budget_violation_sessions":sum(bool(s.get("freeze",{}).get("resources",{}).get("budget_violations")) or s["actual_paid_cost"]>64 for s in sessions),
          "actual_candidate_evaluations":sum(s.get("freeze",{}).get("resources",{}).get("candidate_evaluations",0) for s in sessions),
          "actual_training_fits":sum(s.get("freeze",{}).get("resources",{}).get("training_fits",0) for s in sessions),
          "actual_committee_fits":sum(s.get("freeze",{}).get("resources",{}).get("committee_fits",0) for s in sessions),
          "actual_predictor_evaluations":sum(s.get("freeze",{}).get("resources",{}).get("prediction_evaluations",0) for s in sessions),
          "actual_worker_cpu_seconds":sum(x["observed_resources"]["cpu_seconds"] for x in sessions),
          "actual_worker_wall_seconds":sum(x["observed_resources"]["wall_seconds"] for x in sessions),
          "algorithm_acquisition_cpu_seconds":sum(x.get("freeze",{}).get("acquisition_wall_cpu",{}).get("cpu_seconds",0.) for x in sessions),
          "actual_eval_cpu_seconds":sum(x.get("evaluation_actual_cost",{}).get("cpu_seconds",0.) for x in sessions),
          "same_paid_linear_cpu_seconds":sum(x.get("same_paid_linear_actual_cost",{}).get("cpu_seconds",0.) for x in sessions)}

def summarize(results):
    arms={}
    for arm in PLAN["arms"]:
        sessions=[x for x in results if x["arm"]==arm]
        arms[arm]={"overall":aggregate(sessions),
                   "per_domain":{d:aggregate([x for x in sessions if x["domain"]==d]) for d in PLAN["domains"]}}
    random_arm,active=arms["random-random"]["overall"],arms["active-random"]["overall"]
    effect=active["effective_rate"]-random_arm["effective_rate"]
    gain=random_arm["all_contract_selected_penalty_nrmse"]-active["all_contract_selected_penalty_nrmse"]
    floor=[d for d in PLAN["domains"] if arms["active-random"]["per_domain"][d]["effective_rate"]<
                   arms["random-random"]["per_domain"][d]["effective_rate"]-.02]
    cpu=active["actual_worker_cpu_seconds"]/max(1e-12,random_arm["actual_worker_cpu_seconds"])
    wall=active["actual_worker_wall_seconds"]/max(1e-12,random_arm["actual_worker_wall_seconds"])
    budget=random_arm["budget_violation_sessions"]==0 and active["budget_violation_sessions"]==0
    comparisons={}
    baseline={s["block_id"]:s for s in results if s["arm"]=="random-random"}
    for arm in ("active-random","random-active","active-active"):
        pairs=[]
        for s in results:
            if s["arm"]!=arm:continue
            base=baseline[s["block_id"]]
            x=aggregate([s]);y=aggregate([base])
            pairs.append({"block_id":s["block_id"],"seed":s["seed"],"domain":s["domain"],
                "effective_discovery_delta":x["effective_discoveries"]-y["effective_discoveries"],
                "selected_penalty_nrmse_delta":x["all_contract_selected_penalty_nrmse"]-y["all_contract_selected_penalty_nrmse"],
                "learning_cost_delta":x["actual_learning_cost"]-y["actual_learning_cost"]})
        comparisons[arm]=pairs
    return {"arms":arms,"paired_block_comparisons":comparisons,"primary_discovery_delta":effect,
            "primary_selected_nrmse_improvement":gain,"domain_noninferiority_violations":floor,
            "budget_gate":budget,"resource_ratio_cpu":cpu,"resource_ratio_wall":wall,
            "discovery_gate":effect>=.10,"prediction_gate":gain>=.05,"resource_gate":cpu<=1.15 and wall<=1.15,
            "net_gain_gate":effect>=.10 and gain>=.05 and not floor and budget and cpu<=1.15 and wall<=1.15}

def source_check(repo,head,tree):
    def git(*args):return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
    if git("rev-parse","HEAD")!=head or git("rev-parse","HEAD^{tree}")!=tree or git("status","--porcelain"):
        raise ValueError("implementation is not the exact clean frozen source")

def write_new(path,value):
    with path.open("x",encoding="utf8") as f:f.write(canonical(value)+"\n")

def execute(repo,head,tree,out):
    source_check(repo,head,tree)
    hashes={f:sha(ROOT/f) for f in FILES}
    if any(hashes[k]!=v for k,v in UNCHANGED.items()):raise ValueError("frozen B inputs changed")
    manifest=json.loads((ROOT/"frozen-manifest-b.json").read_text())
    if manifest["implementation_head"]!=head or manifest["implementation_tree"]!=tree or manifest["files"]!=hashes:
        raise ValueError("frozen B binding mismatch")
    corpus=json.loads((ROOT/"corpus-b.json").read_text());counts=assert_isolated(corpus)
    if out.exists():raise FileExistsError(out)
    jobs=[(b,arm) for b in corpus["blocks"] for arm in PLAN["arms"]]
    random.Random(37109).shuffle(jobs)
    results=[]
    with tempfile.TemporaryDirectory(prefix="independent-b-workers-") as td:
        bundle=Path(td)
        for f in WORKER_FILES:shutil.copyfile(ROOT/f,bundle/f)
        assert not (bundle/"corpus_b.py").exists() and not (bundle/"corpus-b.json").exists()
        for i,(b,arm) in enumerate(jobs):
            source_check(repo,head,tree)
            record=worker(bundle,repo,b,arm,bundle/f"oracle-log-{i+1}.jsonl")
            results.append(record);write_new(out.parent/f"{out.stem}-session-{i+1}.json",record)
            print(canonical({"session":i+1,"block_id":b["id"],"domain":b["domain"],"arm":arm,
                 "status":record["status"],"error":record.get("worker_error"),
                 "discoveries":sum(t["effective_discovery"] for t in record["tasks"]),
                 "actual_cost":record["actual_paid_cost"],"cpu":record["observed_resources"]["cpu_seconds"],
                 "wall":record["observed_resources"]["wall_seconds"]}),flush=True)
    source_check(repo,head,tree)
    if hashes!={f:sha(ROOT/f) for f in FILES}:raise ValueError("frozen B files changed during evaluation")
    report={"study":"B","implementation_head":head,"implementation_tree":tree,"frozen_files":hashes,
           "corpus_counts":counts,"worker_results":results,"summary":summarize(results),
           "worker_isolation":"Parent sent actual validation/final data only after receipt of frozen digest; original public metadata and offers supplied to actual integrity gate. Acquisition oracle callbacks and every observed/unknown paid receipt independently checked. Worker bundle contained no formula generator or corpus.",
           "limitations":"8-seed synthetic exploratory comparison; primary active task vs random with same random sampling, committee comparisons secondary only. All eligible contracts and abstentions retained; same-query linear baseline descriptive. Timing on shared host."}
    write_new(out,report)
    print(canonical({"report_sha256":sha(out),"summary":{k:v for k,v in report["summary"].items() if k!="paired_block_comparisons"}}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--head",required=True)
    p.add_argument("--tree",required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    execute(a.repo.resolve(),a.head,a.tree,a.out.resolve())
