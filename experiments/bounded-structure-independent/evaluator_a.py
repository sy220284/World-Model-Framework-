"""Independent A scoring and worker isolation. No model is loaded in this parent."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
from statistics import fmean
import subprocess
import sys
import tempfile
from time import perf_counter
from collections import Counter

from corpus_a import PLAN,canonical,assert_isolated
from scoring import score,scale_of

ROOT=Path(__file__).resolve().parent
FILES=("protocol-a.json","corpus_a.py","corpus-a.json","binding-rules.json","scoring.py","worker_a.py","evaluator_a.py")
WORKER_FILES=("protocol-a.json","scoring.py","worker_a.py")
UNCHANGED={"protocol-a.json":"d92d87715f8bf211d1a700d2ed731fb6bc2b2eabbdead964ce6af0a84ce45ab4",
 "corpus_a.py":"a92803166ba364da8a0629dc809254ceb613f46f958a13f99ad33cc358762e37",
 "corpus-a.json":"41a24f4f6fe62d7b75d3b203fedb26f93a9f7b979bde5cc41ffbe8ab6deefcaa"}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def payload_for(batch,arm):
    out=copy.deepcopy(batch)
    for t in out["tasks"]:
        t["splits"]["blind"]=[{k:r[k] for k in ("id","episode","features")} for r in t["splits"]["blind"]]
    return {"batch":out,"arm":arm}

def finalize(batch,arm,result,reason,observed,payload_hash):
    if result is None:
        result={"batch_id":batch["id"],"seed":batch["seed"],"arm":arm,"tasks":[],"worker_error":reason}
    actual={t["id"]:t for t in result["tasks"]}
    tasks=[]
    for t in batch["tasks"]:
        r=actual.get(t["id"],{"id":t["id"],"domain":t["domain"],"stratum":t["stratum"],
                              "admitted":False,"status":"worker_failed","error":reason or "missing task output"})
        labels=[x["target"] for x in t["splits"]["blind"]]
        scale=scale_of([x["target"] for x in t["splits"]["train"]])
        predictions=r.pop("predictions",[])
        r["descriptive_candidate_score"]=score(labels,predictions,scale)
        r["admission_penalized_score"]=score(labels,predictions,scale,bool(r.get("admitted")))
        r["blind_passed"]=r["admission_penalized_score"]["passes_error_threshold"]
        r["train_scale"]=scale
        if arm in ("fixed","bounded-structure"):
            # Legacy fixed's per-candidate cap makes 256*64 its upper bound;
            # all actual row work must also lie within that theoretical limit.
            bad=bool(r.get("budget_violation") or (r.get("trials") or 0)>256 or
                     (r.get("node_row_cost") or 0)>16384*len(t["splits"]["train"]))
            if bad:
                r["budget_violation"]=True;r["admitted"]=False;r["blind_passed"]=False
                r["admission_penalized_score"]=score(labels,predictions,scale,False)
        tasks.append(r)
    result["tasks"]=tasks;result["worker_resources"]=observed;result["blind_input_payload_sha256"]=payload_hash
    return result

def failure(t):
    if t["blind_passed"]:return "passed"
    if t["status"]=="worker_failed":return "worker_failed"
    if t.get("budget_violation"):return "budget_violation"
    if t.get("error"):return "execution_error"
    if t.get("train_loss") is None:return "missing_candidate"
    if t["train_loss"]>1e-8:return "training_underfit"
    if t.get("validation_loss") is None or t["validation_loss"]>1e-8:return "independent_validation_rejected"
    return "blind_failure"

def metric(tasks):
    return {"tasks":len(tasks),"passes":sum(t["blind_passed"] for t in tasks),
       "pass_rate":fmean(bool(t["blind_passed"]) for t in tasks),
       "admitted":sum(bool(t.get("admitted")) for t in tasks),
       "admission_rate":fmean(bool(t.get("admitted")) for t in tasks),
       "penalty_nrmse":fmean(t["admission_penalized_score"]["nrmse"] for t in tasks),
       "descriptive_actual_nrmse":fmean(t["descriptive_candidate_score"]["nrmse"] for t in tasks),
       "failure_categories":dict(Counter(failure(t) for t in tasks)),
       "admission_failed_targets":sum(t["admission_penalized_score"]["failed_targets"] for t in tasks),
       "descriptive_failed_targets":sum(t["descriptive_candidate_score"]["failed_targets"] for t in tasks),
       "candidate_scores":sum(t.get("trials") or 0 for t in tasks),
       "expanded_nodes_reported":sum(t.get("expanded_nodes") or 0 for t in tasks),
       "candidate_row_work":sum(t.get("row_evaluations") or 0 for t in tasks),
       "node_row_work":sum(t.get("node_row_cost") or 0 for t in tasks),
       "budget_violations":sum(bool(t.get("budget_violation")) for t in tasks)}

def summarize(results):
    arms={}
    for arm in PLAN["arms"]:
        bs=[x for x in results if x["arm"]==arm]
        ts=[t for b in bs for t in b["tasks"]]
        arms[arm]={"overall":metric(ts),
          "by_domain":{d:metric([t for t in ts if t["domain"]==d]) for d in PLAN["domains"]},
          "by_stratum":{s:metric([t for t in ts if t["stratum"]==s]) for s in PLAN["strata"]},
          "actual_cpu_seconds":sum(b["worker_resources"]["cpu_seconds"] for b in bs),
          "actual_wall_seconds":sum(b["worker_resources"]["wall_seconds"] for b in bs),
          "worker_failures":sum("worker_error" in b for b in bs)}
    old,new=arms["fixed"],arms["bounded-structure"]
    gain=new["overall"]["pass_rate"]-old["overall"]["pass_rate"]
    def ratio_gain(key):
        a,b=old["overall"][key],new["overall"][key]
        return (a-b)/max(1e-12,a)
    penalty=ratio_gain("penalty_nrmse");partial=ratio_gain("descriptive_actual_nrmse")
    quality=(gain>=.10 and penalty>=.05 and partial>=.10)
    floor=[]
    for group,keys in (("by_domain",PLAN["domains"]),("by_stratum",PLAN["strata"])):
        for k in keys:
            x,y=old[group][k],new[group][k]
            if y["pass_rate"]<x["pass_rate"]-.02 or y["descriptive_actual_nrmse"]>x["descriptive_actual_nrmse"]+max(.02,.05*x["descriptive_actual_nrmse"]):
                floor.append({"group":group,"key":k})
    cpu=new["actual_cpu_seconds"]/max(1e-12,old["actual_cpu_seconds"])
    wall=new["actual_wall_seconds"]/max(1e-12,old["actual_wall_seconds"])
    budget=not any(arms[x]["overall"]["budget_violations"] for x in ("fixed","bounded-structure"))
    stat=min(("training-mean","raw-linear-ridge","quadratic-ridge"),key=lambda a:arms[a]["overall"]["descriptive_actual_nrmse"])
    # Every task retains a paired seed/domain/stratum score; no aggregate hides
    # a domain-specific result or uses only the newly admitted subset.
    legacy={t["id"]:t for b in results if b["arm"]=="fixed" for t in b["tasks"]}
    pairs=[]
    for b in results:
        if b["arm"]!="bounded-structure":continue
        for t in b["tasks"]:
            orig=legacy[t["id"]]
            pairs.append({"seed":b["seed"],"task_id":t["id"],"domain":t["domain"],"stratum":t["stratum"],
                          "fixed_pass":orig["blind_passed"],"bounded_pass":t["blind_passed"],
                          "actual_nrmse_delta":t["descriptive_candidate_score"]["nrmse"]-orig["descriptive_candidate_score"]["nrmse"]})
    return {"arms":arms,"paired_tasks":pairs,"pass_rate_delta":gain,"penalty_improvement_fraction":penalty,
            "actual_candidate_improvement_fraction":partial,"quality_gate":quality,"noninferiority_violations":floor,
            "cpu_ratio":cpu,"wall_ratio":wall,"cost_gate":cpu<=1.15 and wall<=1.15,"budget_gate":budget,
            "strongest_statistical_comparator":stat,"strongest_statistical_actual_nrmse":arms[stat]["overall"]["descriptive_actual_nrmse"],
            "net_gain_gate":quality and not floor and cpu<=1.15 and wall<=1.15 and budget}

def source_check(repo,head,tree):
    def git(*args):return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
    if git("rev-parse","HEAD")!=head or git("rev-parse","HEAD^{tree}")!=tree or git("status","--porcelain"):
        raise ValueError("implementation is not the exact clean frozen source")

def write_new(path,value):
    with path.open("x",encoding="utf8") as f:f.write(canonical(value)+"\n")

def execute(repo,head,tree,out):
    source_check(repo,head,tree)
    hashes={f:sha(ROOT/f) for f in FILES}
    if any(hashes[k]!=v for k,v in UNCHANGED.items()):raise ValueError("frozen A inputs changed")
    manifest=json.loads((ROOT/"frozen-manifest-a.json").read_text())
    if manifest["implementation_head"]!=head or manifest["implementation_tree"]!=tree or manifest["files"]!=hashes:
        raise ValueError("frozen A binding mismatch")
    corpus=json.loads((ROOT/"corpus-a.json").read_text());counts=assert_isolated(corpus)
    if out.exists():raise FileExistsError(out)
    jobs=[(b,arm) for b in corpus["batches"] for arm in PLAN["arms"]]
    random.Random(28109).shuffle(jobs)
    results=[]
    with tempfile.TemporaryDirectory(prefix="independent-a-workers-") as td:
        bundle=Path(td)
        for f in WORKER_FILES:shutil.copyfile(ROOT/f,bundle/f)
        assert not (bundle/"corpus_a.py").exists() and not (bundle/"corpus-a.json").exists()
        for i,(b,arm) in enumerate(jobs):
            source_check(repo,head,tree)
            payload=canonical(payload_for(b,arm))
            env=os.environ.copy();env["PYTHONPATH"]=str(repo);env["PYTHONDONTWRITEBYTECODE"]="1"
            started=perf_counter();r0=resource.getrusage(resource.RUSAGE_CHILDREN)
            raw=None;reason=None
            try:
                p=subprocess.run([sys.executable,"-B",str(bundle/"worker_a.py")],cwd=bundle,env=env,input=payload,
                                 capture_output=True,text=True,timeout=240)
                if p.returncode:reason="worker exit "+str(p.returncode)+": "+p.stderr[-800:]
                else:raw=json.loads(p.stdout)
            except (subprocess.TimeoutExpired,ValueError) as exc:reason=f"worker {type(exc).__name__}"
            r1=resource.getrusage(resource.RUSAGE_CHILDREN)
            observed={"cpu_seconds":(r1.ru_utime-r0.ru_utime)+(r1.ru_stime-r0.ru_stime),
                      "wall_seconds":perf_counter()-started,"observed_children_peak_rss_kib":r1.ru_maxrss}
            record=finalize(b,arm,raw,reason,observed,hashlib.sha256(payload.encode()).hexdigest())
            results.append(record);write_new(out.parent/f"{out.stem}-batch-{i+1}.json",record)
            print(canonical({"batch":i+1,"seed_batch":b["id"],"arm":arm,"worker_error":reason,
                  "passes":sum(t["blind_passed"] for t in record["tasks"]),
                  "cpu":observed["cpu_seconds"],"wall":observed["wall_seconds"]}),flush=True)
    source_check(repo,head,tree)
    if hashes!={f:sha(ROOT/f) for f in FILES}:raise ValueError("frozen A files changed during evaluation")
    report={"study":"A","implementation_head":head,"implementation_tree":tree,"frozen_files":hashes,
           "corpus_counts":counts,"worker_results":results,"summary":summarize(results),
           "worker_isolation":"No corpus generator or final labels in workers. All rejected actual candidate predictions were scored separately from admission; final labels only scored by independent parent.",
           "limitations":"8-seed synthetic exploratory paired comparison; not broad causal or universal evidence. Timing measured on shared host."}
    write_new(out,report)
    print(canonical({"report_sha256":sha(out),"summary":{k:v for k,v in report["summary"].items() if k!="paired_tasks"}}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--head",required=True)
    p.add_argument("--tree",required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    execute(a.repo.resolve(),a.head,a.tree,a.out.resolve())
