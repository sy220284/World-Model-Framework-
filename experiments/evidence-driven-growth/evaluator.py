"""Independent fourth-round scorer and fresh-process orchestration.

The generator and true blind labels remain in this parent process. Workers
run from a temporary bundle containing only public binding logic, protocol,
train/validation labels, input-only blind observations and separately
authorized later learning feedback. No prior-round data is loaded.
"""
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
from statistics import fmean,pstdev
import subprocess
import sys
import tempfile
from time import perf_counter

from corpus import PLAN,canonical,assert_isolated

ROOT=Path(__file__).resolve().parent
FILES=("protocol.json","corpus.py","corpus.json","binding_rules.json","worker_common.py","growth_worker.py","stage_worker.py","evaluator.py")
WORKER_FILES=("protocol.json","binding_rules.json","worker_common.py","growth_worker.py","stage_worker.py")
BASELINE_HASHES={"protocol.json":"6b13e1cf1350ceedec6c94e6267051474a1f1b098dd9bbda466952240484c698",
                 "corpus.py":"0166c9fb7d9bda24ebe1ee173a2ab46dfc4ccaae2e2fd40136095e5c29ce3b4e",
                 "corpus.json":"f38bbe46c1a7286fef7a9aa4edae77a2e3d19a8ee4e772745ce338c7310750c2"}
ARM_NAMES=tuple(PLAN["arms"])

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def input_only(row):
    return {k:copy.deepcopy(row[k]) for k in ("sample_id","episode","features")}

def growth_payload(batch,arm):
    result={"id":batch["id"],"seed":batch["seed"],"generations":[]}
    for tasks in batch["generations"]:
        group=[]
        for task in tasks:
            out=copy.deepcopy({k:v for k,v in task.items() if k!="splits"})
            out["splits"]={k:[input_only(r) for r in rows] if k=="blind" else copy.deepcopy(rows)
                           for k,rows in task["splits"].items()}
            group.append(out)
        result["generations"].append(group)
    return {"batch":result,"arm":arm}

def stage_payload(chain):
    result=copy.deepcopy(chain)
    for step in result["steps"]:
        step["splits"]["blind"]=[input_only(r) for r in step["splits"]["blind"]]
    result["chains"]["blind"]=[input_only(r) for r in result["chains"]["blind"]]
    result["chains"]["negative"]=[input_only(r) for r in result["chains"]["negative"]]
    # Later learning observation is explicitly separate; only its final
    # observed label is needed. Do not pass formula or intermediate truths.
    result["chains"]["feedback"]=[{**input_only(r),"observed_final":r["observed_final"]}
                                  for r in result["chains"]["feedback"]]
    return result

def score(train_targets,final_targets,predictions,admitted):
    scale=pstdev(train_targets)
    if scale<1e-9:scale=1.
    if len(predictions)!=len(final_targets):
        predictions=[None]*len(final_targets)
    penalty=PLAN["scoring"]["failed_target_normalized_abs_penalty"]
    errors=[];abs_errors=[];fails=0
    for y,p in zip(final_targets,predictions,strict=True):
        if not admitted or type(p) not in (int,float) or not math.isfinite(p):
            fails+=1
            error=penalty
        else:
            error=abs(p-y)/scale
            if not math.isfinite(error*error):
                fails+=1;error=penalty
        errors.append(error*error);abs_errors.append(error*scale)
    nrmse=math.sqrt(fmean(errors))
    max_error=max(abs_errors)
    passed=(admitted and not fails and nrmse<=PLAN["scoring"]["pass_nrmse"] and
           max_error<=PLAN["scoring"]["max_abs_relative_to_train_scale"]*max(1.,scale))
    return {"nrmse":nrmse,"max_abs_error":max_error,"train_label_scale":scale,"passed":bool(passed),
            "failed_targets":fails,"observable_targets":len(final_targets)}

def score_task(task,result):
    preds=result.pop("predictions",[])
    admitted=bool(result.get("execution_admitted"))
    result["blind_score"]=score([r["target"] for r in task["splits"]["train"]],
                                  [r["target"] for r in task["splits"]["blind"]],preds,admitted)
    return result

def failed_result(batch,arm,reason):
    return {"batch_id":batch["id"],"seed":batch["seed"],"arm":arm,"tasks":[],"growth":[],
           "module_generation":{},"worker_error":reason,"blind_payload_contains_no_labels":True}

def evaluate_worker(bundle,filename,payload,repo,timeout=240):
    envelope=canonical(payload)
    env=os.environ.copy();env["PYTHONPATH"]=str(repo);env["PYTHONDONTWRITEBYTECODE"]="1"
    started=perf_counter();r0=resource.getrusage(resource.RUSAGE_CHILDREN)
    reason=None;result=None
    try:
        p=subprocess.run([sys.executable,"-B",str(bundle/filename)],input=envelope,
                capture_output=True,text=True,env=env,cwd=bundle,timeout=timeout)
        if p.returncode:reason="worker exit "+str(p.returncode)+": "+p.stderr[-1000:]
        else:result=json.loads(p.stdout)
    except (subprocess.TimeoutExpired,ValueError) as exc:reason=f"worker {type(exc).__name__}"
    r1=resource.getrusage(resource.RUSAGE_CHILDREN)
    observed={"cpu_seconds":(r1.ru_utime-r0.ru_utime)+(r1.ru_stime-r0.ru_stime),
              "wall_seconds":perf_counter()-started,"worker_peak_rss_kib":r1.ru_maxrss}
    return result,reason,observed,hashlib.sha256(envelope.encode()).hexdigest()

def finalize_growth(batch,arm,result,reason,observed,payload_digest):
    if result is None:result=failed_result(batch,arm,reason)
    tasks_by_id={x["task_id"]:x for x in result["tasks"]}
    expected=[x for gen in batch["generations"] for x in gen]
    scored=[]
    for task in expected:
        rec=tasks_by_id.get(task["task_id"],{"task_id":task["task_id"],"domain":task["domain"],
            "generation":task["generation"],"stratum":task["stratum"],"status":"worker_failed",
            "error":reason or "missing task record","predictions":[]})
        if rec.get("trials") is not None and rec["trials"]>PLAN["candidate_budget_per_task"]:
            rec["execution_admitted"]=False;rec["error"]="actual scored candidate cap exceeded"
        scored.append(score_task(task,rec))
    result["tasks"]=scored;result["observed_worker_resources"]=observed
    result["input_only_worker_payload_sha256"]=payload_digest
    if reason:result["worker_error"]=reason
    return result

def finalize_stage(chain,result,reason,observed,payload_digest):
    if result is None:result={"chain_id":chain["id"],"domain":chain["domain"],"status":"worker_failed",
            "phases":[],"negative_cases":[],"chain_predictions":{},"feedback":None,"worker_error":reason}
    actual={p["id"]:p for p in result["phases"]}
    phases=[]
    for step in chain["steps"]:
        p=actual.get(step["id"],{"id":step["id"],"stage":step["stage"],"predictions":[]})
        p["blind_score"]=score([r["target"] for r in step["splits"]["train"]],
             [r["target"] for r in step["splits"]["blind"]],p.pop("predictions",[]),bool(p.get("training",{}).get("published")))
        phases.append(p)
    result["phases"]=phases
    predictions=result.pop("chain_predictions",{})
    metrics={}
    for step in chain["steps"]:
        name=step["target"]["name"]
        rows=chain["chains"]["blind"]
        target=[r["expected"][name] for r in rows]
        pred=[predictions.get(r["sample_id"],{}).get(name) for r in rows]
        metrics[name]=score([r["target"] for r in step["splits"]["train"]],target,pred,result["status"]=="completed")
    result["whole_chain_scores"]=metrics
    receipt=result.get("receipt",{})
    feedback=result.get("feedback") or {}
    negative=result["negative_cases"]
    expected_neg={"missing_required_input","unknown_required_input","wrong_required_unit","wrong_stage",
                  "no_active_release","blind_replay_as_learning","inactive_release"}
    result["closed_loop_gate"]=(all(x["blind_score"]["passed"] for x in phases) and
        all(x["passed"] for x in metrics.values()) and
        bool(receipt.get("world_immutable") and receipt.get("ledger_immutable_for_execution")
             and receipt.get("idempotent") and receipt.get("all_outputs_derived")) and
        {x["case"] for x in negative}==expected_neg and all(x["refused"] for x in negative) and
        all(x.get("no_new_training_samples",True) for x in negative) and
        feedback.get("gap_detected") is True and feedback.get("release_updated") is False and
        feedback.get("requires_independent_validation") is True and feedback.get("release_ids_unchanged") is True)
    result["observed_worker_resources"]=observed
    result["input_only_worker_payload_sha256"]=payload_digest
    return result

def metric(tasks):
    return {"tasks":len(tasks),"passed":sum(x["blind_score"]["passed"] for x in tasks),
            "pass_rate":fmean(bool(x["blind_score"]["passed"]) for x in tasks),
            "penalized_nrmse":fmean(x["blind_score"]["nrmse"] for x in tasks),
            "failed_targets":sum(x["blind_score"]["failed_targets"] for x in tasks),
            "observable_targets":sum(x["blind_score"]["observable_targets"] for x in tasks),
            "actual_scored_candidates":sum(x.get("trials") or 0 for x in tasks)}

def lineage(batch):
    # Recursive primitive evidence only: puzzle-side actual selected and blind
    # passing references to positive-gain modules created in G0 and G1.
    module_gen=batch.get("module_generation",{})
    deps={}
    saved={}
    for g in batch["growth"]:
        for step in g.get("rounds",[]):
            if step["action"]=="publish" and step["after_representation"]<step["before_representation"]:
                deps[step["capability_id"]]=step["dependencies"]
                saved[step["capability_id"]]=step["before_representation"]-step["after_representation"]
    def ancestors(key,seen=None):
        seen=set() if seen is None else seen
        for dep in deps.get(key,[]):
            if dep not in seen:
                seen.add(dep);ancestors(dep,seen)
        return seen
    first=[]
    second=[]
    for t in batch["tasks"]:
        if t["domain"]!="puzzle" or not t["blind_score"]["passed"]:continue
        if t["generation"]==1:
            first.extend((t["task_id"],c) for c in t["reference_ids"] if module_gen.get(c)==0 and saved.get(c,0)>0)
        if t["generation"]==2:
            for c in t["reference_ids"]:
                if module_gen.get(c)==1 and saved.get(c,0)>0:
                    for d in ancestors(c):
                        if module_gen.get(d)==0 and any(d==f[1] for f in first):
                            second.append((t["task_id"],c,d))
    # Persistent complete-program lineage is explicitly separate from mined
    # primitive lineage. It is not counted toward the recursive gate.
    published={r["publication"]["release_id"]:r for r in batch["tasks"]
               if r.get("publication",{}).get("status")=="active"}
    pfirst=[];psecond=[]
    for r in published.values():
        if not r["blind_score"]["passed"]:continue
        for parent in r["publication"]["dependencies"]:
            if parent not in published:continue
            earlier=published[parent]
            if r["generation"]==1 and earlier["generation"]==0:pfirst.append((r["task_id"],parent))
            if r["generation"]==2 and earlier["generation"]==1:
                if any(published.get(d,{}).get("generation")==0 for d in earlier["publication"]["dependencies"]):
                    psecond.append((r["task_id"],parent))
    return {"g1_actual_primitive_calls":first,"g2_recursive_primitive_calls":second,
            "genuine_recursive_success":bool(first and second),
            "positive_structure_savings":sum(saved.values()),
            "published_module_count":len(saved),
            "persistent_complete_program_g1":pfirst,"persistent_complete_program_g2":psecond}

def summarize(results,stages):
    groups={a:[b for b in results if b["arm"]==a] for a in ARM_NAMES}
    summary={}
    for arm,batches in groups.items():
        rows=[r for b in batches for r in b["tasks"]]
        summary[arm]={"all":metric(rows),"new":metric([r for r in rows if r["generation"]>0]),
           "per_gen":{str(g):metric([r for r in rows if r["generation"]==g]) for g in (0,1,2)},
           "nonreuse":metric([r for r in rows if r["generation"]>0 and r["stratum"] in ("nonreuse","incompatible-unit")]),
           "actual_cpu_seconds":sum(b["observed_worker_resources"]["cpu_seconds"] for b in batches),
           "actual_wall_seconds":sum(b["observed_worker_resources"]["wall_seconds"] for b in batches),
           "worker_failures":sum("worker_error" in b for b in batches)}
    cold,warm=summary["fixed-cold"],summary["fixed-reuse"]
    gain=warm["new"]["pass_rate"]-cold["new"]["pass_rate"]
    error_delta=warm["new"]["penalized_nrmse"]-cold["new"]["penalized_nrmse"]
    cpu=warm["actual_cpu_seconds"]/max(1e-12,cold["actual_cpu_seconds"])
    wall=warm["actual_wall_seconds"]/max(1e-12,cold["actual_wall_seconds"])
    qc=(gain>=.10 and cpu<=1.15 and wall<=1.15) or (gain>=-.02 and error_delta<=.02 and cpu<=.85 and wall<=.90)
    nonreuse=(warm["nonreuse"]["pass_rate"]-cold["nonreuse"]["pass_rate"]>=-.02 and
             warm["nonreuse"]["penalized_nrmse"]-cold["nonreuse"]["penalized_nrmse"]<=.02)
    retention_required=0;retention_lost=[];lineages=[]
    for b in groups["fixed-reuse"]:
        original={t["task_id"]:t for t in b["tasks"]}
        for g in (1,2):
            record=next((x for x in b["growth"] if x["generation"]==g),{})
            kept={r["task_id"]:r["retained"] for r in record.get("retention",[])}
            for tid,t in original.items():
                if t["generation"]<g and t["blind_score"]["passed"]:
                    retention_required+=1
                    if not kept.get(tid):retention_lost.append((b["batch_id"],g,tid))
        lineages.append({"batch_id":b["batch_id"],**lineage(b)})
    incompatible_calls=[t["task_id"] for b in groups["fixed-reuse"] for t in b["tasks"]
                        if t.get("incompatible_reference")]
    nonreuse=nonreuse and not incompatible_calls
    real=sum(l["genuine_recursive_success"] for l in lineages)>=2
    retained=retention_required>0 and not retention_lost
    return {"arms":summary,"new_pass_rate_delta":gain,"new_penalty_nrmse_delta":error_delta,
            "total_cpu_ratio_reuse_cold":cpu,"total_wall_ratio_reuse_cold":wall,
            "quality_cost_gate":qc,"retention_gate":retained,"retention_checks_required":retention_required,
            "retention_lost":retention_lost,"nonreuse_gate":nonreuse,"incompatible_reference_calls":incompatible_calls,
            "real_growth_gate":real,"lineages":lineages,
            "overall_growth_gate":qc and retained and nonreuse and real,
            "stage_closed_loop_gate":all(x["closed_loop_gate"] for x in stages),
            "stage_closed_loop_passed":sum(x["closed_loop_gate"] for x in stages)}

def source_check(repo,head,tree):
    def git(*args):return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
    if git("rev-parse","HEAD")!=head or git("rev-parse","HEAD^{tree}")!=tree or git("status","--porcelain"):
        raise ValueError("implementation is not the exact clean frozen source")

def write_new(path,value):
    with path.open("x",encoding="utf-8") as f:f.write(canonical(value)+"\n")

def execute(repo,head,tree,out):
    source_check(repo,head,tree)
    hashes={f:sha(ROOT/f) for f in FILES}
    if any(hashes[k]!=v for k,v in BASELINE_HASHES.items()):raise ValueError("frozen corpus/protocol changed")
    manifest=json.loads((ROOT/"frozen_manifest.json").read_text())
    if manifest["implementation_head"]!=head or manifest["implementation_tree"]!=tree or manifest["files"]!=hashes:
        raise ValueError("frozen evaluator manifest mismatch")
    if out.exists():raise FileExistsError(out)
    corpus=json.loads((ROOT/"corpus.json").read_text())
    counts=assert_isolated(corpus)
    tasks=[(b,a) for b in corpus["batches"] for a in ARM_NAMES]
    random.Random(9813).shuffle(tasks)
    results=[];stages=[]
    with tempfile.TemporaryDirectory(prefix="independent-growth-worker-") as td:
        bundle=Path(td)
        for f in WORKER_FILES:shutil.copyfile(ROOT/f,bundle/f)
        assert not (bundle/"corpus.py").exists() and not (bundle/"corpus.json").exists()
        for i,(batch,arm) in enumerate(tasks):
            source_check(repo,head,tree)
            r,reason,obs,pid=evaluate_worker(bundle,"growth_worker.py",growth_payload(batch,arm),repo)
            r=finalize_growth(batch,arm,r,reason,obs,pid)
            results.append(r);write_new(out.parent/f"{out.stem}-growth-{i+1}.json",r)
            print(canonical({"batch":i+1,"arm":arm,"id":batch["id"],"worker_error":reason,
                "passed":sum(t["blind_score"]["passed"] for t in r["tasks"]),"cpu":obs["cpu_seconds"],
                "wall":obs["wall_seconds"]}),flush=True)
        for i,b in enumerate(corpus["batches"]):
            source_check(repo,head,tree)
            chain=b["stage_chain"]
            r,reason,obs,pid=evaluate_worker(bundle,"stage_worker.py",stage_payload(chain),repo)
            r=finalize_stage(chain,r,reason,obs,pid)
            stages.append(r);write_new(out.parent/f"{out.stem}-stage-{i+1}.json",r)
            print(canonical({"stage_batch":i+1,"domain":chain["domain"],"worker_error":reason,
                "closed_loop_gate":r["closed_loop_gate"],"cpu":obs["cpu_seconds"],"wall":obs["wall_seconds"]}),flush=True)
    source_check(repo,head,tree)
    if hashes!={f:sha(ROOT/f) for f in FILES}:raise ValueError("evaluation inputs changed during the run")
    summary=summarize(results,stages)
    report={"version":1,"implementation_head":head,"implementation_tree":tree,"frozen_files":hashes,
           "corpus_counts":counts,"worker_results":results,"stage_results":stages,"summary":summary,
           "worker_isolation":"Worker bundle contained no corpus generator/dataset. Blind features only provided to worker; independent scorer received predictions and true blind labels after workers returned.",
           "limits":["Synthetic benign numeric mechanisms only.","Equal candidate-score cap, not equal CPU/FLOPs.",
             "Complete-program persistent reuse and ModuleStore abstraction are separate evidence tracks.",
             "Only actual admitted blind-passing recursive ModuleStore references contribute to primitive growth gate.",
             "Rejected cases remain in all metrics; independent stage closed loop is separate from growth evidence."]}
    write_new(out,report)
    print(canonical({"report_sha256":sha(out),"summary":summary}),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo",type=Path,required=True);parser.add_argument("--head",required=True)
    parser.add_argument("--tree",required=True);parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    execute(args.repo.resolve(),args.head,args.tree,args.out.resolve())
