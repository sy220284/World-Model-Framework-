"""Fresh-process orchestrator and preregistered decision report.

Do not run until the implementation commit and this evaluator are frozen. This
file neither tunes the implementation nor alters the corpus based on outcomes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import resource
from statistics import fmean
import subprocess
import sys
from time import perf_counter

from corpus import PLAN, canonical, digest, assert_isolated, window_samples
from scoring import score

ROOT=Path(__file__).resolve().parent
BASE=("mean","last-visible","raw")
ARMS=tuple(PLAN["arms"])
KS=tuple(str(x) for x in PLAN["support_episode_budgets"])
TIMEOUT=240

def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def failed_metric(episodes):
    rows=window_samples(episodes,"blind")
    return score(rows,[None]*len(rows),[1.]*6)

def failed_batch(batch,reason):
    result={"batch_id":batch["batch_id"],"domain":batch["domain"],"seed":batch["seed"],
            "pretrain":{"status":"worker_failed","reason":reason},"partition_isolation":None,
            "latent_diagnostics":{},"arms":{},"secondary_transfer":[],"worker_error":reason}
    for arm in ARMS:
        source={k:failed_metric(batch["source"][k]) for k in ("clean_test","missing_test")}
        shifts=[{k:{"metrics":failed_metric(g["test"]),"support_episodes":int(k)}
                 for k in (("0",) if arm=="encoder-direct" else KS)} for g in batch["shift"]]
        result["arms"][arm]={"status":"worker_failed","source":source,"shift":shifts}
    return result

def task_metrics(batch, arm):
    item=batch["arms"][arm]
    source=[item["source"][k] for k in ("clean_test","missing_test")]
    shifts=[r["metrics"] for shift in item["shift"] for r in shift.values()]
    return source+shifts

def arm_summary(batches,arm):
    def source(key):
        return fmean(b["arms"][arm]["source"][key]["nrmse"] for b in batches)
    summary={"clean_nrmse":source("clean_test"),"missing_nrmse":source("missing_test"),
             "source_passed_episodes":sum(b["arms"][arm]["source"][k]["passed_episodes"] for b in batches for k in ("clean_test","missing_test")),
             "source_episodes":sum(b["arms"][arm]["source"][k]["episode_count"] for b in batches for k in ("clean_test","missing_test")),
             "curve":{},"per_domain":{},"unavailable_batches":sum(b["arms"][arm]["status"]!="completed" for b in batches)}
    summary["source_nrmse"]=fmean((summary["clean_nrmse"],summary["missing_nrmse"]))
    keys=("0",) if arm=="encoder-direct" else KS
    for k in keys:
        m=[shift[k]["metrics"] for b in batches for shift in b["arms"][arm]["shift"]]
        summary["curve"][k]={"nrmse":fmean(r["nrmse"] for r in m),"episode_count":sum(r["episode_count"] for r in m),
                             "passed_episodes":sum(r["passed_episodes"] for r in m),
                             "failed_targets":sum(r["failed_targets"] for r in m)}
    if arm!="encoder-direct":
        summary["early_transfer_nrmse"]=fmean(summary["curve"][k]["nrmse"] for k in ("1","2","4"))
    all_metrics=[m for b in batches for m in task_metrics(b,arm)]
    summary["failed_targets"]=sum(m["failed_targets"] for m in all_metrics)
    summary["observed_targets"]=sum(m["observable_targets"] for m in all_metrics)
    if all("end_to_end_excluding_shared_pretrain" in b["arms"][arm] and "data_binding" in b for b in batches):
        total={}
        for measure in ("cpu_seconds","wall_seconds"):
            value=sum(b["arms"][arm]["end_to_end_excluding_shared_pretrain"][measure]+b["data_binding"][measure] for b in batches)
            pretraining=(sum(b["pretrain"][measure] for b in batches)
                         if arm in ("latent","raw+latent","encoder-direct") else 0.)
            total[measure]=value+pretraining
            total["shared_pretraining_"+measure]=pretraining
        summary["actual_pipeline_time"]=total
    else:
        summary["actual_pipeline_time"]=None
    for domain in sorted({b["domain"] for b in batches}):
        subset=[b for b in batches if b["domain"]==domain]
        summary["per_domain"][domain]={"source_nrmse":fmean(
            b["arms"][arm]["source"][key]["nrmse"] for b in subset for key in ("clean_test","missing_test")),
            "shift_by_mechanism":[{k:fmean(b["arms"][arm]["shift"][i][k]["metrics"]["nrmse"] for b in subset)
                                   for k in keys} for i in range(2)]}
    return summary

def noninferior(value,baseline):
    return value<=baseline+max(.02,.05*baseline)

def lower_by_tenth(value,base):
    return base-value>1e-12 and value<=.9*base

def support_efficiency(batches,candidate,baseline):
    paired=[]
    for b in batches:
        for i in range(2):
            def needed(arm):
                return next((int(k) for k in KS if b["arms"][arm]["shift"][i][k]["metrics"]["nrmse"]<=.65),9)
            a,c=needed(candidate),needed(baseline)
            paired.append({"batch_id":b["batch_id"],"shift":i,"candidate":a if a<9 else ">8",
                           "baseline":c if c<9 else ">8","relation":"less" if a<c else "more" if a>c else "equal"})
    return {"pairs":paired,"fewer_episodes":sum(r["relation"]=="less" for r in paired),
            "more_episodes":sum(r["relation"]=="more" for r in paired),
            "same_or_both_unattained":sum(r["relation"]=="equal" for r in paired)}

def decisions(batches,summaries):
    source_best=min(BASE,key=lambda a:summaries[a]["source_nrmse"])
    transfer_best=min(BASE,key=lambda a:summaries[a]["early_transfer_nrmse"])
    out={}
    rank_ok=all(len(b["latent_diagnostics"])==4 and all(x["noncollapsed"] for x in b["latent_diagnostics"].values()) for b in batches)
    for a in ("latent","raw+latent","encoder-direct"):
        r=summaries[a];s=summaries[source_best];t=summaries[transfer_best]
        source_gain=lower_by_tenth(r["source_nrmse"],s["source_nrmse"])
        source_ni=all(noninferior(r[f"{k}_nrmse"],min(summaries[b][f"{k}_nrmse"] for b in BASE)) for k in ("clean","missing"))
        entry={"source_comparator":source_best,"source_gain_fraction":(s["source_nrmse"]-r["source_nrmse"])/max(1e-12,s["source_nrmse"]),
               "source_gain_gate":source_gain,"source_noninferiority_gate":source_ni,
               "all_heldout_noncollapse_gate":rank_ok}
        if a!="encoder-direct":
            sr=[]
            for domain in r["per_domain"]:
                for shift in range(2):
                    for k in KS:
                        value=r["per_domain"][domain]["shift_by_mechanism"][shift][k]
                        base=min(summaries[b]["per_domain"][domain]["shift_by_mechanism"][shift][k] for b in BASE)
                        if not noninferior(value,base):
                            sr.append({"domain":domain,"shift":shift,"k":k,"candidate_nrmse":value,"best_fixed_nrmse":base})
            transfer_gain=lower_by_tenth(r["early_transfer_nrmse"],t["early_transfer_nrmse"])
            failure_gate=r["failed_targets"]<=min(summaries[b]["failed_targets"] for b in BASE)
            comparable=r["actual_pipeline_time"] and t["actual_pipeline_time"]
            ratios=({m:r["actual_pipeline_time"][m]/max(1e-12,t["actual_pipeline_time"][m])
                     for m in ("cpu_seconds","wall_seconds")} if comparable else None)
            resources=bool(ratios and all(v<=1.15 for v in ratios.values()))
            quality=source_gain and source_ni and transfer_gain and not sr and failure_gate and rank_ok
            entry.update({"transfer_comparator":transfer_best,"early_transfer_gain_fraction":
                (t["early_transfer_nrmse"]-r["early_transfer_nrmse"])/max(1e-12,t["early_transfer_nrmse"]),
                "transfer_gain_gate":transfer_gain,"noninferiority_violations":sr,
                "failure_gate":failure_gate,"sample_efficiency":support_efficiency(batches,a,transfer_best),
                "resource_ratio":ratios,"resource_gate":resources,"quality_gate":quality,"net_gain_gate":quality and resources})
        else:
            entry["note"]="Direct encoder predicts future without transfer adaptation; not comparable to all four support budgets as one net-gain pipeline."
        out[a]=entry
    return out

def secondary_summary(batches):
    results=[]
    for b in batches: results.extend(b.get("secondary_transfer",[]))
    report={"runs":len(results),"completed":sum(r["status"]=="completed" for r in results),
            "unavailable":sum(r["status"]!="completed" for r in results),"curves":{}}
    for arm in ("raw","latent","hybrid"):
        report["curves"][arm]={}
        for k in (1,4):
            rr=[r["arms"][arm]["metrics"] for r in results if r["support_episodes"]==k]
            if rr:
                report["curves"][arm][str(k)]={"nrmse":fmean(x["nrmse"] for x in rr),"runs":len(rr),
                    "failed_targets":sum(x["failed_targets"] for x in rr)}
    return report

def check_head(repo,head):
    actual=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    status=subprocess.check_output(["git","-C",str(repo),"status","--porcelain"],text=True)
    if actual!=head or status: raise ValueError("implementation is not the exact clean frozen HEAD")
    subprocess.run(["git","-C",str(repo),"merge-base","--is-ancestor",PLAN["source_commit"],head],check=True)

def write_new(path,value):
    if path.exists(): raise FileExistsError(path)
    raw=canonical(value)+"\n"
    with path.open("x",encoding="utf-8") as f: f.write(raw)

def execute(repo,head,out):
    check_head(repo,head)
    files=("protocol.json","corpus.py","corpus.json","scoring.py","binding.py","worker.py",
           "secondary_protocol.json","transfer_secondary.py","evaluator.py")
    fingerprints={n:filehash(ROOT/n) for n in files}
    # Early frozen artifacts must remain byte-identical.
    required={"protocol.json":"91785b0c266f0e574a71c033bd2d8ad6b26f257234db5e4cf4cd67cf8a62931b",
              "corpus.py":"e159306963dd445781dc1d3aa850fe96b8ab6ad36cfbac0854a64bd2dc74659f",
              "corpus.json":"114f047a0d357d21fa1bc6c69ffdcc96950cc304dbdb81b52929a0ca839b69ac",
              "scoring.py":"db3630606b8144c4cfc1886994eb44b1e3d3cf350c7336b1833bd935c74a14d2"}
    if any(fingerprints[k]!=v for k,v in required.items()):raise ValueError("sealed protocol, dataset or scorer hash mismatch")
    manifest=ROOT/"frozen_manifest.json"
    expected=json.loads(manifest.read_text())
    if expected["implementation_head"]!=head or expected["files"]!=fingerprints:
        raise ValueError("final binding fingerprint mismatch, do not run")
    if out.exists():raise FileExistsError(out)
    corpus=json.loads((ROOT/"corpus.json").read_text())
    corpus_counts=assert_isolated(corpus)
    batch_order=list(corpus["batches"])
    random.Random(12773).shuffle(batch_order)
    batch_results=[]
    for i,batch in enumerate(batch_order):
        check_head(repo,head)
        started=perf_counter(); r0=resource.getrusage(resource.RUSAGE_CHILDREN)
        env=os.environ.copy()
        env["PYTHONPATH"]=str(repo);env["PYTHONDONTWRITEBYTECODE"]="1"
        try:
            completed=subprocess.run([sys.executable,"-B",str(ROOT/"worker.py")],input=canonical(batch),
                capture_output=True,text=True,env=env,cwd=ROOT,timeout=TIMEOUT)
            if completed.returncode!=0:
                result=failed_batch(batch,"worker exit "+str(completed.returncode)+": "+completed.stderr[-800:])
            else:
                result=json.loads(completed.stdout)
        except (subprocess.TimeoutExpired,ValueError) as exc:
            result=failed_batch(batch,f"worker {type(exc).__name__}")
        r1=resource.getrusage(resource.RUSAGE_CHILDREN)
        result["observed_worker_wall_seconds"]=perf_counter()-started
        result["observed_worker_cpu_seconds"]=(r1.ru_utime-r0.ru_utime)+(r1.ru_stime-r0.ru_stime)
        batch_results.append(result)
        write_new(out.parent/f"{out.stem}-batch-{i+1}.json",result)
        print(canonical({"batch":i+1,"batch_id":batch["batch_id"],"domain":batch["domain"],
            "pretrain_status":result["pretrain"]["status"],
            "actual_cpu_seconds":result["observed_worker_cpu_seconds"],
            "actual_wall_seconds":result["observed_worker_wall_seconds"],
            "worker_error":result.get("worker_error")}),flush=True)
    check_head(repo,head)
    if fingerprints!={n:filehash(ROOT/n) for n in files}:raise ValueError("evaluation code changed during sealed run")
    summaries={arm:arm_summary(batch_results,arm) for arm in ARMS}
    report={"version":1,"implementation_head":head,"frozen_files":fingerprints,"corpus_counts":corpus_counts,
            "batch_count":len(batch_results),"batch_order":[b["batch_id"] for b in batch_results],
            "worker_failures":sum("worker_error" in b for b in batch_results),
            "real_comparison_cpu_seconds":sum(b["observed_worker_cpu_seconds"] for b in batch_results),
            "real_comparison_wall_seconds":sum(b["observed_worker_wall_seconds"] for b in batch_results),
            "max_worker_rss_kib":max((b.get("peak_rss_kib",0) for b in batch_results),default=0),
            "actual_training_admission":{b["batch_id"]:b["pretrain"]["status"] for b in batch_results},
            "arms":summaries,"primary_decisions":decisions(batch_results,summaries),
            "secondary_summary":secondary_summary(batch_results),"results":batch_results,
            "limitations":["Synthetic observational forecasting only; knowledge inputs are observed graph-count features, not direct rule or graph-reasoning proof.",
              "Episode-level splits; overlapping windows in the same episode are not independent.",
              "No heldout labels were used for training or selection. Support-episode budgets replay the same heldout episodes, not new independent evaluation.",
              "Peak RSS is fresh-process batch peak, not per-arm isolated memory.",
              "The separate transfer API is exploratory and may disable symbolic search at wide dimensions; this is not primitive emergence.",
              "Frozen representation and independent fixed baselines are judged by predeclared gates; no online implementation changes or re-fitting on heldout episodes."]}
    write_new(out,report)
    print(canonical({"report":str(out),"digest":filehash(out),"arms":{a:{k:r[k] for k in ("source_nrmse","failed_targets","actual_pipeline_time")} for a,r in summaries.items()},
                     "decisions":{a:{"source_gain_gate":r["source_gain_gate"],"net_gain_gate":r.get("net_gain_gate")} for a,r in report["primary_decisions"].items()}}),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--head",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    execute(args.repo.resolve(),args.head,args.out.resolve())
