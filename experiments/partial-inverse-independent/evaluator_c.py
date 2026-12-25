"""Frozen independent C evaluator; one fresh input-only blind worker per task."""
import argparse,hashlib,json,os,random,resource,shutil,subprocess,sys,tempfile,time
from collections import Counter
from pathlib import Path
from corpus_c import PLAN,canonical,assert_isolated
from scoring_c import training_scale,score,summarize
ROOT=Path(__file__).resolve().parent
FILES=("protocol-c.json","corpus_c.py","corpus-c.json","scoring_c.py","pre-frozen-c.sha256",
       "resource-clarification-c.json","binding-c.json","worker_c.py","evaluator_c.py")
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(canonical(v).encode()).hexdigest()
def payload_for(task,arm):
    splits=task["splits"]
    return {"task_id":task["id"],"arm":arm,"train":splits["train"],"validation":splits["validation"],
            "blind":[{k:r[k] for k in ("id","episode","features")} for r in splits["blind"]]}
def source_check(repo,head,tree):
    def git(*args):return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
    if Path(git("rev-parse","--show-toplevel")).resolve()!=Path(repo).resolve():raise ValueError("source root required")
    if git("rev-parse","HEAD")!=head or git("rev-parse","HEAD^{tree}")!=tree or git("status","--porcelain","--untracked-files=all"):
        raise ValueError("not clean exact frozen implementation")
def write_new(path,value):
    with path.open("x",encoding="utf8") as f:f.write(canonical(value)+"\n")
def one_task(bundle,repo,task,arm):
    payload=payload_for(task,arm);scale=training_scale([r["target"] for r in task["splits"]["train"]])
    env=os.environ.copy();env["PYTHONPATH"]=str(repo);env["PYTHONDONTWRITEBYTECODE"]="1"
    started=time.perf_counter();u0=resource.getrusage(resource.RUSAGE_CHILDREN)
    result=None;mode="completed";error=None
    try:
        process=subprocess.run([sys.executable,"-B",str(bundle/"worker_c.py")],input=canonical(payload),
            capture_output=True,cwd=bundle,env=env,text=True,timeout=120)
        if process.returncode!=0:raise ValueError("worker exit "+str(process.returncode))
        result=json.loads(process.stdout)
        if result["task_id"]!=task["id"] or result["arm"]!=arm or not result["blind_inputs_only"] or len(result["predictions"])!=32:
            raise ValueError("worker result contradicts frozen task")
    except subprocess.TimeoutExpired:
        mode="timeout";error="120 second timeout";result=None
    except (ValueError,TypeError,KeyError) as exc:
        mode="worker_failed";error=str(exc);result=None
    u1=resource.getrusage(resource.RUSAGE_CHILDREN)
    elapsed=time.perf_counter()-started
    cpu=(u1.ru_utime-u0.ru_utime)+(u1.ru_stime-u0.ru_stime)
    if result is None:
        result={"task_id":task["id"],"arm":arm,"status":mode,"error":error,"admitted":False,
                "candidate_exists":False,"budget_violation":False,"auxiliary_work_measurement_complete":False,
                "predictions":[None]*32,"peak_rss_kib":None}
    y=[r["target"] for r in task["splits"]["blind"]]
    predicted=result.pop("predictions")
    candidate=score(y,predicted,scale,bool(result["candidate_exists"]))
    admitted=score(y,predicted,scale,bool(result["admitted"]))
    status=result["status"]
    if mode!="completed":failure=mode
    elif status=="error":failure="implementation_error"
    elif result["budget_violation"]:failure="budget_violation"
    elif not result["candidate_exists"]:failure="no_candidate"
    elif not result["admitted"]:
        train_loss=result.get("train_loss")
        failure="train_underfit" if train_loss is None or train_loss>PLAN["candidate_budget"]["fit_tolerance"] else "validation_rejected"
    elif not admitted["passes"]:failure="blind_error"
    else:failure="passed"
    result.update({"domain":task["domain"],"complexity":task["complexity"],"mechanism_family":task["mechanism_family"],
                   "seed":task["seed"],"worker_status":mode,"worker_error":error,"failure_category":failure,
                   "train_scale":scale,"candidate_score":candidate,"admission_score":admitted,"blind_passed":admitted["passes"],
                   "external_cpu_seconds":cpu,"external_wall_seconds":elapsed,"observed_children_peak_rss_kib":u1.ru_maxrss,
                   "payload_sha256":digest(payload)})
    return result

def accounting(results):
    counters=("trials","expanded_nodes","row_evaluations","validation_evaluations","node_row_cost","execution_node_rows",
        "reported_train_work_row_proxy","coefficient_fits","generated_candidates","invalid_trials","residual_probes","coverage_probes",
        "inverse_probes","inverse_proposals","cache_hits","auxiliary_rows","inverse_goal_rows","projection_rows","match_rows",
        "decomposition_trials","decomposition_goals","decomposition_matches","combined_node_rows","validation_node_rows")
    output={}
    for arm in PLAN["arms"]:
        records=[r for r in results if r["arm"]==arm]
        output[arm]={"native_counters":{k:{"sum":sum(r[k] for r in records if type(r.get(k)) in (int,float)),
                       "measured_tasks":sum(type(r.get(k)) in (int,float) for r in records)}
                       for k in counters},"failure_categories":dict(Counter(r["failure_category"] for r in records)),
            "worker_status":dict(Counter(r["worker_status"] for r in records)),
            "admitted":sum(bool(r["admitted"]) for r in records),
            "full_common_work_comparable_tasks":sum(bool(r.get("auxiliary_work_measurement_complete")) for r in records),
            "max_reported_work_proxy":max((r.get("reported_train_work_row_proxy") or 0 for r in records)),
            "budget_violations":sum(bool(r["budget_violation"]) for r in records)}
    return output

def execute(repo,head,tree,out):
    source_check(repo,head,tree)
    hashes={f:sha(ROOT/f) for f in FILES}
    sealed=json.loads((ROOT/"frozen-manifest-c.json").read_text())
    if sealed["implementation_head"]!=head or sealed["implementation_tree"]!=tree or sealed["files"]!=hashes:
        raise ValueError("C frozen source/inputs mismatch")
    corpus=json.loads((ROOT/"corpus-c.json").read_text())
    counts=assert_isolated(corpus)
    if out.exists():raise FileExistsError(out)
    jobs=[(t,a) for t in corpus["tasks"] for a in PLAN["arms"]]
    random.Random(902631).shuffle(jobs)
    results=[]
    with tempfile.TemporaryDirectory(prefix="c-input-only-workers-") as tmp:
        bundle=Path(tmp)
        for f in ("worker_c.py","protocol-c.json"):shutil.copyfile(ROOT/f,bundle/f)
        for i,(t,a) in enumerate(jobs,1):
            source_check(repo,head,tree)
            r=one_task(bundle,repo,t,a);results.append(r)
            write_new(out.parent/f"{out.stem}-task-{i}.json",r)
            print(canonical({"step":i,"arm":a,"status":r["failure_category"],"passed":r["blind_passed"],
                "cpu":r["external_cpu_seconds"],"wall":r["external_wall_seconds"]}),flush=True)
    source_check(repo,head,tree)
    if hashes!={f:sha(ROOT/f) for f in FILES}:raise ValueError("C frozen inputs changed")
    summary=summarize(results)
    report={"study":"C","implementation_head":head,"implementation_tree":tree,"frozen_files":hashes,
            "corpus_counts":counts,"worker_results":results,"summary":summary,"resource_accounting":accounting(results),
            "limits":"Native row counters have incomplete shared scope; no proven equivalent actual row-work cap across all three APIs. All measured proxies and actual full CPU/wall/RSS retained. 6 seeds synthetic exploratory, no default change from insufficient proof."}
    write_new(out,report)
    print(canonical({"report_sha256":sha(out),"overall":{k:v["overall"] for k,v in summary["arms"].items()},
                    "gates":{k:v for k,v in summary.items() if k not in ("arms","comparisons")}}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--head",required=True)
    p.add_argument("--tree",required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    execute(a.repo.resolve(),a.head,a.tree,a.out.resolve())
