"""Independent frozen evaluation for benign scalar-table backend routing.

This file is the sealed evaluator, not part of the learner/repository. No
mechanism definitions or final labels are delivered to worker processes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass


PROTOCOL = "independent-adaptive-router-v1"
SEEDS = (238591, 940127, 583219)
DEV_SEED = 782441
N_TRAIN, N_SELECTION, N_TEST = 48, 20, 32
SYMBOLIC_BUDGET = 100
LEARNED_OPTIONS = {"hidden": 8, "epochs": 180, "learning_rate": 0.04}
PASS_NRMSE = 0.20
FLOOR_RATE = 0.02
FLOOR_ERROR = 0.02
MIN_CPU_SAVING = 0.15
MIN_WALL_SAVING = 0.10
MIN_QUALITY_GAIN = 0.05
MAX_CPU_GROWTH = 0.05
MAX_WALL_GROWTH = 0.10
INVALID_ERROR = 10.0
TIMEOUT_SECONDS = 30
METHODS = ("symbolic", "learned", "auto")


@dataclass(frozen=True)
class Family:
    role: str
    name: str
    domain: str
    fn: object
    train_noise: float = 0.0


# Development and retention share only these explicitly disclosed families.
# The other families are not in the learner, old benchmark or developer samples.
# Their definitions, seeds and labels are established before candidate runs.
DEVELOPMENT = (
    Family("retention", "R01", "numeric", lambda a,b,c: 4.7*a-1.3*b+.55*c+2.2),
    Family("retention", "R02", "knowledge", lambda a,b,c: math.tanh(.7*a+.2*b)+.15*c),
    Family("retention", "R03", "numeric", lambda a,b,c: a/(2+.2*b*b)+.1*c),
)
HELD = (
    Family("blind", "H01", "numeric", lambda a,b,c: 1.8*a*a-.6*a*b+.45*c+.2),
    Family("blind", "H02", "knowledge", lambda a,b,c: .7*abs(a+.3*b)+1.4*abs(c-.2*a)),
    Family("blind", "H03", "knowledge", lambda a,b,c: math.log1p(math.exp(.75*a-.45*b))+.25*c),
    Family("blind", "H04", "numeric", lambda a,b,c: 1/(1+math.exp(-(a+.5*b-.6*a*c)))),
    Family("blind", "H05", "numeric", lambda a,b,c: max(.75,min(1.8,.7*a+.5*b))+.25*c),
    Family("blind", "H06", "numeric", lambda a,b,c: .5*a*b*c+.8*b+.3),
    Family("blind", "H07", "knowledge", lambda a,b,c: math.sqrt(1+(a-b)**2)-.5*c, .025),
    Family("blind", "H08", "numeric", lambda a,b,c: math.exp(-.3*a*a)*math.cos(.8*b)+.15*c),
    Family("blind", "H09", "knowledge", lambda a,b,c: math.log1p(a*a+b*b)-.25*c, .02),
)


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(dumps(value).encode()).hexdigest()


def bytes_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def task(family, seed, *, dev=False):
    opaque = digest([PROTOCOL, family.name, seed, "dev" if dev else family.role])[:20]
    features = ("column_a", "column_b", "column_c")
    target = "observed_value"

    def batch(role, n, with_label):
        records, truths = [], {}
        for index in range(n):
            key = digest([opaque,role,index])
            rng = random.Random(int(key,16))
            # Wider interpolation/extrapolation support in final evaluation.
            span = 1.35 if role == "test" else 1.0
            a,b,c = (rng.uniform(-span,span) for _ in range(3))
            y = family.fn(a,b,c)
            if with_label and family.train_noise:
                y += rng.gauss(0,family.train_noise)
            attrs = {f: {"kind":"number","value":v} for f,v in zip(features,(a,b,c),strict=True)}
            if with_label:
                attrs[target] = {"kind":"number","value":y}
            records.append({"id":key,"episode":opaque+":"+role,"domain":family.domain,
                            "entity":key,"time":index,"attributes":attrs})
            truths[key] = y
        return records, truths

    training, train_truth = batch("train", N_TRAIN, True)
    selection, selection_truth = batch("selection", N_SELECTION, True)
    test, test_truth = batch("test", N_TEST, False)
    scales = statistics.pstdev(tuple(train_truth.values()))
    return {
        "task": opaque, "family": family.name, "role": "development" if dev else family.role,
        "seed": seed, "domain": family.domain, "scale": max(scales,1e-12),
        "request": {"train":training,"selection":selection,"test":test,"features":features,
                    "target":target,"symbolic_budget":SYMBOLIC_BUDGET,
                    "learned_options":LEARNED_OPTIONS,"pass_nrmse":PASS_NRMSE},
        "selection_truth":selection_truth, "test_truth":test_truth,
    }


def plan():
    return [task(f,s) for s in SEEDS for f in (*DEVELOPMENT,*HELD)]


def write_manifest(directory):
    directory = Path(directory)
    all_tasks = plan()
    manifest = {
        "protocol": PROTOCOL, "seeds": list(SEEDS), "development_seed": DEV_SEED,
        "counts": {"train":N_TRAIN,"selection":N_SELECTION,"test":N_TEST,
                   "retention_families":len(DEVELOPMENT),"blind_families":len(HELD)},
        "frozen_plan_sha256":digest(all_tasks),
        "sealed_evaluator_sha256":bytes_digest(__file__),
        "fixed_budgets":{"symbolic":SYMBOLIC_BUDGET,"learned":LEARNED_OPTIONS},
        "thresholds":{"pass_nrmse":PASS_NRMSE,"max_success_regression":FLOOR_RATE,
                      "max_mean_error_regression":FLOOR_ERROR,
                      "min_cpu_saving":MIN_CPU_SAVING,"min_wall_saving":MIN_WALL_SAVING,
                      "min_quality_gain":MIN_QUALITY_GAIN,"max_cpu_growth":MAX_CPU_GROWTH,
                      "max_wall_growth":MAX_WALL_GROWTH,"invalid_error_penalty":INVALID_ERROR},
        "timeout_seconds":TIMEOUT_SECONDS,
    }
    manifest_path = directory/"frozen-manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError("sealed plan/evaluator has changed after freezing")
    else:
        manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    dev = directory/"developer-examples.json"
    # Developers can inspect these disjoint development episodes only. No held
    # mechanism or held seed, truth, task IDs or hidden family name goes here.
    dev.write_text(json.dumps([{"request": t["request"],"test_truth":t["test_truth"]}
                               for f in DEVELOPMENT
                               for t in [task(f,DEV_SEED,dev=True)]],indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    return manifest


def nrmse(prediction, truth, scale):
    if not isinstance(prediction,dict) or set(prediction)!=set(truth):
        return None
    values = tuple(prediction[k] for k in truth)
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in values):
        return None
    try:
        result = math.sqrt(statistics.mean((prediction[k]-v)**2 for k,v in truth.items()))/scale
    except (ArithmeticError,ValueError):
        return None
    return result if math.isfinite(result) else None


def evaluate(root, worker, t, method):
    # Worker receives no evaluator path, labels, role, family name or output
    # directory. Time the full fresh process (import, fit, selection, inference).
    request = {**t["request"],"method":method}
    started = time.perf_counter()
    result, fault = {}, None
    try:
        proc = subprocess.run([sys.executable,"-E","-S","-B",str(worker)],
                              input=dumps(request),text=True,encoding="utf8",
                              stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                              cwd=root,timeout=TIMEOUT_SECONDS,check=False)
        if proc.returncode:
            fault = f"worker exit {proc.returncode}"
        else:
            result = json.loads(proc.stdout)
            if not isinstance(result,dict):
                raise ValueError("worker response must be object")
    except subprocess.TimeoutExpired:
        fault = "timeout"
    except (ValueError,OSError) as error:
        fault = type(error).__name__
    elapsed = time.perf_counter()-started
    test_error = nrmse(result.get("predictions"),t["test_truth"],t["scale"])
    selection_error = nrmse(result.get("selection_predictions"),t["selection_truth"],t["scale"])
    cpu = result.get("cpu_seconds")
    rss = result.get("peak_rss_kib")
    if not result.get("abstained") and (test_error is None or selection_error is None):
        fault = fault or "invalid_predictions"
    if type(cpu) not in (float,int) or not math.isfinite(cpu) or cpu<0:
        fault = fault or "missing_resource_evidence"
        cpu = None
    if type(rss) is not int or rss<=0:
        fault = fault or "missing_memory_evidence"
        rss = None
    passed = fault is None and test_error is not None and test_error<=PASS_NRMSE
    return {"task":t["task"],"seed":t["seed"],"family":t["family"],"role":t["role"],
            "domain":t["domain"],"method":method,"backend":result.get("backend"),
            "status":"error" if fault else "abstained" if result.get("abstained") else "completed",
            "fault":fault,"passed":passed,"selection_nrmse":selection_error,"test_nrmse":test_error,
            "cpu_seconds":cpu,"wall_seconds":elapsed,"peak_rss_kib":rss,
            "fit_stats":result.get("fit_stats",{}),"selection_reason":result.get("selection_reason")}


def summarize(records):
    measured=[r for r in records if r["cpu_seconds"] is not None]
    errors=[r["test_nrmse"] if r["fault"] is None and r["test_nrmse"] is not None
            else INVALID_ERROR for r in records]
    return {"tasks":len(records),"passed":sum(r["passed"] for r in records),
            "pass_rate":statistics.mean(r["passed"] for r in records),
            "mean_penalized_nrmse":statistics.mean(errors),
            "cpu_seconds_total":sum(r["cpu_seconds"] for r in measured) if len(measured)==len(records) else None,
            "wall_seconds_total":sum(r["wall_seconds"] for r in records),
            "peak_rss_kib":max((r["peak_rss_kib"] or 0 for r in records),default=0),
            "faults":sum(bool(r["fault"]) for r in records),
            "abstained":sum(r["status"]=="abstained" for r in records),
            "backend_counts":{k:sum(r["backend"]==k for r in records)
                              for k in sorted({str(r["backend"]) for r in records})}}


def compare(records, methods):
    summaries={m:{role:summarize([r for r in records if r["method"]==m and
                                   (role=="all" or r["role"]==role)])
                   for role in ("all","blind","retention")} for m in methods}
    if not all(m in methods for m in METHODS):
        return {"summaries":summaries,"claim":"incomplete arms"}
    def strongest(role):
        return min(("symbolic","learned"),key=lambda m:(
            -summaries[m][role]["pass_rate"],summaries[m][role]["mean_penalized_nrmse"],
            summaries[m][role]["cpu_seconds_total"] if summaries[m][role]["cpu_seconds_total"] is not None else math.inf))
    best=strongest("blind")
    old=strongest("retention")
    ab, ar, aa=(summaries["auto"][r] for r in ("blind","retention","all"))
    bb, br, ba=summaries[best]["blind"],summaries[old]["retention"],summaries[best]["all"]
    enough=(
        ab["pass_rate"]>=bb["pass_rate"]-FLOOR_RATE and
        ar["pass_rate"]>=br["pass_rate"]-FLOOR_RATE and
        ab["mean_penalized_nrmse"]<=bb["mean_penalized_nrmse"]+FLOOR_ERROR and
        ar["mean_penalized_nrmse"]<=br["mean_penalized_nrmse"]+FLOOR_ERROR)
    cpu_ratio=(aa["cpu_seconds_total"]/ba["cpu_seconds_total"]
               if aa["cpu_seconds_total"] is not None and ba["cpu_seconds_total"] else None)
    wall_ratio=aa["wall_seconds_total"]/ba["wall_seconds_total"] if ba["wall_seconds_total"] else None
    gain=ab["pass_rate"]-bb["pass_rate"]
    resource_gain=bool(cpu_ratio is not None and wall_ratio is not None and
                       cpu_ratio<=1-MIN_CPU_SAVING and wall_ratio<=1-MIN_WALL_SAVING)
    quality_gain=bool(cpu_ratio is not None and wall_ratio is not None and gain>=MIN_QUALITY_GAIN and
                      cpu_ratio<=1+MAX_CPU_GROWTH and wall_ratio<=1+MAX_WALL_GROWTH)
    # Frozen held evaluation is still small, descriptive evidence only.
    complete=all(not summaries[m]["all"]["faults"] for m in METHODS)
    return {"summaries":summaries,"best_fixed_blind":best,"best_fixed_retention":old,
            "quality_floor_passed":enough,"blind_pass_rate_gain":gain,
            "total_cpu_ratio":cpu_ratio,"total_wall_ratio":wall_ratio,
            "resource_gain":resource_gain,"quality_gain_with_bounded_cost":quality_gain,
            "net_benefit_gate_passed":bool(complete and enough and (resource_gain or quality_gain)),
            "claim":"three-seed frozen synthetic evaluation; not proof of general-purpose continual evolution"}


def run(repo, output, methods):
    base=Path(__file__).resolve().parent
    manifest=write_manifest(base)
    head=subprocess.run(["git","rev-parse","HEAD"],cwd=repo,text=True,
                        check=True,capture_output=True).stdout.strip()
    tree=subprocess.run(["git","status","--porcelain"],cwd=repo,text=True,
                        check=True,capture_output=True).stdout
    records=[]
    with tempfile.TemporaryDirectory(prefix="ywm-sealed-worker-") as td:
        root=Path(td)
        package=root/"ywm_research"
        shutil.copytree(Path(repo)/"ywm_research",package,
                        ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        shutil.copyfile(base/"protocol_worker.py",root/"worker.py")
        worker=root/"worker.py"
        package_hash=digest([(str(p.relative_to(package)),bytes_digest(p)) for p in sorted(package.rglob("*.py"))])
        for t in plan():
            order=list(methods)
            random.Random(int(digest(t["task"]),16)).shuffle(order)
            for method in order:
                records.append(evaluate(root,worker,t,method))
                # Checkpoint independently acquired records, not held truths.
                partial={"manifest":manifest,"repo_head":head,"repo_dirty":bool(tree),
                         "package_sha256":package_hash,"worker_sha256":bytes_digest(worker),
                         "python":sys.version,"platform":platform.platform(),
                         "records":records,"completed":False}
                Path(output).write_text(json.dumps(partial,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
        partial["results"]=compare(records,methods)
        partial["completed"]=True
        Path(output).write_text(json.dumps(partial,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(partial["results"],ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--repo")
    p.add_argument("--output")
    p.add_argument("--methods",nargs="+",default=list(METHODS))
    a=p.parse_args()
    if a.freeze:
        print(json.dumps({"plan_sha256":write_manifest(Path(__file__).resolve().parent)["frozen_plan_sha256"],
                          "tasks":len(plan()),"labels":"sealed"},indent=2))
    elif a.repo and a.output:
        if len(set(a.methods))!=len(a.methods) or not set(a.methods)<={"symbolic","learned","auto","eager","adaptive-symbolic"}:
            p.error("invalid method set")
        run(a.repo,a.output,tuple(a.methods))
    else:
        p.error("use --freeze or --repo --output")


if __name__=="__main__":
    main()
