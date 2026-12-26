"""Reproduce public development comparisons; never imports experiment/held-out datasets."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests_research")]
from ywm_research.birth import fit
from ywm_research.bounded_structure import fit_structure
from test_bounded_structure import _FAMILIES, task

SEEDS = (101, 102, 103)
BUDGET = 240
MAX_NODES = 64
TOLERANCE = 1e-8


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def json_digest(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def before_fix(source):
    """Reverse only the documented enumeration and resource-boundary patch.

    This reproduces the pre-fix search source kept in the development session.
    It is used exclusively for this public comparison, never deployment.
    """
    start = source.index("def _unary_wrappers(features):")
    end = source.index("def _key(values):", start)
    source = source[:start] + source[end:]
    old = "for expr in _unary_wrappers(binary):"
    new = "for expr in _interleave((Expr.call(op,c.expr) for c in binary) for op in _UNARY):"
    if source.count(old) != 1:
        raise ValueError("unexpected unary wrapper source")
    source = source.replace(old, new)
    old = '''        def equivalent(x,p):
            delta=x-p
            return math.isfinite(delta) and abs(math.remainder(delta,math.tau))<=eps
        if self.op=="sin":
            return all(equivalent(x,p) or equivalent(x,math.pi-p)
                       for x,p in zip(values,self.phase,strict=True))
        if self.op=="cos":
            return all(equivalent(x,p) or equivalent(x,-p)
                       for x,p in zip(values,self.phase,strict=True))'''
    new = '''        if self.op=="sin":
            return all(abs(math.remainder(x-p,math.tau))<=eps or
                       abs(math.remainder(x-(math.pi-p),math.tau))<=eps
                       for x,p in zip(values,self.phase,strict=True))
        if self.op=="cos":
            return all(abs(math.remainder(x-p,math.tau))<=eps or
                       abs(math.remainder(x+p,math.tau))<=eps
                       for x,p in zip(values,self.phase,strict=True))'''
    if source.count(old) != 1:
        raise ValueError("unexpected periodic constraint source")
    source = source.replace(old, new)
    old = '''    # Retained training columns must be explicitly bounded. All requested
    # contexts remain intact; reject a larger workload rather than truncating.
    if budget*len(rows)>2_000_000:
        raise ValueError("training column storage bound exceeded")
'''
    if source.count(old) != 1:
        raise ValueError("unexpected training storage bound")
    source = source.replace(old, "")
    module = ModuleType("ywm_research._public_before_fix_search")
    module.__package__ = "ywm_research"
    sys.modules[module.__name__] = module
    exec(compile(source, "(public pre-fix reconstruction)", "exec"), module.__dict__)
    return module.fit_structure, digest(source)


def measured(mode, fn, rows, targets, validation, validation_targets):
    cpu, wall = process_time(), perf_counter()
    kwargs = dict(budget=BUDGET, max_nodes=MAX_NODES, tolerance=TOLERANCE,
                  validation_rows=validation, validation_targets=validation_targets)
    if mode == "fixed":
        kwargs["schedule"] = "fixed"
    else:
        kwargs["expanded_node_budget"] = BUDGET * MAX_NODES
    try:
        result = fn(rows, targets, **kwargs)
    except Exception as exc:
        return {"status":"error","error_type":type(exc).__name__,"error":str(exc),
                "cpu_seconds":process_time()-cpu,"wall_seconds":perf_counter()-wall}
    observed = {"cpu_seconds":process_time()-cpu,"wall_seconds":perf_counter()-wall,
                "status":result.status,"train_mse":result.train_loss,
                "validation_mse":result.validation_loss,
                "candidate_id":result.capability.id if result.capability else None}
    for key in ("trials","generated_candidates","invalid_trials","coefficient_fits",
                "row_evaluations","node_row_cost","execution_node_rows","cache_hits",
                "validation_evaluations","expanded_nodes","structural_duplicates",
                "behavior_duplicates","residual_probes","coverage_probes","inverse_probes",
                "inverse_proposals","validation_node_rows","stop_reason"):
        if hasattr(result,key):
            observed[key]=getattr(result,key)
    if observed["trials"]>BUDGET or observed["node_row_cost"]>BUDGET*MAX_NODES*len(rows):
        raise RuntimeError("declared paired budget violated")
    return observed


def summarize(records):
    out={}
    for mode in ("fixed","before_unary_fix","bounded"):
        values=[row["arms"][mode] for row in records]
        out[mode]=dict(
            cases=len(values),admitted=sum(v["status"]=="admitted" for v in values),
            states=dict(Counter(v["status"] for v in values)),
            trials=sum(v.get("trials",0) for v in values),
            generated_candidates=sum(v.get("generated_candidates",0) for v in values),
            node_row_cost=sum(v.get("node_row_cost",0) for v in values),
            execution_node_rows=sum(v.get("execution_node_rows",0) for v in values),
            cpu_seconds=sum(v["cpu_seconds"] for v in values),
            wall_seconds=sum(v["wall_seconds"] for v in values),
            families={family:{"passed":sum(r["family"]==family and r["arms"][mode]["status"]=="admitted" for r in records),
                              "total":sum(r["family"]==family for r in records)}
                      for family in sorted({r["family"] for r in records})},
        )
    for mode in ("before_unary_fix","bounded"):
        out[mode]["paired_against_fixed"] = dict(Counter(
            ("preserved" if a and b else "gain" if b else "regression" if a else "both_failed")
            for a,b in ((r["arms"]["fixed"]["status"]=="admitted", r["arms"][mode]["status"]=="admitted")
                        for r in records)))
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    source=(ROOT/"ywm_research/bounded_structure.py").read_text()
    before,pre_hash=before_fix(source)
    modes=(("fixed",fit),("before_unary_fix",before),("bounded",fit_structure))
    records=[]
    for seed in SEEDS:
        for index in range(len(_FAMILIES)):
            family,name,rows,targets,validation,vy=task(index,seed)
            order=list(modes)
            rotate=(seed+index)%len(order)
            order=order[rotate:]+order[:rotate]
            arms={mode:measured(mode,fn,rows,targets,validation,vy) for mode,fn in order}
            records.append({"family":family,"case":name,"case_index":index,"seed":seed,
                            "train_rows":len(rows),"validation_rows":len(validation),
                            "features":list(rows[0]),
                            "dataset_digest":json_digest([rows,targets,validation,vy]),
                            "run_order":[name for name,_ in order],"arms":arms})
    # Preserve the first instrumented measurements in addition to this full
    # controlled rerun; runtimes vary with concurrent executor load.
    prior={
        "pre_fix_observation":{
            "fixed":{"admitted":14,"trials":6043,"cpu_seconds":11.406158,"wall_seconds":11.586877,
                     "node_row_cost":4015776,"execution_node_rows":4015776},
            "bounded":{"admitted":25,"trials":3292,"cpu_seconds":2.713161,"wall_seconds":2.728228,
                       "node_row_cost":412080,"execution_node_rows":134424,
                       "paired":{"preserved":12,"gain":13,"regression":2,"both_failed":9}},
        },
        "post_fix_observation":{
            "fixed":{"admitted":14,"trials":6043,"cpu_seconds":27.519534,"wall_seconds":28.651022,
                     "node_row_cost":4015776,"execution_node_rows":4015776},
            "bounded":{"admitted":29,"trials":2884,"cpu_seconds":4.592397,"wall_seconds":5.113576,
                       "node_row_cost":294960,"execution_node_rows":103464,
                       "paired":{"preserved":12,"gain":17,"regression":2,"both_failed":5}},
        },
    }
    code_commit=subprocess.check_output(
        ["git","log","-1","--format=%H","--","ywm_research/bounded_structure.py"],
        cwd=ROOT,text=True).strip()
    code_tree=subprocess.check_output(["git","rev-parse",f"{code_commit}^{{tree}}"],
                                      cwd=ROOT,text=True).strip()
    result={
        "protocol":{"name":"public development only; no independent blind evaluation",
                    "generator":"tests_research/test_bounded_structure.py:task",
                    "reproduce":"python experiments/bounded-structure-development/replay.py --output /tmp/bounded-development.json",
                    "families":sorted({r["family"] for r in records}),"seeds":list(SEEDS),
                    "cases_per_seed":len(_FAMILIES),"candidate_budget":BUDGET,
                    "max_expanded_nodes_per_candidate":MAX_NODES,
                    "aggregate_expanded_nodes_ceiling":BUDGET*MAX_NODES,
                    "tolerance_mse":TOLERANCE,"training_only_selection":True,
                    "one_validation_gate":True,
                    "code_commit":code_commit,"code_tree":code_tree,
                    "fixed_source_sha256":digest((ROOT/"ywm_research/birth.py").read_text()),
                    "post_fix_source_sha256":digest(source),
                    "reconstructed_pre_fix_source_sha256":pre_hash,
                    "generator_sha256":digest((ROOT/"tests_research/test_bounded_structure.py").read_text()),
                    "python":sys.version.split()[0]},
        "prior_observed_summaries":prior,
        "rerun_summary":summarize(records),
        "tasks":records,
        "limitations":["All labels and formulas here are intentionally public invented development fixtures.",
                       "No old/new independent blind mechanism or outcome is accessed by this program.",
                       "Equal candidate budgets and theoretical aggregate node ceilings are not equal CPU budgets.",
                       "CPU and wall include generation, caches, training and validation; duplicate behavior is merely a training-search heuristic.",
                       "The re-created pre-fix scheduler differs only by the captured late-binding unary and resource-boundary changes.",
                       "Regressions and common failures are retained; fixed remains default pending independent results."],
    }
    data=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(data,encoding="utf-8")
        print(json.dumps(result["rerun_summary"],indent=2,ensure_ascii=False))
    else:
        print(data,end="")


if __name__=="__main__":
    main()
