"""One fresh A arm/seed worker, without final labels or formula generator."""
import json
import math
import resource
import sys
from pathlib import Path
from statistics import fmean
from ywm_research.birth import fit,EvidenceLedger
from scoring import clock,elapsed,fit_stat,predict_stat

ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/"protocol-a.json").read_text())

def data(rows):return tuple(r["features"] for r in rows),tuple(r["target"] for r in rows)
def blind_inputs(rows):
    if not rows or any(set(r)!={"id","episode","features"} for r in rows):raise ValueError("blind rows must not contain labels")
    return tuple(r["features"] for r in rows)

def predict_cap(cap,row):
    if cap is None:return None
    try:
        p=cap.evaluate(tuple(row[x] for x in cap.params))
        return p if math.isfinite(p) else None
    except (ValueError,ArithmeticError,KeyError):
        return None

def run(batch,arm):
    if arm not in PLAN["arms"]:raise ValueError("unknown study A arm")
    t0=clock();out=[];evidence=EvidenceLedger()
    for task in batch["tasks"]:
        started=clock();r={"id":task["id"],"domain":task["domain"],"stratum":task["stratum"],"status":"error"}
        final=blind_inputs(task["splits"]["blind"])
        r["predictions"]=[None]*len(final)
        try:
            tr,yt=data(task["splits"]["train"]);va,yv=data(task["splits"]["validation"])
            if arm in ("fixed","bounded-structure"):
                spec=PLAN["search_budget"]
                options={"budget":spec["candidate_scores"],"max_nodes":spec["max_expanded_nodes"],
                         "tolerance":spec["train_validation_mse_tolerance"],
                         "validation_rows":va,"validation_targets":yv,"evidence":evidence,
                         "train_ids":tuple(x["id"] for x in task["splits"]["train"]),
                         "validation_ids":tuple(x["id"] for x in task["splits"]["validation"])}
                fitting=clock()
                if arm=="fixed":
                    result=fit(tr,yt,schedule="fixed",**options)
                else:
                    from ywm_research.bounded_structure import fit_structure
                    result=fit_structure(tr,yt,expanded_node_budget=spec["total_expanded_node_allowance"],**options)
                r["fit_cost"]=elapsed(fitting)
                r.update({k:getattr(result,k,None) for k in ("status","train_loss","validation_loss","trials","expanded_nodes",
                    "row_evaluations","validation_evaluations","node_row_cost","execution_node_rows","coefficient_fits",
                    "generated_candidates","invalid_trials","stop_reason","residual_probes","coverage_probes",
                    "inverse_probes","inverse_proposals","behavior_duplicates","stages","cpu_seconds","wall_seconds")})
                cap=result.capability
                r["content_id"]=cap.id if cap else None
                r["candidate_expanded_size"]=cap.expr.size(expanded=True) if cap else None
                r["budget_violation"]=bool(result.trials>spec["candidate_scores"] or
                    r["expanded_nodes"] is not None and r["expanded_nodes"]>spec["total_expanded_node_allowance"] or
                    r["candidate_expanded_size"] is not None and r["candidate_expanded_size"]>spec["max_expanded_nodes"])
                # Evaluate actual training winner, even if the independent
                # admission rejected it. Only status admitted can pass.
                t=clock()
                vp=[predict_cap(cap,row) for row in va]
                ind=fmean((a-b)**2 for a,b in zip(vp,yv,strict=True)) if all(v is not None for v in vp) else None
                r["independent_validation_mse"]=ind
                r["admitted"]=(r["status"]=="admitted" and not r["budget_violation"] and ind is not None and
                               ind<=spec["train_validation_mse_tolerance"] and r["train_loss"]<=spec["train_validation_mse_tolerance"])
                r["verification_cost"]=elapsed(t)
                t=clock();r["predictions"]=[predict_cap(cap,row) for row in final];r["prediction_cost"]=elapsed(t)
            else:
                t=clock();model=fit_stat(tr,yt,arm);r["fit_cost"]=elapsed(t)
                t=clock()
                train=fmean((predict_stat(model,x)-y)**2 for x,y in zip(tr,yt,strict=True))
                val=fmean((predict_stat(model,x)-y)**2 for x,y in zip(va,yv,strict=True))
                r["train_loss"]=train;r["validation_loss"]=val
                r["admitted"]=train<=PLAN["search_budget"]["train_validation_mse_tolerance"] and val<=PLAN["search_budget"]["train_validation_mse_tolerance"]
                r["status"]="admitted" if r["admitted"] else "rejected";r["verification_cost"]=elapsed(t)
                t=clock();r["predictions"]=[predict_stat(model,x) for x in final];r["prediction_cost"]=elapsed(t)
        except (ValueError,ArithmeticError,TypeError,KeyError,AttributeError,ImportError) as exc:
            r["admitted"]=False;r["status"]="error";r["error"]=f"{type(exc).__name__}: {exc}"
        r["total_cost"]=elapsed(started);out.append(r)
    return {"batch_id":batch["id"],"seed":batch["seed"],"arm":arm,"tasks":out,
            "pipeline_cost":elapsed(t0),"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "blind_inputs_only":True}

if __name__=="__main__":
    payload=json.load(sys.stdin)
    print(json.dumps(run(payload["batch"],payload["arm"]),sort_keys=True,ensure_ascii=False,allow_nan=False))
