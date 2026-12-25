"""Independent C single-task worker; no final target labels or mechanism data."""
import json,math,resource,sys,time
from pathlib import Path
from statistics import fmean
from ywm_research.birth import fit,EvidenceLedger
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/"protocol-c.json").read_text())

COUNTERS=(
    "trials","expanded_nodes","expanded_node_budget","row_evaluations","validation_evaluations",
    "validation_node_rows","node_row_cost","execution_node_rows","coefficient_fits",
    "generated_candidates","invalid_trials","stop_reason","residual_probes","coverage_probes",
    "inverse_probes","inverse_proposals","behavior_duplicates","structural_duplicates",
    "cache_hits","operator_trials","stages","cpu_seconds","wall_seconds","validation_cpu_seconds","validation_wall_seconds",
    "auxiliary_rows","auxiliary_row_limit","inverse_goal_rows","projection_rows","match_rows","decomposition_trials",
    "decomposition_goals","decomposition_matches","combined_node_rows"
)
def clock():return time.perf_counter(),time.process_time()
def elapsed(start):return {"wall_seconds":time.perf_counter()-start[0],"cpu_seconds":time.process_time()-start[1]}
def predict_cap(cap,row):
    if cap is None:return None
    try:
        p=cap.evaluate(tuple(row[x] for x in cap.params))
        return p if type(p) in (int,float) and math.isfinite(p) else None
    except (ValueError,TypeError,ArithmeticError,KeyError):return None
def checked_mse(p,y):
    if not all(v is not None for v in p):return None
    loss=fmean((a-b)**2 for a,b in zip(p,y,strict=True))
    return loss if math.isfinite(loss) else None
def data(rows):return tuple(r["features"] for r in rows),tuple(r["target"] for r in rows)
def run(payload):
    if set(payload)!={"task_id","arm","train","validation","blind"}:raise ValueError("unexpected task payload fields")
    arm=payload["arm"]
    if arm not in PLAN["arms"]:raise ValueError("unknown arm")
    final=payload["blind"]
    if len(final)!=32 or any(set(r)!={"id","episode","features"} for r in final):raise ValueError("blind must be input-only")
    tr,yt=data(payload["train"]);va,yv=data(payload["validation"])
    assert len(tr)==48 and len(va)==24
    q=PLAN["candidate_budget"]
    kwargs={"budget":q["budget"],"max_nodes":q["max_nodes"],"tolerance":q["fit_tolerance"],
            "validation_rows":va,"validation_targets":yv,"evidence":EvidenceLedger(),
            "train_ids":tuple(x["id"] for x in payload["train"]),"validation_ids":tuple(x["id"] for x in payload["validation"])}
    started=clock();r={"task_id":payload["task_id"],"arm":arm,"status":"error","admitted":False,"budget_violation":False,
                        "predictions":[None]*32,"candidate_exists":False,"blind_inputs_only":True}
    try:
        fit_started=clock()
        if arm=="fixed":
            x=fit(tr,yt,schedule="fixed",**kwargs)
        elif arm=="bounded":
            from ywm_research.bounded_structure import fit_structure
            x=fit_structure(tr,yt,expanded_node_budget=q["expanded_node_budget"],**kwargs)
        else:
            from ywm_research.partial_inverse import fit_decomposed
            x=fit_decomposed(tr,yt,expanded_node_budget=q["expanded_node_budget"],**kwargs)
        r["fit_cost"]=elapsed(fit_started)
        public=x.to_record() if hasattr(x,"to_record") else {}
        r.update({k:public.get(k,getattr(x,k,None)) for k in COUNTERS})
        r.update({k:getattr(x,k,None) for k in ("status","train_loss","validation_loss")})
        cap=x.capability
        r["candidate_exists"]=cap is not None
        r["candidate_expanded_size"]=cap.expr.size(expanded=True) if cap is not None else None
        r["content_id"]=cap.id if cap is not None else None
        nodes=max(v for v in (r["node_row_cost"],r["execution_node_rows"]) if v is not None)
        r["candidate_node_row_proxy"]=nodes
        if arm=="decomposed":
            aux=r["auxiliary_rows"];combined=r["combined_node_rows"]
            if (type(aux)!=int or aux<0 or type(combined)!=int or combined!=r["node_row_cost"]+aux):
                raise ValueError("decomposed row accounting not consistent with public contract")
            r["reported_train_work_row_proxy"]=nodes+aux
            r["reported_work_scope"]="candidate_node_rows_plus_reported_decomposed_auxiliary_rows"
        else:
            r["reported_train_work_row_proxy"]=nodes
            r["reported_work_scope"]="candidate_node_rows_only_auxiliary_row_count_unavailable"
        r["auxiliary_work_measurement_complete"]=False
        r["budget_violation"]=bool(r["trials"]>q["budget"] or
            (r["expanded_nodes"] is not None and r["expanded_nodes"]>q["expanded_node_budget"]) or
            (r["candidate_expanded_size"] is not None and r["candidate_expanded_size"]>q["max_nodes"]) or
            r["reported_train_work_row_proxy"]>q["max_train_candidate_row_equivalent"] or
            (arm=="decomposed" and r["auxiliary_rows"]>r["auxiliary_row_limit"]))
        started_val=clock()
        r["independent_validation_mse"]=checked_mse([predict_cap(cap,row) for row in va],yv)
        ind=r["independent_validation_mse"]
        r["admitted"]=bool(r["status"]=="admitted" and not r["budget_violation"] and ind is not None and
                           ind<=q["fit_tolerance"] and r["train_loss"] is not None and r["train_loss"]<=q["fit_tolerance"])
        r["verification_cost"]=elapsed(started_val)
        predict_started=clock()
        r["predictions"]=[predict_cap(cap,row["features"]) for row in final]
        r["prediction_cost"]=elapsed(predict_started)
    except (ValueError,TypeError,ArithmeticError,KeyError,AttributeError,ImportError) as exc:
        r["admitted"]=False;r["status"]="error";r["error_type"]=type(exc).__name__;r["error"]=str(exc)
    r["pipeline_cost"]=elapsed(started)
    r["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r
if __name__=="__main__":
    payload=json.load(sys.stdin)
    print(json.dumps(run(payload),sort_keys=True,ensure_ascii=False,allow_nan=False))
