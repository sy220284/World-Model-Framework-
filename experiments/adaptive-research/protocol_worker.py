"""Disposable worker: labelled train/selection and unlabelled final inputs only."""
import inspect
import json
import math
import resource
import statistics
import sys
from time import perf_counter

from ywm_research.world import World
from ywm_research.backends import LearnedBackend, NumericContract, SymbolicBackend
from ywm_research.birth import fit

# Predeclared from three disclosed development examples only (max observed
# median = .10451 ms); broad headroom reduces timing noise. Final data never
# enter this choice.
MAX_INFERENCE_SECONDS_PER_ROW = 0.001


def world(records):
    return World.from_jsonl("\n".join(json.dumps(r) for r in records))


def predictions(predictor, w):
    return {o.id:predictor.predict_observation(o) for o in w.observations}


def threshold(req,train,selection,names,target):
    from ywm_research.routing import RoutingCriteria
    scale=max(statistics.pstdev(e.target for e in train.examples(names,target)),1e-12)
    tau=req["pass_nrmse"]*scale
    # For n selection rows, max|e| <= sqrt(n)*RMSE. Thus this absolute
    # criterion is redundant with the exact predeclared normalized MSE limit.
    return RoutingCriteria(max_mse=tau*tau,
                           max_abs_error=tau*math.sqrt(len(selection.observations)),
                           expected_predictions=len(req["test"]),
                           min_selection_rows=len(selection.observations),
                           max_inference_seconds_per_row=MAX_INFERENCE_SECONDS_PER_ROW)


def symbolic(req,train,names,target,schedule,criteria):
    rows=train.examples(names,target)
    kwargs={"budget":req["symbolic_budget"],"tolerance":criteria.max_mse}
    if "schedule" not in inspect.signature(fit).parameters:
        raise ValueError("fixed/adaptive schedule comparison not implemented")
    kwargs["schedule"]=schedule
    result=fit([dict(e.features) for e in rows],[e.target for e in rows],**kwargs)
    stats={k:getattr(result,k) for k in ("trials","row_evaluations","coefficient_fits",
              "generated_candidates","node_row_cost","prior_trials","invalid_trials") if hasattr(result,k)}
    stats["schedule"]=schedule
    if result.capability is None:
        return None,stats
    return SymbolicBackend(NumericContract.from_world(train,names,target),result.capability),stats


def learned(req,train,names,target):
    options=dict(req["learned_options"])
    options["seed"]=19
    backend=LearnedBackend.fit(train,names,target,**options)
    return backend,{"gradient_epochs":options["epochs"],"hidden":options["hidden"],
                    "train_rows":len(train.observations)}


def routed(req,train,selection,names,target,criteria,strategy,schedule):
    """All routing claims use the real production orchestrator, not a reimplementation."""
    from ywm_research.routing import fit_route
    options=dict(req["learned_options"])
    options["seed"]=19
    parameters=inspect.signature(fit_route).parameters
    kwargs={"criteria":criteria,"symbolic_budget":req["symbolic_budget"],
            "learned_options":options}
    if "strategy" in parameters:
        kwargs["strategy"]=strategy
    elif strategy!="eager":
        raise ValueError("staged routing is not implemented")
    if "symbolic_schedule" in parameters:
        kwargs["symbolic_schedule"]=schedule
    elif "schedule" in parameters:
        kwargs["schedule"]=schedule
    elif schedule!="fixed":
        raise ValueError("adaptive symbolic routing integration not implemented")
    route=fit_route(train,selection,names,target,**kwargs)
    record=route.to_record()
    stats={"candidates":record["candidates"],"routing_criteria":record["criteria"],
           "route_total_seconds":route.total_wall_seconds,"strategy":strategy,
           "symbolic_schedule":schedule,"route_status":route.status}
    return (route if route.status=="selected" else None),stats,route.selected_backend,route.reason


def fixed_selection(model,sel,names,target,criteria):
    """Record precisely the same selection readiness criteria for forced baselines.

    Forced baselines still output their independent final prediction, even if
    selection would veto deployment. This conservative comparison never
    weakens a baseline to make automatic routing look better.
    """
    durations=[]
    previous=None
    stable=True
    cases=sel.examples(names,target)
    for _ in range(3):
        start=perf_counter()
        estimates={e.observation_id:model.predict(e.features) for e in cases}
        durations.append((perf_counter()-start)/len(cases))
        if previous is not None and estimates!=previous:
            stable=False
        previous=estimates
    errors=[abs(previous[e.observation_id]-e.target) for e in cases]
    mse=statistics.mean(e*e for e in errors)
    max_error=max(errors)
    rate=statistics.median(durations)
    passed=(stable and len(cases)>=criteria.min_selection_rows and
            mse<=criteria.max_mse and max_error<=criteria.max_abs_error and
            rate<=criteria.max_inference_seconds_per_row)
    return previous,{"passed":passed,"selection_mse":mse,"selection_max_abs_error":max_error,
                     "median_inference_seconds_per_row":rate,
                     "selection_rows":len(cases),"criteria":criteria.to_record()}


def run(req):
    train,sel,test=(world(req[k]) for k in ("train","selection","test"))
    names=tuple(req["features"]); target=req["target"]
    method=req["method"]; stats={}; reason=None; selection_predictions=None
    if any(target in o.attributes for o in test.observations):
        raise ValueError("test truth must not enter the worker")
    criteria=threshold(req,train,sel,names,target)
    if method in {"symbolic","adaptive-symbolic"}:
        model,stats=symbolic(req,train,names,target,"fixed" if method=="symbolic" else "adaptive",criteria)
        backend="symbolic"
    elif method=="learned":
        model,stats=learned(req,train,names,target)
        backend="learned"
    elif method in {"auto","eager","staged-fixed"}:
        # The primary automatic arm is staged + adaptive search; eager uses
        # fixed search. The optional staged-fixed arm isolates their interaction.
        strategy="eager" if method=="eager" else "staged"
        schedule="adaptive" if method=="auto" else "fixed"
        model,stats,backend,reason=routed(req,train,sel,names,target,criteria,strategy,schedule)
    else:
        raise ValueError("unknown method")
    if model is not None and method in {"symbolic","adaptive-symbolic","learned"}:
        selection_predictions,stats["selection_gate"]=fixed_selection(model,sel,names,target,criteria)
    if model is None:
        result={"abstained":True,"predictions":{},"selection_predictions":{}}
    else:
        result={"abstained":False,"predictions":predictions(model,test),
                "selection_predictions":selection_predictions if selection_predictions is not None else predictions(model,sel)}
    stats={k:v for k,v in stats.items() if v is not None}
    r=resource.getrusage(resource.RUSAGE_SELF)
    result.update(backend=backend or "abstained",fit_stats=stats,selection_reason=reason,
                  cpu_seconds=r.ru_utime+r.ru_stime,peak_rss_kib=r.ru_maxrss)
    return result


if __name__=="__main__":
    print(json.dumps(run(json.load(sys.stdin)),ensure_ascii=False,allow_nan=False))
