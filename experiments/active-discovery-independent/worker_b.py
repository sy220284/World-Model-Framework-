"""Interactive active-discovery worker: final/validation labels arrive only after freeze."""
import json
import math
import resource
import sys
from pathlib import Path
from statistics import fmean

from ywm_research.active_discovery import (ObservableField,ObservationOffer,EvaluationCase,
                                           run_discovery,evaluate_discovery)
from scoring import clock,elapsed,fit_stat,predict_stat
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/"protocol-b.json").read_text())

def make_fields(raw):
    result=[]
    for field in raw:
        if field["kind"]!="number":raise ValueError("expected explicit numeric metadata")
        result.append(ObservableField(field["name"],unit=field["unit"],visible=field["visible"],
                       horizons=tuple(field["horizons"]),alias_group=field["alias_group"],resolution=field["resolution"]))
    return tuple(result)

def make_offers(raw):
    return tuple(ObservationOffer(r["id"],r["episode"],r["anchor_time"],r["target_time"],r["target"],
                    tuple(tuple(x) for x in r["features"]),cost=r["cost"],entity=r["entity"]) for r in raw)

def make_cases(raw):
    return tuple(EvaluationCase(r["id"],r["episode"],tuple(tuple(x) for x in r["features"]),r["target_value"],
                   anchor_time=r["anchor_time"],target_time=r["target_time"],
                   feature_times=tuple(tuple(x) for x in r["feature_times"]),
                   feature_units=tuple(tuple(x) for x in r["feature_units"]),entity=r["entity"]) for r in raw)

def key(contract):return f"{contract.target}@{contract.horizon}"

def baseline_same_paid(frozen,offers,final):
    by_id={o.id:o for o in offers}
    result={}
    for task in frozen.tasks:
        start=clock();x=[];y=[]
        for receipt in frozen.receipts:
            offer=by_id[receipt.offer_id]
            if offer.target==task.contract.target and offer.horizon==task.contract.horizon and receipt.status=="observed":
                x.append(offer.row);y.append(receipt.value)
        cases=make_cases(final[key(task.contract)])
        known=[c for c in cases if c.target_value is not None]
        selected=[]
        error=None
        try:
            model=fit_stat(x,y,"raw-linear-ridge") if x else None
            for case in known:
                p=predict_stat(model,case.row)
                if p is not None and math.isfinite(p):
                    val=((p-case.target_value)/task.train_scale)**2
                    if math.isfinite(val):selected.append(val)
        except (ValueError,TypeError,ArithmeticError,KeyError) as exc:error=str(exc)
        covered=len(known)>=max(2,math.ceil(.75*len(cases)))
        value=(math.sqrt(fmean(selected)) if selected and covered and len(selected)==len(known) else 10.)
        result[task.contract.id]={"nrmse_or_penalty":value,
             "descriptive_observed_subset_nrmse":math.sqrt(fmean(selected)) if selected else None,
             "training_known_labels":len(x),"actual_predictions":len(selected),
             "final_observed":len(known),"coverage_sufficient":covered,
             "cost":elapsed(start),"error":error}
    return result

def first_phase(initial,log):
    fields=make_fields(initial["fields"]);offers=make_offers(initial["offers"])
    by_id={o.id:o for o in offers};oracle=initial["oracle"]
    if set(by_id)!=set(oracle):raise ValueError("learning oracle does not match public offers")
    queried=set()
    def measure(offer_id):
        if offer_id not in by_id or offer_id in queried:raise ValueError("oracle received unknown/repeated paid offer")
        queried.add(offer_id)
        value=oracle[offer_id]
        log.write(json.dumps({"offer_id":offer_id,"cost":by_id[offer_id].cost,
                              "status":"unknown" if value is None else "observed"},sort_keys=True)+"\n")
        log.flush()
        return value
    q=PLAN["query_budget"];started=clock()
    frozen=run_discovery(initial["domain"],fields,offers,measure,seed=initial["seed"],arm=initial["arm"],
             budget=q["learning_cost_capacity"],fit_budget=q["fit_budget_per_fit"],
             warmup_per_contract=q["warmup_per_contract"],rounds=q["rounds"],
             max_nominations=q["max_nominations"],cpu_limit_seconds=q["cpu_limit_seconds"])
    receipts=[]
    for r in frozen.receipts:
        expected=oracle[r.offer_id]
        if (r.offer_id not in queried or r.cost!=by_id[r.offer_id].cost or
            (r.status=="observed" and r.value!=expected) or
            (r.status=="unknown" and expected is not None)):
            raise ValueError("actual paid observation differs from independent oracle")
        receipts.append({"offer_id":r.offer_id,"episode":r.episode,"cost":r.cost,"status":r.status})
    if set(r["offer_id"] for r in receipts)!=queried or sum(r["cost"] for r in receipts)!=frozen.spent:
        raise ValueError("query ledger and actually accessed oracle differ")
    public_freeze={"frozen_digest":frozen.digest,"pool_digest":frozen.pool_digest,"budget":frozen.budget,
         "spent":frozen.spent,"receipts":receipts,"nominations":list(frozen.nominations),
         "eligible_contracts":[{"id":t.contract.id,"target":t.contract.target,"horizon":t.contract.horizon} for t in frozen.tasks],
         "resources":dict(frozen.resources),"acquisition_wall_cpu":elapsed(started)}
    return frozen,fields,offers,public_freeze

def second_phase(frozen,fields,offers,public_freeze,evaluation):
    # Evaluation payload is received only after the immutable digest is sent
    # to the parent. Original public offers/fields are independently supplied
    # again for the integrity gate.
    if evaluation["expected_digest"]!=public_freeze["frozen_digest"]:
        raise ValueError("parent expected a different immutable frozen digest")
    expected_fields=make_fields(evaluation["expected_fields"])
    expected_offers=make_offers(evaluation["expected_offers"])
    requested={"validation":{},"final":{}}
    def provider(which,contract):
        cid=contract.id
        if cid in requested[which]:raise ValueError("evaluation provider called twice for one contract")
        data=make_cases(evaluation[which][key(contract)])
        requested[which][cid]={"cases":len(data),"observed":sum(c.target_value is not None for c in data)}
        return data  # explicit bounded tuple, not streaming iterator
    q=PLAN["query_budget"];t=clock()
    result=evaluate_discovery(frozen,lambda c:provider("validation",c),lambda c:provider("final",c),
        validation_count=q["validation_per_nomination"],final_count=q["final_cases_per_contract"],
        expected_digest=evaluation["expected_digest"],expected_offers=expected_offers,expected_fields=expected_fields)
    evaluation_cost=elapsed(t)
    if frozen.digest!=public_freeze["frozen_digest"]:
        raise ValueError("frozen digest changed during evaluation")
    if set(requested["validation"])!=set(frozen.nominations) or len(requested["final"])!=len(frozen.tasks):
        raise ValueError("actual validation or final label requests differ from declared rule")
    t=clock();stat=baseline_same_paid(frozen,offers,evaluation["final"]);stat_cost=elapsed(t)
    by_id={x.contract.id:x for x in frozen.tasks}
    tasks=[]
    for rec in result["tasks"]:
        task=by_id[rec["contract_id"]]
        final=rec["final"];normalized=final.get("selected_normalized_mse")
        covered=bool(final.get("sufficient_observations"))
        complete=covered and final.get("selected_predictions")==final.get("observed")
        normal=(math.sqrt(normalized) if complete and type(normalized) in (int,float) and math.isfinite(normalized) and normalized>=0 else 10.)
        model=final.get("model_mse")
        effective=bool(rec["effective_discovery"])
        discovered=(math.sqrt(model)/task.train_scale if effective and model is not None and math.isfinite(model) else 10.)
        tasks.append({**rec,"training_attempts":task.attempts,"training_known":task.known,"train_scale":task.train_scale,
                      "prequential_count":task.prequential_count,"prequential_gain":task.prequential_gain,
                      "selected_nrmse_or_penalty":normal,"discovery_nrmse_or_penalty":discovered,
                      "same_paid_linear":stat[rec["contract_id"]]})
    selected_decls={k:v for k,v in result.items() if k!="tasks"}
    return {"frozen_digest":frozen.digest,"freeze":public_freeze,"evaluation":selected_decls,
            "tasks":tasks,"label_requests":requested,"evaluation_actual_cost":evaluation_cost,
            "same_paid_linear_actual_cost":stat_cost,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "unchanged_after_evaluation":True}

if __name__=="__main__":
    # A two-message protocol: not even the evaluation data bytes are present in
    # this worker until after the first freeze message has been emitted.
    log_path=Path(sys.argv[1])
    with log_path.open("x",encoding="utf8") as log:
        try:
            initial=json.loads(sys.stdin.readline())
            frozen,fields,offers,freeze=first_phase(initial,log)
            print(json.dumps({"phase":"frozen",**freeze},sort_keys=True,ensure_ascii=False,allow_nan=False),flush=True)
        except Exception as exc:
            print(json.dumps({"phase":"failed","error":f"{type(exc).__name__}: {exc}"},ensure_ascii=False),flush=True)
            raise SystemExit(1)
        try:
            evaluation=json.loads(sys.stdin.readline())
            result=second_phase(frozen,fields,offers,freeze,evaluation)
            print(json.dumps({"phase":"evaluated","result":result},sort_keys=True,ensure_ascii=False,allow_nan=False),flush=True)
        except Exception as exc:
            print(json.dumps({"phase":"evaluation_failed","error":f"{type(exc).__name__}: {exc}"},ensure_ascii=False),flush=True)
            raise SystemExit(1)
