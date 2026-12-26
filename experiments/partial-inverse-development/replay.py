"""Reproduce predeclared public-only comparison; no search configuration tuning."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from cases import DEVELOPMENT,HOLDOUT,DEV_SEEDS,HOLDOUT_SEEDS,BUDGET,MAX_NODES,TRAIN_ROWS,VALIDATION_ROWS,data
from ywm_research.birth import fit
from ywm_research.bounded_structure import fit_structure
from ywm_research.partial_inverse import fit_decomposed

ARMS={"fixed":fit,"bounded":fit_structure,"decomposed":fit_decomposed}
def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def measure(name,rows,y,vr,vy):
    start_cpu,start_wall=process_time(),perf_counter()
    r=ARMS[name](rows,y,budget=BUDGET,max_nodes=MAX_NODES,
                 validation_rows=vr,validation_targets=vy)
    cpu,wall=process_time()-start_cpu,perf_counter()-start_wall
    record={
        "arm":name,"status":r.status,"train_loss":r.train_loss,"validation_loss":r.validation_loss,
        "capability":r.capability.to_json() if r.capability else None,
        "capability_id":r.capability.id if r.capability else None,
        "trials":r.trials,"generated_candidates":r.generated_candidates,"invalid_trials":r.invalid_trials,
        "row_evaluations":r.row_evaluations,"node_row_cost":r.node_row_cost,
        "execution_node_rows":r.execution_node_rows,"auxiliary_rows":getattr(r,"auxiliary_rows",0),
        "combined_node_rows":r.node_row_cost+getattr(r,"auxiliary_rows",0),
        "coefficient_fits":r.coefficient_fits,"operator_trials":r.operator_trials,
        "validation_evaluations":r.validation_evaluations,"stop_reason":r.stop_reason,
        "cpu_seconds":cpu,"wall_seconds":wall,
    }
    if name!="fixed":
        record["detail"]=r.to_record()
    else:
        record["validation_wall_seconds"]=r.validation_seconds
    assert record["trials"]<=BUDGET
    assert record["combined_node_rows"]<=BUDGET*MAX_NODES*len(rows)
    return record

def summarize(tasks):
    summary={}
    for arm in ARMS:
        rows=[t["arms"][arm] for t in tasks]
        summary[arm]={"statuses":dict(Counter(r["status"] for r in rows)),
                      "invalid_validation":sum(r["validation_loss"] is None for r in rows)}
        for key in ("trials","generated_candidates","invalid_trials","node_row_cost","execution_node_rows",
                    "auxiliary_rows","combined_node_rows","cpu_seconds","wall_seconds","validation_evaluations"):
            summary[arm][key]=sum(r[key] for r in rows)
        summary[arm]["by_domain"]={
            domain:sum(t["arms"][arm]["status"]=="admitted" for t in tasks if t["domain"]==domain)
            for domain in sorted(set(t["domain"] for t in tasks))}
    b,d="bounded","decomposed"
    gain=[t for t in tasks if t["arms"][b]["status"]!="admitted" and t["arms"][d]["status"]=="admitted"]
    regression=[t for t in tasks if t["arms"][b]["status"]=="admitted" and t["arms"][d]["status"]!="admitted"]
    same=sum(t["arms"][b]["status"]==t["arms"][d]["status"]=="admitted" for t in tasks)
    summary["paired"]={"both_pass":same,"gains":len(gain),"regressions":len(regression),
        "both_fail":len(tasks)-same-len(gain)-len(regression),
        "gain_families":sorted({t["name"] for t in gain}),
        "gains_by_task":[[t["name"],t["seed"]] for t in gain],
        "regressions_by_task":[[t["name"],t["seed"]] for t in regression]}
    summary["decomposed_cpu_ratio_vs_bounded"]=summary[d]["cpu_seconds"]/summary[b]["cpu_seconds"]
    return summary

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    groups={}
    ordinal=0
    for name,fixtures,seeds in (("development",DEVELOPMENT,DEV_SEEDS),("public_holdout",HOLDOUT,HOLDOUT_SEEDS)):
        tasks=[]
        for fixture in fixtures:
            domain,mechanism,truth=fixture
            for seed in seeds:
                rows,y,vr,vy=data(fixture,seed)
                arms=list(ARMS)
                order=arms[ordinal%3:]+arms[:ordinal%3];ordinal+=1
                result={arm:measure(arm,rows,y,vr,vy) for arm in order}
                print(name,domain,mechanism,seed,[(a,result[a]["status"],round(result[a]["cpu_seconds"],3)) for a in ARMS],flush=True)
                tasks.append({"domain":domain,"name":mechanism,"seed":seed,
                              "known_public_target":truth.to_json(),"target_nodes":truth.size(),
                              "row_schema":list(rows[0]),"training_digest":digest([rows,y]),
                              "validation_digest":digest([vr,vy]),"run_order":order,"arms":result})
        summary=summarize(tasks)
        groups[name]={"tasks":tasks,"summary":summary}
        print("SUMMARY",name,json.dumps(summary,sort_keys=True),flush=True)
    sd=groups["development"]["summary"]
    report={"scope":"predeclared public development and public holdout; not independently blind",
            "algorithm_frozen_commit":"9bdc3d9ec1fc1f08aa261f414b6eeb85cfaa057f",
            "original_bounded_commit":"b740f76452fb918c8866987861e9f3e5a2a8c94d",
            "case_protocol_precommit":"bdbdea8bcfe8f105b060cfc84b9704cd43926638",
            "previous_diagnostic":{"tasks":24,"fixed_admitted":0,"bounded_admitted":0,
                                   "fixed_cpu_seconds":40.838616934,"bounded_cpu_seconds":11.966915121,
                                   "all_bounded_missing_root_child":24},
            "budget":{"candidate_scores":BUDGET,"max_expanded_expression_nodes":MAX_NODES,
                      "aggregate_candidate_and_new_auxiliary_row_units":BUDGET*MAX_NODES*TRAIN_ROWS,
                      "train_rows":TRAIN_ROWS,"validation_rows":VALIDATION_ROWS,"tolerance":1e-8},
            "hashes":{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                      for p in ("ywm_research/birth.py","ywm_research/bounded_structure.py","ywm_research/partial_inverse.py",
                                "experiments/partial-inverse-development/cases.py","experiments/partial-inverse-development/PROTOCOL.md")},
            "groups":groups,
            "continue_to_independent_evaluation":len(sd["paired"]["gain_families"])>=2 and sd["decomposed_cpu_ratio_vs_bounded"]<=1.25,
            "limitations":["Validation is independent of training but public to experiment design; not a blind test.",
                            "Fixed counts actual eager row-node proxy through failures; bounded charges the full candidate proxy.",
                            "Auxiliary rows are conservatively counted projection/index, inverse and lookup passes; measured CPU/wall includes all overhead.",
                            "Existing bounded residual/coverage/inverse probe counts remain in detail; no claim that the row proxy measures every instruction.",
                            "No new grammar or target-specific rule. No change to the default search and no claim of general discovery."]}
    args.output.write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
