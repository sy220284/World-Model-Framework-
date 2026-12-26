"""Actual six-stage offline numeric chain and explicit independent feedback."""
import json
import resource
import sys
import tempfile
from pathlib import Path
from ywm_research.world import Value,Observation,World
from ywm_research.backends import NumericContract
from ywm_research.memory import Memory,canonical_hash
from ywm_research.runtime import learn,predict
from ywm_research.stage_runtime import StageStep,run_stages
from ywm_research.stage_feedback import review_stage_feedback
from worker_common import PLAN,start,elapsed,assert_blind_input,world_for,register

def rejects(name,fn):
    try:fn()
    except (ValueError,KeyError,TypeError,ArithmeticError) as exc:
        return {"case":name,"refused":True,"reason":str(exc)}
    return {"case":name,"refused":False}

def outcomes_world(domain,rows,field,unit,fake=False):
    return World(domain,tuple(Observation(r["sample_id"],r["episode"],domain,r["episode"],1,
                   {field:Value("number",0.0 if fake else r["observed_final"],unit)}) for r in rows))

def run(chain):
    started=start()
    domain=chain["domain"];source=chain["id"]
    result={"chain_id":source,"domain":domain,"phases":[],"negative_cases":[],"status":"incomplete",
            "chain_predictions":{},"feedback":None,"blind_inputs_only":True}
    assert_blind_input(chain["chains"]["blind"])
    for step in chain["steps"]:assert_blind_input(step["splits"]["blind"])
    with tempfile.TemporaryDirectory(prefix="growth-stage-") as td:
        tmp=Path(td);db=tmp/"phases.sqlite";plan=[];releases=[]
        for step in chain["steps"]:
            phase_started=start()
            c=NumericContract(domain,tuple((x["name"],x["unit"]) for x in step["features"]),
                              step["target"]["name"],step["target"]["unit"])
            plan.append(StageStep(step["stage"],step["context"],c))
            units=dict(c.features)
            phase={"id":step["id"],"stage":step["stage"],"predictions":[None]*len(step["splits"]["blind"])}
            try:
                paths={}
                for split in ("train","validation","blind"):
                    rows=step["splits"][split]
                    w=world_for(domain,rows,units,target=c.target if split!="blind" else None,target_unit=c.target_unit)
                    p=tmp/(step["id"]+"-"+split+".jsonl");p.write_text(w.to_jsonl());paths[split]=p
                clock=start()
                learned=learn(store=db,train_path=paths["train"],validation_path=paths["validation"],
                         features=c.feature_names,target=c.target,source=source,context=step["context"],
                         budget=PLAN["stage_chain"]["candidate_budget_per_step"],schedule="fixed",stage=step["stage"])
                phase["training_cost"]=elapsed(clock)
                phase["training"]=learned
                with Memory(db) as memory:
                    register(memory,source,step["splits"]["blind"],"blind",step["id"]+":blind")
                if learned.get("published"):
                    clock=start()
                    p=predict(store=db,release_id=learned["release_id"],observations_path=paths["blind"])
                    phase["predictions"]=[p["predictions"][r["sample_id"]] for r in step["splits"]["blind"]]
                    phase["prediction_cost"]=elapsed(clock)
                    releases.append(learned["release_id"])
            except (ValueError,KeyError,TypeError,ArithmeticError) as exc:
                phase["error"]=f"{type(exc).__name__}: {exc}"
            phase["total_cost"]=elapsed(phase_started);result["phases"].append(phase)
        if len(releases)==len(plan):
            with Memory(db) as memory:
                raw=chain["chains"]["blind"];unit_by_name=chain["raw_units"]
                register(memory,source,raw,"blind",source+":chain-blind")
                query=world_for(domain,raw,unit_by_name)
                old_digest=query.digest();revision=memory.status()["revision"]
                clock=start()
                try:
                    receipt=run_stages(memory,plan,query)
                    again=run_stages(memory,plan,query)
                    result["chain_cost"]=elapsed(clock)
                    result["chain_predictions"]={sid:{name:v["value"] for name,v in values.items()}
                                                     for sid,values in receipt["derived_values"].items()}
                    result["receipt"]={"receipt_id":receipt["receipt_id"],"scope":receipt["scope"],
                                     "execution_count":len(receipt["executions"]),
                                     "actual_release_ids":sorted({x["release_id"] for x in receipt["executions"]}),
                                     "world_immutable":query.digest()==old_digest,
                                     "ledger_immutable_for_execution":memory.status()["revision"]==revision,
                                     "idempotent":again["receipt_id"]==receipt["receipt_id"],
                                     "all_outputs_derived":all(x["output"]["kind"]=="derived" for x in receipt["executions"])}
                    result["status"]="completed"
                except (ValueError,KeyError,TypeError,ArithmeticError) as exc:
                    result["error"]=str(exc);result["total_cost"]=elapsed(started)
                    return result
                for case in chain["negative_cases"]:
                    row=chain["chains"]["negative"][case["record_index"]]
                    field=case["field"]
                    def mutate(r,fields):
                        if case["case"]=="missing_required_input":fields.pop(field)
                        elif case["case"]=="unknown_required_input":fields[field]=Value("unknown",unit=unit_by_name[field])
                        else:fields[field]=Value("number",r["features"][field],case["unit"])
                        return fields
                    bad=world_for(domain,[row],unit_by_name,overrides=mutate)
                    result["negative_cases"].append(rejects(case["case"],lambda:run_stages(memory,plan,bad)))
                wrong=[StageStep("用",plan[0].context,plan[0].contract)]
                result["negative_cases"].append(rejects("wrong_stage",lambda:run_stages(memory,wrong,query)))
                no_release=[StageStep(plan[0].stage,plan[0].context+".absent",plan[0].contract)]
                result["negative_cases"].append(rejects("no_active_release",lambda:run_stages(memory,no_release,query)))
                # The worker has no true blind outcome labels. Use fabricated
                # zero labels for an intentional same-source blind replay.
                last=plan[-1]
                fake=outcomes_world(domain,raw,last.contract.target,last.contract.target_unit,fake=True)
                before=memory.status()
                replay=rejects("blind_replay_as_learning",lambda:review_stage_feedback(memory,plan,query,receipt,fake,
                    source=source,context=last.context,stage=last.stage.value,abs_tol=.1,role="learning"))
                replay["no_new_training_samples"]=memory.status()["splits"]==before["splits"]
                result["negative_cases"].append(replay)
                feedback=chain["chains"]["feedback"]
                feed_query=world_for(domain,feedback,unit_by_name)
                observed=outcomes_world(domain,feedback,last.contract.target,last.contract.target_unit)
                clock=start()
                try:
                    follow=run_stages(memory,plan,feed_query)
                    before_ids=[r["id"] for r in memory.active()]
                    review=review_stage_feedback(memory,plan,feed_query,follow,observed,source=source,
                                context=last.context,stage=last.stage.value,abs_tol=.1,role="learning")
                    after_ids=[r["id"] for r in memory.active()]
                    result["feedback"]={k:review[k] for k in ("status","training_count","unknown_outcomes",
                                  "gap_detected","release_updated","requires_independent_validation","next")}
                    result["feedback"]["release_ids_unchanged"]=before_ids==after_ids
                    result["feedback"]["cost"]=elapsed(clock)
                except (ValueError,KeyError,TypeError,ArithmeticError) as exc:
                    result["feedback"]={"status":"rejected","reason":str(exc),"cost":elapsed(clock)}
                # Inactive release is an explicit negative in the disposable
                # ledger only, performed after all positive executions.
                memory.retire(releases[0],receipt=source+":negative-retire")
                result["negative_cases"].append(rejects("inactive_release",lambda:run_stages(memory,plan,query)))
                result["memory_status"]=memory.status()
    result["total_cost"]=elapsed(started)
    result["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result

if __name__=="__main__":
    print(json.dumps(run(json.load(sys.stdin)),sort_keys=True,ensure_ascii=False,allow_nan=False))
