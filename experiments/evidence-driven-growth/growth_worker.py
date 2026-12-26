"""One independent cold or reuse chain over a seed, without blind labels."""
import json
import math
import resource
import sys
import tempfile
from pathlib import Path
from collections import defaultdict
from statistics import fmean

from ywm_research.birth import fit,EvidenceLedger
from ywm_research.structure import ModuleStore,Capability
from ywm_research.growth_library import grow_library
from ywm_research.growth_memory import retrieve_library,SemanticBinding
from ywm_research.growth_search import search_reuse_only
from ywm_research.memory import Memory
from ywm_research.runtime import predict

from worker_common import (PLAN,RULES,start,elapsed,contract_for,data,by_ids,assert_blind_input,
                           refs,closure,calls,witness,predictions,world_for,register)

def phase_record(result,*,extra=None):
    result_dict={key:getattr(result,key,None) for key in ("status","train_loss","validation_loss","trials",
        "row_evaluations","validation_evaluations","node_row_cost","coefficient_fits","invalid_trials",
        "stop_reason","reference_ids","transitive_reference_ids","reference_trials","residual_probes",
        "stages","validation_cpu_seconds","validation_wall_seconds","cpu_seconds","wall_seconds")}
    result_dict["content_id"]=result.capability.id if result.capability else None
    if extra:result_dict.update(extra)
    return result_dict

def mapping_for(task,older):
    if task["stratum"]=="nonreuse" or older["stratum"] in ("nonreuse","incompatible-unit") or older["domain"]!=task["domain"]:return None
    targets={f["semantic"]:f["name"] for f in task["features"]}
    if any(f["semantic"] not in targets for f in older["features"]):return None
    return SemanticBinding(older["release_id"],task["context"],
           tuple((f["name"],targets[f["semantic"]]) for f in older["features"]),
           (older["target"]["name"],task["target"]["name"]))

def puzzle_bindings(task,store,witnesses,meta):
    if task["stratum"] in ("nonreuse","incompatible-unit"):return {}
    target={f["semantic"]:f for f in task["features"]}
    candidates=defaultdict(set)
    for w in witnesses:
        source=meta[w.source_id]
        if source["domain"]!="puzzle":continue
        by_name={f["name"]:f for f in source["features"]}
        for node in calls(w.expr):
            if node.name not in store.active_library or not all(a.kind=="var" for a in node.args):continue
            if any(a.name not in by_name for a in node.args):continue
            slots=tuple(by_name[a.name] for a in node.args)
            if all(f["semantic"] in target and f["unit"]==target[f["semantic"]]["unit"] for f in slots):
                args=tuple(target[f["semantic"]]["name"] for f in slots)
                if len(set(args))==len(args):candidates[node.name].add(args)
    # All author-visible bindings are based on independently observed prior uses;
    # stable selection is independent of new train/validation/heldout targets.
    return {key:min(choices) for key,choices in sorted(candidates.items())}

def register_task(memory,batch_id,task):
    refs_={}
    for split in ("train","validation","blind"):
        rows=task["splits"][split]
        refs_[split]=register(memory,batch_id,rows,split,task["task_id"]+":"+split)
    return refs_

def invoke(task,cap,lib,release,store_path,tmp):
    blind=task["splits"]["blind"]
    if cap is None:return [None]*len(blind)
    if release is None:
        return predictions(cap,lib,blind)
    if release["status"]!="active":return [None]*len(blind)
    units={x["name"]:x["unit"] for x in task["features"]}
    w=world_for(task["domain"],blind,units)
    path=tmp/(task["task_id"]+"-query.jsonl")
    path.write_text(w.to_jsonl())
    r=predict(store=store_path,release_id=release["id"],observations_path=path)
    return [r["predictions"][x["sample_id"]] for x in blind]

def run(batch,arm):
    if arm not in PLAN["arms"]:raise ValueError("unknown arm")
    for generation in batch["generations"]:
        for task in generation:assert_blind_input(task["splits"]["blind"])
    t0=start();out=[];growth=[];witnesses=();store=ModuleStore()
    meta={t["task_id"]:t for gen in batch["generations"] for t in gen}
    releases=[];saved={};module_generation={};ledger=EvidenceLedger()
    with tempfile.TemporaryDirectory(prefix="growth-observations-") as td:
        tmp=Path(td);store_path=tmp/"memory.sqlite"
        # Durable store closed and re-opened between generations; no model
        # winner from the opposite arm ever enters this process.
        for g,generation in enumerate(batch["generations"]):
            with Memory(store_path) as memory:
                old_release_ids=tuple(r["release_id"] for r in releases)
                old_witnesses=witnesses
                pending=[]
                for task in generation:
                    rec={"task_id":task["task_id"],"generation":g,"domain":task["domain"],"stratum":task["stratum"],
                         "status":"error","predictions":[None]*len(task["splits"]["blind"]),"cost":{}}
                    run_started=start()
                    try:
                        tr,yt=data(task["splits"]["train"]);va,yv=data(task["splits"]["validation"])
                        typed=task["domain"] in ("inventory","knowledge")
                        contract=contract_for(task)
                        clock=start()
                        evidence_refs=register_task(memory,batch["id"],task) if typed else None
                        rec["cost"]["register"]=elapsed(clock)
                        kwargs={"validation_rows":va,"validation_targets":yv,"budget":PLAN["candidate_budget_per_task"],
                                "max_nodes":PLAN["max_expanded_nodes"],"tolerance":PLAN["training_validation_mse_tolerance"],
                                "evidence":ledger,"train_ids":by_ids(task["splits"]["train"]),
                                "validation_ids":by_ids(task["splits"]["validation"])}
                        snap=None;lib={}
                        clock=start()
                        if arm=="fixed-cold":
                            r=fit(tr,yt,schedule="fixed",**kwargs)
                            rec["retrieval"]={"eligible_roots":0,"disabled":True}
                        else:
                            if typed:
                                # Only the old generation's explicitly published
                                # releases are present during all new fitting.
                                mappings=tuple(x for prior in releases if (x:=mapping_for(task,prior)) is not None)
                                snap=retrieve_library(memory,contract,context=task["context"],
                                      mappings=mappings,max_releases=RULES["typed_retrieval_max_releases"],stage=task["stage"])
                                lib=dict(snap.library);rec["retrieval"]=snap.report()
                                rec["cost"]["retrieval"]=elapsed(clock)
                                clock=start()
                                rw=search_reuse_only(tr,yt,library=snap,contract=contract,**kwargs)
                            else:
                                bindings=puzzle_bindings(task,store,old_witnesses,meta)
                                rec["retrieval"]={"eligible_roots":len(bindings),"bindings":{k:list(v) for k,v in bindings.items()}}
                                lib=dict(store.active_library)
                                rec["cost"]["retrieval"]=elapsed(clock)
                                clock=start()
                                rw=search_reuse_only(tr,yt,store=store,bindings=bindings,contract=contract,**kwargs)
                            r=rw.reuse
                            rec["search_evidence"]={"library_provenance":rw.library_provenance,"used_release_ids":list(rw.used_release_ids),
                               "eligible_roots":list(rw.eligible_roots),"library_verification_cpu_seconds":rw.library_verification_cpu_seconds,
                               "library_verification_wall_seconds":rw.library_verification_wall_seconds,
                               "total_cpu_seconds":rw.cpu_seconds,"total_wall_seconds":rw.wall_seconds}
                        rec["cost"]["fit"]=elapsed(clock)
                        cap=r.capability
                        rec.update(phase_record(r))
                        rec["reference_ids"]=sorted(refs(cap.expr)) if cap else []
                        rec["transitive_reference_ids"]=sorted(closure(cap.expr,lib)) if cap else []
                        if cap and task["stratum"]=="incompatible-unit" and rec["reference_ids"]:
                            rec["incompatible_reference"]=True
                        pending.append((task,rec,cap,lib,snap,evidence_refs,contract))
                    except (ValueError,TypeError,ArithmeticError,KeyError,AttributeError) as exc:
                        rec["status"]="error";rec["error"]=f"{type(exc).__name__}: {exc}"
                        out.append(rec)
                    rec["cost"]["fit_phase_total"]=elapsed(run_started)
                # Publication follows the entire generation of fitting.
                new_witnesses=[]
                for task,rec,cap,lib,snap,evidence_refs,contract in pending:
                    clock=start();release=None
                    try:
                        admitted=rec["status"]=="admitted" and cap is not None
                        validation_started=start()
                        if cap is not None:
                            expected=task["splits"]["validation"]
                            try:
                                independent=fmean((cap.evaluate(tuple(r["features"][p] for p in cap.params),lib)-r["target"])**2 for r in expected)
                            except (ArithmeticError,ValueError,KeyError):
                                independent=None
                            rec["independent_validation_mse"]=independent
                            admitted=admitted and independent is not None and independent<=PLAN["training_validation_mse_tolerance"]
                        rec["cost"]["independent_validation_replay"]=elapsed(validation_started)
                        publication_started=start()
                        if evidence_refs is not None and cap is not None:
                            deps=()
                            bindings=[]
                            if snap is not None:
                                snap.recheck(memory,cap.expr)
                                deps=snap.dependency_release_ids(cap.expr)
                                bindings=snap.binding_records(cap.expr)
                            release=memory.publish(task["context"],{"numeric_contract":contract.to_record(),"stage":task["stage"]},
                                cap.to_json(),dependencies=deps,evidence={"passed":bool(admitted),
                                    "validation":evidence_refs["validation"],"mse":rec["validation_loss"],
                                    "train_mse":rec["train_loss"],"reuse_bindings":bindings},receipt=task["task_id"]+":publication")
                            rec["publication"]={"release_id":release["id"],"status":release["status"],
                                                "dependencies":list(release["dependencies"])}
                            admitted=admitted and release["status"]=="active"
                            if admitted:
                                releases.append({**{k:task[k] for k in ("domain","context","features","stage","target","generation","stratum")},
                                                 "release_id":release["id"]})
                        rec["execution_admitted"]=admitted
                        rec["cost"]["publication"]=elapsed(publication_started)
                        if admitted:
                            inference_started=start()
                            pred=invoke(task,cap,lib,release,store_path,tmp)
                            rec["predictions"]=pred
                            rec["cost"]["initial_blind_inference"]=elapsed(inference_started)
                            saved[task["task_id"]]=(task,cap,dict(lib),release,pred)
                            # For structure mining, external typed references
                            # are expanded from their actual validated program,
                            # never by reconstructing labels or hidden formulas.
                            if arm=="fixed-reuse":
                                witness_started=start()
                                try:
                                    w=witness(task,cap,lib,inline=task["domain"]!="puzzle")
                                    new_witnesses.append(w);rec["strict_witness"]=True
                                except (ValueError,ArithmeticError,KeyError) as exc:
                                    rec["strict_witness"]=False;rec["witness_rejection"]=str(exc)
                                rec["cost"]["witness_verification"]=elapsed(witness_started)
                    except (ValueError,ArithmeticError,KeyError,TypeError) as exc:
                        rec["execution_admitted"]=False
                        rec["error"]=f"{type(exc).__name__}: {exc}"
                    rec["cost"]["publication_and_initial_prediction"]=elapsed(clock)
                    out.append(rec)
                clock=start()
                if arm=="fixed-reuse":
                    all_witnesses=tuple((*witnesses,*new_witnesses))
                    if all_witnesses:
                        try:
                            grown=grow_library(all_witnesses,store=store,
                                    max_rounds=RULES["structural_mining_max_rounds_per_generation"],
                                    candidate_budget=RULES["structural_mining_candidate_checks_per_generation"])
                            store=grown.store;witnesses=grown.witnesses
                            item=grown.to_record()
                            for step in grown.rounds:
                                if step.action=="publish":module_generation[step.capability_id]=g
                        except (ValueError,ArithmeticError,KeyError) as exc:
                            item={"error":str(exc),"rounds":[]}
                            witnesses=all_witnesses
                    else:item={"rounds":[],"stop_reason":"no_strict_admitted_witness"}
                else:item={"rounds":[],"stop_reason":"cold_no_mining"}
                item["generation"]=g;item["mining_cost"]=elapsed(clock)
                item["known_module_generations"]=dict(module_generation)
                # Compare every previously obtained actual blind prediction
                # with the current persisted publication and/or rewritten
                # expression. No true blind target reaches this worker.
                retention=[];clock=start()
                witness_by_id={w.source_id:w for w in witnesses}
                for tid,(task,cap,oldlib,release,prior) in saved.items():
                    if task["generation"]>=g:continue
                    try:
                        current=invoke(task,cap,oldlib,release,store_path,tmp)
                        if tid in witness_by_id:
                            rewritten=Capability(cap.params,witness_by_id[tid].expr)
                            compact=predictions(rewritten,store.active_library,task["splits"]["blind"])
                        else: compact=current
                        stable=all(a is not None and b is not None and c is not None and
                                   math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9) and
                                   math.isclose(a,c,rel_tol=1e-9,abs_tol=1e-9)
                                   for a,b,c in zip(prior,current,compact,strict=True))
                        retention.append({"task_id":tid,"retained":stable,"prediction_count":len(prior)})
                    except (ValueError,ArithmeticError,TypeError,KeyError) as exc:
                        retention.append({"task_id":tid,"retained":False,"error":str(exc)})
                item["retention"]=retention;item["retention_cost"]=elapsed(clock)
                item["memory_status"]=memory.status()
                item["prior_persistent_release_count"]=len(old_release_ids)
                growth.append(item)
    return {"batch_id":batch["id"],"seed":batch["seed"],"arm":arm,"tasks":out,"growth":growth,
            "module_generation":module_generation,"pipeline_cost":elapsed(t0),
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "blind_payload_contains_no_labels":True}

if __name__=="__main__":
    payload=json.load(sys.stdin)
    print(json.dumps(run(payload["batch"],payload["arm"]),sort_keys=True,ensure_ascii=False,allow_nan=False))
