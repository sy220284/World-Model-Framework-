"""Explicit admission of one genuinely confirmed, frozen numeric discovery.

A detached research report cannot publish a task. Supply the actual original
paid pool/receipts, evaluator-owned independent cases and a *new* task
validation set. Nothing is fitted or selected using those labels. Scope is
deliberately limited to observed-only, same-frame inventory, knowledge and
abstract puzzle tasks; no measurement calls or environment actions occur.
"""
import math

from .active_discovery import (
    EvaluationCase, FrozenDiscovery, ObservableField, _input_fingerprint, _pool_manifest,
    _merge_observed_fact,
    _validate_frozen, evaluate_discovery,
)
from .memory import Memory, canonical_hash
from .runtime import _content
from .stage_runtime import StageStep
from .stage_tasks import DOMAINS, _project
from .structure import Capability
from .world import Observation, Value, World


def _limits(max_mse,max_abs_error):
    if (type(max_mse) not in (int,float) or not math.isfinite(max_mse)
            or not 0<=max_mse<=1e-8 or type(max_abs_error) not in (int,float)
            or not math.isfinite(max_abs_error) or max_abs_error<0):
        raise ValueError("explicit finite task tolerances required; MSE cannot exceed the existing 1e-8 gate")


def _check_task(frozen,task,step,expected_candidate_id):
    if (not isinstance(step,StageStep) or step.task_contract is None
            or step.contract.domain not in DOMAINS or step.contract.domain!=frozen.domain
            or task.contract.horizon!=0 or step.task_contract.horizon!=0
            or step.contract.target!=task.contract.target or step.contract.target_unit!=task.contract.unit
            or step.contract.features!=task.contract.feature_units
            or any(b.kind!="observed" for b in step.task_contract.inputs)):
        raise ValueError("bridge requires explicitly identical observed-only same-frame field/unit task contract")
    if (not isinstance(task.capability,Capability) or task.capability.id!=expected_candidate_id
            or set(task.capability.params)!=set(step.contract.feature_names)):
        raise ValueError("selected immutable discovery candidate identity differs")
    task.capability.expr.validate({},allowed_vars=task.capability.params)


def _cases(batches,expected,lookup,role,selected_id,fields):
    if not isinstance(batches,dict) or set(batches)!=expected:
        raise ValueError(f"complete evaluator-owned {role} case batches required, not a summary")
    count=None
    ids,episodes,inputs=set(),set(),set()
    facts,aliases={},{}
    refs=[]
    for cid in sorted(batches):
        batch=batches[cid]
        if type(batch) not in (tuple,list) or not 2<=len(batch)<=(32 if role=="validation" else 128):
            raise ValueError("invalid evaluator case count")
        count=len(batch) if count is None else count
        if len(batch)!=count:
            raise ValueError("evaluation uses a fixed case count per contract")
        contract=lookup[cid].contract
        for c in batch:
            if (not isinstance(c,EvaluationCase) or c.target_time is None
                    or c.target_time!=c.anchor_time+contract.horizon
                    or c.feature_units!=contract.feature_units
                    or tuple(c.row)!=contract.features or c.id in ids
                    or (cid==selected_id and any(time!=c.anchor_time for _,time in c.feature_times))):
                raise ValueError("explicit evaluator identity, same-anchor selected timing, unit and unique case required")
            owner=(c.episode,c.entity)
            times=dict(c.feature_times)
            for name,value in c.features:
                field=fields[name]
                _merge_observed_fact(facts,aliases,owner,times[name],name,field.unit,value,field.alias_group)
            if c.target_value is not None:
                field=fields[contract.target]
                _merge_observed_fact(facts,aliases,owner,c.target_time,contract.target,
                                     contract.unit,c.target_value,field.alias_group)
            ids.add(c.id);episodes.add(c.episode)
            inputs.add(_input_fingerprint(contract,c.row,dict(c.feature_times),c.anchor_time))
            # Evidence hashes only; final labels never enter task learning or
            # the durable ledger in raw form.
            case_hash=canonical_hash({"id":c.id,"episode":c.episode,"entity":c.entity,
                "anchor_time":c.anchor_time,"target_time":c.target_time,"features":c.features,
                "feature_times":c.feature_times,"feature_units":c.feature_units,
                "target_value":c.target_value})
            refs.append((c,{"kind":"discovery_evaluation_exposure","contract_id":cid,
                            "role":role,"observed":c.target_value is not None,"case_hash":case_hash}))
    return count,ids,episodes,inputs,refs


def _check_admission_facts(query,outcomes,fields):
    """Same-role raw worlds may repeat facts, but cannot contradict them."""
    facts,aliases={},{}
    for world in (query,outcomes):
        for row in world.observations:
            for name,value in row.attributes.items():
                field=fields.get(name)
                if field is not None and value.kind!="unknown" and (
                    value.kind!="number" or value.unit!=field.unit):
                    raise ValueError("fresh admission fact contradicts declared field kind or unit")
                _merge_observed_fact(facts,aliases,(row.episode,row.entity),row.time,
                    name,value.unit,value.value,field.alias_group if field is not None else None,
                    kind=value.kind)


def _strict_score(cap,rows,targets):
    try:
        absolute=[abs(cap.evaluate(tuple(row[p] for p in cap.params))-target)
                  for row,target in zip(rows,targets,strict=True)]
        if not absolute or not all(math.isfinite(x) for x in absolute):
            return None,None
        mse=math.fsum(x*x for x in absolute)/len(absolute)
        return (mse,max(absolute)) if math.isfinite(mse) else (None,None)
    except (ArithmeticError,ValueError):
        return None,None


def publish_confirmed_discovery(memory:Memory,*,frozen:FrozenDiscovery,expected_digest,
         expected_offers,expected_fields,contract_id,expected_candidate_id,step,source,
         discovery_validation,discovery_final,admission_query,admission_outcomes,
         max_mse,max_abs_error,publish=False):
    """Evaluate actual provided cases, then explicitly admit the identical program.

    The caller independently retained the frozen digest, original public pool
    and field schema, and must supply real evaluator-owned case batches.
    A second distinct set of raw outcomes is required for strict stage
    admission. It does not consume the discovery validation or final labels.
    All observed/unknown/unused-visible exposure identities are retained with
    their original roles, on the existing Memory ledger, in one transaction.
    """
    if publish is not True:
        raise ValueError("explicit publish=True required for discovery admission")
    _limits(max_mse,max_abs_error)
    if not isinstance(memory,Memory) or not isinstance(frozen,FrozenDiscovery):
        raise ValueError("durable Memory and actual frozen discovery required")
    if not isinstance(source,str) or not source.strip() or source.strip()!=source:
        raise ValueError("explicit data source required")
    if not isinstance(expected_digest,str) or frozen.digest!=expected_digest:
        raise ValueError("frozen discovery identity differs from independently retained digest")
    contracts=_validate_frozen(frozen)
    if (type(expected_fields) not in (tuple,list) or not all(isinstance(f,ObservableField) for f in expected_fields)
            or tuple(sorted(expected_fields,key=lambda f:f.name))!=frozen.observable_fields
            or type(expected_offers) not in (tuple,list) or
            _pool_manifest(frozen.observable_fields,contracts,expected_offers)!=(
                frozen.pool_episodes,frozen.pool_offer_ids,frozen.pool_inputs,frozen.pool_digest)):
        raise ValueError("original independently retained field and public offer manifest required")
    lookup={t.contract.id:t for t in frozen.tasks}
    if contract_id not in frozen.nominations or contract_id not in lookup:
        raise ValueError("only an actual frozen nomination may be considered")
    task=lookup[contract_id]
    _check_task(frozen,task,step,expected_candidate_id)
    if any(o.target==task.contract.target and o.horizon==0
           and any(t!=o.anchor_time for _,t,_ in o.features) for o in expected_offers):
        raise ValueError("selected discovery offer has past rather than same-anchor input facts")
    # Preflight complete evidence before evaluation. There are no external
    # callbacks: the existing evaluator receives the supplied concrete cases.
    fields={field.name:field for field in frozen.observable_fields}
    vcount,vids,veps,vinputs,vrefs=_cases(discovery_validation,set(frozen.nominations),lookup,"validation",contract_id,fields)
    fcount,fids,feps,finputs,frefs=_cases(discovery_final,set(lookup),lookup,"blind",contract_id,fields)
    pids,peps=set(frozen.pool_offer_ids),set(frozen.pool_episodes)
    pinputs={x for _,rows in frozen.pool_inputs for x in rows}
    if (pids&(vids|fids) or vids&fids or peps&(veps|feps) or veps&feps
            or pinputs&(vinputs|finputs) or vinputs&finputs):
        raise ValueError("discovery evaluation overlaps prior evidence")
    vx,vy,validation,vproof=_project(memory,step,admission_query,admission_outcomes,source,(),None,"validation")
    _check_admission_facts(admission_query,admission_outcomes,fields)
    fresh_ids={label[k] for label in vproof["labels"] for k in ("query_id","outcome_id")}
    fresh_episodes={r["episode"] for r in validation}
    fresh_inputs={_input_fingerprint(task.contract,dict(row),{k:0 for k in row},0) for row in vx}
    if (len(validation)<2 or fresh_ids&(pids|vids|fids) or fresh_episodes&(peps|veps|feps)
            or fresh_inputs&(pinputs|vinputs|finputs) or len(fresh_inputs)!=len(validation)):
        raise ValueError("stage admission requires a genuinely fresh independent fact/outcome validation set")
    # Reconstruct training projections only from the actual observed paid
    # receipts for this task. Unqueried and failed/unknown measurements have
    # no label. An offer's own ID is its measurement receipt identity.
    by_id={o.id:o for o in expected_offers}
    received={r.offer_id:r for r in frozen.receipts}
    queries,outcomes,selected_ids=[],[],set()
    for receipt,decision in zip(frozen.receipts,frozen.decisions,strict=True):
        if decision["contract_id"]!=contract_id or receipt.status!="observed":
            continue
        offer=by_id[receipt.offer_id]
        if (offer.target!=task.contract.target or offer.horizon!=0
                or offer.episode!=receipt.episode or offer.cost!=receipt.cost
                or any(time!=offer.anchor_time for _,time,_ in offer.features)):
            raise ValueError("bridge requires original same-anchor paid training observations")
        queries.append(Observation(offer.id,offer.episode,frozen.domain,offer.entity,offer.anchor_time,
            {name:Value("number",value,dict(task.contract.feature_units)[name])
             for name,_,value in offer.features}))
        outcomes.append(Observation(offer.id,offer.episode,frozen.domain,offer.entity,offer.target_time,
                                    {task.contract.target:Value("number",receipt.value,task.contract.unit)}))
        selected_ids.add(offer.id)
    if len(selected_ids)!=task.known:
        raise ValueError("paid observed labels differ from frozen training support")
    train_query,train_outcomes=World(frozen.domain,tuple(queries)),World(frozen.domain,tuple(outcomes))
    x,y,train,tproof=_project(memory,step,train_query,train_outcomes,source,(),None,"train")
    # Actual evaluator validation and final labels may judge the frozen
    # candidate, but never serve as fresh task validation or candidate fit.
    report=evaluate_discovery(frozen,lambda c:discovery_validation[c.id],lambda c:discovery_final[c.id],
        validation_count=vcount,final_count=fcount,expected_digest=expected_digest,
        expected_fields=expected_fields,expected_offers=expected_offers)
    confirmed=next(r for r in report["tasks"] if r["contract_id"]==contract_id)
    train_mse,train_abs=_strict_score(task.capability,x,y)
    val_mse,val_abs=_strict_score(task.capability,vx,vy)
    passed=(confirmed["effective_discovery"] is True and train_mse is not None and val_mse is not None
            and train_mse<=max_mse and val_mse<=max_mse
            and train_abs<=max_abs_error and val_abs<=max_abs_error)
    # One exposure per original public offer: selected known offers already
    # appear in the logical stage training projection. Other visible offers
    # and actual paid unknown/nonselected receipts are kept as hashes only,
    # explicitly not counted as target training labels.
    prior={"train":[{"source":source,"sample_id":o.id,"episode":o.episode,
                    "payload":{"kind":"discovery_public_offer","offer_hash":canonical_hash(o.to_record()),
                               "paid":o.id in received,
                               "receipt_hash":canonical_hash(received[o.id].to_record()) if o.id in received else None}}
                   for o in sorted(expected_offers,key=lambda z:z.id) if o.id not in selected_ids],
           "validation":[{"source":source,"episode":c.episode,"sample_id":c.id,"payload":p} for c,p in vrefs],
           "blind":[{"source":source,"episode":c.episode,"sample_id":c.id,"payload":p} for c,p in frefs]}
    prior_refs={role:memory._sample_request(rows,role) if rows else [] for role,rows in prior.items()}
    program=_content(task.capability)
    report_digest=canonical_hash({k:v for k,v in report.items() if k not in ("cpu_seconds","wall_seconds")})
    proof={"version":1,"source":source,"label_identity_version":1,
           "step_hash":canonical_hash(step.to_record()),"producer_release_ids":[],
           "train":tproof,"validation":vproof,"discovery":{
               "frozen_digest":expected_digest,"contract_id":contract_id,"candidate_id":expected_candidate_id,
               "program_hash":canonical_hash(program),"evaluation_digest":report_digest,
               "original_confirmation":confirmed,"prior_roles_digest":canonical_hash(prior_refs),
               "evaluation_exposures":{"validation":report["validation_labels"],"blind":report["final_labels"]},
               "paid_learning_receipts":len(received),"paid_cost":frozen.spent,
               "unqueried_public_offers":len(expected_offers)-len(received),
               "limits":{"max_mse":max_mse,"max_abs_error":max_abs_error},
               "max_absolute_errors":{"train":train_abs,"validation":val_abs}}}
    event=memory._publish_stage_task(step.context,step.signature(),program,train,validation,proof,passed,
          {"train_mse":train_mse,"mse":val_mse},prior_exposures=prior)
    release=memory.get(event["release"]["id"])
    if Capability.from_json(release["program"]).id!=expected_candidate_id:
        raise ValueError("published program is not the original frozen candidate")
    return {"published":release["status"]=="active" and passed,"release_id":release["id"],
            "status":release["status"],"candidate_id":expected_candidate_id,"contract_id":contract_id,
            "confirmed_discovery":confirmed["effective_discovery"],"training_labels":len(train),
            "paid_learning_receipts":len(received),"paid_cost":frozen.spent,
            "unqueried_public_offers":len(expected_offers)-len(received),
            "train_mse":train_mse,"validation_mse":val_mse,"train_max_abs_error":train_abs,
            "validation_max_abs_error":val_abs,
            "scope":"explicit_verified_same_candidate_numeric_admission"}
