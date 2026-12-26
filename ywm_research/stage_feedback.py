"""Bind later observed learning labels to a validated offline stage execution.

No stage feedback automatically adapts a capability. Exact version-bound
numeric training projections accumulate in the existing bounded ledger.
Independent validation is still required before any publication. The caller
supplies trustworthy role/source identities; this is not provenance proof.
"""
from .gaps import GapDetector
from .memory import Memory, canonical_hash
from .stage_runtime import ABI, SCOPE, _steps, run_stages
from .world import Observation, SixStage, Value, World


def _verify_prefix(memory, plan, query, receipt, index):
    # Verify the original complete receipt's self-hash and immutable query and
    # plan identity, then reproduce only the relevant target and its prefix.
    # A later, unrelated suffix release need not remain active.
    keys = ("abi", "scope", "world_digest", "steps", "executions", "derived_values")
    if (not isinstance(receipt, dict) or receipt.get("status") != "completed"
            or not all(k in receipt for k in keys)
            or canonical_hash({k: receipt[k] for k in keys}) != receipt.get("receipt_id")
            or receipt["abi"] != ABI or receipt["scope"] != SCOPE
            or receipt["world_digest"] != query.digest()
            or receipt["steps"] != [step.to_record() for step in plan]
            or not isinstance(receipt["executions"], list)):
        raise ValueError("stale, changed, or unbound stage receipt")
    prefix = plan[:index+1]
    current = run_stages(memory, prefix, query)
    length = len(current["executions"])
    if (len(receipt["executions"]) != len(plan)*len(query.observations)
            or canonical_hash(receipt["executions"][:length]) != canonical_hash(current["executions"])):
        raise ValueError("stale, changed, or unbound stage receipt prefix")
    return current


def _event(step, q):
    # No model/version ID: re-learning the same raw event against a different
    # version must not create another independent learning exposure.
    return "stage-feedback:" + canonical_hash({"stage":step.stage.value,
        "context":step.context,"query_id":q.id,"domain":q.domain,"episode":q.episode})


def review_stage_feedback(memory, steps, query, receipt, outcomes, *, source,
                          context, stage, abs_tol=.1, role="learning"):
    if not isinstance(memory, Memory) or not isinstance(query, World) or not isinstance(outcomes, World):
        raise ValueError("stage feedback requires durable memory and explicit worlds")
    if role not in ("learning", "train"):
        raise ValueError("only later learning observations may enter gap diagnosis")
    if not isinstance(source, str) or not source.strip() or source.strip() != source:
        raise ValueError("explicit learning data source required")
    stage = SixStage(stage)
    plan = _steps(steps)
    match = [i for i,x in enumerate(plan) if x.stage == stage and x.context == context]
    if len(match) != 1:
        raise ValueError("feedback requires exactly one declared stage context")
    index = match[0]
    step = plan[index]
    contract = step.contract
    if step.task_contract is not None:
        raise ValueError("versioned task outcomes require learn_stage_task with raw fact/outcome pairs and producer replay; legacy feedback manifest cannot bind this contract")
    if query.domain != outcomes.domain or query.domain != contract.domain:
        raise ValueError("feedback domain mismatch")
    from .facts import check_facts
    check_facts(query,outcomes)
    # Validate tolerance before any intake side effects.
    detector = GapDetector(abs_tol=abs_tol)
    current = _verify_prefix(memory, plan, query, receipt, index)
    original = {o.id:o for o in query.observations}
    actual = {o.id:o for o in outcomes.observations}
    if set(actual) - set(original):
        raise ValueError("outcome not bound to a query observation")
    for key,o in actual.items():
        q=original[key]
        if (o.episode,o.entity)!=(q.episode,q.entity) or o.time<q.time:
            raise ValueError("outcome identity or time mismatch")
    # Every row in a stage uses the same actual release. Version changes of
    # upstream stages create a new stream rather than pooling incomparable
    # residuals or training inputs.
    runs = current["executions"]
    prefix = [{"context":s.context, "signature":s.signature(),
               "release_id":runs[i*len(original)]["release_id"],
               "content_id":runs[i*len(original)]["content_id"]}
              for i,s in enumerate(plan[:index+1])]
    stream = {"source":source,"prefix":prefix}
    submitted, skipped = [], 0
    for run in runs[index*len(original):]:
        q=original[run["observation_id"]]
        o=actual.get(q.id)
        label=None if o is None else o.attributes.get(contract.target)
        if label is not None and (label.kind not in ("number","unknown") or
                label.unit != contract.target_unit):
            raise ValueError("feedback target kind or unit mismatch")
        if label is None or label.kind=="unknown":
            skipped+=1
            continue
        event=_event(step,q)
        attrs={name:Value("number",run["inputs"][name],unit) for name,unit in contract.features}
        attrs[contract.target]=label
        projection=Observation(event,q.episode,q.domain,q.entity,q.time,attrs)
        # Reject numerical feedback that cannot be consumed by the detector
        # before committing it; absent outcomes remain explicit, never zero.
        detector.predict(event,context,run["inputs"],run["output"]["value"],
                         role=role,episode=q.episode,model_id=run["release_id"])
        detector.observe(event,label.value)
        submitted.append({"sample":{"source":source,"episode":q.episode,"sample_id":event,
                                   "payload":projection.to_record()},
                          "query_id":q.id,"query_digest":current["world_digest"],
                          "execution_hash":canonical_hash(run),
                          "receipt_id":receipt["receipt_id"],
                          "prefix_receipt_id":current["receipt_id"],
                          "outcome_hash":canonical_hash(o.to_record()),
                          "outcome_time":o.time,"prediction":run["output"]["value"]})
    if submitted:
        memory.record_stage_feedback(stream,submitted,expected_revision=current["ledger_revision"],
                                     worlds=(query,outcomes))
    saved=memory.stage_feedback_records(stream)
    # Detection uses observed learning feedback only, in durable registration
    # order; it does not claim coverage of still-unobserved outcomes.
    detector=GapDetector(abs_tol=abs_tol)
    rows, decisions = [], []
    for item in saved:
        projection=Observation.from_record(item["sample"]["payload"])
        rows.append(projection)
        detector.predict(projection.id,context,projection.numeric_features(contract.feature_names),
                         item["prediction"],role="learning",episode=projection.episode,
                         model_id=prefix[-1]["release_id"])
        decisions.append(detector.observe(projection.id,projection.attributes[contract.target].value))
    registered=None
    training_jsonl=""
    if rows:
        training=World(query.domain,tuple(rows))
        registered=canonical_hash({"source":source,"split":"train","world":training.digest()})
        memory.compose_training_samples([{"source":source,"episode":r.episode,"sample_id":r.id,
                                         "payload":r.to_record()} for r in training.observations],
                                        "external:"+registered,feedback_stream=stream)
        training_jsonl=training.to_jsonl()
    status=detector.status()
    return {"status":"reviewed","receipt_id":receipt["receipt_id"],
            "verified_prefix_receipt_id":current["receipt_id"],
            "stage":stage.value,"context":context,"source":source,
            "numeric_contract":contract.to_record(),"feedback_stream_id":canonical_hash(stream),
            "feedback_prefix":prefix,"gap_scope":"observed_learning_feedback_in_ledger_order",
            "training_count":len(rows),"submitted_known_count":len(submitted),
            "unknown_outcomes":skipped,"training_jsonl":training_jsonl,
            "training_data_kind":"stage_learning_projection_not_world_truth",
            "training_exposure":registered,"gap_detected":status["active_gaps"]>0,
            "gap_status":status,"decisions":decisions,
            "release_updated":False,"requires_independent_validation":True,
            "next":"learn_with_separate_validation" if rows else "collect_observed_learning_feedback"}
