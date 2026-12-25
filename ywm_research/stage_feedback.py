"""Bind later observed learning labels to a validated offline stage execution.

This does not adapt or activate a capability. A training dataset is registered
under the existing external learn receipt, so a later learn command can replay
the exposure and must provide a separate validation episode. The caller is the
source of evidence/role declarations; identity checks are not provenance proof.
"""
from .gaps import GapDetector
from .memory import Memory, canonical_hash
from .stage_runtime import StageStep, run_stages
from .world import Observation, SixStage, Value, World


def review_stage_feedback(memory, steps, query, receipt, outcomes, *, source,
                          context, stage, abs_tol=.1, role="learning"):
    if not isinstance(memory, Memory) or not isinstance(query, World) or not isinstance(outcomes, World):
        raise ValueError("stage feedback requires durable memory and explicit worlds")
    if role not in ("learning", "train"):
        raise ValueError("only later learning observations may enter gap diagnosis")
    if not isinstance(source, str) or not source.strip() or source.strip() != source:
        raise ValueError("explicit learning data source required")
    stage = SixStage(stage)
    plan = tuple(x if isinstance(x, StageStep) else StageStep.from_record(x) for x in steps)
    match = [x for x in plan if x.stage == stage and x.context == context]
    if len(match) != 1:
        raise ValueError("feedback requires exactly one declared stage context")
    contract = match[0].contract
    if query.domain != outcomes.domain or query.domain != contract.domain:
        raise ValueError("feedback domain mismatch")
    if not isinstance(receipt, dict) or receipt.get("status") != "completed":
        raise ValueError("a completed stage execution is required")
    current = run_stages(memory, plan, query)
    # The current ledger may contain more unrelated observations. The receipt
    # identity includes the complete actual execution but not that revision.
    payload_keys = ("abi", "scope", "world_digest", "steps", "executions", "derived_values")
    if (not all(k in receipt for k in payload_keys) or
            canonical_hash({k:receipt[k] for k in payload_keys}) != receipt.get("receipt_id") or
            receipt["receipt_id"] != current["receipt_id"]):
        raise ValueError("stale, changed, or unbound stage receipt")
    original = {o.id:o for o in query.observations}
    actual = {o.id:o for o in outcomes.observations}
    if set(actual) - set(original):
        raise ValueError("outcome not bound to a query observation")
    for key,o in actual.items():
        q=original[key]
        if (o.episode,o.entity)!=(q.episode,q.entity) or o.time<q.time:
            raise ValueError("outcome identity or time mismatch")
    detector = GapDetector(abs_tol=abs_tol,max_events=max(4096,len(original)))
    rows, decisions, skipped = [], [], 0
    for run in current["executions"]:
        if run["stage"] != stage.value or run["context"] != context:
            continue
        q=original[run["observation_id"]]
        o=actual.get(q.id)
        label=None if o is None else o.attributes.get(contract.target)
        if label is not None and (label.kind not in ("number","unknown") or
                label.unit != contract.target_unit):
            raise ValueError("feedback target kind or unit mismatch")
        event = "stage-feedback:" + canonical_hash({"stage":stage.value,"context":context,
                  "query_id":q.id,"domain":q.domain,"episode":q.episode})
        detector.predict(event,context,run["inputs"],run["output"]["value"],
                         role=role,episode=q.episode,model_id=run["release_id"])
        decisions.append(detector.observe(event,None if label is None else label.value))
        if label is None or label.kind=="unknown":
            skipped+=1
            continue
        attrs = {name:Value("number",run["inputs"][name],unit)
                 for name,unit in contract.features}
        attrs[contract.target] = label
        rows.append(Observation(event,q.episode,q.domain,q.entity,q.time,attrs))
    registered=None
    training_jsonl=""
    if rows:
        training=World(query.domain,tuple(rows))
        # Use exactly the exposure identity and payload from runtime.learn.
        registered=canonical_hash({"source":source,"split":"train","world":training.digest()})
        memory.record_samples([{"source":source,"episode":r.episode,"sample_id":r.id,
                                "payload":r.to_record()} for r in training.observations],
                              "train","external:"+registered)
        training_jsonl=training.to_jsonl()
    return {"status":"reviewed","receipt_id":current["receipt_id"],"stage":stage.value,
            "context":context,"source":source,"numeric_contract":contract.to_record(),
            "training_count":len(rows),"unknown_outcomes":skipped,"training_jsonl":training_jsonl,
            "training_exposure":registered,"gap_detected":detector.status()["active_gaps"]>0,
            "gap_status":detector.status(),"decisions":decisions,
            "release_updated":False,"requires_independent_validation":True,
            "next":"learn_with_separate_validation" if rows else "collect_observed_learning_feedback"}
