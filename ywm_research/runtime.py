"""Demonstrate observation, gap-driven learning, validation and persistent reuse."""
import json
from statistics import mean
from pathlib import Path

from .backends import NumericContract, SymbolicBackend
from .birth import PredictionTracker, fit
from .memory import Memory
from .structure import Capability, Expr, canonical
from .world import World


_DOMAIN = "inventory"
_CONTEXT = "inventory.replenishment"
_FEATURES = ("opening", "received")
_TARGET = "closing"


def _world(split, pairs, *, features=_FEATURES, target=_TARGET):
    records = []
    for i, (opening, received) in enumerate(pairs):
        attrs = {key: {"kind": "number", "unit": "items", "value": value}
                 for key, value in zip((*features, target),
                                       (opening, received, opening + received))}
        records.append({"id": f"{split}:{i}", "episode": split,
                        "domain": _DOMAIN, "entity": "stock-A", "time": i,
                        "attributes": attrs})
    return World.from_jsonl("\n".join(json.dumps(record) for record in records))


def _samples(world, features=_FEATURES, target=_TARGET):
    return [{"source": "synthetic-inventory-v1", "episode": row.episode,
             "sample_id": row.observation_id,
             "payload": {"inputs": dict(row.features), "target": row.target}}
            for row in world.examples(features, target)]


def _examples(world, features=_FEATURES, target=_TARGET):
    examples = world.examples(features, target)
    return [dict(row.features) for row in examples], [row.target for row in examples]


def _mse(cap, rows, values, library=None):
    return mean((cap.evaluate(tuple(row[param] for param in cap.params), library) - value) ** 2
                for row, value in zip(rows, values))


def _content(capability):
    return {"params": list(capability.params), "expr": canonical(capability.expr)}


def _refs(expr):
    found = {expr.name} if expr.kind == "call" else set()
    for child in expr.args:
        found.update(_refs(child))
    return found


def _resolve_release(memory, release_id):
    """Shared verified execution resolver, including immutable dependencies."""
    from .growth_memory import resolve_for_execution
    return resolve_for_execution(memory, release_id)


def _current_publication(memory, receipt):
    """A receipt is a historic outcome, not a new activation authorization."""
    prior = memory.receipt(receipt)
    if prior is None:
        return None
    release = memory.get(prior["id"])
    if release["status"] != "active":
        raise ValueError("previous demo publication is not active; use a new experiment")
    return release


def _transfer(memory, parent_release, parent_cap):
    # Explicitly declared semantic rebinding: opening->stock, received->delivery.
    # Separate records, same inventory conservation mechanism; not a new family.
    names = ("stock", "delivery")
    def world(role, pairs):
        return _world("transfer:" + role, pairs, features=names)
    train_world = world("train", [(12, 3), (4, 8), (7, 5), (16, 2)])
    val_world = world("validation", [(5, 13), (8, 7), (18, 4)])
    blind_world = world("blind", [(20, 5), (2, 12), (10, 1)])
    train, labels = _examples(train_world, names)
    val, val_labels = _examples(val_world, names)
    holdout, hold_labels = _examples(blind_world, names)
    task_signature = train_world.task_signature(names, _TARGET)
    if any(w.task_signature(names, _TARGET) != task_signature for w in (val_world, blind_world)):
        raise ValueError("incompatible transfer schema")
    signature = {"world": task_signature, "features": {"stock": "opening", "delivery": "received"}}
    context = "inventory.replenishment.rebound"
    def register(role, w):
        samples = _samples(w, names)
        memory.record_samples(samples, role, f"demo:transfer:{role}")
        return [{k: s[k] for k in ("source", "episode", "sample_id")} for s in samples]
    register("train", train_world)
    validation_ref = register("validation", val_world)
    register("blind", blind_world)
    previous = _current_publication(memory, "demo:transfer:publish")
    existing = memory.active(context, signature)
    if previous is not None:
        release = previous
    elif existing:
        release = existing[0]
    else:
        result = fit(train, labels, budget=120, validation_rows=val,
                     validation_targets=val_labels, library={parent_cap.id: parent_cap},
                     schedule="fixed")
        cap = result.capability
        if result.status != "admitted" or cap is None or _refs(cap.expr) != {parent_cap.id}:
            raise RuntimeError("rebound task failed to reuse the independently published capability")
        release = memory.publish(context, signature, _content(cap),
                                 dependencies=(parent_release["id"],),
                                 evidence={"passed": True, "validation": validation_ref,
                                           "mse": result.validation_loss},
                                 receipt="demo:transfer:publish")
    cap, library = _resolve_release(memory, release["id"])
    held_mse = _mse(cap, holdout, hold_labels, library)
    return {"release_id": release["id"], "content_id": cap.id,
            "dependency_release_ids": release["dependencies"],
            "reused_previous": parent_cap.id in _refs(cap.expr),
            "retention_mse": held_mse, "retention_passed": held_mse <= 1e-8}


def _backend_study(train, holdout, symbolic):
    """Explicit historical research comparison, never a release admission gate."""
    from .backends import LearnedBackend

    contract = symbolic.contract
    learned = LearnedBackend.fit(train, _FEATURES, _TARGET, seed=17, epochs=300)
    rows, targets = _examples(holdout)
    # The two models share the same observation contract and are independently
    # evaluated, not blended or selected from holdout labels.
    return {
        "signature": contract.signature(),
        "mode": "explicit_research_comparison",
        "learned_status": "evaluated",
        "learned_holdout_mse": mean((learned.predict(r)-y)**2 for r,y in zip(rows,targets)),
        "symbolic_holdout_mse": mean((symbolic.predict(r)-y)**2 for r,y in zip(rows,targets)),
        "learned_feature_dimension": len(learned.latent_features(rows[0])),
    }


def _six_stages(world, signature, capability, predictor):
    """Concrete six-stage example on an authored, invented inventory scenario."""
    opening = 8.0
    options = (0, 2, 4, 6)
    scenarios = [{"received": n, "predicted_closing": predictor.predict(
        {"opening": opening, "received": n})} for n in options]
    eligible = [row for row in scenarios if row["predicted_closing"] >= 12-1e-8]
    selected = min((row["received"] for row in eligible), default=None)
    next_stock = opening
    projection = []
    for receipt in (2, 3, 1):
        next_stock = predictor.predict({"opening": next_stock, "received": receipt})
        projection.append(next_stock)
    return {
        "象": {"observations": len(world.observations), "digest": world.digest()},
        "数": {"domain": world.domain, "signature": signature},
        "理": {"content_id": capability.id},
        "变": {"opening": opening, "scenarios": scenarios},
        "势": {"conditional_stock": projection, "assumed_receipts": [2, 3, 1]},
        "用": {"target_minimum": 12, "selected_replenishment": selected,
              "offline_example_only": True},
    }


def demo(path, *, compare_backends=False):
    """Invented inventory scenario using validated fixed-symbolic capabilities.

    The historical learned-backend comparison requires explicit opt-in. It
    measures a separate ephemeral candidate and never changes a release.
    """
    if type(compare_backends) is not bool:
        raise ValueError("compare_backends must be an explicit boolean")
    train = _world("train", [(4, 3), (9, 2), (3, 7), (5, 2), (10, 6), (14, 8)])
    validation = _world("validation", [(8, 5), (6, 9), (11, 4)])
    retention = _world("retention", [(2, 10), (13, 7), (1, 6)])
    signature = train.task_signature(_FEATURES, _TARGET)
    if any(world.task_signature(_FEATURES, _TARGET) != signature
           for world in (validation, retention)):
        raise ValueError("incompatible world schemas")
    rows, labels = _examples(train)
    val_rows, val_labels = _examples(validation)
    held_rows, held_labels = _examples(retention)
    tracker = PredictionTracker(min_repeats=3, threshold=0.1)
    gap = None
    for i, (row, target) in enumerate(zip(rows, labels)):
        tracker.predict(f"train:{i}", _CONTEXT, row, row["opening"])
        observed_gap = tracker.observe(f"train:{i}", target)
        if observed_gap is not None:
            gap = observed_gap
    if gap is None:
        raise RuntimeError("demo did not detect the expected repeated prediction error")
    baseline = mean((row["opening"] - target) ** 2
                    for row, target in zip(val_rows, val_labels))
    with Memory(path) as memory:
        for split, world in (("train", train), ("validation", validation),
                             ("blind", retention)):
            memory.record_samples(_samples(world), split, f"demo:{split}")
        previous = _current_publication(memory, "demo:publication")
        active = [previous] if previous is not None else memory.active(context=_CONTEXT, signature=signature)
        reused = bool(active)
        trials = 0
        if reused:
            stored = active[0]
            capability, _ = _resolve_release(memory, stored["id"])
        else:
            result = fit(gap.rows, gap.targets, budget=500,
                         validation_rows=val_rows, validation_targets=val_labels,
                         schedule="fixed")
            capability = result.capability
            trials = result.trials
            if capability is None or result.status != "admitted":
                raise RuntimeError("no capability met the independent validation threshold")
            evidence = {"passed": True,
                        "validation": [{key: row[key] for key in ("source", "episode", "sample_id")}
                                       for row in _samples(validation)],
                        "mse": result.validation_loss}
            stored = memory.publish(_CONTEXT, signature,
                                    _content(capability),
                                    evidence=evidence, receipt="demo:publication")
        held_mse = _mse(capability, held_rows, held_labels)
        transferred = _transfer(memory, stored, capability)
        contract = NumericContract.from_world(train, _FEATURES, _TARGET)
        symbolic = SymbolicBackend(contract, capability)
        backends = {
            "signature": contract.signature(),
            "mode": "default_symbolic",
            "learned_status": "not_run",
            "learned_holdout_mse": None,
            "learned_feature_dimension": None,
            "symbolic_holdout_mse": held_mse,
        }
        if compare_backends:
            backends = _backend_study(train, retention, symbolic)
        stages = _six_stages(train, signature, capability, symbolic)
        return {"domain": _DOMAIN, "world_digest": train.digest(),
                "gap": {"observations": len(gap.event_ids), "context": gap.context},
                "published": True, "reused": reused, "capability_id": stored["id"],
                "trials": trials, "baseline_mse": baseline,
                "validation_mse": stored["evidence"]["mse"],
                "content_id": capability.id, "transfer": transferred,
                "backends": backends, "six_stages": stages,
                "retention": {"mse": held_mse, "passed": held_mse <= 1e-8}}


def status(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError("research ledger does not exist")
    with Memory(path) as memory:
        return {"ledger": memory.status(), "active_ids": [entry["id"] for entry in memory.active()]}


def _load_world(path):
    path = Path(path)
    content = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".csv":
        return World.from_csv(content)
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return World.from_jsonl(content)
    raise ValueError("observations must be structured CSV or JSONL")


def learn(*, store, train_path, validation_path, features, target, source, context, budget=100,
          schedule='fixed', stage=None, reuse=False, reuse_bindings=(), growth_budget=0):
    """Learn from explicitly sourced, episode-disjoint table observations.

    The candidate is generated only from training labels; validation comes
    afterwards and can admit or quarantine the single chosen candidate.
    A receipt retries that precise experiment, never resets its exposure.
    """
    from .memory import canonical_hash
    if schedule not in ("fixed", "adaptive", "bounded", "joint", "nested", "deep"):
        raise ValueError("unknown search schedule")
    if (type(growth_budget) is not int or not 0<=growth_budget<=512
            or (growth_budget and schedule!="deep")):
        raise ValueError("growth_budget needs deep and 0..512 additional trials")
    if type(reuse) is not bool or (reuse_bindings and not reuse) or (reuse and schedule != "fixed"):
        raise ValueError("explicit reuse uses fixed search and authorized semantic bindings")
    bindings=()
    if reuse:
        from .growth_memory import SemanticBinding
        bindings=tuple(x if isinstance(x,SemanticBinding) else SemanticBinding.from_record(x)
                       for x in reuse_bindings)
    train, validation = _load_world(train_path), _load_world(validation_path)
    contract = NumericContract.from_world(train, features, target)
    signature = {"numeric_contract": contract.to_record()}
    if stage is not None:
        from .world import SixStage
        stage = SixStage(stage).value
        signature["stage"] = stage
    stage_report = {"stage": stage} if stage is not None else {}
    if validation.task_signature(features, target) != contract.signature():
        raise ValueError("training and validation schemas differ")
    if set(e.episode for e in train.observations) & set(e.episode for e in validation.observations):
        raise ValueError("training and validation episodes overlap")
    rows, targets = _examples(train, features, target)
    val_rows, val_targets = _examples(validation, features, target)
    if {canonical_hash(row) for row in rows} & {canonical_hash(row) for row in val_rows}:
        raise ValueError("training and validation input content overlap; supply disjoint independent records")
    request = canonical_hash({"source": source, "context": context, "signature": signature,
                              "train": train.digest(), "validation": validation.digest(), "budget": budget,
                              **({"growth_budget":growth_budget} if growth_budget else {}),
                              **({"schedule": schedule} if schedule != "fixed" else {}),
                              **({"reuse":True,"reuse_bindings":[b.to_record() for b in bindings]} if reuse else {})})
    def register(memory, split, world):
        samples = [{"source": source, "episode": record.episode, "sample_id": record.id,
                    "payload": record.to_record()} for record in world.observations]
        receipt = canonical_hash({"source": source, "split": split, "world": world.digest()})
        result=memory.record_samples(samples, split, "external:" + receipt)
        if split=="train":
            memory.verify_training_feedback(samples,result)
        return [{k: s[k] for k in ("source", "episode", "sample_id")} for s in samples], result
    with Memory(store) as memory:
        prior = memory.receipt("external-result:" + request)
        if prior is not None:
            current = memory.get(prior["id"])
            return {"published": current["status"] == "active" and prior.get("validation_passed", True),
                    "release_id": current["id"], "status": current["status"],
                    "revalidated": prior.get("revalidated", False), "replayed": True,
                    **({"blocked_reason":prior["blocked_reason"]} if "blocked_reason" in prior else {}),
                    **stage_report}
        _, intake = register(memory, "train", train)
        feedback=intake.get("feedback")
        feedback_active=()
        if feedback is not None:
            if feedback["context"]!=context or feedback["signature"]!=signature:
                raise ValueError("stage feedback training manifest belongs to another stage contract")
            feedback_active=tuple(feedback["required_active"])
            if any(memory.get(rid)["status"]!="active" for rid in feedback_active):
                raise ValueError("stage feedback training manifest belongs to a stale target or prefix")
        evidence, _ = register(memory, "validation", validation)
        # No use of validation labels during candidate selection.
        dependencies=()
        require_active=()
        reuse_report={}
        extra_evidence={}
        if reuse:
            from time import process_time,perf_counter
            from .growth_memory import retrieve_library
            from .growth_search import search_reuse_only
            c0,w0=process_time(),perf_counter()
            library=retrieve_library(memory,contract,context=context,mappings=bindings,stage=stage)
            retrieval_cpu,retrieval_wall=process_time()-c0,perf_counter()-w0
            search=search_reuse_only(rows,targets,validation_rows=val_rows,
                                    validation_targets=val_targets,budget=budget,
                                    library=library,contract=contract)
            candidate=search.reuse
            if candidate.capability is None:
                raise ValueError("no executable training candidate")
            model=candidate.capability
            val_loss=candidate.validation_loss
            library.recheck(memory,model.expr)
            dependencies=library.dependency_release_ids(model.expr)
            require_active=tuple(search.used_release_ids)
            if set(require_active)!=set(dependencies):
                raise ValueError("search and durable dependency identities differ")
            extra_evidence["reuse_bindings"]=library.binding_records(model.expr)
            # Avoid manufacturing a new generation by wrapping an identical
            # same-contract published function in a direct identity call.
            forwarded=False
            if model.expr.kind=="call" and len(dependencies)==1:
                existing=memory.get(dependencies[0])
                root=library.library[model.expr.name]
                if (existing["context"]==context and existing["signature"]==signature
                    and tuple(arg.name if arg.kind=="var" else None for arg in model.expr.args)==root.params
                    and model.params==root.params):
                    model=root
                    dependencies=tuple(existing["dependencies"])
                    extra_evidence["reuse_bindings"]=existing["evidence"].get("reuse_bindings",[])
                    forwarded=True
            passed=candidate.status=="admitted"
            reuse_report={"reuse_requested":True,"forwarding_revalidation":forwarded,
                          "used_release_ids":list(search.used_release_ids),"library":library.report(),
                          "search_cpu_seconds":search.cpu_seconds,"search_wall_seconds":search.wall_seconds,
                          "retrieval_cpu_seconds":retrieval_cpu,"retrieval_wall_seconds":retrieval_wall,
                          "candidate_trials":candidate.trials,"reference_trials":candidate.reference_trials}
            extra_evidence["reuse_search"]={k:v for k,v in reuse_report.items() if k!="library"}
        else:
            if schedule in ("bounded", "joint", "nested", "deep"):
                from .bounded_structure import fit_structure
                candidate=fit_structure(rows,targets,budget=budget,joint=schedule!="bounded",
                                        nested=schedule in ("nested","deep"), deep=schedule=="deep",
                                        growth_budget=growth_budget)
                counters={"experimental":True,"candidate_resources":{
                    "trials":candidate.trials,"expanded_nodes":candidate.expanded_nodes,
                    "expanded_node_budget":candidate.expanded_node_budget,
                    "execution_node_rows":candidate.execution_node_rows,
                    "cpu_seconds":candidate.cpu_seconds,"wall_seconds":candidate.wall_seconds,
                    "stop_reason":candidate.stop_reason}}
                if schedule in ("joint","nested","deep"):
                    counters["candidate_resources"]["joint"]=next(
                        (stage for stage in candidate.stages if stage["stage"]=="joint"), None)
                if schedule=="deep":
                    counters["candidate_resources"]["deep"]=next(
                        (stage for stage in candidate.stages if stage["stage"]=="deep"), None)
                if schedule in ("nested","deep"):
                    counters["candidate_resources"]["nested"]=next(
                        (stage for stage in candidate.stages if stage["stage"]=="nested"), None)
                if growth_budget:
                    counters["candidate_resources"].update(
                        base_budget=budget,growth_budget=growth_budget,
                        residual_graph=next((s for s in candidate.stages
                                             if s["stage"]=="residual_graph"),None))
                reuse_report.update(counters)
                extra_evidence["bounded_search"]=counters["candidate_resources"]
            else:
                candidate=fit(rows,targets,budget=budget,schedule=schedule)
            if candidate.capability is None:
                raise ValueError("no executable training candidate")
            model=candidate.capability
            try:
                val_loss=_mse(model,val_rows,val_targets)
            except (ArithmeticError,ValueError):
                val_loss=None
            passed=val_loss is not None and val_loss<=1e-8 and candidate.train_loss<=1e-8
        if feedback is not None:
            extra_evidence["feedback_stream_id"]=feedback["stream_id"]
            require_active=tuple(sorted(set(require_active)|set(feedback_active)))
        current = memory.publish(context, signature, _content(model), dependencies=dependencies,
                                 evidence={"passed": bool(passed), "validation": evidence,
                                           "mse": val_loss, "train_mse": candidate.train_loss,
                                           **extra_evidence},
                                 receipt="external-result:" + request,require_active=require_active,
                                 examples=(list(zip(rows,targets)),list(zip(val_rows,val_targets))))
        if "blocked_reason" in current:
            reuse_report["blocked_reason"]=current["blocked_reason"]
        return {"published": current["status"] == "active" and current.get("validation_passed", True),
                "release_id": current["id"], "status": current["status"], "validation_mse": val_loss,
                "train_mse": candidate.train_loss, "trials": candidate.trials,
                "revalidated": current.get("revalidated", False), "replayed": False, "schedule": schedule,
                **stage_report,**reuse_report}


def predict(*, store, release_id, observations_path):
    """Predict values for declared, unlabelled observations; no learning on query."""
    world = _load_world(observations_path)
    if not Path(store).is_file():
        raise ValueError("research ledger does not exist")
    with Memory(store) as memory:
        release = memory.get(release_id)
        if release["status"] != "active":
            raise ValueError("release is not active")
        signature = release["signature"]
        if not isinstance(signature, dict) or "numeric_contract" not in signature:
            raise ValueError("release has no external numeric observation contract")
        if "task_contract" in signature:
            raise ValueError("versioned task predictions require stage-run with exact source and time contracts")
        contract = NumericContract.from_record(signature["numeric_contract"])
        cap, library = _resolve_release(memory, release_id)
        if set(cap.params) != set(contract.feature_names):
            raise ValueError("capability does not match the declared numeric contract")
        predictions = {}
        for observation in world.observations:
            row = contract.observed_features(observation)
            predictions[observation.id] = cap.evaluate(tuple(row[p] for p in cap.params), library)
        return {"release_id": release_id, "predictions": predictions}


def diagnose_feedback(path, *, abs_tol):
    """Review paired training feedback without updating a prediction model."""
    from .gaps import GapDetector
    detector = GapDetector(abs_tol=abs_tol)
    decisions = []
    fields = {"event_id", "context", "episode", "features", "prediction", "outcome", "role", "model_id"}
    with Path(path).open(encoding="utf-8") as lines:
        for line in lines:
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or set(record) != fields:
                raise ValueError("feedback requires explicit event, context, episode, role, features, prediction and outcome")
            detector.predict(record["event_id"],record["context"],record["features"],record["prediction"],
                             role=record["role"],episode=record["episode"],model_id=record["model_id"])
            decision = detector.observe(record["event_id"], record["outcome"])
            decisions.append(decision)
    return {"status": detector.status(), "decisions": decisions,
            "note":"Residual patterns are diagnostic hypotheses, not proof of mechanism."}
