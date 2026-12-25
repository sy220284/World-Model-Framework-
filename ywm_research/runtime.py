"""Demonstrate observation, gap-driven learning, validation and persistent reuse."""
import json
from statistics import mean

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


def _resolve_release(memory, release_id, stack=()):
    """Resolve precisely the validated releases committed as dependencies."""
    if release_id in stack:
        raise ValueError("cyclic release dependency")
    release = memory.get(release_id)
    if release["status"] not in {"active", "validated", "retired"}:
        raise ValueError("unvalidated or quarantined release")
    data = release["program"]
    cap = Capability(tuple(data["params"]), Expr.from_json(data["expr"]))
    children, library = {}, {}
    for dependency in release["dependencies"]:
        child, subtree = _resolve_release(memory, dependency, (*stack, release_id))
        if child.id in children:
            raise ValueError("ambiguous content identity across direct dependencies")
        children[child.id] = child
        for key, value in {child.id: child, **subtree}.items():
            if key in library and _content(library[key]) != _content(value):
                raise ValueError("conflicting dependency content")
            library[key] = value
    if _refs(cap.expr) != set(children):
        raise ValueError("stored expression and release dependency set differ")
    cap.expr.validate(library, allowed_vars=cap.params)
    return cap, library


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
    existing = memory.active(context, signature)
    if existing:
        release = existing[0]
    else:
        result = fit(train, labels, budget=120, validation_rows=val,
                     validation_targets=val_labels, library={parent_cap.id: parent_cap})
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


def demo(path):
    """Run a deterministic, small, invented inventory scenario (not a benchmark)."""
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
        active = memory.active(context=_CONTEXT, signature=signature)
        reused = bool(active)
        trials = 0
        if reused:
            stored = active[0]
            capability, _ = _resolve_release(memory, stored["id"])
        else:
            result = fit(gap.rows, gap.targets, budget=500,
                         validation_rows=val_rows, validation_targets=val_labels)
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
        return {"domain": _DOMAIN, "world_digest": train.digest(),
                "gap": {"observations": len(gap.event_ids), "context": gap.context},
                "published": True, "reused": reused, "capability_id": stored["id"],
                "trials": trials, "baseline_mse": baseline,
                "validation_mse": stored["evidence"]["mse"],
                "content_id": capability.id, "transfer": transferred,
                "retention": {"mse": held_mse, "passed": held_mse <= 1e-8}}


def status(path):
    if not path.is_file():
        raise ValueError("research ledger does not exist")
    with Memory(path) as memory:
        return {"ledger": memory.status(), "active_ids": [entry["id"] for entry in memory.active()]}
