"""Predict first, then learn from delayed observations. No code in stream records."""

from copy import deepcopy
from hashlib import sha256
import json
import numpy as np
from ywm_capabilities import (
    empty,
    graph,
    publish,
    synthesize,
    learn,
    loss,
    leaves,
    abstractions,
)
from ywm_program import INPUTS, V, execute
from ywm_store import Library
from ywm_v4 import slots

TOL = 1e-10


def arrays(raw):
    if not isinstance(raw, dict) or not raw or not set(raw) <= INPUTS.keys():
        raise ValueError("unknown ports")
    x = {k: np.asarray(v, dtype=float) for k, v in raw.items()}
    shapes = {v.shape for k, v in x.items() if INPUTS[k] == V}
    if len(shapes) != 1:
        raise ValueError("need matching vector inputs")
    shape = next(iter(shapes))
    if len(shape) != 2 or not 1 <= shape[0] <= 4096 or not 1 <= shape[1] <= 32:
        raise ValueError("invalid dimensions")
    for k, v in x.items():
        if not np.isfinite(v).all() or np.abs(v).max(initial=0) > 1e6:
            raise ValueError("invalid observation")
        if INPUTS[k] != V and (v.shape != (shape[0], 1) or (v < 1e-4).any()):
            raise ValueError("expected positive time column")
    return x, shape


def read_block(block):
    x, shape = arrays(block["inputs"])
    y = np.asarray(block["targets"], dtype=float)
    if y.shape != shape or not np.isfinite(y).all() or abs(y).max() > 1e6:
        raise ValueError("invalid delayed labels")
    return x, y


def subset(x, idx):
    return {k: v[idx] for k, v in x.items()}


def queries(committee, pool, n):
    """Choose interventions before observing their outcomes."""
    pred = np.stack([execute((x,), pool)[0] for x in committee])
    variance = pred.var(0).mean(1)
    return np.argsort(-variance, kind="stable")[:n], float(variance.max())


def evaluate(memory, context, raw):
    x, _ = arrays(raw)
    key = memory["active"].get(context)
    if not key:
        return dict(status="abstain", reason="unknown context")
    model = graph(memory)[key]
    if any(a.op not in x for a in leaves(model)):
        return dict(status="abstain", reason="incompatible ports")
    pred = execute((model,), x)[0]
    if not np.isfinite(pred).all():
        return dict(status="abstain", reason="invalid output")
    return dict(status="predicted", key=key, output=pred.tolist())


def cycle(memory, context, train, pool, observe, audit, budget=180, arm="E", extras=()):
    """Two search passes. Only the selected pool labels are requested."""
    if arm not in ("A", "B", "C", "D", "E") or not 48 <= budget <= 4096:
        raise ValueError("invalid arm or budget")
    x, y = train
    roots = graph(memory)
    previous = memory["active"].get(context)
    incumbent = roots.get(previous)
    compatible = incumbent is not None and all(a.op in x for a in leaves(incumbent))
    prior = loss(incumbent, x, y) if compatible else None
    event = dict(
        context=context, prior=prior, previous=previous, revision=memory["revision"] + 1
    )
    if compatible and prior <= TOL:
        # Audit can veto reuse, but cannot teach the search strategy.
        passed = loss(incumbent, *audit) <= TOL
        if not passed:
            memory["active"].pop(context)
        memory["revision"] += 1
        return dict(
            **event,
            status="reused" if passed else "abstain",
            key=previous if passed else None,
            spent=0,
        )
    pilot, first, committee = synthesize(memory, x, y, budget // 3, arm, extras)
    idx, spread = queries(committee, pool, 4)
    outcomes = observe(idx)
    if outcomes.shape != (len(idx), y.shape[1]) or not np.isfinite(outcomes).all():
        raise ValueError("bad intervention response")
    challenged = loss(pilot, subset(pool, idx), outcomes)
    new = {k: np.concatenate((v, pool[k][idx])) for k, v in x.items()}
    labels = np.concatenate((y, outcomes))
    # If replay fails to explain the interventions, release the second pass
    # to the cold generator instead of spending the same budget on replay twice.
    strategy = "A" if arm == "E" and challenged > TOL else arm
    if first["fit"] and challenged <= TOL:
        root, info = pilot, dict(first, train=loss(pilot, new, labels))
        spent, duplicates = first["spent"], first["duplicates"]
    else:
        root, info, _ = synthesize(
            memory, new, labels, budget - budget // 3, strategy, extras
        )
        spent, duplicates = (
            first["spent"] + info["spent"],
            first["duplicates"] + info["duplicates"],
        )
    if arm in ("D", "E"):
        learn(memory, info)
    after = loss(root, *audit)
    before = loss(incumbent, *audit) if compatible else None
    valid = info["fit"] and after <= TOL
    status = "abstain"
    if valid and (before is None or before > TOL):
        publish(memory, context, root, info["source"])
        status = "admitted"
    elif before is not None and before <= TOL and prior <= TOL:
        status = "reused"
    else:
        # Quarantine a failing release. Keep its program for future revalidation.
        memory["active"].pop(context, None)
    memory["revision"] += 1
    return dict(
        **event,
        status=status,
        key=memory["active"].get(context),
        audit=after,
        before=before,
        query=idx.tolist(),
        disagreement=spread,
        counterexample=challenged,
        spent=spent,
        duplicates=duplicates,
        candidate=root.describe(),
        source=info["source"],
        order=info["order"],
        strategy=strategy,
        train=info["train"],
    )


def snapshot(lib):
    return lib.data["growth"].setdefault(
        "continual", dict(model=empty(), seen={}, events=[], checkpoints=[])
    )


def camera_templates(lib):
    _, bank = slots(lib)
    return [r[0] for r in bank.values()]


def process(path, record, budget=180):
    lib = Library(path)
    state = snapshot(lib)
    if not isinstance(record, dict):
        raise ValueError("expected JSON object")
    name = (
        record.get("context")
        if "context" in record
        else "auto:" + ",".join(sorted(record["inputs"]))
    )
    if not isinstance(name, str) or not name or len(name) > 128:
        raise ValueError("invalid context")
    if "targets" not in record:
        if "pool" in record:
            raise ValueError("probe needs training examples")
        return evaluate(state["model"], name, record["inputs"])
    if "pool" in record:
        # Interactive active learning. No pool label or admission access.
        x, y = read_block(record)
        pool, shape = arrays(record["pool"])
        if set(x) != set(pool) or shape[1] != y.shape[1] or not 48 <= budget <= 4096:
            raise ValueError("incompatible experiment pool")
        _, info, committee = synthesize(
            state["model"], x, y, budget // 3, extras=camera_templates(lib)
        )
        idx, variance = queries(committee, pool, 4)
        return dict(
            status="query",
            indices=idx.tolist(),
            disagreement=variance,
            spent=info["spent"],
        )

    x, y = read_block(record)
    if len(y) < 24:
        raise ValueError("need at least 24 independent rows")
    # Chronological split. Block exact repeat inputs across learn and audit,
    # including previously exposed data under the same stream contract.
    ids = [
        sha256(
            json.dumps(
                {k: x[k][i].tolist() for k in sorted(x)}, allow_nan=False
            ).encode()
        ).hexdigest()
        for i in range(len(y))
    ]
    if len(set(ids)) != len(ids) or set(ids).intersection(state["seen"]):
        raise ValueError("duplicate or exposed sample")
    cut = len(y) // 3
    model = state["model"]
    prior = deepcopy(model)
    event = cycle(
        model,
        name,
        (subset(x, slice(0, cut)), y[:cut]),
        subset(x, slice(cut, 2 * cut)),
        lambda idx: y[cut + idx],
        (subset(x, slice(2 * cut, None)), y[2 * cut :]),
        budget,
        extras=camera_templates(lib),
    )
    state["seen"].update(dict.fromkeys(ids, model["revision"]))
    state["checkpoints"].append(prior)
    del state["checkpoints"][:-8]
    state["events"].append(event)
    lib.save()
    return event


def revert(path):
    lib = Library(path)
    state = snapshot(lib)
    if not state["checkpoints"]:
        raise ValueError("no continual snapshot")
    previous = state["checkpoints"].pop()
    graph(previous)
    previous["revision"] = state["model"]["revision"] + 1
    state["model"] = previous
    event = dict(status="reverted", revision=previous["revision"])
    state["events"].append(event)
    lib.save()
    return event


def describe(lib):
    state = snapshot(lib)
    model = state["model"]
    roots = graph(model)
    return dict(
        revision=model["revision"],
        skills=len(roots),
        active=model["active"],
        abstracts=len(abstractions(roots)),
        episodes=len(model["episodes"]),
        snapshots=len(state["checkpoints"]),
    )
