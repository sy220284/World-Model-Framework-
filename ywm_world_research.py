"""Optional, one-way observation adapter. The research package never imports the simulator."""

from ywm_research.backends import NumericContract
from ywm_research.memory import InactiveVersionError, Memory
from ywm_research.stage_runtime import StageStep
from ywm_research.stage_tasks import InputBinding, TaskContract, learn_stage_task
from ywm_research.world import Observation, Value, World


def _worlds(rows):
    questions, answers = [], []
    for episode, tick, axis, start, shift, end in rows:
        key = f"map-{episode}"
        entity = f"agent-0-{axis}"
        uid = f"{key}/{tick}/{axis}"
        questions.append(
            Observation(
                uid + "/q",
                key,
                "puzzle",
                entity,
                tick,
                dict(
                    coordinate=Value("number", start, "cells"),
                    step=Value("number", shift, "cells"),
                ),
            )
        )
        answers.append(
            Observation(
                uid + "/y",
                key,
                "puzzle",
                entity,
                tick + 1,
                dict(destination=Value("number", end, "cells")),
            )
        )
    return World("puzzle", questions), World("puzzle", answers)


def refresh_pins(path, data, minds):
    """Revoke cached closures at the decision boundary, including on restart."""
    motion = data.get("research", {})
    bindings = [(motion, minds[0], None)]
    for mind in minds:
        for axis, state in getattr(mind, "model", {}).get("published", {}).items():
            bindings.append((state, mind, int(axis)))
    inactive = Memory.inactive_pins(
        path, (state["release"] for state, _, _ in bindings if state.get("release"))
    )
    for state, mind, axis in bindings:
        if state.get("release") in inactive:
            state["suspended"] = state.pop("release")
            state["reason"] = "external"
            if axis is None:
                mind.forecast = None
            else:
                mind.metabolism.pop(axis, None)
                mind.shadow_costs.pop(axis, None)


def observe(path, data, s, before, known):
    """Learn free translation, excluding collisions and previously unknown actions."""
    state = data.setdefault("research", dict(train=[], validation=[], release=None))
    if state.get("release") or state.get("suspended") or known is None:
        return
    end = s["positions"][0]
    if list(before) == end:
        return
    train = state["train"]
    if len(train) >= 12 and train[-1][0] == s["seed"]:
        return
    batch = train if len(train) < 12 else state["validation"]
    for axis in range(2):
        pair = [before[axis], known[axis]]
        if any(row[3:5] == pair for row in train + state["validation"]):
            continue
        batch.append([s["seed"], s["tick"] - 1, axis, *pair, end[axis]])
        if len(batch) >= (12 if batch is train else 6):
            break
    if len(state["validation"]) < 6:
        return
    source = f"ywm-map/{data['mode']}/{data['seed']}/{data['agents']}"
    if "rules" in data:
        source += "/" + data["rules"]
    task = StageStep(
        "变",
        source,
        NumericContract(
            "puzzle",
            (("coordinate", "cells"), ("step", "cells")),
            "destination",
            "cells",
        ),
        TaskContract(
            "free-translation",
            (InputBinding("coordinate", "observed"), InputBinding("step", "observed")),
            1,
        ),
    )
    with Memory(path) as db:
        receipt = learn_stage_task(
            db, task, *_worlds(train), *_worlds(state["validation"]), source=source
        )
    if not receipt["published"]:
        raise ValueError("free translation failed validation")
    state.update(
        release=receipt["release_id"],
        task=task.to_record(),
        predictions=0,
        mismatches=0,
    )


def predictor(path, state):
    """Verify the exact active release on restart. Predict only a free-step estimate."""
    from ywm_research.stage_runtime import _resolve

    task = StageStep.from_record(state["task"])
    with Memory(path) as db:
        release, cap, _ = _resolve(db, task)
        if release["id"] != state["release"]:
            raise ValueError("world release changed")

    def forecast(pos, shift):
        result = []
        for x, v in zip(pos, shift, strict=True):
            y = cap.expr.evaluate(dict(coordinate=x, step=v))
            if abs(y - round(y)) > 1e-7 or abs(y) > 100:
                raise ValueError("invalid grid estimate")
            result.append(round(y))
        return tuple(result)

    return forecast


def _levels(rows, agent, axis):
    questions, answers = [], []
    for seed, tick, start, end in rows:
        episode = f"map-{seed}"
        entity = f"agent-{agent}-need-{axis}"

        def observation(field, t, value, episode=episode, entity=entity):
            return Observation(
                f"{episode}/{entity}/{t}/{field}",
                episode,
                "puzzle",
                entity,
                t,
                {field: Value("number", value, "points")},
            )

        questions.append(observation("level", tick, start))
        answers.append(observation("next_level", tick + 1, end))
    return World("puzzle", questions), World("puzzle", answers)


def bind_cost(db, state):
    """Pin the accepted predictor. Invalid predictions must not set survival deadlines."""
    from ywm_research.stage_runtime import _resolve

    release, cap, _ = _resolve(db, StageStep.from_record(state["task"]))
    if release["id"] != state["release"]:
        raise ValueError("body model release changed")
    # The finite sensor domain permits an exact lookup, with no SQLite in the planner.
    costs = {}
    for level in range(1, 101):
        rate = level - cap.expr.evaluate({"level": level})
        if not 0 < round(rate, 9) <= 100:
            raise ValueError("invalid predicted body consumption")
        costs[level] = round(rate, 9)
    def predict(level):
        return costs[level]

    if len(set(costs.values()))>1:
        # The level is a sufficient state only under this single-axis contract.
        # Build deadlines once, not once per route. Preserve fractional slack.
        deadlines = {}
        for level, rate in costs.items():
            if not float(rate).is_integer():
                raise ValueError("nonintegral level transition")
            deadlines[level] = level/rate if level<=rate else 1+deadlines[level-rate]
        predict.deadline = deadlines.__getitem__
    return predict


def _install_cost(db, mind, axis, state):
    # Passing a prediction gate is not permission to control the planner.
    # Research comparisons explicitly clone these closures onto frozen worlds.
    model = bind_cost(db, state)
    state["shadow"] = hasattr(model, "deadline")
    mind.shadow_costs.pop(axis, None)
    mind.metabolism.pop(axis, None)
    target = mind.shadow_costs if state["shadow"] else mind.metabolism
    target[axis] = model


def restore_costs(path, minds):
    with Memory(path) as db:
        for mind in minds:
            for axis, state in mind.model.get("published", {}).items():
                if state.get("release"):
                    _install_cost(db, mind, int(axis), state)


def _restart_samples(state, seed, reason):
    # Never recycle a veto or a counterexample into a fresh admission.
    state.update(train=[], validation=[], after_map=seed, reason=reason,
                 attempts=state.get("attempts", 0) + 1)
    state.pop("frozen", None)


def _ready(rows, state):
    if len(rows)<12:
        return False
    changes = sorted((x,x-y) for _,_,x,y in rows)
    boundaries = [(x,z) for (x,a),(z,b) in zip(changes,changes[1:]) if a!=b]
    # Only fit a switch if both adjacent levels have been witnessed.
    if boundaries:
        return len(boundaries)==1 and boundaries[0][1]-boundaries[0][0]==1
    # On a retry require coverage of the region where the old contract failed.
    # Only the live sensor level is carried forward, never a veto label.
    if "counterexample" in state:
        return changes[0][0]<=state["counterexample"][2]<=changes[-1][0]
    if state.get("attempts"):
        return changes[-1][0]-changes[0][0]>=60
    return True


def observe_costs(path, data, minds, s, before):
    """Only successful free moves supply training labels. Validate on later maps."""
    for agent, (mind, (pos, body)) in enumerate(zip(minds, before, strict=True)):
        if pos == tuple(s["positions"][agent]):
            continue
        for axis, (level, end) in enumerate(zip(body, s["bodies"][agent], strict=True)):
            if end <= 0:
                continue
            state = mind.model.setdefault("published", {}).setdefault(
                str(axis), dict(train=[], validation=[])
            )
            if state.get("release"):
                bound = mind.shadow_costs if axis in mind.shadow_costs else mind.metabolism
                predicted = level - bound[axis](level)
                state["checked"] += 1
                if abs(predicted - end) > 1e-7:
                    state["mismatches"] += 1
                    rid = state["release"]
                    with Memory(path) as db:
                        db.retire(rid, f"cost-drift/{rid}/{s['seed']}/{s['tick']}")
                    state["suspended"] = state.pop("release")
                    state["counterexample"] = [s["seed"],s["tick"]-1,level,end,predicted]
                    del bound[axis]
                    _restart_samples(state,s["seed"],"drift")
                continue
            if state.get("suspended") and state.get("reason") not in ("drift","rejected"):
                continue
            if s["seed"]<=state.get("after_map",-1):
                continue
            train, valid = state["train"], state["validation"]
            if not state.get("frozen") and _ready(train,state):
                state["frozen"] = True
            if state.get("frozen") and train[-1][0] == s["seed"]:
                continue
            if any(r[2] == level for r in train + valid):
                if not state.get("frozen") and any(r[2]==level and r[3]!=end for r in train):
                    _restart_samples(state,s["seed"],"rejected")
                continue
            (valid if state.get("frozen") else train).append(
                [s["seed"], s["tick"] - 1, level, end]
            )
            if len(valid) != 6:
                continue
            source = (
                f"body/{data['mode']}/{data['seed']}/{data['agents']}/{agent}/{axis}"
            )
            if "rules" in data:
                source += "/" + data["rules"]
            step = StageStep(
                "变",
                source,
                NumericContract(
                    "puzzle", (("level", "points"),), "next_level", "points"
                ),
                TaskContract(
                    "free-step-consumption", (InputBinding("level", "observed"),), 1
                ),
            )
            with Memory(path) as db:
                if state.get("suspended") and db.get(state["suspended"])["status"]=="quarantined":
                    state["reason"]="external"
                    continue
                try:
                    receipt = learn_stage_task(
                        db,
                        step,
                        *_levels(train, agent, axis),
                        *_levels(valid, agent, axis),
                        source=source, schedule="increments",
                    )
                except InactiveVersionError:
                    _restart_samples(state,s["seed"],"rejected")
                    continue
                if not receipt["published"]:
                    state["rejected"] = receipt["release_id"]
                    _restart_samples(state,s["seed"],"rejected")
                    continue
                if state.pop("suspended",None):
                    state["recoveries"]=state.get("recoveries",0)+1
                state.pop("reason",None)
                state.update(
                    task=step.to_record(),
                    release=receipt["release_id"],
                    checked=0,
                    mismatches=0,
                )
                _install_cost(db, mind, axis, state)
