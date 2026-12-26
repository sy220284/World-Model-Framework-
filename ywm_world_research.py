"""Optional, one-way observation adapter. The research package never imports the simulator."""

from ywm_research.backends import NumericContract
from ywm_research.memory import Memory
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


def observe(path, data, s, before, known):
    """Learn free translation, excluding collisions and previously unknown actions."""
    state = data.setdefault("research", dict(train=[], validation=[], release=None))
    if state["release"] or known is None:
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
