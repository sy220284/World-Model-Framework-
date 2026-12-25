"""One real checkpoint across processes. Frozen evaluation is in ywm_evolution."""

import argparse
import json
from pathlib import Path
import numpy as np
from ywm_arena import trials
from ywm_evolution import generation, measure, TOL, FAMILIES
from ywm_meta import update_generator
from ywm_program import execute
from ywm_store import Library


def replay(roots, task, seed):
    """Use actual per-tick motion as an independent check on the batched scorer."""
    batch = trials(task, seed, n=1, dimension=3)
    commands = execute(roots, batch.obs)
    if not batch.moving:
        return dict(error=float(np.linalg.norm(commands[0] - batch.truth)))
    x = batch.obs["ego"].copy()
    v = np.clip(commands[0] / batch.steps, -0.38, 0.38)
    path = [x[0].tolist()]
    for _ in range(int(batch.steps.item())):
        x += v
        path.append(x[0].tolist())
    terminal = v if len(commands) == 1 else np.clip(commands[1], -0.38, 0.38)
    return dict(
        error=float(np.linalg.norm(x - batch.truth)),
        path=path,
        terminal_speed=float(np.linalg.norm(terminal)),
        energy=float((v**2).sum() * batch.steps.item()),
    )


def cycle(path, task, start, budget=1200):
    if start < 0 or not 10 <= budget <= 5000:
        raise ValueError("invalid run parameters")
    lib = Library(path)
    lin = lib.lineage
    if task == "rollback":
        lin.rollback()
        return lin.snapshot()
    if task == "generator":
        return update_generator(lin, start)
    if task not in FAMILIES:
        raise ValueError("unknown task")
    if set(range(start, start + 20)).intersection(lin.data["used"]):
        raise ValueError("previously used seeds")
    key = lin.data["active"].get(task)
    probe = trials(task, start)
    if key and probe.loss(lin.programs[key]) <= TOL:
        event = "reuse"
        lin.data["used"].extend(range(start, start + 20))
        lib.save()
    else:
        record, _, _ = generation(lib, task, start, True, budget)
        if not record["accepted"]:
            return dict(event="abstain", evidence=record)
        event = "generated"
    lib = Library(path)
    key = lib.lineage.data["active"][task]
    roots = lib.lineage.roots()[key]
    result = dict(
        event=event,
        task=task,
        start=start,
        key=key,
        parents=lib.lineage.data["catalog"][key]["parents"],
        fresh=measure(trials(task, start + 19, n=64, dimension=3), roots),
        replay=replay(roots, task, start + 18),
    )
    lib.lineage.data["events"].append(result)
    lib.save()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("task", choices=(*FAMILIES, "generator", "rollback"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, default=1200)
    args = parser.parse_args()
    print(
        json.dumps(
            cycle(args.checkpoint, args.task, args.seed, args.budget),
            indent=2,
            allow_nan=False,
        )
    )
