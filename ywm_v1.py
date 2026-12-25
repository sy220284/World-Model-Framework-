"""Run a bounded continual-learning and control experiment on CPU."""

import argparse
import json
import tempfile
from pathlib import Path
import torch
from benchmark import GOAL
from ywm_explore import explore
from ywm_planning import Planner
from ywm_rules import sample, loss, fit, Rule
from ywm_skills import generate, restore
from ywm_store import Library
from ywm_suite import Arena
from ywm_system import System
from ywm_state import result as task_result
from ywm_vision import Scene, Tracker, command


def control(rule, regime, seeds):
    return [
        System(rule.model(), Arena(regime, i), i).run(GOAL, 10)["final_distance"]
        for i in seeds
    ]


def learn_context(lib, name, start, count, *, temporal=False):
    env = Arena(name, start)
    probe = [sample(env, start)]
    # Context names label the experiment for scoring; retrieval uses prediction error.
    confirmation = [sample(env, start + i) for i in (6, 7)]
    known = lib.confirmed(probe, confirmation)
    test = [sample(env, start + 500 + i) for i in range(count)]
    if known is not None:
        return dict(
            context=name,
            event="reuse",
            transitions=24,
            equation=known.export(),
            test_mse=loss(known, test),
        )
    rule, seen, stats = explore(env, start + 1, temporal=temporal)
    random, _, _ = explore(env, start + 1, active=False, temporal=temporal)
    baseline = fit([seen[0]], 2)
    audit = [sample(env, start + 10 + i) for i in range(3)]
    retention = {
        k: [sample(Arena(k, 0), start + 20 + j)]
        for j, k in enumerate(lib.data["routes"])
    }
    seeds = list(range(start + 40, start + 40 + count))
    pair = [control(r, name, seeds) for r in (baseline, rule)]
    references = {k: control(r, name, seeds) for k, r in lib.references(name).items()}
    incumbent = lib.get(name) if name in lib.data["routes"] else baseline
    record = lib.promote(
        name,
        rule,
        probe + confirmation + seen,
        audit,
        retention,
        pair,
        seeds,
        references=references,
    )
    selected = rule if record["accepted"] else incumbent
    test_seeds = list(range(start + 250, start + 250 + count))
    return dict(
        context=name,
        event="admit" if record["accepted"] else "reject",
        equation=rule.export(),
        audit_mse=record["mse"],
        retention=record["retention"],
        baseline_mse=loss(baseline, test),
        test_mse=loss(selected, test),
        active_mse=loss(rule, test),
        random_mse=loss(random, test),
        control_before=control(incumbent, name, test_seeds),
        control_after=control(selected, name, test_seeds),
        **stats,
    )


def teach(lib, start):
    groups = [
        [sample(Arena("normal", 0), start + 10 * k + i) for i in range(2)]
        for k in range(4)
    ]
    for name, sign in (("follow", 1), ("mirror", -1)):
        lib.data["skills"][name] = generate(
            groups, lambda e, stage: e.states[:, 1, :2] * (sign if stage else 1)
        )
    lib.save()


@torch.no_grad()
def vision_trial(
    lib,
    instruction,
    d,
    seed,
    rule,
    oracle=False,
    steps=12,
    *,
    regime="wind",
    trace=None,
):
    task = command(instruction)
    program = restore(lib.data["skills"][task])
    model = rule.model()
    scene = Scene(seed, d, regime)
    tracker = Tracker()
    planner = Planner("cem")
    rng = torch.Generator().manual_seed(seed)
    distances = []
    state_errors = []
    prior = None
    for i in range(steps):
        # Consume identical camera noise even for the state-input comparison.
        frame = scene.frame(hide=i == 3)
        x = scene.x if oracle else tracker.observe(*frame, prior=prior)
        state_errors.append(float((x[:, :d] - scene.x[:, :d]).square().mean()))
        h = min(planner.horizon, steps - i)
        forecast = model.rollout(x[None], torch.zeros(1, h, 2, d), tick=i)[0][0]
        target = program(forecast)
        action = planner.choose(
            lambda pair: model.rollout(*pair, tick=i)[0], rng, x, target, "track"
        )
        if trace is not None:
            trace.append(
                dict(
                    estimate=x.tolist(),
                    action=action.tolist(),
                    innovation=None
                    if prior is None
                    else float((prior[:, :d] - x[:, :d]).square().mean()),
                )
            )
        prior = model(x[None], action[None], tick=i)[0][0]
        scene.step(action)
        # Score against the task definition, never against the generated program.
        expected = scene.x[1, :d] * (1 if task == "follow" else -1)
        distances.append(float((scene.x[0, :d] - expected).norm()))
    return dict(
        final=distances[-1],
        mean=sum(distances) / steps,
        position_mse=sum(state_errors) / steps,
        misses=tracker.missed,
        **task_result(distances, float(scene.x[0, d:].norm()), 0, "track"),
    )


def run(path, seed=40000, count=5):
    if count < 1 or count > 100 or seed < 0:
        raise ValueError("invalid seed or count")
    if Path(path).exists():
        raise FileExistsError("choose a new checkpoint for an independent experiment")
    lib = Library(path)
    lib.data["reserved"] = [[seed, seed + 8000]]
    lib.save()
    events = []
    for i, name in enumerate(("normal", "wind", "dynamic", "local", "normal")):
        lib = Library(path)
        events.append(learn_context(lib, name, seed + 1000 * i, count))
    lib = Library(path)
    teach(lib, seed + 5000)
    lib = Library(path)
    rule = lib.confirmed(
        [sample(Arena("wind", 0), seed + 6000)],
        [sample(Arena("wind", 0), seed + i) for i in (6001, 6002)],
    )
    if rule is None:
        return dict(events=events, status="no validated wind model")
    events.append(learn_context(lib, "wind", seed + 7000, count))
    tasks = {}
    for d in (2, 3):
        for instruction in ("跟踪右侧物体", "mirror the right object"):
            for oracle in (False, True):
                name = f"{d}D/{command(instruction)}/{'state' if oracle else 'camera'}"
                tasks[name] = [
                    vision_trial(lib, instruction, d, seed + 6100 + i, rule, oracle)
                    for i in range(count)
                ]
    # Exercise a durable rollback on a copy, never change the published checkpoint.
    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp) / "recovery.json"
        clone.write_bytes(Path(path).read_bytes())
        expected = lib.data["versions"][-1]
        Library(clone).rollback()
        if Library(clone).data["routes"] != expected:
            raise RuntimeError("rollback failed")
    return dict(
        rollback_verified=True,
        status="evaluated",
        seed=seed,
        count=count,
        events=events,
        skills=lib.data["skills"],
        tasks=tasks,
    )


def deploy(path, instruction, regime, seed, d, count=5):
    """Run on a separate deployment stream. Don't use final benchmark scores to learn."""
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    if (
        regime not in ("normal", "wind", "local")
        or d not in (2, 3)
        or not 1 <= count <= 100
        or seed < 0
    ):
        raise ValueError("invalid deployment budget")
    lib = Library(path)
    restore(lib.data["skills"][command(instruction)])
    # Require a fresh seed block for probing, adaptation and execution.
    if any(seed < hi and seed + 1000 > lo for lo, hi in lib.data["reserved"]) or any(
        seed <= int(key.split(":")[1]) < seed + 1000 for key in lib.data["used"]
    ):
        raise ValueError("deployment seed range already used")
    lib.data["reserved"].append([seed, seed + 1000])
    event = learn_context(lib, regime, seed, count)
    if event["event"] == "reject":
        return dict(status="abstain", event=event)
    if event["event"] == "reuse":
        rule = Rule(**event["equation"])
        lib.data["used"].extend(f"env:{seed + i}" for i in (0, 6, 7))
    else:
        rule = lib.get(regime)
    trace = []
    result = vision_trial(
        lib, instruction, d, seed + 800, rule, regime=regime, trace=trace
    )
    lib.data["used"].append(f"env:{seed + 800}")
    lib.data["audit"].append(
        dict(
            event="deployment",
            seed=seed,
            regime=regime,
            instruction=instruction,
            trace=trace,
            result=result,
            equation=rule.export(),
        )
    )
    lib.save()
    return dict(status="executed", event=event, result=result)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=40000)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--deploy", choices=["normal", "wind", "local"])
    parser.add_argument("--dimension", type=int, choices=[2, 3], default=2)
    parser.add_argument("--instruction", default="跟踪右侧物体")
    args = parser.parse_args()
    if args.deploy:
        if not args.checkpoint:
            parser.error("--deploy requires --checkpoint")
        result = deploy(
            args.checkpoint,
            args.instruction,
            args.deploy,
            args.seed,
            args.dimension,
            args.count,
        )
    else:
        with tempfile.TemporaryDirectory() as tmp:
            result = run(
                args.checkpoint or Path(tmp) / "library.json", args.seed, args.count
            )
    print(json.dumps(result, indent=2, allow_nan=False))
