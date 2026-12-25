"""Five matched arms on deterministic, delayed vector laws and unseen dimensions."""

import argparse
import json
import numpy as np
from ywm_capabilities import empty, graph, loss, abstractions
from ywm_continual import cycle, TOL


def inputs(rng, d, n, scale=1.0):
    return dict(
        position=rng.uniform(-scale, scale, (n, d)),
        velocity=rng.uniform(-scale, scale, (n, d)),
        horizon=rng.integers(1, 7, (n, 1)).astype(float),
    )


def world(name, x):
    p, v, h = (
        (x["position"], x["velocity"], x["horizon"])
        if "position" in x
        else (x["ego"], x["offset"], x["age"])
    )
    return {
        "travel": lambda: p + v * h,
        "balance": lambda: p - v * h,
        "yield": lambda: p * h + v,
        "rate": lambda: (p - v) / h,
        "drift": lambda: v - p * h,
        "flux": lambda: (v - p) / h,
        "blend": lambda: (p + v) / 2,
        "gate": lambda: np.where(v > 0, p, v),
        "demand": lambda: p * v,
        "decay": lambda: p / (1 + abs(p)),
        "ratio": lambda: (p + v) / h,
        "nonlinear": lambda: np.sin(p) + v,
        "load": lambda: p + v / (1 + abs(v)),
        "feedback": lambda: (p - v) / (1 + abs(p - v)),
        "net": lambda: p * v - v,
        "adjust": lambda: (p + v) * h,
        "spend": lambda: p - v / h,
        "compound": lambda: p + (v * h) / (1 + abs(v * h)),
        "supply": lambda: p * h - v,
        "cross": lambda: p + v * p,
        "signed": lambda: np.where(v > 0, p, -p),
    }[name]()


TASKS = (
    "blend",
    "demand",
    "rate",
    "travel",
    "balance",
    "decay",
    "flux",
    "yield",
    "gate",
    "drift",
    "ratio",
    "nonlinear",
)


CHALLENGE = (
    "load",
    "feedback",
    "net",
    "adjust",
    "spend",
    "compound",
    "supply",
    "cross",
    "signed",
)


def experiment(seed, budget, arm, tasks=TASKS):
    memory = empty()
    rng = np.random.default_rng(seed)
    logs = []
    # Same order for all arms. Third generation uses new names and new dimensions.
    for generation in range(3):
        for name in rng.permutation(tasks):
            name = str(name)
            context = f"{generation}/{name}"
            d = generation + 2
            x, pool, audit, test = [
                inputs(rng, dim, n, s)
                for dim, n, s in ((d, 12, 1), (d, 24, 1.5), (d, 16, 1), (d + 1, 32, 2))
            ]
            if generation == 2:
                x, pool, audit, test = [
                    dict(ego=b["position"], offset=b["velocity"], age=b["horizon"])
                    for b in (x, pool, audit, test)
                ]
            event = cycle(
                memory,
                context,
                (x, world(name, x)),
                pool,
                lambda i: world(name, {k: v[i] for k, v in pool.items()}),
                (audit, world(name, audit)),
                budget,
                arm,
            )
            # Score outside the learner. No final outcomes are written back.
            valid = event["status"] == "admitted"
            err = (
                loss(graph(memory)[event["key"]], test, world(name, test))
                if valid
                else None
            )
            if arm == "A":
                memory = empty()
            logs.append(
                dict(
                    task=name,
                    generation=generation,
                    passed=valid and err <= TOL,
                    error=err,
                    spent=event["spent"],
                    source=event["source"],
                    candidate=event["candidate"],
                )
            )
    return logs, len(abstractions(graph(memory)))


def report(seeds, budget, tasks=TASKS):
    rows = {}
    for arm in "ABCDE":
        trials = [experiment(s, budget, arm, tasks) for s in seeds]
        logs = [r for trial, _ in trials for r in trial]
        rows[arm] = dict(
            passed=sum(r["passed"] for r in logs),
            total=len(logs),
            by_seed=[sum(r["passed"] for r in t) for t, _ in trials],
            generations=[
                sum(r["passed"] for r in logs if r["generation"] == g) for g in range(3)
            ],
            cost_by_generation=[
                float(np.mean([r["spent"] for r in logs if r["generation"] == g]))
                for g in range(3)
            ],
            mean_cost=float(np.mean([r["spent"] for r in logs])),
            abstractions=[n for _, n in trials],
            macro_wins=sum(
                r["passed"] and r["source"].startswith("macro:") for r in logs
            ),
            reuse_wins=sum(
                r["passed"] and r["source"].startswith("reuse:") for r in logs
            ),
            by_task={
                k: sum(r["passed"] for r in logs if r["task"] == k) for k in tasks
            },
            example=trials[0][0],
        )
    return dict(seeds=list(seeds), budget=budget, arms=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=710000)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--budget", type=int, default=180)
    p.add_argument("--challenge", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            report(
                range(a.seed, a.seed + a.repeats),
                a.budget,
                CHALLENGE if a.challenge else TASKS,
            ),
            allow_nan=False,
            indent=2,
        )
    )
