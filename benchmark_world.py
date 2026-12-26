"""Matched map resets, one training history, independent frozen actions per arm."""

import argparse
import csv
import json
from copy import deepcopy
from itertools import pairwise
from statistics import mean
from time import process_time_ns

from ywm_childhood import Life, birth
from ywm_deliberation import NODES, Deliberate
from ywm_infant import Mind, newborn

GUIDANCE = ("planner", "guided", "landmarks")
ARMS = ("newborn", "shallow", "classic5", "planner", "growth", "adaptive")


def train(seed, count):
    state = birth(seed, 2, "grove", policy="growth")
    sim = Life(state)
    while state["episode"] < count or state["current"]:
        sim.tick()
    return state["people"]


def run(people, seed, mode, arm):
    state = birth(seed, 2, mode, policy="planner")
    state["people"] = deepcopy(people)
    if arm == "newborn":
        state["people"][0] = newborn()
    m = state["people"][0]
    sim = Life(state, learning=False)
    if arm == "classic5":
        sim.minds[0] = Mind(m, False, depth=5)
    else:
        sim.minds[0] = Deliberate(
            m,
            arm if arm in ("growth", "adaptive", "guided", "landmarks") else "planner",
            learning=False,
            depth=2 if arm == "shallow" else 5,
        )
    g = m["growth"]
    start = m["activations"], m["completions"], g["nodes"], g["chain_calls"]
    prior_hints = g.get("hints", 0)
    t = process_time_ns()
    while not state["recent"]:
        sim.tick()
    elapsed = process_time_ns() - t
    row = state["recent"][0]
    calls = m["activations"] - start[0]
    ok = m["completions"] - start[1]
    nodes = g["nodes"] - start[2]
    if arm != "classic5" and (g["peak_nodes"] > NODES or nodes > row["tick"] * NODES):
        raise AssertionError("node budget exceeded")
    if (
        calls
        != sum(g["outcomes"].values()) - sum(people[0]["growth"]["outcomes"].values())
        and arm != "newborn"
    ):
        raise AssertionError("unaccounted skill exit")
    return dict(
        map_seed=seed,
        mode=mode,
        arm=arm,
        win=int(row["survived"]),
        steps=row["tick"],
        blocked=row["blocked"][0],
        harvest=row["harvest"][0],
        calls=calls,
        completed=ok,
        chains=g["chain_calls"] - start[3],
        nodes=nodes if arm != "classic5" else None,
        **({"hints": g.get("hints", 0) - prior_hints} if arm in GUIDANCE[1:] else {}),
        cpu_us=elapsed // 1000,
    )


def summarize(rows):
    result = {}
    for arm in ARMS:
        sub = [r for r in rows if r["arm"] == arm]
        result[arm] = {
            "wins": sum(x["win"] for x in sub),
            "n": len(sub),
            "steps": round(mean(x["steps"] for x in sub), 2),
            "cpu_us_per_tick": round(
                sum(x["cpu_us"] for x in sub) / sum(x["steps"] for x in sub), 2
            ),
            "calls": sum(x["calls"] for x in sub),
            "chains": sum(x["chains"] for x in sub),
            "completed": sum(x["completed"] for x in sub),
        }

    def pairs(a, b):
        def by_key(arm):
            return {
                (x["seed"], x["mode"], x["map_seed"]): x["win"]
                for x in rows
                if x["arm"] == arm
            }

        u, v = by_key(a), by_key(b)
        if u.keys() != v.keys() or len(u) != len(rows) // len(ARMS):
            raise ValueError("unpaired rows")
        return {
            "gained": sum(u[k] > v[k] for k in u),
            "lost": sum(u[k] < v[k] for k in u),
        }

    for a, b in [
        ("growth", "planner"),
        ("adaptive", "growth"),
        ("planner", "classic5"),
    ]:
        result[a + " vs " + b] = pairs(a, b)
    return result


def benchmark(seeds, training, tests, arms=ARMS):
    if (
        not 1 <= training <= 1000
        or not 1 <= tests <= 1000
        or not seeds
        or min(seeds) < 0
    ):
        raise ValueError("invalid map range")
    ordered = sorted(seeds)
    if any(b - a < training + tests for a, b in pairwise(ordered)):
        raise ValueError("overlapping map ranges")
    for seed in seeds:
        people = train(seed, training)
        for mode in ("grove", "islands"):
            for k in range(tests):
                # Rotate order to distribute cache warmup. Every run gets a fresh clone.
                for i in range(len(arms)):
                    arm = arms[(i + k) % len(arms)]
                    yield dict(
                        seed=seed,
                        training=training,
                        **run(people, seed + training + k, mode, arm),
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--training", type=int, default=24)
    parser.add_argument("--tests", type=int, default=20)
    parser.add_argument("--csv")
    parser.add_argument("--guidance", action="store_true")
    args = parser.parse_args()
    if args.seeds is None:
        args.seeds = (
            [340000, 350000, 360000, 370000]
            if args.guidance
            else [240000, 250000, 260000, 270000]
        )
    if args.guidance:
        rows = list(benchmark(args.seeds, args.training, args.tests, GUIDANCE))
        for r in rows:
            r.setdefault("hints", 0)
    else:
        rows = list(benchmark(args.seeds, args.training, args.tests))
    if args.csv:
        with open(args.csv, "x", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    if args.guidance:
        for arm in GUIDANCE:
            sub = [r for r in rows if r["arm"] == arm]
            print(
                arm,
                len(sub),
                sum(r["win"] for r in sub),
                mean(r["steps"] for r in sub),
                sum(r["hints"] for r in sub),
            )
    else:
        print(json.dumps(summarize(rows), indent=2))
