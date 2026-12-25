"""Run the four-arm capability experiment. No holdout result feeds search."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
from ywm_arena import trials
from ywm_curriculum import baseline, focus, objective, propose
from ywm_meta import update_generator
from ywm_graph import Gate
from ywm_program import execute
from ywm_search import discover
from ywm_store import Library

FAMILIES = ("forecast", "intercept", "occluded", "stop")
TOL = 1e-8


def measure(batch, roots):
    costs = batch.costs(*execute(roots, batch.obs))
    return dict(
        loss=float(costs.mean()),
        success=float((costs <= TOL).mean()),
        worst=float(costs.max()),
    )


def generation(
    lib,
    name,
    start,
    accumulate,
    limit,
    *,
    shuffle=False,
    uniform=False,
    bank=None,
    policy=None,
):
    lineage = lib.lineage
    data = lineage.data
    keys = list(range(start, start + 20))
    if set(data["used"]).intersection(keys):
        raise ValueError("exposed generation")
    if bank is None:
        bank = lineage.roots()
    if policy is None:
        policy = data["policy"]
    probe = trials(name, start)
    prior = baseline(probe, bank)
    gap = propose(probe, prior)
    train = trials(name, start + 1)
    roots, stats = discover(
        train.obs,
        objective(train, None if uniform else gap),
        bank,
        policy,
        limit,
        shuffle=start if shuffle else None,
        dual=name == "stop",
    )
    audit = trials(name, start + 2)
    audit_loss = audit.loss(roots)
    retained = {}
    for j, task in enumerate(FAMILIES):
        if task in data["active"]:
            old = lineage.programs[data["active"][task]]
            check = trials(task, start + 3 + j)
            retained[task] = [
                check.loss(old),
                check.loss(roots if name == task else old),
            ]
    accepted = Gate(TOL, 1e-12).accepts(audit_loss, audit.loss(prior)) and all(
        new <= old * 1.05 + 1e-12 for old, new in retained.values()
    )
    record = dict(
        event="capability",
        task=name,
        start=start,
        accepted=accepted,
        before=audit.loss(prior),
        audit=audit_loss,
        retained=retained,
        gap=gap,
        expression=[r.describe() for r in roots],
        **stats,
    )
    data["used"].extend(keys)
    data["events"].append(record)
    if accumulate and accepted:
        key = lineage.publish(name, roots, record)
        record["key"] = key
        record["parents"] = data["catalog"][key]["parents"]
    lib.save()
    return record, roots, prior


def arm(path, start, mode, policy, limit, *, shuffle=False, uniform=False, omit=False):
    pending = []
    snapshots = []
    for j, name in enumerate(FAMILIES):
        lib = Library(path)
        lin = lib.lineage
        if j == 0:
            lin.data["policy"] = policy.copy()
        excluded = []
        if omit and j:
            previous = lin.data["active"].get(FAMILIES[j - 1])
            if previous:
                excluded.append(previous)
        bank = lin.roots(excluded)
        snapshots.append(bank)
        record, roots, prior = generation(
            lib,
            name,
            start + 100 * j,
            mode in ("B", "D"),
            limit,
            bank=bank,
            shuffle=shuffle,
            uniform=uniform,
        )
        if "key" in record:
            roots = Library(path).lineage.roots()[record["key"]]
        pending.append((record, roots, prior))
    return pending, snapshots


def evaluate(pending):
    rows = []
    for record, roots, prior in pending:
        batch = trials(record["task"], record["start"] + 19, n=64, dimension=3)
        gap = record["gap"]
        result = measure(batch, roots)
        if gap:
            mask = focus(batch.obs, gap)
            if mask.any():
                result["recurrence"] = [
                    float((batch.costs(*execute(r, batch.obs))[mask] > TOL).mean())
                    for r in (prior, roots)
                ]
        deployed = roots if record["accepted"] else prior
        rows.append(
            dict(
                **record,
                test=result,
                deployed=measure(batch, deployed),
                direct=measure(batch, prior),
            )
        )
    return rows


def summarize(rows):
    return dict(
        cumulative=[
            sum(row["test"]["worst"] <= TOL and row["cost"] <= cap for row in rows)
            for cap in (200, 500, 1000, 1500)
        ],
        deployed_success=float(np.mean([r["deployed"]["success"] for r in rows])),
        direct_success=float(np.mean([r["direct"]["success"] for r in rows])),
        solved=sum(r["test"]["worst"] <= TOL for r in rows),
        success=float(np.mean([r["test"]["success"] for r in rows])),
        cost=sum(r["cost"] for r in rows),
        evaluations=sum(r["evaluated"] for r in rows),
    )


def experiment(folder, start=1000, repeats=3, limit=1200):
    if start < 0 or repeats < 1 or not 10 <= limit <= 5000:
        raise ValueError("invalid run parameters")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    meta = folder / "generator.json"
    begin = perf_counter()
    updates = [
        update_generator(Library(meta).lineage, start + i * 100) for i in range(3)
    ]
    policy = Library(meta).lineage.data["policy"]
    overhead = sum(u["train_cost"] + u["validation_cost"] for u in updates)
    groups = []
    for i in range(repeats):
        seed = start + 1000 * (i + 1)
        pending = {}
        for mode in ("A", "B", "C", "D", "random", "uniform", "ablate"):
            p = policy if mode in ("C", "D") else {}
            run, snaps = arm(
                folder / f"{i}-{mode}.json",
                seed,
                "B" if mode in ("uniform", "ablate") else mode,
                p,
                limit,
                shuffle=mode == "random",
                uniform=mode == "uniform",
                omit=mode == "ablate",
            )
            pending[mode] = run
            if mode == "B":
                frozen = snaps
        # Compare strategies on identical snapshots, without changing those snapshots.
        pending["same_bank"] = [
            generation(
                Library(folder / f"{i}-shared.json"),
                task,
                seed + 100 * j,
                False,
                limit,
                bank=frozen[j],
                policy=policy,
            )
            for j, task in enumerate(FAMILIES)
        ]
        groups.append({mode: evaluate(rows) for mode, rows in pending.items()})
    totals = {
        k: summarize([r for group in groups for r in group[k]]) for k in groups[0]
    }
    for k in ("C", "D", "same_bank"):
        totals[k]["including_meta"] = totals[k]["cost"] + overhead
    # Bootstrap whole curricula, keeping paired arms and tasks together.
    rng = np.random.default_rng(start)
    pairs = {}
    for left, right in (
        ("A", "B"),
        ("A", "C"),
        ("B", "D"),
        ("B", "same_bank"),
        ("ablate", "B"),
        ("uniform", "B"),
    ):
        delta = np.array(
            [
                summarize(g[right])["success"] - summarize(g[left])["success"]
                for g in groups
            ]
        )
        pairs[right + "-" + left] = dict(
            mean=float(delta.mean()),
            interval=np.quantile(
                rng.choice(delta, (2000, len(delta))).mean(1), [0.025, 0.975]
            ).tolist(),
        )
    return dict(
        paired=pairs,
        start=start,
        repeats=repeats,
        limit=limit,
        tolerance=TOL,
        policy=policy,
        updates=updates,
        overhead=overhead,
        summary=totals,
        groups=groups,
        seconds=perf_counter() - begin,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--budget", type=int, default=1200)
    args = p.parse_args()
    with TemporaryDirectory() as tmp:
        dest = args.out or Path(tmp) / "run"
        result = experiment(dest, args.seed, args.repeats, args.budget)
        (dest / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(json.dumps(result["summary"], indent=2))
