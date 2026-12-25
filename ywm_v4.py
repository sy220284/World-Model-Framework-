"""Bounded program growth for all six modules, with a single atomic release."""

import argparse
from copy import deepcopy
import json
from ywm_curriculum import failure_slice, focus
from ywm_graph import Gate
from ywm_lineage import Lineage, initial
from ywm_meta import propose_policy
from ywm_modules import STAGES, PORTS, scenes, score, local, costs
from ywm_program import walk
from ywm_search import discover
from ywm_store import Library
from ywm_v3 import reserve
from ywm_transfer import camera

TOL = 1e-8


class Slot:
    """Use V2 Lineage per interface. Only the owning checkpoint may commit."""

    def __init__(self, data):
        self.data = dict(growth=data)

    def save(self):
        pass


def slots(lib):
    data = lib.data["growth"].setdefault(
        "six",
        dict(level=0, slots={k: initial() for k in STAGES}, versions=[], events=[]),
    )
    if set(data["slots"]) != set(STAGES):
        raise ValueError("incomplete release")
    bank = {}
    for k in STAGES:
        lin = Lineage(Slot(data["slots"][k]))
        for roots in lin.programs.values():
            if len(roots) != 1 or any(
                not x.args and x.op not in PORTS[k] for x in walk(roots)
            ):
                raise ValueError("wrong module interface")
        if k in lin.data["active"]:
            bank[k] = lin.programs[lin.data["active"][k]]
    if data["level"] not in (0, 1, 2) or len(bank) != (
        len(STAGES) if data["level"] else 0
    ):
        raise ValueError("partial release")
    return data, bank


def search(name, scene, bank, policy, budget, gap=None):
    obs = dict(zip(PORTS[name], scene[1][name][0], strict=True))
    parents = {name: bank[name]} if name in bank else {}
    mask = focus(obs, gap) if gap else None

    def objective(y):
        loss = costs(scene, name, y)
        return (
            loss.mean()
            if mask is None or not mask.any()
            else (loss.mean() + loss[mask].mean()) / 2
        )

    return discover(
        obs,
        objective,
        parents,
        policy,
        budget,
        breadth=True,
    )


def propose(name, slot, bank, start, level, budget):
    probe = scenes(start, level, 2)
    train = scenes(start + 3, level, 2)
    policy = slot["policy"]
    prior = float(local(train, name, bank).mean())
    if name in bank and prior <= TOL:
        return bank[name], dict(event="reuse", accepted=False), policy
    gap = failure_slice(
        dict(zip(PORTS[name], probe[1][name][0], strict=True)), local(probe, name, bank)
    )
    roots, stats = search(name, train, bank, policy, budget, gap)
    # Credit from search only. Check search efficiency on new problems before adoption.
    history = [e["search"] for e in slot["events"] if "search" in e][-15:]
    stats["passed"] = stats["loss"] <= TOL
    proposal = propose_policy(history + [stats])
    checks = []
    for i in range(2):
        probe = scenes(start + 1 + i, level, 2)
        validation = scenes(start + 4 + i, level, 3)
        pair = []
        for p in (policy, proposal):
            result, metrics = search(name, probe, bank, p, budget)
            metrics["loss"] = float(local(validation, name, {name: result}).max())
            pair.append(metrics)
        checks.append(pair)
    faster = (
        all(b["loss"] <= TOL and b["loss"] <= a["loss"] + 1e-12 for a, b in checks)
        and sum(b["cost"] - a["cost"] for a, b in checks) < 0
    )
    candidate = {name: roots}
    audit = []
    for stage in range(1, level + 1):
        for d in (2, 3):
            batch = scenes(start + 10 * stage + d, stage, d)
            before, after = [local(batch, name, b) for b in (bank, candidate)]
            old, new = float(before.mean()), float(after.mean())
            ok = (
                Gate(TOL, 1e-12).accepts(new, old)
                if stage == level
                else new <= old + 1e-12
            )
            audit.append(
                dict(
                    level=stage,
                    d=d,
                    before=old,
                    after=new,
                    passed=bool(ok and after.max() <= TOL),
                )
            )
    record = dict(
        event="proposal",
        expression=roots[0].describe(),
        search=stats,
        focus=gap,
        prior=prior,
        policy_checks=[[a["cost"], b["cost"]] for a, b in checks],
        policy_improved=faster,
        audit=audit,
        accepted=all(a["passed"] for a in audit),
    )
    return roots, record, proposal if faster else policy


def compare(old, new, start, level):
    rows = []
    for stage in range(1, level + 1):
        for d in (2, 3):
            batch = scenes(start + stage * 10 + d, stage, d)
            a, b = score(batch, old), score(batch, new)
            ok = (
                b["success"] >= a["success"]
                and b["worst"] <= TOL
                and (
                    b["mse"] <= a["mse"] + 1e-12
                    if stage < level or old == new
                    else Gate(TOL, 1e-12).accepts(b["mse"], a["mse"])
                )
            )
            rows.append(dict(level=stage, d=d, before=a, after=b, passed=ok))
    return rows


def grow(path, start, budget=2400):
    if not 10 <= budget <= 10000:
        raise ValueError("invalid search budget")
    lib = Library(path)
    data, old = slots(lib)
    reserve(lib, start)
    level = min(2, data["level"] + 1)
    candidate = old.copy()
    records = {}
    policies = {}
    for i, name in enumerate(STAGES):
        slot = data["slots"][name]
        roots, r, policy = propose(name, slot, old, start + 50 * i, level, budget)
        records[name] = r
        policies[name] = policy
        if r["accepted"]:
            candidate[name] = roots
    checks = compare(old, candidate, start + 400, level)
    accepted = (
        all(x["passed"] for x in checks)
        and all(r["accepted"] or r["event"] == "reuse" for r in records.values())
        and any(r["accepted"] for r in records.values())
    )
    if accepted:
        data["versions"].append(
            dict(
                level=data["level"],
                mapping={
                    k: Lineage(Slot(s)).snapshot() for k, s in data["slots"].items()
                },
            )
        )
        data["level"] = level
    for name, r in records.items():
        slot = data["slots"][name]
        if accepted and r["accepted"]:
            lin = Lineage(Slot(slot))
            key = lin.publish(name, candidate[name], r)
            slot["policy"] = policies[name]
            r.update(key=key, parents=slot["catalog"][key]["parents"])
        slot["events"].append(dict(seed=start, **r))
    event = (
        "promote"
        if accepted
        else "reuse"
        if all(x["passed"] for x in checks)
        and all(r["event"] == "reuse" for r in records.values())
        else "reject"
    )
    report = dict(event=event, seed=start, level=level, modules=records, checks=checks)
    data["events"].append(report)
    lib.save()
    # Re-open the frozen release. No test scores flow into future proposals.
    _, active = slots(Library(path))
    return dict(**report, test=evaluate(active, start + 700, level))


def evaluate(bank, start, level):
    rows = []
    for d in (2, 3):
        scene = scenes(start + d, level, d, 128)
        rows.append(
            dict(
                d=d,
                seed=start + d,
                active=score(scene, bank),
                without={
                    k: score(scene, {j: r for j, r in bank.items() if j != k})
                    for k in STAGES
                },
            )
        )
    return rows


def deploy(path, start):
    lib = Library(path)
    data, bank = slots(lib)
    if not bank:
        raise ValueError("no active programs")
    reserve(lib, start)
    rows = evaluate(bank, start, data["level"])
    result = dict(event="deploy", level=data["level"], seed=start, test=rows)
    data["events"].append(result)
    lib.save()
    return result


def rollback(path):
    lib = Library(path)
    data, _ = slots(lib)
    if not data["versions"]:
        raise ValueError("no earlier release")
    version = data["versions"].pop()
    for k, snapshot in version["mapping"].items():
        data["slots"][k].update(deepcopy(snapshot))
    data["level"] = version["level"]
    data.pop("camera", None)
    data.pop("practice", None)
    slots(lib)
    record = dict(event="rollback", level=data["level"])
    data["events"].append(record)
    lib.save()
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("grow", "deploy", "rollback", "camera"))
    parser.add_argument("checkpoint")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--budget", type=int, default=2400)
    args = parser.parse_args()
    if args.mode != "rollback" and args.seed is None:
        parser.error("seed is required")
    result = (
        grow(args.checkpoint, args.seed, args.budget)
        if args.mode == "grow"
        else deploy(args.checkpoint, args.seed)
        if args.mode == "deploy"
        else camera(args.checkpoint, args.seed, args.count)
        if args.mode == "camera"
        else rollback(args.checkpoint)
    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
