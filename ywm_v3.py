"""One checkpoint for dynamics, learned programs, validation and deployment."""

from pathlib import Path
import argparse
import json
import torch
from ywm_bridge import paired, gate, trial
from ywm_cycle import cycle
from ywm_transfer import enabled
from ywm_evolution import FAMILIES
from ywm_forecast import ensemble
from ywm_rules import sample, Rule
from ywm_store import Library
from ywm_suite import Arena
from ywm_v1 import learn_context


def reserve(lib, start):
    if start < 0 or any(
        start < hi and start + 1000 > lo for lo, hi in lib.data["reserved"]
    ):
        raise ValueError("overlapping run")
    if any(start <= int(key.split(":")[1]) < start + 1000 for key in lib.data["used"]):
        raise ValueError("exposed samples")
    if any(start <= i < start + 1000 for i in lib.lineage.data["used"]):
        raise ValueError("exposed curriculum")
    lib.data["reserved"].append([start, start + 1000])
    lib.save()


def build(path, start=50000, count=5, regime="dynamic", *, attach=False):
    if Path(path).exists() and not attach:
        raise FileExistsError(path)
    if not 1 <= count <= 100:
        raise ValueError("invalid count")
    lib = Library(path)
    if attach and (
        lib.data["rules"]
        or lib.data["audit"]
        or lib.data["reserved"]
        or not (
            lib.data["growth"].get("continual") or lib.data["growth"].get("childhood")
        )
    ):
        raise ValueError("cannot initialize over existing experiment")
    reserve(lib, start)
    reserve(lib, start + 1000)
    event = learn_context(lib, regime, start, count, temporal=True)
    if event["event"] != "admit":
        return dict(status="abstain", learning=event)
    rule = lib.get(regime)
    env = Arena(regime, 0)
    others = ensemble(
        rule,
        [sample(env, start + 150 + i) for i in range(3)],
        [sample(env, start + 153)],
    )
    lineage = []
    for j, name in enumerate(FAMILIES):
        record = cycle(path, name, start + 1000 + j * 100)
        lineage.append(record)
        if record["event"] == "abstain":
            return dict(status="abstain", learning=event, lineage=lineage)
    lib = Library(path)
    return evaluate(
        lib, regime, others, start, count, 1.0, 0.0, learning=event, lineage=lineage
    )


def current(lib):
    for event in reversed(lib.data["audit"]):
        if event.get("event") in ("bridge", "bridge_fallback"):
            return event["route"]
    raise ValueError("no verified deployment")


def iterate(path, start, count=5):
    """Refine the generated program's share using only the previous gate decision."""
    lib = Library(path)
    route = current(lib)
    name = route["regime"]
    if not 1 <= count <= 100:
        raise ValueError("invalid count")
    if route["rule_id"] != lib.data["routes"].get(name) or route[
        "key"
    ] != lib.lineage.data["active"].get("occluded"):
        return dict(status="abstain", reason="dependency changed")
    reserve(lib, start)
    incumbent = route["active_weight"]
    # Bisect toward the trusted controller after a rejection. After admission
    # test a stronger physics contribution against the new incumbent.
    weight = (route["weight"] + (0 if route["accepted"] else incumbent)) / 2
    others = [Rule(**r) for r in route["alternatives"]]
    return evaluate(
        lib, name, others, start, count, weight, incumbent, previous=route["seed"]
    )


def evaluate(lib, regime, others, start, count, weight, incumbent, **details):
    rule = lib.get(regime)
    key = lib.lineage.data["active"]["occluded"]
    program = lib.lineage.roots()[key]
    # Snapshot the deployed incumbent before writing the challenger decision.
    modules = (
        enabled(lib, current(lib), program if incumbent else None)
        if "previous" in details
        else None
    )
    audit = paired(
        rule,
        others,
        regime,
        program,
        range(start + 700, start + 700 + count),
        weight,
        incumbent,
        incumbent_modules=modules,
    )
    accepted = gate(audit)
    route = dict(
        regime=regime,
        rule_id=lib.data["routes"][regime],
        key=key,
        alternatives=[r.export() for r in others],
        accepted=accepted,
        incumbent=incumbent,
        weight=weight,
        active_weight=weight if accepted else incumbent,
        seed=start,
        count=count,
    )
    lib.data["audit"].append(dict(event="bridge", route=route, checks=audit))
    lib.save()
    # No final scores are available when choosing the active route.
    test = paired(
        rule,
        others,
        regime,
        program,
        range(start + 850, start + 850 + count),
        weight,
        incumbent,
        incumbent_modules=modules,
    )
    return dict(
        status="evaluated",
        route=route,
        **details,
        audit=audit,
        test=test,
    )


def deploy(path, start, d=3):
    if d not in (2, 3):
        raise ValueError("invalid dimension")
    lib = Library(path)
    route = current(lib)
    name = route["regime"]
    reserve(lib, start)

    def finish(record):
        history = lib.data["audit"]
        previous = next(
            (
                e
                for e in reversed(history)
                if e.get("event") in ("bridge_run", "bridge", "bridge_fallback")
            ),
            {},
        )
        prior = previous.get("result", {})
        history.append(dict(event="bridge_run", seed=start, result=record))
        if record.get("weight") and (
            record["status"] == "abstain"
            or (
                not record["success"]
                and prior.get("controller") == record["controller"]
                and prior.get("success") is False
            )
        ):
            # Fail closed on a broken observation contract or repeated task failure.
            record["fallback_next"] = True
            history.append(
                dict(
                    event="bridge_fallback",
                    seed=start,
                    route=dict(
                        route,
                        weight=record["weight"],
                        active_weight=0.0,
                        accepted=False,
                    ),
                )
            )
        lib.save()
        return record

    if route["rule_id"] != lib.data["routes"].get(name):
        return finish(dict(status="abstain", reason="rule changed"))
    env = Arena(name, 0)
    rule = lib.confirmed([sample(env, start)], [sample(env, start + i) for i in (1, 2)])
    if rule is None or rule != lib.get(name):
        return finish(dict(status="abstain", reason="unconfirmed dynamics"))
    key = route["key"]
    weight = route["active_weight"]
    program = (
        lib.lineage.roots().get(key)
        if weight and lib.lineage.data["active"].get("occluded") == key
        else None
    )
    alternatives = [Rule(**r) for r in route["alternatives"]]
    modules = enabled(lib, route, program)
    r = trial(
        rule,
        alternatives,
        name,
        start + 10,
        d,
        program,
        trace=True,
        weight=weight,
        modules=modules,
    )
    if modules and not r["success"]:
        lib.data["growth"]["six"].pop("camera", None)
        r["modules_disabled"] = True
    r["modules_enabled"] = bool(modules)
    return finish(
        dict(
            **r,
            weight=weight if program else 0,
            controller=key if program else "physics",
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["build", "iterate", "deploy"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--dimension", type=int, choices=(2, 3), default=3)
    p.add_argument(
        "--regime", choices=("normal", "wind", "dynamic", "local"), default="dynamic"
    )
    args = p.parse_args()
    r = (
        build(args.checkpoint, args.seed, args.count, args.regime)
        if args.mode == "build"
        else iterate(args.checkpoint, args.seed, args.count)
        if args.mode == "iterate"
        else deploy(args.checkpoint, args.seed, args.dimension)
    )
    print(json.dumps(r, allow_nan=False, indent=2))
