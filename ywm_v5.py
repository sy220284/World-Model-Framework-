"""Self-directed camera practice, with separate research and deployment decisions."""

import argparse
from copy import deepcopy
import json
import torch
from ywm_bridge import gate, trial
from ywm_curriculum import focus
from ywm_practice import exercises, mine, pack, propose, restore, ranking
from ywm_rules import Rule
from ywm_store import Library
from ywm_transfer import enabled, signature
from ywm_v3 import current, reserve
from ywm_v4 import slots


def improve(path, start, count=5, budget=128):
    if not 2 <= count <= 50 or not 1 <= budget <= 512:
        raise ValueError("invalid practice limits")
    lib = Library(path)
    data, base = slots(lib)
    route = current(lib)
    name = route["regime"]
    if data["level"] != 2 or route["rule_id"] != lib.data["routes"].get(name):
        raise ValueError("need a current V3 route and V4 second generation")
    weight = route["active_weight"]
    if weight and lib.lineage.data["active"].get("occluded") != route["key"]:
        raise ValueError("controller changed")
    program = lib.lineage.roots()[route["key"]] if weight else None
    incumbent = enabled(lib, route, program)
    rule = lib.get(name)
    others = [Rule(**r) for r in route["alternatives"]]
    sig = signature(data, route)
    lab = data.get("practice", {})
    if lab.get("signature") != sig:
        lab = dict(signature=sig, history=[], champion=pack(incumbent or base))
    bank = restore(lab["champion"])
    reserve(lib, start)

    def run(seed, d, modules, trace=False):
        return trial(
            rule,
            others,
            name,
            seed,
            d,
            program,
            weight=weight,
            modules=modules,
            trace=trace,
        )

    def collect(offset, d):
        reports = [run(start + offset + i, d, incumbent, True) for i in range(count)]
        return exercises([r["frames"] for r in reports if r["status"] == "executed"])

    def compare(offset, candidate):
        return {
            str(d): [
                [run(start + offset + i, d, m) for m in (incumbent, candidate)]
                for i in range(count)
            ]
            for d in (2, 3)
        }

    report = dict(
        seed=start,
        count=count,
        budget=budget,
        event="practice",
        advanced=False,
        accepted=False,
    )

    def finish(reason):
        report["reason"] = reason
        data["practice"] = lab
        data["events"].append(report)
        lib.save()
        return report

    probe = collect(0, 2)
    train = collect(100, 2)
    if probe is None or train is None:
        return finish("missing observations")
    # Mine once per release, counting a given stage/program only once.
    sources = [base, bank] + [restore(v["champion"]) for v in lab["history"][-4:]]
    templates = mine(sources)
    # Compare the proposed order on fresh training episodes before using it
    # for the next mutation round. Neither audit nor deployment updates it.
    history = lab.setdefault("training", [])
    order = lab.get("priority", [])
    suggestion = ranking(history)
    if suggestion != order:
        tuning = collect(50, 2)
        if tuning is not None:
            pair = [
                propose(probe, tuning, bank, templates, budget, p)[1]
                for p in (order, suggestion)
            ]
            if all("after" in a for a in pair):
                accepted = pair[1]["after"] + 1e-12 < pair[0]["after"]
                report["meta"] = dict(
                    before=pair[0]["after"],
                    after=pair[1]["after"],
                    accepted=accepted,
                    proposal=suggestion,
                )
                if accepted:
                    order = suggestion
                    lab["priority"] = order
    candidate, search = propose(probe, train, bank, templates, budget, order)
    history.append({k: search[k] for k in ("attempts", "rewards") if k in search})
    del history[:-16]
    report["search"] = search
    if candidate is bank:
        return finish(search.get("reason", "no improvement"))
    evidence = []
    for d in (2, 3):
        audit = collect(200 + 100 * (d - 2), d)
        if audit is None:
            return finish("missing validation")
        subset = focus(audit.features(), search["gap"])
        if subset.sum() < 4 or audit.support(subset) < 2:
            return finish("unsupported validation slice")
        a, b = [audit.errors(m) for m in (bank, candidate)]
        inertial = audit.errors({k: v for k, v in base.items() if k != "理"})
        retained = []
        for last in lab["history"][-4:]:
            mask = focus(audit.features(), last["gap"])
            if mask.sum() < 4 or audit.support(mask) < 2:
                return finish("insufficient retention evidence")
            retained.append(
                dict(before=float(a[mask].mean()), after=float(b[mask].mean()))
            )
        evidence.append(
            dict(
                d=d,
                windows=len(a),
                episodes=audit.support(subset),
                inertial=float(inertial.mean()),
                retention=retained,
                support=int(subset.sum()),
                before=float(a.mean()),
                after=float(b.mean()),
                slice_before=float(a[subset].mean()),
                slice_after=float(b[subset].mean()),
            )
        )
    report["validation"] = evidence
    if not all(
        r["after"] + 1e-12 < r["before"]
        and r["slice_after"] < r["slice_before"]
        and all(p["after"] <= p["before"] * 1.05 + 1e-12 for p in r["retention"])
        for r in evidence
    ):
        return finish("delayed observation regression")
    # The practice winner can seed new searches, but cannot authorize deployment.
    lab["history"].append(
        dict(
            champion=lab["champion"],
            gap=search["gap"],
            seed=start,
            camera=deepcopy(data.get("camera")),
        )
    )
    lab["champion"] = pack(candidate)
    report["advanced"] = True
    checks = compare(500, candidate)
    accepted = gate(checks) and all(
        b["proposals"] for pairs in checks.values() for _, b in pairs
    )
    report.update(checks=checks, accepted=accepted)
    if accepted:
        data["camera"] = dict(
            signature=sig,
            accepted=True,
            bank=pack(candidate),
            seed=start,
            checks=checks,
        )
    finish("camera admitted" if accepted else "practice only")
    # Final outcomes stay outside the checkpoint and cannot affect the next round.
    return dict(**report, test=compare(800, candidate))


def undo(path):
    lib = Library(path)
    data, _ = slots(lib)
    lab = data.get("practice", {})
    if not lab.get("history") or lab["signature"] != signature(data, current(lib)):
        raise ValueError("no matching practice snapshot")
    previous = lab["history"].pop()
    restore(previous["champion"])
    lab["champion"] = previous["champion"]
    # Rollback cannot re-enable a controller disabled after a live failure.
    if data.get("camera", {}).get("seed") == previous["seed"]:
        data.pop("camera")
        if previous["camera"] is not None:
            data["camera"] = previous["camera"]
    record = dict(event="practice_rollback", remaining=len(lab["history"]))
    data["events"].append(record)
    lib.save()
    return record


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("practice", "rollback"))
    p.add_argument("checkpoint")
    p.add_argument("--seed", type=int)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--budget", type=int, default=128)
    p.add_argument("--rounds", type=int, choices=range(1, 21), default=1)
    args = p.parse_args()
    if args.mode == "practice" and args.seed is None:
        p.error("practice needs a fresh seed")
    if args.rounds > 1:
        if args.mode != "practice":
            p.error("rounds only apply to practice")
        r = [
            improve(args.checkpoint, args.seed + 1000 * i, args.count, args.budget)
            for i in range(args.rounds)
        ]
    else:
        r = (
            undo(args.checkpoint)
            if args.mode == "rollback"
            else improve(args.checkpoint, args.seed, args.count, args.budget)
        )
    print(json.dumps(r, ensure_ascii=False, allow_nan=False, indent=2))
