"""Learn operation ordering. Only the independent evaluator can promote a ranking."""

from collections import Counter
from ywm_arena import trials
from ywm_search import discover
from ywm_curriculum import objective
from ywm_program import OPS

TRAIN = ("shift", "rendezvous")
CHECK = "drift"
LIMIT = 500


def attempt(name, seed, policy):
    data = trials(name, seed)
    program, stats = discover(data.obs, objective(data), {}, policy, LIMIT)
    stats["passed"] = trials(name, seed + 1, dimension=3).loss(program) <= 1e-8
    return stats


def propose_policy(history):
    wins, uses = Counter(), Counter()
    for row in history:
        uses.update(row["attempts"])
        if row["passed"]:
            wins.update(row["wins"])
    # Smoothed per-attempt credit for operators appearing in successful programs.
    credit = {k: wins[k] / (uses[k] + 4) for k in OPS}
    return {
        k: round(2 * v / max(0.001, max(credit.values())), 4) for k, v in credit.items()
    }


def compare(old, new, start):
    rows = []
    for i, name in enumerate((CHECK, *TRAIN)):
        for j in range(3):
            seed = start + 10 * i + j * 2
            a, b = (attempt(name, seed, p) for p in (old, new))
            rows.append(
                dict(
                    family=name,
                    seed=seed,
                    old=a["cost"],
                    new=b["cost"],
                    before=a["passed"],
                    after=b["passed"],
                )
            )
    held = [r for r in rows if r["family"] == CHECK]
    accepted = (
        all(not r["before"] or r["after"] for r in rows)
        and all(r["after"] for r in held)
        and sum(r["new"] for r in held) < sum(r["old"] for r in held)
    )
    return accepted, rows


def update_generator(lineage, start):
    d = lineage.data
    keys = set(range(start, start + 60))
    if keys.intersection(d["used"]):
        raise ValueError("generator data already exposed")
    old = d["policy"]
    history = [
        attempt(name, start + 10 * i + 2 * j, old)
        for i, name in enumerate(TRAIN)
        for j in range(3)
    ]
    # Only prior search statistics are available to online updates. Neither
    # audit losses nor rollout/test scores are training signals.
    experience = [
        dict(wins=e["wins"], attempts=e["attempts"], passed=e["loss"] <= 1e-8)
        for e in d["events"]
        if e["event"] == "capability"
    ][-32:]
    proposal = propose_policy(history + experience)
    accepted, checks = compare(old, proposal, start + 30)
    record = dict(
        event="generator",
        start=start,
        history=history,
        prior_searches=len(experience),
        proposal=proposal,
        old=old,
        checks=checks,
        accepted=accepted,
        train_cost=sum(r["cost"] for r in history),
        validation_cost=sum(r["old"] + r["new"] for r in checks),
    )
    d["used"].extend(sorted(keys))
    d["events"].append(record)
    if accepted:
        d["history"].append(lineage.snapshot())
        d["policy"] = proposal
    lineage.library.save()
    return record
