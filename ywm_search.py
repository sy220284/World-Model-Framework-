"""Finite typed search. No target positions or intermediate labels in the generator."""

from collections import Counter
from itertools import product
import random
import numpy as np
from ywm_graph import Budget
from ywm_program import Expr, INPUTS, OPS, V, T, walk


def discover(
    obs, score, bank, policy, limit=160, *, shuffle=None, dual=False, breadth=False
):
    budget = Budget(limit)
    rng = random.Random(shuffle)
    inputs = [Expr(name) for name in INPUTS if name in obs]
    base = [x for x in inputs if x.kind == V]
    times = [x for x in inputs if x.kind == T]
    library = list(dict.fromkeys(x for roots in bank.values() for x in roots))
    cache = {}
    seen = set()
    ranked = []
    signatures = set()
    history = []
    duplicate = 0

    def test(roots):
        nonlocal duplicate
        if roots in seen:
            return
        seen.add(roots)
        cost = len(walk(roots))
        if cost > 128 or not budget.charge(cost):
            return
        values = [x.compute(obs, cache) for x in roots]
        sig = tuple(np.round(y, 8).tobytes() for y in values)
        if sig in signatures:
            duplicate += 1
            return
        signatures.add(sig)
        loss = float(score(*values))
        if np.isfinite(loss) and loss >= 0:
            history.append((roots[0].op, loss))
            ranked.append((loss, roots))

    def best():
        return min(ranked, key=lambda pair: pair[0])

    for saved in bank.values():
        if len(saved) == 1 or dual:
            test(saved)
    for x in library + base:
        test((x,))
    if not ranked:
        raise ValueError("no executable candidate")
    if breadth:
        # Try shallow compositions before pruning by intermediate loss.
        # A useful difference may score poorly until converted to a rate.
        order = sorted(OPS, key=lambda op: -policy.get(op, 0))
        for op in order:
            args = [library + base if kind == V else times for kind in OPS[op][0]]
            for parents in product(*args):
                x = Expr(op, parents)
                test((x,))
                if best()[0] <= 1e-12:
                    return report(best(), budget, history, duplicate)
                for outer in order:
                    if OPS[outer][0] == (V, T):
                        for t in times:
                            test((Expr(outer, (x, t)),))
                            if best()[0] <= 1e-12:
                                return report(best(), budget, history, duplicate)
    round_id = 0
    while budget.remaining >= 2 and best()[0] > 1e-12:
        before = budget.spent
        top = [r[0] for _, r in sorted(ranked, key=lambda pair: pair[0])[:4]]
        atoms = [x for x in cache if x.args and len(walk((x,))) <= 3 and x.kind == V]
        pool = list(dict.fromkeys(top[:1] + library + base + top[1:] + atoms))
        # Only expand the best few candidates, but allow both operand orders.
        options = []
        # Preserve the best simple subexpressions, even after a deep chain
        # temporarily fits the training examples more closely.
        simple = [
            r[0]
            for _, r in sorted(ranked, key=lambda pair: pair[0])
            if len(walk((r[0],))) <= 3 and r[0].args
        ][:4]
        for op, (types, _) in OPS.items():
            args = [pool if k == V else times for k in types]
            for parents in product(*args):
                if round_id and not any(
                    x in top or x in base or x in library for x in parents
                ):
                    continue
                if (
                    len(parents) == 2
                    and parents[0] not in top + base + library
                    and parents[1] not in top + base + library
                ):
                    continue
                x = Expr(op, parents)
                if (x,) not in seen:
                    priority = sum(
                        min(pool.index(y), 6) for y in parents if y.kind == V
                    ) + 0.32 * len(walk((x,)))
                    if op == "add" and pool.index(parents[0]) > pool.index(parents[1]):
                        continue
                    if (
                        len(parents) == 2
                        and parents[0] in library
                        and parents[1] in atoms
                        and parents[1] not in library
                    ):
                        priority -= 5

                    if (
                        not library
                        and len(parents) == 2
                        and parents[0] in base
                        and parents[1] in simple
                    ):
                        priority -= 5
                    options.append((priority - policy.get(op, 0), x))
        options.sort(key=lambda row: row[0])
        if shuffle is not None:
            rng.shuffle(options)
        for _, x in options[:14]:
            test((x,))
            if best()[0] <= 1e-12:
                break
        if dual:
            # A second output controls the velocity after the deadline.
            first = best()[1][0]
            for y in sorted(
                dict.fromkeys(r[0] for _, r in ranked), key=lambda e: len(walk((e,)))
            ):
                test((first, y))
                if best()[0] <= 1e-12:
                    break
        if before == budget.spent:
            break
        round_id += 1
    return report(best(), budget, history, duplicate)


def report(result, budget, history, duplicate):
    loss, roots = result
    return roots, dict(
        loss=loss,
        cost=budget.spent,
        evaluated=len(history),
        duplicates=duplicate,
        wins=dict(Counter(x.op for x in walk(roots) if x.args)),
        attempts=dict(Counter(op for op, _ in history if op in OPS)),
    )
