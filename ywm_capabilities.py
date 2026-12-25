"""Typed, persistent skill graph and budgeted synthesis over the YWM expression ABI."""

from collections import Counter
from itertools import product, permutations
import math
import numpy as np
from ywm_normalize import normal
from ywm_program import Expr, V, T, EXTENDED, encode, decode, walk, execute
from ywm_practice import rewrite


def empty():
    return dict(nodes={}, active={}, episodes=[], credit={}, revision=0)


def leaves(expr):
    return [x for x in walk((expr,)) if not x.args]


def graph(memory):
    roots = {}
    for key, item in memory["nodes"].items():
        (root,) = decode(key, item["code"], limit=24)
        if any(
            k not in roots or roots[k] not in walk((root,)) for k in item["parents"]
        ):
            raise ValueError("invalid capability dependency")
        roots[key] = root
    if not set(memory["active"].values()) <= roots.keys():
        raise ValueError("unknown active skill")
    return roots


def publish(memory, context, root, source):
    key, code = encode((root,))
    roots = graph(memory)
    if key not in roots:
        nodes = walk((root,))
        memory["nodes"][key] = dict(
            code=code,
            origin=context,
            source=source,
            inputs=[x.op for x in leaves(root)],
            parents=[k for k, r in roots.items() if r.args and r in nodes],
        )
    memory["active"][context] = key
    return key


def abstractions(roots):
    """Alpha-renaming preserves repeated bindings, unlike a type-only shape."""
    support = {}
    for key, root in roots.items():
        for x in walk((root,)):
            if not x.args or not 3 <= len(walk((x,))) <= 9:
                continue
            slots = {
                V: iter(["position", "velocity", "ego", "offset"]),
                T: iter(["horizon", "age"]),
            }
            template = rewrite(x, {a: Expr(next(slots[a.kind])) for a in leaves(x)})
            if key not in support.setdefault(template, []):
                support[template].append(key)
    return {x: keys for x, keys in support.items() if len(keys) >= 2}


def bind(template, ports):
    mapping = leaves(template)
    groups = [[x for x in mapping if x.kind == kind] for kind in (V, T)]
    for v, t in product(
        *(
            permutations([p for p in ports if p.kind == kind], len(g))
            for kind, g in zip((V, T), groups)
        )
    ):
        yield rewrite(template, dict(zip(groups[0] + groups[1], v + t)))


def loss(root, obs, y):
    if root is None:
        return float(np.mean(y**2))
    return float(np.mean((execute((root,), obs)[0] - y) ** 2))


def order(memory, signature, arm):
    names = list(EXTENDED)
    if arm not in "DE":
        return names
    # The operator posterior is conditioned on available ports, not task labels.
    records = memory["episodes"][-32:]
    freq = Counter(
        e["operator"] for e in records if e["ports"] == signature and e["fit"]
    )
    if arm == "D":
        return sorted(names, key=lambda op: -freq[op])
    stats = memory["credit"].get(signature, {})

    def value(op):
        n, gain = stats.get(op, [0, 0.0])
        return (gain + 1) / (n + 2) + math.sqrt(
            math.log(2 + len(records)) / (n + 1)
        ) * 0.2

    return sorted(names, key=lambda op: -value(op))


def features(obs, y):
    # Dimension-free statistics from the training segment only.
    norm = max(float(np.linalg.norm(y)), 1e-12)
    out = [math.log(norm / math.sqrt(y.size) + 1e-12)]
    for name, x in sorted(obs.items()):
        if x.shape == y.shape and Expr(name).kind == V:
            out.append(float((x * y).sum() / (norm * max(np.linalg.norm(x), 1e-12))))
    return out


def synthesize(memory, obs, y, budget, arm="E", extras=()):
    """Each raw execution is charged by expanded DAG size, including reused skills."""
    ports = [Expr(k) for k in sorted(obs)]
    signature = ",".join(p.op for p in ports)
    rules = order(memory, signature, arm)
    roots = graph(memory) if arm != "A" else {}
    summary = features(obs, y)
    if arm == "E":
        # Retrieve productions by similarity of earlier successful training
        # episodes. Neither the task name nor a held-out score enters this index.
        def distance(e):
            return sum((a - b) ** 2 for a, b in zip(summary, e["summary"], strict=True))

        near = sorted(
            [e for e in memory["episodes"] if e["ports"] == signature and e["fit"]],
            key=distance,
        )
        preferred = list(dict.fromkeys(e["key"] for e in near if e["key"] in roots))
        roots = {
            **{k: r for k, r in roots.items() if k not in preferred},
            **{k: roots[k] for k in reversed(preferred)},
        }
    templates = abstractions(roots) if arm in "CDE" else {}
    vectors = [p for p in ports if p.kind == V]
    times = [p for p in ports if p.kind == T]
    seen = set()
    outputs = {}
    predictions = {}
    board = []
    attempts = Counter()
    gains = Counter()
    spent = collisions = pruned = 0
    base = max(1e-15, float(np.mean(y * y)))

    solved = False

    def consider(x, source):
        nonlocal spent, collisions, pruned, solved
        if solved and len(board) >= 2:
            return
        cost = len(walk((x,)))
        if cost > 24 or cost + spent > budget:
            return
        key = normal(x)
        if key in seen:
            pruned += 1
            return
        seen.add(key)
        spent += cost
        with np.errstate(all="ignore"):
            pred = execute((x,), obs)[0]
            err = (pred - y) ** 2
        if not np.isfinite(err).all():
            return
        fingerprint = np.round(pred, 9)
        fingerprint[fingerprint == 0] = 0
        token = fingerprint.tobytes()
        if token in outputs:
            collisions += 1
            return
        outputs[token] = x
        predictions[x] = pred
        score = float(err.mean())
        board.append((score, cost, x, source))
        solved = solved or score < 1e-12
        if x.op in EXTENDED:
            attempts[x.op] += 1
            gains[x.op] += max(0, 1 - score / base)

    for x in vectors:
        consider(x, "input")
    # Leave budget for new compositions even when memory grows.
    retrieval = roots if arm != "E" else {k: roots[k] for k in reversed(preferred[:2])}
    for k, x in reversed(list(retrieval.items())):
        if spent >= budget * 0.25:
            break
        if set(leaves(x)) <= set(ports):
            consider(x, "reuse:" + k)
    if arm == "E":
        # Mutate the closest *learned* multi-operation programs, preserving types.
        # A credit update changes which alternatives are attempted next time.
        for parent in preferred[:1]:
            root = roots[parent]
            if len(walk((root,))) < 4:
                continue
            for node in reversed(walk((root,))):
                if not node.args:
                    continue
                for op in rules:
                    if spent >= budget * 0.18:
                        break
                    if op != node.op and EXTENDED[op][0] == EXTENDED[node.op][0]:
                        consider(
                            rewrite(root, {node: Expr(op, node.args)}), "edit:" + parent
                        )
                if node.op == "sub":
                    consider(
                        rewrite(root, {node: Expr("sub", node.args[::-1])}),
                        "edit:" + parent,
                    )
    if arm == "E" and not preferred and not templates:
        # A new interface: lift previous solutions by type before mutating them.
        for parent, root in reversed(list(roots.items())):
            if spent >= budget * 0.26:
                break
            if len(walk((root,))) < 4:
                continue
            for lifted in bind(root, ports):
                if spent >= budget * 0.26:
                    break
                consider(lifted, "lift:" + parent)
    if arm in "CDE":
        for template in [*templates, *extras]:
            if spent >= budget * 0.43:
                break
            for x in bind(template, ports):
                if spent >= budget * 0.43:
                    break
                consider(x, "macro:" + encode((template,))[0])

    def best():
        return sorted(board, key=lambda item: item[:2])

    frontier = vectors
    for depth in range(3):
        if spent >= budget - 1 or (solved and len(board) >= 2):
            break

        # Interleave operators and retain multiple hypotheses for active queries.
        def expand(op):
            kinds, _ = EXTENDED[op]
            for xs in product(
                frontier, *[vectors if k == V else times for k in kinds[1:]]
            ):
                yield Expr(op, xs)
                if op == "sub" and depth:
                    yield Expr(op, xs[::-1])

        # Reserve the first breadth pass for the complete fixed alphabet.
        alphabet = list(EXTENDED) if arm == "E" and depth == 0 else rules
        streams = {op: expand(op) for op in alphabet}
        limit = (0.62, 0.85, 1)[depth] * budget
        while streams and spent < limit and not (solved and len(board) >= 2):
            for op in list(streams):
                x = next(streams[op], None)
                if x is None:
                    del streams[op]
                else:
                    consider(x, "compose")
                if spent >= limit:
                    break
        # Match additive residuals against paid intermediate outputs. A small
        # rate term may rank poorly alone even when it closes the whole gap.
        if best()[0][0] > 1e-12:
            for term, pred in list(predictions.items()):
                for op, goal in (("add", y - pred), ("sub", pred - y)):
                    probe = np.round(goal, 9)
                    probe[probe == 0] = 0
                    match = outputs.get(probe.tobytes())
                    if match is not None:
                        consider(Expr(op, (term, match)), "residual")
        frontier = [r[2] for r in best() if r[2].args][:6]
        if not frontier:
            break
    winners = best()
    score, cost, root, source = winners[0]
    info = dict(
        spent=spent,
        unique=len(outputs),
        duplicates=collisions,
        pruned=pruned,
        source=source,
        key=encode((root,))[0],
        summary=summary,
        operator=root.op,
        ports=signature,
        fit=score < 1e-10,
        train=score,
        order=rules,
        attempts=dict(attempts),
        gains=dict(gains),
    )
    return root, info, [row[2] for row in winners[:5]]


def learn(memory, info):
    stats = memory["credit"].setdefault(info["ports"], {})
    for op, n in info["attempts"].items():
        uses, gain = stats.get(op, [0, 0.0])
        stats[op] = [0.9 * uses + n, 0.9 * gain + info["gains"][op]]
    memory["episodes"].append(
        {
            k: info[k]
            for k in ("ports", "operator", "fit", "source", "train", "summary", "key")
        }
    )
    del memory["episodes"][:-64]
