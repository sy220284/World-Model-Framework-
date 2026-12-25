"""Form delayed camera exercises and grow typed programs from existing subgraphs."""

from collections import Counter
from dataclasses import dataclass, fields
from itertools import product
import numpy as np
import torch
from ywm_normalize import normal
from ywm_curriculum import failure_slice, focus
from ywm_modules import STAGES, PORTS, Sensors, camera_sample
from ywm_program import Expr, EXTENDED, V, walk, encode, decode


def pack(bank):
    return {name: encode(bank[name]) for name in STAGES}


def restore(payload):
    if set(payload) != set(STAGES):
        raise ValueError("incomplete camera bank")
    bank = {}
    for k, (key, code) in payload.items():
        roots = decode(key, code)
        if len(roots) != 1 or any(
            not x.args and x.op not in PORTS[k] for x in walk(roots)
        ):
            raise ValueError("incompatible camera ports")
        bank[k] = roots
    return bank


@dataclass
class Practice:
    observations: Sensors
    future: np.ndarray
    episodes: np.ndarray

    def features(self):
        s = self.observations
        return dict(
            gap=s.gap,
            horizon=s.horizon,
            initialized=s.speed_known.astype(float),
            speed=(s.frame - s.previous) / s.zoom / s.gap,
            separation=(s.frame - s.origin) / s.zoom - s.ego,
        )

    def support(self, mask):
        return int(np.unique(self.episodes[mask]).size)

    def errors(self, bank):
        s = self.observations
        command = s.run(bank)["用"]
        reached = s.ego + s.horizon * np.clip(command, -0.38, 0.38)
        return ((reached - self.future) ** 2).sum(1)


def exercises(episodes):
    """Never pair two episodes or use an inferred position as a future label."""
    inputs = []
    targets = []
    ids = []
    for index, frames in enumerate(episodes):
        previous = None
        for i, f in enumerate(frames):
            if f["peak"] is None or not f["observed"][1]:
                continue
            x = torch.tensor(f["state"])
            pixel = torch.tensor(f["peak"])
            d = len(pixel)
            if previous is not None:
                for later in frames[i + 1 :]:
                    h = later["tick"] - f["tick"]
                    if h > f["horizon"]:
                        break
                    if h < 2 or not later["observed"][1] or later["peak"] is None:
                        continue
                    s = camera_sample(pixel, previous, x, f["tick"], h)
                    inputs.append(s)
                    ids.append(index)
                    targets.append((np.array(later["peak"]) - s.origin) / s.zoom)
            previous = (
                pixel,
                f["tick"],
                x[1, d:],
                f.get("velocity_valid", [False, f["tick"] > 0])[1],
            )
    if not inputs:
        return None
    values = {
        f.name: np.concatenate([getattr(s, f.name) for s in inputs])
        for f in fields(Sensors)
        if f.name != "repeat"
    }
    return Practice(
        Sensors(repeat=True, **values), np.concatenate(targets), np.asarray(ids)
    )


def rewrite(x, mapping):
    if x in mapping:
        return mapping[x]
    return Expr(x.op, tuple(rewrite(c, mapping) for c in x.args))


def pattern(x):
    if not x.args:
        return x.kind
    return (x.op, tuple(pattern(c) for c in x.args))


def mine(banks):
    """Repeated typed subgraphs become callable templates with rebindable ports."""
    counts = Counter()
    samples = {}
    programs = set()
    for bank in banks:
        for stage, roots in bank.items():
            if (stage, roots) in programs:
                continue
            programs.add((stage, roots))
            seen = set()
            for x in walk(roots):
                if not x.args or not 3 <= len(walk((x,))) <= 7:
                    continue
                shape = pattern(x)
                seen.add(shape)
                samples[shape] = x
            counts.update(seen)
    return [samples[k] for k, count in counts.most_common() if count >= 2]


def mutations(root, name, templates, priority=()):
    ports = [Expr(k) for k in PORTS[name]]
    nodes = list(walk((root,)))
    vectors = [x for x in ports if x.kind == V]
    times = [x for x in ports if x.kind != V]
    # Reconnect an existing branch or splice in a learned macro.
    for x in reversed(nodes):
        for y in dict.fromkeys(ports + nodes):
            if x.kind == y.kind and x != y:
                yield rewrite(root, {x: y}), "rewire"
    for tree in templates:
        leaves = [x for x in walk((tree,)) if not x.args]
        args = [vectors if x.kind == V else times for x in leaves]
        for values in product(*args):
            yield rewrite(tree, dict(zip(leaves, values))), tree.describe()
    order = list(dict.fromkeys([*priority, *EXTENDED]))
    for x in reversed(nodes):
        if x.kind != V:
            continue
        for op in order:
            types, _ = EXTENDED[op]
            args = [vectors if k == V else times for k in types[1:]]
            for rest in product(*args):
                yield rewrite(root, {x: Expr(op, (x, *rest))}), op


def propose(probe, train, bank, templates, budget, priority=()):
    gap = failure_slice(probe.features(), probe.errors(bank))
    if not gap:
        return bank, dict(reason="no measured gap")
    mask = focus(train.features(), gap)
    if (
        mask.sum() < 4
        or train.support(mask) < 2
        or probe.support(focus(probe.features(), gap)) < 2
    ):
        return bank, dict(reason="insufficient support", gap=gap)

    def loss(candidate):
        e = train.errors(candidate)
        return float((e.mean() + e[mask].mean()) / 2)

    before = best = loss(bank)
    info = dict(
        gap=gap,
        before=before,
        support=int(mask.sum()),
        episodes=train.support(mask),
        templates=[t.describe() for t in templates],
    )
    winner = bank
    evaluated = Counter()
    collisions = Counter()
    attempts = Counter()
    rewards = Counter()
    prefix = train.observations.run(bank)
    baseline = prefix["用"]

    def key(y):
        # A local behavioural equivalence only, never a semantic rewrite.
        rounded = np.round(y, 7)
        rounded[rounded == 0] = 0.0
        return rounded.tobytes()

    # Replace one stage at a time on identical delayed observations.
    ablation = {
        k: loss({n: r for n, r in bank.items() if n != k}) - before for k in STAGES
    }
    info["ablation_delta"] = ablation
    info["suspect"] = (
        min(ablation, key=ablation.get) if min(ablation.values()) < -1e-12 else None
    )
    pruned = Counter()
    for name in STAGES:
        (root,) = bank[name]
        sensor = train.observations
        local = {"理": sensor.kick, "变": sensor.drive, "用": sensor.drift}.get(name)
        zeros = ("offset",) if local is not None and not np.any(local) else ()
        seen = {normal(root, zeros)}
        outputs = {key(baseline)}
        for x, source in mutations(root, name, templates, priority):
            if len(walk((x,))) > 128:
                continue
            shape = normal(x, zeros)
            if shape in seen:
                pruned[name] += 1
                continue
            seen.add(shape)
            candidate = {**bank, name: (x,)}
            action = train.observations.run(candidate, prefix=prefix, changed=name)[
                "用"
            ]
            fingerprint = key(action)
            if fingerprint in outputs:
                collisions[name] += 1
                continue
            outputs.add(fingerprint)
            evaluated[name] += 1
            s = train.observations
            err = (
                (s.ego + s.horizon * np.clip(action, -0.38, 0.38) - train.future) ** 2
            ).sum(1)
            value = float((err.mean() + err[mask].mean()) / 2)
            if source in EXTENDED:
                attempts[source] += 1
                rewards[source] += max(0.0, before - value)
            if value + 1e-12 < best:
                best = value
                winner = candidate
                info.update(
                    module=name,
                    source=source,
                    expression=x.describe(),
                    parent=encode((root,))[0],
                )
            if evaluated[name] >= budget:
                break
    return winner, dict(
        **info,
        after=best,
        evaluated=dict(evaluated),
        duplicates=dict(collisions),
        structural_pruned=dict(pruned),
        attempts=dict(attempts),
        rewards=dict(rewards),
        priority=list(priority),
    )


def ranking(history):
    """Smoothed credit only from training losses. No audit or test rewards."""
    tries = Counter()
    gain = Counter()
    for record in history[-16:]:
        tries.update(record.get("attempts", {}))
        gain.update(record.get("rewards", {}))
    return sorted(
        (k for k in EXTENDED if gain[k] > 0), key=lambda k: -gain[k] / (tries[k] + 4)
    )
