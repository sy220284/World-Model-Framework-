"""Form delayed camera exercises and grow typed programs from existing subgraphs."""

from collections import Counter
from dataclasses import dataclass, fields
from itertools import product
import numpy as np
import torch
from ywm_curriculum import failure_slice, focus
from ywm_modules import STAGES, PORTS, Sensors, camera_sample
from ywm_program import Expr, OPS, V, walk, encode, decode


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


def mutations(root, name, templates):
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
    for x in reversed(nodes):
        if x.kind != V:
            continue
        for op, (types, _) in OPS.items():
            args = [vectors if k == V else times for k in types[1:]]
            for rest in product(*args):
                yield rewrite(root, {x: Expr(op, (x, *rest))}), "compose"


def propose(probe, train, bank, templates, budget):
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
    for name in STAGES:
        (root,) = bank[name]
        seen = {root}
        for x, source in mutations(root, name, templates):
            if x in seen or len(walk((x,))) > 128:
                continue
            seen.add(x)
            candidate = {**bank, name: (x,)}
            evaluated[name] += 1
            value = loss(candidate)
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
    return winner, dict(**info, after=best, evaluated=dict(evaluated))
