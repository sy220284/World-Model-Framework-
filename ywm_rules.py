"""Search a bounded family of object-wise equations, with held-out model selection."""

from dataclasses import dataclass, asdict
import math
import torch
from ywm_laws import LawModel
from ywm_learning import Episode, errors


def sample(env, seed, steps=8, policy=None):
    env.seed = seed
    x = env.reset()
    g = torch.Generator().manual_seed(seed + 1000000)
    states = [x]
    actions = []
    for tick in range(steps):
        u = torch.empty(12 if policy else 1, len(x), 2).uniform_(
            -0.08, 0.08, generator=g
        )
        a = (
            policy.at(x, u, tick)
            if hasattr(policy, "at")
            else policy(x, u)
            if policy
            else u[0]
        )
        x = env.step(a)
        states.append(x)
        actions.append(a)
    return Episode(f"env:{seed}", torch.stack(states), torch.stack(actions))


@dataclass(frozen=True)
class Rule:
    radius: float
    scale: float
    local: bool
    weights: tuple
    frequency: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "weights", tuple(self.weights))
        if (
            not 0 <= self.frequency <= 2
            or (self.frequency and not self.scale)
            or self.radius not in (2, 4, 8, 16)
            or self.scale not in (0, 3, 6, 9, 12)
            or type(self.local) != bool
            or (
                len(self.weights) != 4 + int(bool(self.scale))
                and not (self.frequency and len(self.weights) == 6)
            )
            or not all(math.isfinite(v) for v in self.weights)
        ):
            raise ValueError("invalid equation")

    def model(self):
        return Equation(self)

    def export(self):
        return asdict(self)


def features(x, a, radius, scale, local, frequency=0.0, tick=0, quadrature=False):
    p, v = x.chunk(2, -1)
    r = p[:, None] - p[:, :, None]
    terms = [
        v,
        a,
        (r * torch.exp(-radius * r.square().sum(-1, keepdim=True))).sum(2),
        -p,
    ]
    if scale:
        z = torch.tanh(scale * v.flip(-1))
        if local:
            z = z * (p[..., :1] > 0)
        if frequency:
            t = torch.as_tensor(tick, device=x.device, dtype=x.dtype).reshape(-1, 1, 1)
            terms.append(z * torch.cos(t * frequency))
            if quadrature:
                terms.append(z * torch.sin(t * frequency))
        else:
            terms.append(z)
    return torch.stack(terms, -1)


class Equation(LawModel):
    def __init__(self, rule):
        super().__init__()
        self.rule = rule
        self.frequency = rule.frequency
        self.coefficients = torch.tensor(rule.weights, dtype=torch.float64)

    def rollout(self, x, actions, *, tick=0):
        out = []
        for i, a in enumerate(actions.unbind(1)):
            x, _ = self(x, a, tick=tick + i)
            out.append(x)
        return torch.stack(out, 1), 0

    def forward(self, x, a, *, tick=0):
        velocity = (self.features(x, a, tick) @ self.coefficients).to(x.dtype)
        return torch.cat([x[..., : a.size(-1)] + velocity, velocity], -1), 0

    def features(self, x, a, tick=0):
        r = self.rule
        return features(
            x.double(),
            a.double(),
            r.radius,
            r.scale,
            r.local,
            r.frequency,
            tick,
            len(r.weights) == 6,
        )


def fit(rows, radius, scale=0, local=False, frequency=0.0):
    x = torch.cat([e.states[:-1] for e in rows]).double()
    a = torch.cat([e.actions for e in rows]).double()
    y = torch.cat([e.states[1:, :, 2:] for e in rows]).double().flatten()
    time = (
        torch.cat([torch.arange(len(e.actions)) + e.tick for e in rows])
        if frequency
        else 0
    )
    f = features(x, a, radius, scale, local, frequency, time, bool(frequency)).reshape(
        len(y), -1
    )
    if torch.linalg.matrix_rank(f) < f.size(1):
        raise ValueError("unidentifiable features")
    w = torch.linalg.lstsq(f, y).solution
    # Sequentially threshold insignificant columns, refitting retained terms.
    keep = w.abs() >= 1e-6
    if keep.any() and not keep.all():
        w[~keep] = 0
        w[keep] = torch.linalg.lstsq(f[:, keep], y).solution
    return Rule(radius, scale, local, tuple(w.tolist()), frequency)


def loss(rule, rows):
    values = list(errors(rule.model(), rows))
    return (
        sum(values) / len(values)
        if values and all(map(math.isfinite, values))
        else math.inf
    )


def distinct(*groups):
    keys = [e.key for group in groups for e in group]
    if not all(groups) or len(set(keys)) != len(keys):
        raise ValueError("empty or overlapping partitions")


def search(train, selection, *, temporal=False):
    distinct(train, selection)
    candidates = []
    for radius in (2, 4, 8, 16):
        for scale in (0, 3, 6, 9, 12):
            for local in (False, True) if scale else (False,):
                try:
                    rule = fit(train, radius, scale, local)
                except ValueError:
                    continue
                value = loss(rule, selection)
                if math.isfinite(value):
                    candidates.append((value + 1e-8 * (bool(scale) + local), rule))
    # Expand only if stationary hypotheses leave a measurable prediction gap.
    if temporal and min((v for v, _ in candidates), default=math.inf) > 1e-6:
        for i in range(1, 16):
            for scale in (3, 6, 9, 12):
                for radius in (2, 4, 8, 16):
                    try:
                        rule = fit(train, radius, scale, False, i / 10)
                    except ValueError:
                        continue
                    value = loss(rule, selection)
                    if math.isfinite(value):
                        candidates.append((value + 2e-8, rule))
    if not candidates:
        raise ValueError("no identifiable candidates")
    _, best = min(candidates, key=lambda t: t[0])
    if best.frequency and loss(best, selection) > 1e-12:
        # Refine off-grid frequency while fitting phase via linear quadratures.
        # The best coarse scale can change as frequency converges. Profile
        # each structure on training data before comparing validation rollouts.
        x = torch.cat([e.states[:-1] for e in train]).double()
        a = torch.cat([e.actions for e in train]).double()
        y = torch.cat([e.states[1:, :, 2:] for e in train]).double().flatten()
        ticks = torch.cat(
            [torch.arange(len(e.actions)) + e.tick for e in train]
        ).double()
        for radius in (2, 4, 8, 16):
            for scale in (3, 6, 9, 12):
                seeds = [
                    (v, r.frequency)
                    for v, r in candidates
                    if r.frequency and r.radius == radius and r.scale == scale
                ]
                if not seeds:
                    continue
                freq = min(seeds)[1]
                lo = max(0.001, freq - 0.1)
                hi = min(2.0, freq + 0.1)
                fixed = features(x, a, radius, scale, False).reshape(len(y), -1)

                def residual(f):
                    angle = (ticks * f).repeat_interleave(x.size(1) * 2)
                    basis = torch.stack((angle.cos(), angle.sin()), 1)
                    design = torch.cat((fixed[:, :4], fixed[:, 4:5] * basis), 1)
                    w = torch.linalg.lstsq(design, y).solution
                    return (design @ w - y).square().mean()

                for _ in range(30):
                    left, right = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
                    if residual(left) < residual(right):
                        hi = right
                    else:
                        lo = left
                try:
                    rule = fit(train, radius, scale, False, (lo + hi) / 2)
                except ValueError:
                    continue
                candidates.append((loss(rule, selection) + 2e-8, rule))
    return min(candidates, key=lambda t: t[0])[1], len(candidates)
