"""Train a local velocity correction and evaluate it on independent rollouts."""

from dataclasses import dataclass
import torch
from torch import nn
from ywm_emergence import Emergence
from ywm_graph import Gate
from ywm_clock import advance, roll


@dataclass(frozen=True)
class Episode:
    key: str
    states: torch.Tensor
    actions: torch.Tensor
    tick: int = 0

    def __post_init__(self):
        x, a = self.states, self.actions
        if (
            type(self.tick) is not int
            or self.tick < 0
            or not self.key
            or x.ndim != 3
            or x.shape[-1] != 4
            or not len(a)
            or a.shape != (len(x) - 1, x.shape[1], 2)
            or not x.shape[1]
            or not torch.isfinite(x).all()
            or not torch.isfinite(a).all()
        ):
            raise ValueError("invalid episode")


class Corrected(nn.Module):
    def __init__(self, base, learner):
        super().__init__()
        self.base = base
        self.frequency = getattr(base, "frequency", 0)
        self.register_buffer("readout", torch.tensor(learner.readout))
        self.count = len(learner.nodes)
        for i, (_, w) in enumerate(learner.nodes):
            self.register_buffer(f"w{i}", torch.tensor(w))

    def forward(self, x, a, *, tick=0):
        state, cost = advance(self.base, x, a, tick)
        f = torch.cat((x, a), -1).double()
        for i in range(self.count):
            w = getattr(self, f"w{i}")
            z = torch.tanh(f[..., : len(w)] @ w)
            f = torch.cat((f, z.unsqueeze(-1)), -1)
        dv = (f @ self.readout).to(x.dtype)
        return state + torch.cat((dv, dv), -1), cost

    def rollout(self, x, actions, *, tick=0):
        states = []
        edges = 0
        for i, a in enumerate(actions.unbind(1)):
            x, c = self(x, a, tick=tick + i)
            states.append(x)
            edges += c
        return torch.stack(states, 1), edges


def residual_data(model, episodes):
    features = []
    targets = []
    for episode in episodes:
        x, a = episode.states, episode.actions
        pred, _ = advance(model, x[:-1], a, torch.arange(len(a)) + episode.tick)
        features.append(torch.cat((x[:-1], a), -1).reshape(-1, 6))
        targets.append((x[1:, ..., 2:] - pred[..., 2:]).reshape(-1, 2))
    return tuple(torch.cat(rows).cpu().numpy() for rows in (features, targets))


def errors(model, episodes):
    for episode in episodes:
        x = episode.states
        pred, _ = roll(model, x[:1], episode.actions[None], episode.tick)
        yield float((pred[0] - x[1:]).square().mean())


@torch.no_grad()
def learn(
    model,
    train,
    selection,
    audit,
    retention,
    *,
    gate: Gate,
    budget=2000000,
    tolerance=0.05,
    seed=0,
    recursive=False,
    trigger=1e-8,
):
    """Selection may be reused. Audit and retention are read once after freezing."""
    splits = [tuple(rows) for rows in (train, selection, audit, retention)]
    keys = [e.key for rows in splits for e in rows]
    if (
        not all(splits)
        or len(set(keys)) != len(keys)
        or not 0 <= tolerance <= 1
        or not 0 <= trigger < float("inf")
    ):
        raise ValueError("need four nonempty disjoint episode sets and valid limits")
    train, selection, audit, retention = splits
    report = {
        "seed": seed,
        "episodes": [[e.key for e in rows] for rows in splits],
        "accepted": False,
    }
    gap = max(errors(model, train))
    report["train_gap"] = gap
    if gap <= trigger:
        return None, dict(report, reason="below_trigger")
    actions = torch.cat([e.actions.reshape(-1, 2) for e in train])
    if torch.linalg.matrix_rank(actions - actions.mean(0)) < 2:
        return None, dict(report, reason="insufficient_interventions")
    learner = Emergence(6, budget, seed, recursive)
    learner.fit(*residual_data(model, train), residual_data(model, selection))
    candidate = Corrected(model, learner)
    before = list(errors(model, audit))
    after = list(errors(candidate, audit))
    old = list(errors(model, retention))
    kept = list(errors(candidate, retention))
    report.update(
        audit_before=before,
        audit_after=after,
        old_before=old,
        old_after=kept,
        nodes=len(learner.nodes),
        fit_cost_proxy=learner.budget.spent,
    )
    if not all(gate.accepts(new, base) for new, base in zip(after, before)):
        return None, dict(report, reason="audit")
    if not all(
        0 <= v <= u * (1 + tolerance) + 1e-12 and u < float("inf")
        for u, v in zip(old, kept)
    ):
        return None, dict(report, reason="retention")
    return candidate, dict(report, accepted=True, reason="promoted")
