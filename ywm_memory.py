"""Bounded replay and transactional adaptation with held-out validation."""

import copy
import random
import torch
from ywm import evaluate
from ywm_learning import Episode


class Replay:
    def __init__(self, capacity=256, seed=7):
        if capacity < 1:
            raise ValueError("capacity")
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.records = {}
        self.seen = 0

    @property
    def items(self):
        return [(x, a) for x, a, _, _ in self.records.values()]

    @property
    def episodes(self):
        return {
            k: Episode(k, x[start:], a[start:], tick=start)
            for (k, _), (x, a, start, valid) in self.records.items()
            if valid and len(a) > start
        }

    def add(self, x, a, *, key=None, skip=0, valid=True):
        if len(x) != len(a) or (key is not None and len(x) != 1):
            raise ValueError("invalid replay batch")
        for s, u in zip(x, a):
            self.seen += 1
            name = key or f"batch:{self.seen}"
            if len(self.records) >= self.capacity:
                del self.records[next(iter(self.records))]
            self.records[name, self.seen] = (
                s.detach().cpu().clone(),
                u.detach().cpu().clone(),
                skip,
                valid,
            )

    def sample(self, count):
        rows = list(self.episodes.values())
        if count < 1 or not rows:
            raise ValueError("empty replay or invalid count")
        shape = self.rng.choice(rows).states.shape[1:]
        pool = [e for e in rows if e.states.shape[1:] == shape]
        batch = self.rng.sample(pool, min(count, len(pool)))
        length = min(len(e.actions) for e in batch)
        starts = [self.rng.randint(0, len(e.actions) - length) for e in batch]
        return (
            torch.stack([e.states[i : i + length + 1] for e, i in zip(batch, starts)]),
            torch.stack([e.actions[i : i + length] for e, i in zip(batch, starts)]),
        )


def adapt(
    model, train, validation, retention, replay=None, steps=20, lr=0.001, tolerance=0.05
):
    """Return candidate metrics; promote only on improvement and retention."""
    if steps < 1 or lr <= 0 or tolerance < 0:
        raise ValueError("invalid adaptation settings")
    candidate = copy.deepcopy(model)
    for p in candidate.parameters():
        p.requires_grad_(False)
    candidate.adapter.weight.requires_grad_(True)
    opt = torch.optim.Adam(candidate.adapter.parameters(), lr=lr)
    before = evaluate(model, *validation)["mse"]
    old = evaluate(model, *retention)["mse"]
    x, a = train
    for _ in range(steps):
        y, _ = candidate.rollout(x[:, 0], a)
        loss = (y - x[:, 1:]).square().mean()
        if replay is not None and replay.episodes:
            rx, ra = replay.sample(16)
            ry, _ = candidate.rollout(rx[:, 0], ra)
            loss = loss + 0.5 * (ry - rx[:, 1:]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    new = evaluate(candidate, *validation)["mse"]
    kept = evaluate(candidate, *retention)["mse"]
    accepted = (
        new < before
        and kept <= old * (1 + tolerance)
        and all(torch.isfinite(p).all() for p in candidate.parameters())
    )
    if accepted:
        model.load_state_dict(candidate.state_dict())
    return dict(
        before=before,
        candidate=new,
        retention_before=old,
        retention_candidate=kept,
        accepted=accepted,
    )
