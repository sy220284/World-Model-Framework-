"""Finite-horizon CPU control. Only the first action of each plan is executed."""

from dataclasses import dataclass
from ywm_forecast import roll
import math
import torch


@dataclass(frozen=True)
class Planner:
    method: str = "shoot"
    horizon: int = 5
    candidates: int = 128
    deadline: bool = True
    risk: float = 0.0

    def __post_init__(self):
        if (
            self.method not in ("shoot", "cem", "mppi")
            or self.horizon < 1
            or self.candidates < 4
            or not math.isfinite(self.risk)
            or self.risk < 0
        ):
            raise ValueError("invalid planner")

    def choose(
        self,
        rollout,
        rng,
        x,
        targets,
        mode="move",
        alternatives=(),
        *,
        tick=0,
        obstacle=None,
        pursuit=False,
        proposal=None,
    ):
        d = x.shape[-1] // 2
        if (
            x.ndim != 2
            or d not in (2, 3)
            or x.shape[-1] != 2 * d
            or targets.shape != (len(targets), d)
        ):
            raise ValueError("invalid state or target")
        h = len(targets)
        if not 1 <= h <= self.horizon or mode not in ("move", "hold", "track"):
            raise ValueError("invalid task")
        if self.risk and not alternatives:
            raise ValueError("risk penalty needs alternative dynamics")

        def score(y, a):
            delta = y[:, :, 0, :d] - targets
            dist = delta.square().sum(-1)
            cost = dist[:, -1] + 0.01 * a.square().sum((1, 2, 3))
            if mode == "hold":
                cost += 0.5 * dist.mean(1) + 2 * y[:, -1, 0, d:].square().sum(-1)
            elif mode == "track":
                cost += dist.mean(1)
                if pursuit:
                    cost += 2 * delta.norm(dim=-1).mean(1)
                    cost += (y[:, -1, 0, d:] - y[:, -1, 1, d:]).square().sum(-1)
            if obstacle is not None:
                # Minimum distance to each swept segment, including the first tick.
                points = y[:, :, 0, :2]
                start = torch.cat([x[0, :2].expand(len(y), 1, 2), points[:, :-1]], 1)
                path = points - start
                t = (
                    -(start * path).sum(-1) / path.square().sum(-1).clamp_min(1e-12)
                ).clamp(0, 1)
                clearance = (start + t[..., None] * path).norm(dim=-1).amin(
                    1
                ) - obstacle
                cost += 1000 * (clearance < 0.005) + 12 * (0.06 - clearance).clamp_min(
                    0
                )
            return cost

        if pursuit:
            # Discrete stopping distance at the actuator limit, per axis.
            pos, vel = x[0].chunk(2)
            last = x[1, :d]
            chase = []
            for goal in targets:
                drift = goal - last
                gap = last - pos
                desired = drift + gap.sign() * (
                    (0.0025 + 0.2 * gap.abs()).sqrt() - 0.05
                )
                acc = (desired - vel).clamp(-0.1, 0.1)
                chase.append(acc)
                vel = vel + acc
                pos = pos + vel
                last = goal
            chase = torch.stack(chase)
        mean = torch.zeros(h, d)
        scale = 0.08
        best = None
        # Keep the same total number of sampled sequences across optimizers.
        rounds = 1 if self.method == "shoot" else min(3, self.candidates // 4)
        for i in range(rounds):
            n = self.candidates // rounds + int(i < self.candidates % rounds)
            a = torch.zeros(n, h, len(x), d)
            u = a[:, :, 0]
            u[:] = mean + scale * torch.randn(n, h, d, generator=rng)
            u[0] = 0 if best is None else best
            u[1] = (targets[-1] - x[0, :d] - x[0, d:] * h).clamp(-0.1, 0.1) / h
            if pursuit:
                u[2] = chase
            if proposal is not None:
                # Replace one random sequence, keeping the total budget fixed.
                if (
                    n < 4
                    or proposal.shape != (d,)
                    or not torch.isfinite(proposal).all()
                ):
                    raise ValueError("invalid pursuit proposal")
                u[3].zero_()
                u[3, 0] = proposal - x[0, d:]
            u.clamp_(-0.1, 0.1)
            batch = x[None].expand(n, -1, -1)
            cost = score(rollout((batch, a)), a)
            if self.risk:
                scores = [cost] + [
                    score(roll(m, batch, a, tick)[0], a) for m in alternatives
                ]
                scores = torch.stack(scores)
                cost = scores.mean(0) + self.risk * scores.std(0, unbiased=False)
            if not torch.isfinite(cost).all():
                raise ValueError("non-finite rollout")
            best = u[cost.argmin()].clone()
            if self.method == "cem":
                elite = u[cost.topk(max(2, n // 5), largest=False).indices]
                mean = elite.mean(0)
                scale = elite.std(0, unbiased=False).clamp_min(0.008)
            elif self.method == "mppi":
                mean = (torch.softmax(-cost / 0.03, 0)[:, None, None] * u).sum(0)
        result = torch.zeros(len(x), d)
        result[0] = best[0]
        return result
