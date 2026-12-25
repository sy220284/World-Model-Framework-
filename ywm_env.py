"""Controlled rendered environment with identity-coded objects.
This is a synthetic perception benchmark, not general visual understanding.
"""

import torch
from ywm_state import Belief


class Environment:
    def __init__(self, n=8, seed=7, damping=0.98, strength=0.025):
        self.n = n
        self.seed = seed
        self.damping = damping
        self.strength = strength
        self.reset()

    def reset(self):
        g = torch.Generator().manual_seed(self.seed)
        self.state = torch.cat(
            [
                torch.rand(self.n, 2, generator=g) * 2 - 1,
                torch.randn(self.n, 2, generator=g) * 0.08,
            ],
            -1,
        )
        return self.state.clone()

    def step(self, a):
        p, v = self.state.split(2, -1)
        r = p[None] - p[:, None]
        d = r.square().sum(-1, keepdim=True)
        v = self.damping * v + self.strength * (r * torch.exp(-8 * d)).sum(1) + a
        self.state = torch.cat([p + v, v], -1)
        return self.state.clone()

    def render(self, size=64, extent=4.0):
        axis = torch.linspace(-extent, extent, size)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        p = self.state[:, :2]
        return torch.exp(
            -(
                (xx[None] - p[:, 0, None, None]).square()
                + (yy[None] - p[:, 1, None, None]).square()
            )
            / (2 * (2 * extent / (size - 1)) ** 2)
        )


class Perception:
    def __init__(self, extent=4.0):
        self.extent = extent
        self.reset()

    def reset(self):
        self.belief = None
        self.prior = None

    def observe(self, image, velocity=None):
        if image.ndim != 3 or image.shape[-1] != image.shape[-2]:
            raise ValueError("expected object heatmaps")
        valid = torch.isfinite(image).all((-1, -2)) & (image.amax((-1, -2)) > 0.5)
        image = torch.where(valid[:, None, None], image, 0.0)
        axis = torch.linspace(
            -self.extent,
            self.extent,
            image.shape[-1],
            device=image.device,
            dtype=image.dtype,
        )
        mass = image.sum((-1, -2)).clamp_min(1e-12)
        p = torch.stack(
            [
                (image.sum(-2) * axis).sum(-1) / mass,
                (image.sum(-1) * axis).sum(-1) / mass,
            ],
            -1,
        )
        v = torch.zeros_like(p) if velocity is None else velocity
        if self.belief is not None:
            old, drift = self.belief.state.chunk(2, -1)
            prediction = (
                self.prior
                if self.prior is not None
                else torch.cat([old + drift, drift], 1)
            )
            pred, rate = prediction.chunk(2, -1)
            if velocity is None:
                v = torch.where((valid & self.belief.valid)[:, None], p - old, rate)
            p = torch.where(valid[:, None], p, pred)
        self.prior = None
        self.belief = Belief.update(self.belief, torch.cat([p, v], -1), valid)
        return self.belief.state


def parse_goal(text):
    """Restricted grounded language interface: move object 0 to x y."""
    parts = text.lower().split()
    if len(parts) != 6 or parts[:4] != ["move", "object", "0", "to"]:
        raise ValueError("unsupported goal")
    goal = torch.tensor([float(parts[4]), float(parts[5])])
    if not torch.isfinite(goal).all():
        raise ValueError("nonfinite goal")
    return goal
