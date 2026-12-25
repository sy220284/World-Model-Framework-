"""Hierarchical spatial dynamics with bounded local message budgets."""

import math
import torch
from torch import nn
from ywm_spatial import SpatialWorld


class MultiScaleWorld(SpatialWorld):
    def __init__(
        self, h=48, radius=math.sqrt(0.65), max_neighbors=16, coarse_scale=2.0
    ):
        super().__init__(h, radius, max_neighbors)
        if not math.isfinite(coarse_scale) or coarse_scale <= 0:
            raise ValueError("invalid coarse scale")
        self.coarse_scale = coarse_scale
        self.coarse = nn.Sequential(nn.Linear(8, h), nn.SiLU(), nn.Linear(h, 2))
        nn.init.zeros_(self.coarse[-1].weight)
        nn.init.zeros_(self.coarse[-1].bias)

    def forward(self, x, a):
        local, edges = super().forward(x, a)
        b, n, _ = x.shape
        batch = torch.arange(b, device=x.device)[:, None, None].expand(b, n, 1)
        keys = torch.cat(
            [batch, torch.floor(x[..., :2].detach() / self.coarse_scale).long()], -1
        )
        _, inv = torch.unique(keys.reshape(-1, 3), dim=0, return_inverse=True)
        groups = int(inv.max()) + 1
        sums = x.new_zeros(groups, 4).index_add(0, inv, x.reshape(-1, 4))
        counts = x.new_zeros(groups, 1).index_add(0, inv, x.new_ones(b * n, 1))
        context = (sums / counts)[inv].reshape(b, n, 4)
        delta = self.coarse(torch.cat([x, context], -1))
        v = local[..., 2:] + delta
        return torch.cat([x[..., :2] + v, v], -1), edges


def budget_for_uncertainty(uncertainty, low=4, high=32, threshold=0.01):
    """External calibrated uncertainty selects a bounded integer budget."""
    if (
        low < 1
        or high < low
        or threshold <= 0
        or not math.isfinite(uncertainty)
        or uncertainty < 0
    ):
        raise ValueError("invalid budget inputs")
    return low + round((high - low) * min(1.0, uncertainty / threshold))


class AdaptiveWorld(MultiScaleWorld):
    """Preserve exact local weights; opt into the separate regional residual explicitly."""

    def __init__(self, h=48, *, regional=False, threshold=256):
        super().__init__(h, max_neighbors=None)
        self.regional = regional
        self.threshold = threshold
        self.backend = None

    def forward(self, x, a):
        from ywm import World

        if self.regional:
            self.backend = "regional"
            return super().forward(x, a)
        p = x[..., :2]
        area = (p.amax(1) - p.amin(1)).prod(-1).clamp_min(1)
        if (
            x.device.type == "cpu"
            and x.size(1) >= self.threshold
            and (x.size(1) / area).max() < 8
        ):
            self.backend = "grid"
            return SpatialWorld.forward(self, x, a)
        self.backend = "dense_distances"
        return World.forward(self, x, a)
