"""Forecast hypotheses are fitted on exploration data only."""

from dataclasses import dataclass
import torch
from ywm_rules import fit, loss


@dataclass(frozen=True)
class Forecast:
    paths: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor
    worst_offset: torch.Tensor
    effective: int


def branches(models, x, actions, tick=0, variance=None, tolerance=0.08):
    if not models or not len(actions) or tolerance <= 0:
        raise ValueError("invalid forecast")
    predictions = torch.stack(
        [roll(m, x[None], actions[None], tick)[0][0] for m in models]
    )
    if not torch.isfinite(predictions).all():
        raise ValueError("nonfinite path")
    center = predictions.mean(0)
    d = actions.shape[-1]
    spread = predictions[..., :d].var(0, unbiased=False)
    if variance is not None:
        spread = spread + variance[None, :, None]
    worst = (predictions[..., :d] - center[None, ..., :d]).norm(dim=-1).amax(dim=(0, 2))
    valid = spread.sum(-1).sqrt().amax(dim=1) <= tolerance
    h = max(1, int(valid.int().cumprod(0).sum()))
    return Forecast(predictions, center, spread, worst, h)


def roll(model, x, actions, tick):
    return (
        model.rollout(x, actions, tick=tick)
        if hasattr(model, "frequency")
        else model.rollout(x, actions)
    )


def ensemble(primary, train, select):
    """Pick two structurally different fits by validation error."""
    alternatives = []
    for radius in (2, 4, 8, 16):
        try:
            r = fit(train, radius, primary.scale, primary.local, primary.frequency)
        except ValueError:
            continue
        if radius != primary.radius:
            alternatives.append((loss(r, select), r))
    return tuple(r for _, r in sorted(alternatives, key=lambda pair: pair[0])[:2])
