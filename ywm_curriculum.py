"""Select recurrent failure slices from outcome data, never from acceptance tests."""

import numpy as np
from ywm_program import Expr, execute


def baseline(batch, bank):
    options = [(Expr("position"),), *bank.values()]
    return min(
        (r for r in options if len(r) == 1 or batch.family == "stop"), key=batch.loss
    )


def buckets(obs):
    for name, value in obs.items():
        magnitude = np.linalg.norm(value, axis=1)
        cut = float(np.median(magnitude))
        yield name, cut, magnitude > cut


def propose(batch, roots):
    costs = batch.costs(*execute(roots, batch.obs))
    return failure_slice(batch.obs, costs)


def failure_slice(obs, costs):
    if costs.mean() < 1e-10:
        return None
    candidates = []
    for name, cut, high in buckets(obs):
        for side, mask in ((True, high), (False, ~high)):
            if mask.sum() < 4 or (~mask).sum() < 4:
                continue
            contrast = float(costs[mask].mean() - costs[~mask].mean())
            if contrast > 0:
                candidates.append(
                    dict(
                        feature=name,
                        above=side,
                        threshold=cut,
                        contrast=contrast,
                        support=int(mask.sum()),
                        before=float(costs[mask].mean()),
                    )
                )
    return max(candidates, key=lambda x: x["contrast"], default=None)


def focus(obs, gap):
    return (np.linalg.norm(obs[gap["feature"]], axis=1) > gap["threshold"]) == gap[
        "above"
    ]


def objective(batch, gap=None):
    mask = focus(batch.obs, gap) if gap else None

    def score(*outputs):
        costs = batch.costs(*outputs)
        if mask is None or not mask.any():
            return float(costs.mean())
        return float(0.5 * costs.mean() + 0.5 * costs[mask].mean())

    return score
