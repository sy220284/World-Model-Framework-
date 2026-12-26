"""Frozen baselines trained on the same masked histories as the encoder."""

import math
from .representation_transfer import _linear


def compare(model, train, selection, metrics, gain):
    names = model.spec.context_schema
    width = len(names) * 2
    if len(train) * width * width * len(model.spec.future_schema) > 30_000_000:
        return dict(preferred=False, reason="linear_work_limit")

    def inputs(r):
        return {
            f"x{i}": x
            for i, x in enumerate(model.normalized_context(r.context, r.context_mask))
        }

    xs = [inputs(r) for r in train]
    vx = [inputs(r) for r in selection]
    linear = []
    held = []
    coverage = 0
    for i, (target, unit) in enumerate(model.spec.future_schema):
        suffix = ".attr:" + target.removeprefix("future.attr:")
        history = [
            j
            for j, (name, u) in reversed(list(enumerate(names)))
            if name.endswith(suffix) and u == unit
        ]
        rows = [(x, r.future[i]) for x, r in zip(xs, train) if r.future_mask[i]]
        fit = _linear(*zip(*rows))
        for x, r in zip(vx, selection):
            if not r.future_mask[i]:
                continue
            index = next((j for j in history if r.context_mask[j]), None)
            coverage += int(index is not None)
            last = model.future_means[i] if index is None else r.context[index]
            y = r.future[i]
            linear.append(((fit.expr.evaluate(x) - y) / model.future_scales[i]) ** 2)
            held.append(((last - y) / model.future_scales[i]) ** 2)
    scores = dict(
        linear=math.fsum(linear) / len(linear),
        persistence=math.fsum(held) / len(held),
        mean=metrics.baseline_normalized_mse,
    )
    if not all(map(math.isfinite, scores.values())):
        raise ValueError("nonfinite comparator")
    return dict(
        preferred=metrics.normalized_mse + 1e-12 < min(scores.values()) * (1 - gain),
        normalized_mse=scores,
        observed=len(linear),
        persistence_covered=coverage,
        fallback="training_mean",
        minimum_relative_gain=gain,
    )
