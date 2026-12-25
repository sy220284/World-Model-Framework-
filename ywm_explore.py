"""Choose interventions by disagreement between plausible dynamics."""

import torch
from ywm_rules import sample, fit, search, loss, distinct


class Probe:
    def __init__(self, rules):
        if len(rules) < 2:
            raise ValueError("need competing hypotheses")
        self.models = [r.model() for r in rules]
        self.scores = []

    def __call__(self, x, actions):
        return self.at(x, actions, 0)

    def at(self, x, actions, tick):
        batch = x.expand(len(actions), -1, -1)
        # Two steps: the first action changes velocity, exposing nonlinear effects.
        future = []
        for m in self.models:
            y = m(batch, actions, tick=tick)[0]
            future.append(m(y, torch.zeros_like(actions), tick=tick + 1)[0])
        utility = torch.stack(future).var(0, unbiased=False).mean((1, 2))
        if not torch.isfinite(utility).all():
            raise ValueError("invalid forecast")
        self.scores.append([float(utility.mean()), float(utility.max())])
        return actions[utility.argmax()]


def explore(env, start, active=True, *, temporal=False):
    pilot = sample(env, start)
    hypotheses = [fit([pilot], radius) for radius in (2, 8, 16)]
    if temporal:
        # Competing frequencies force interventions to expose phase dependence.
        hypotheses.extend(fit([pilot], 8, 9, False, f) for f in (0.3, 0.9, 1.5))
    probe = Probe(hypotheses)
    train = [pilot] + [
        sample(env, start + i, policy=probe if active else None) for i in (1, 2)
    ]
    selection = [sample(env, start + 3)]
    distinct(train, selection)
    rule, count = search(train, selection, temporal=temporal)
    return (
        rule,
        train + selection,
        dict(
            candidate_count=count,
            transitions=sum(len(e.actions) for e in train),
            selection_mse=loss(rule, selection),
            disagreement=probe.scores,
        ),
    )
