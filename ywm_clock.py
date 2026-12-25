"""Keep legacy stationary model signatures while propagating absolute time."""


def advance(model, x, actions, tick):
    return (
        model(x, actions, tick=tick)
        if hasattr(model, "frequency")
        else model(x, actions)
    )


def roll(model, x, actions, tick):
    return (
        model.rollout(x, actions, tick=tick)
        if hasattr(model, "frequency")
        else model.rollout(x, actions)
    )
