"""Independent kinematic tasks. Only observations and scalar outcomes reach search."""

from dataclasses import dataclass
import numpy as np
from ywm_program import execute

TASKS = ("shift", "drift", "forecast", "rendezvous", "intercept", "occluded", "stop")


@dataclass
class Trials:
    family: str
    seed: int
    obs: dict
    truth: np.ndarray
    steps: np.ndarray
    moving: bool

    def costs(self, command, brake=None):
        if self.moving:
            # A velocity servo receives a desired displacement and spreads it
            # over the remaining ticks. After the deadline the target stops.
            speed = np.clip(command / self.steps, -0.38, 0.38)
            reached = self.obs["ego"] + speed * self.steps
            energy = (speed**2).sum(1) * self.steps[:, 0]
            cost = ((reached - self.truth) ** 2).sum(1) + np.maximum(0, energy - 1.0)
            if self.family == "stop":
                terminal = speed if brake is None else np.clip(brake, -0.38, 0.38)
                cost += 2 * (terminal**2).sum(1)
            return cost
        return ((command - self.truth) ** 2).sum(1)

    def loss(self, roots):
        return float(self.costs(*execute(roots, self.obs)).mean())


def trials(family, seed, n=24, dimension=2):
    if family not in TASKS or n < 1:
        raise ValueError("invalid task")
    rng = np.random.default_rng(seed)
    p, v, ego, offset = [
        rng.uniform(-a, a, (n, dimension)) for a in (0.5, 0.065, 0.35, 0.18)
    ]
    h = rng.integers(5, 11, (n, 1)).astype(float)
    age = rng.integers(1, 5, (n, 1)).astype(float)
    obs = dict(position=p, velocity=v, ego=ego, offset=offset, horizon=h, age=age)
    moving = family in ("rendezvous", "intercept", "occluded", "stop")
    # Keep scoring state private. Integrate the target independently of the candidate.
    target = p.copy()
    if family == "shift":
        target += offset
    if family == "drift":
        target = offset.copy()
    if family == "rendezvous":
        target += offset
    if family in ("drift", "forecast", "intercept", "occluded", "stop"):
        duration = h + (age if family in ("occluded", "stop") else 0)
        for t in range(int(duration.max())):
            target += v * (duration > t)
    return Trials(family, seed, obs, target, h, moving)
