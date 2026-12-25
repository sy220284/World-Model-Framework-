"""Paired, seeded stress tests. Environment internals are used for scoring only."""

import argparse
import json
import math
from time import perf_counter
import torch
from benchmark import base, GOAL, summary
from ywm_system import System
from ywm_env import Environment
from ywm_planning import Planner

REGIMES = ("normal", "wind", "dynamic", "local", "obstacle", "hidden")
MODES = ("move", "hold", "track")


class Arena(Environment):
    def __init__(self, regime, seed, n=8, strength=0.025):
        if regime not in REGIMES:
            raise ValueError("unknown regime")
        self.regime = regime
        super().__init__(n, seed, strength=strength)

    def reset(self):
        self.t = 0
        self.contacts = 0
        self.latent = (
            torch.randn(2, generator=torch.Generator().manual_seed(self.seed + 900000))
            * 0.012
        )
        return super().reset()

    def step(self, a):
        p, v = self.state.split(2, -1)
        wind = 0.018 * torch.tanh(9 * v.flip(-1))
        if self.regime == "wind":
            a = a + wind
        elif self.regime == "dynamic":
            a = a + wind * math.cos(0.6 * self.t)
        elif self.regime == "local":
            a = a + wind * (p[:, :1] > 0)
        elif self.regime == "hidden":
            a = a + self.latent
        self.t += 1
        super().step(a)
        if self.regime == "obstacle":
            # Segment test against a stationary disk. Reflect incoming velocity.
            q, u = self.state.split(2, -1)
            alpha = (-(p * u).sum(1) / u.square().sum(1).clamp_min(1e-9)).clamp(0, 1)
            hit = (p + alpha[:, None] * u).norm(dim=1) < 0.22
            normal = torch.nn.functional.normalize(p, dim=1)
            reflected = u - 2 * (u * normal).sum(1, keepdim=True).clamp_max(0) * normal
            self.contacts += int(hit[0])
            q[hit] = normal[hit] * p[hit].norm(dim=1, keepdim=True).clamp_min(0.221)
            u[hit] = reflected[hit]
        return self.state.clone()


def evaluate(model, regime, seeds, planner, mode="move"):
    rows = []
    for seed in seeds:
        env = Arena(regime, seed)
        sys = System(model, env, seed, planner=planner)
        r = sys.run(
            GOAL,
            10,
            mode=mode,
            velocity=(0.02, -0.01) if mode == "track" else (0.0, 0.0),
        )
        r["contacts"] = env.contacts
        r["success"] = r["success"] and not env.contacts
        ep = next(iter(sys.replay.episodes.values()))
        pred = model.rollout(ep.states[:1], ep.actions[None])[0][0]
        r["mse"] = float((pred - ep.states[1:]).square().mean())
        rows.append(r)
    return {k: summary([r[k] for r in rows])["mean"] for k in rows[0]} | {
        "worst": max(r["final_distance"] for r in rows)
    }


def suite(count):
    if count < 1:
        raise ValueError("positive count required")
    seeds = range(30000, 30000 + count)
    rows = []
    for regime in REGIMES:
        for mode in MODES:
            for method in ("fixed", "shoot", "cem", "mppi"):
                planner = (
                    Planner(deadline=False) if method == "fixed" else Planner(method)
                )
                t = perf_counter()
                r = evaluate(base(), regime, seeds, planner, mode)
                rows.append(
                    dict(
                        regime=regime,
                        mode=mode,
                        method=method,
                        seconds=perf_counter() - t,
                        **r,
                    )
                )
    return dict(start=seeds.start, count=count, rows=rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=5)
    print(json.dumps(suite(parser.parse_args().count), allow_nan=False, indent=2))
