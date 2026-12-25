"""CPU experiments. Audit data select promotions, test episodes only report outcomes."""

import argparse
import json
import numpy as np
import torch
from ywm_env import Environment
from ywm_graph import Gate
from ywm_laws import LawModel
from ywm_system import System as CurrentSystem
from ywm_planning import Planner
from functools import partial

# Preserve the historical fixed horizon for the published V0.4 experiment.
System = partial(CurrentSystem, planner=Planner(deadline=False))
from ywm_learning import errors
from ywm_emergence import experiment

GOAL = "move object 0 to 0.5 0.5"


class Wind(Environment):
    """A velocity-dependent perturbation outside the four-term law library."""

    def step(self, a):
        velocity = self.state[:, 2:]
        return super().step(a + 0.018 * torch.tanh(9 * velocity.flip(-1)))


def base():
    model = LawModel()
    model.coefficients.copy_(torch.tensor([0.98, 1.0, 0.025, 0.0]))
    return model


def collect(system, seeds, explore=True):
    for seed in seeds:
        system.run(GOAL, steps=8, control=False, seed=seed, explore=explore)
    return tuple(system.replay.episodes.values())


def loop(seed):
    # Retention samples the same regime. A separate regression tests drift.
    start = seed * 100

    def batch(offset, env=Wind):
        return collect(
            System(base(), env(), seed=start + offset),
            range(start + offset, start + offset + 3),
        )

    system = System(base(), Wind())
    collect(system, range(start, start + 6))
    record = system.update(
        batch(10),
        batch(20),
        batch(30),
        gate=Gate(0.01),
        seed=seed,
        command=GOAL,
        control_cases=range(start + 60, start + 72),
    )
    test = batch(40)
    prior = System(base(), Wind())
    before = np.mean(list(errors(prior.model, test)))
    after = np.mean(list(errors(system.model, test)))

    def control(model):
        return np.mean(
            [
                System(model, Wind(seed=s), seed=s).run(GOAL, steps=10)[
                    "final_distance"
                ]
                for s in range(start + 50, start + 60)
            ]
        )

    return dict(
        accepted=record["accepted"],
        before=before,
        after=after,
        control_before=control(prior.model),
        control_after=control(system.model),
    )


def summary(values):
    a = np.asarray(values, float)
    return dict(mean=float(a.mean()), std=float(a.std()), median=float(np.median(a)))


def run(seeds=100, loops=5):
    if seeds < 1 or loops < 1:
        raise ValueError("positive seed counts required")
    from legacy_emergence import experiment as original

    report = {"seeds": seeds, "loops": loops, "fit_budget": 2000000}
    for task in ("legacy", "nested", "interaction", "linear"):
        rows = [
            original(i) if task == "legacy" else experiment(i, task=task)
            for i in range(seeds)
        ]
        report[task] = {
            key: {
                metric: summary([r[key][metric] for r in rows])
                for metric in ("test_mse", "cost_proxy", "nodes")
            }
            for key in rows[0]
        }
        report[task]["recursive_wins"] = sum(
            r["True"]["test_mse"] < r["False"]["test_mse"] for r in rows
        )
    rows = [loop(100 + i) for i in range(loops)]
    report["closed_loop"] = {key: summary([r[key] for r in rows]) for key in rows[0]}
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--loops", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run(args.seeds, args.loops), indent=2, allow_nan=False))
