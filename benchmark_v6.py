"""Compare identical frozen physics routes in two source checkouts."""

import argparse
import json
import time
import numpy as np
import torch
from ywm_store import Library
from ywm_v3 import current
from ywm_rules import Rule
from ywm_bridge import trial
from ywm_vision import Scene


class Drift(Scene):
    def step(self, a):
        super().step(a)
        if self.t == 7:
            self.x[1, self.d] += 0.03


def measure(rule, others, scene, n, start):
    t = time.perf_counter()
    rows = [
        trial(
            rule,
            others,
            "dynamic",
            seed,
            d,
            scene=scene(seed, d, "dynamic"),
            trace=True,
        )
        for d in (2, 3)
        for seed in range(start, start + n)
    ]
    elapsed = time.perf_counter() - t
    done = [r for r in rows if r["status"] == "executed"]
    metrics = {
        key: float(np.mean([r[key] for r in done]))
        for key in (
            "mean_distance",
            "final_distance",
            "after_acquisition",
            "misses",
            "risk_steps",
        )
        if done and key in done[0]
    }
    return dict(
        total=len(rows),
        executed=len(done),
        success=sum(int(r["success"]) for r in rows),
        ms=elapsed * 1000 / len(rows),
        **metrics,
    )


def kernel(rules, d):
    from ywm_kernel import PairEngine

    engine = PairEngine(rules)
    models = [r.model() for r in rules]
    x = torch.randn(43, 2, 2 * d) * 0.3
    a = torch.randn(43, 5, 2, d) * 0.1

    def old():
        return torch.stack([m.rollout(x, a)[0] for m in models])

    def new():
        return engine.predict(x.numpy().astype(float), a.numpy())

    error = float(np.abs(old().numpy() - new()).max())

    def ms(f):
        t = time.perf_counter()
        for _ in range(500):
            f()
        return (time.perf_counter() - t) * 2

    return dict(
        d=d, rules=len(rules), error=error, reference_ms=ms(old), batch_ms=ms(new)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--kernel", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(123)
    lib = Library(args.checkpoint)
    route = current(lib)
    rule = lib.get("dynamic")
    others = [Rule(**r) for r in route["alternatives"]]
    results = {
        str(start): {
            scene.__name__: measure(rule, others, scene, n, start)
            for scene, n in [(Scene, 40), (Drift, 20)]
        }
        for start in (310000, 410000)
    }
    if args.kernel:
        results["kernel"] = [kernel([rule, *others], d) for d in (2, 3)]
    print(json.dumps(results, indent=2))
