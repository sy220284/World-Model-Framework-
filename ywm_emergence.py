"""Nonlinear feature discovery. Selection on train, promotion on separate episodes."""

import numpy as np
from ywm_graph import Budget


class Emergence:
    def __init__(
        self, dimension, budget, seed=0, recursive=True, *, strategy="residual", pool=16
    ):
        if (
            strategy not in {"residual", "random", "linear"}
            or dimension < 1
            or pool < 1
        ):
            raise ValueError("invalid search configuration")
        self.dimension = dimension
        self.budget = Budget(budget)
        self.rng = np.random.default_rng(seed)
        self.nodes = []
        self.recursive = recursive
        self.strategy = strategy
        self.pool = pool
        self.history = []

    def features(self, x):
        f = np.asarray(x, dtype=float)
        if f.ndim != 2 or f.shape[1] != self.dimension or not np.isfinite(f).all():
            raise ValueError("invalid observations")
        for parents, w in self.nodes:
            f = np.column_stack((f, np.tanh(f[:, parents] @ w)))
        return f

    def fit(self, x, y, validation, rounds=20):
        if hasattr(self, "readout"):
            raise ValueError("fit a fresh candidate")
        f = self.features(x)
        vf = self.features(validation[0])
        y, vy = np.asarray(y, float), np.asarray(validation[1], float)
        if (
            not len(f)
            or not len(vf)
            or len(f) != len(y)
            or len(vf) != len(vy)
            or y.shape[1:] != vy.shape[1:]
            or y.ndim not in (1, 2)
            or not np.isfinite(y).all()
            or not np.isfinite(vy).all()
        ):
            raise ValueError("invalid targets")

        def solve(features):
            return np.linalg.lstsq(features, y, rcond=None)[0]

        def mse(features, w):
            return float(np.mean((features @ w - vy) ** 2))

        def work(k):
            return (len(f) + len(vf)) * k * k + k**3

        if not self.budget.charge(work(self.dimension)):
            raise ValueError("insufficient initial budget")
        self.readout = solve(f)
        loss = mse(vf, self.readout)
        if self.strategy == "linear":
            return self
        for _ in range(rounds):
            k = f.shape[1]
            width = k if self.recursive else self.dimension
            guided = self.strategy == "residual"
            count = self.pool if guided else 1
            # Proxy includes candidate generation, projection, fit and validation.
            cost = work(k + 1) + (len(f) + len(vf)) * width * count
            if guided:
                cost += work(k) + len(f) * count * (2 * k + 1)
            if not self.budget.charge(cost):
                break
            directions = self.rng.normal(size=(width, count))
            directions *= self.rng.uniform(0.3, 2, count) / np.linalg.norm(
                directions, axis=0
            )
            z = np.tanh(f[:, :width] @ directions)
            index = 0
            if guided:
                # Score only the component outside the fitted feature span.
                orth = z - f @ np.linalg.lstsq(f, z, rcond=None)[0]
                r = (y - f @ self.readout).reshape(len(f), -1)
                energy = (orth**2).sum(0)
                gain = ((orth.T @ r) ** 2).sum(1) / np.maximum(energy, 1e-12)
                index = int(gain.argmax())
            direction = directions[:, index]
            cf = np.column_stack((f, z[:, index]))
            cv = np.column_stack((vf, np.tanh(vf[:, :width] @ direction)))
            cw = solve(cf)
            trial = mse(cv, cw)
            accepted = bool(np.isfinite(trial) and trial < loss - 1e-10)
            self.history.append(
                dict(accepted=accepted, loss=trial, cost=self.budget.spent)
            )
            if accepted:
                self.nodes.append((np.arange(width), direction.copy()))
                f, vf, self.readout, loss = cf, cv, cw, trial
        return self

    def predict(self, x):
        return self.features(x) @ self.readout


def experiment(seed=0, budget=2000000, task="nested"):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, (900, 3))
    a, b, c = x.T
    targets = {
        "nested": a + np.tanh(2 * b + c) + np.tanh(a + np.tanh(2 * b + c)),
        "linear": a - 2 * b + c,
        "interaction": np.sin(a * b) * c,
    }
    y = targets[task][:, None]
    out = {}
    for name, recursive, strategy in [
        ("linear", False, "linear"),
        ("random", False, "random"),
        ("random_recursive", True, "random"),
        ("False", False, "residual"),
        ("True", True, "residual"),
    ]:
        model = Emergence(3, budget, seed, recursive, strategy=strategy).fit(
            x[:400], y[:400], (x[400:650], y[400:650]), rounds=100
        )
        out[name] = dict(
            test_mse=float(np.mean((model.predict(x[650:]) - y[650:]) ** 2)),
            cost_proxy=model.budget.spent,
            nodes=len(model.nodes),
        )
    return out


if __name__ == "__main__":
    import json

    print(json.dumps([experiment(seed) for seed in range(5)], indent=2))
