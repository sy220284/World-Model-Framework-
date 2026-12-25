"""Emit a deterministic JSONL lab stream. No simulator or labels needed for prediction."""

import json
import numpy as np


def examples():
    rng = np.random.default_rng(319)
    for name, dimension in (
        ("motion", 2),
        ("flow", 3),
        ("inventory", 4),
        ("inventory", 4),
        ("inventory", 4),
        ("inventory", 4),
    ):
        q = rng.uniform(1, 5, (36, dimension))
        rate = rng.uniform(0.1, 0.4, q.shape)
        h = rng.integers(1, 5, (36, 1)).astype(float)
        if name == "motion":
            x = dict(position=q, velocity=rate, horizon=h)
        elif name == "flow":
            x = dict(position=rate, velocity=q, horizon=h)
        else:
            x = dict(ego=q, offset=rate, age=h)
        row = dict(
            context=name,
            inputs={k: v.tolist() for k, v in x.items()},
            targets=(q + rate * h).tolist(),
        )
        yield row


if __name__ == "__main__":
    for i, row in enumerate(examples()):
        if i == 3:
            row.pop("targets")
        if i == 4:
            row["targets"] = (
                np.asarray(row["inputs"]["ego"])
                - np.asarray(row["inputs"]["offset"]) * np.asarray(row["inputs"]["age"])
            ).tolist()
        if i == 5:
            row["targets"] = np.sin(row["inputs"]["ego"]).tolist()
        print(json.dumps(row))
