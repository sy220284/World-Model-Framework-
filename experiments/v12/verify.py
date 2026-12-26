"""Check complete paired archives, budgets, attrition and claimed win differences."""

import csv
from pathlib import Path

ROOT = Path(__file__).parent


def verify(path, seeds, arms, expected):
    with (ROOT / path).open() as f:
        rows = list(csv.DictReader(f))
    keys = {
        (s, mode, s + 24 + k)
        for s in seeds
        for mode in ("grove", "islands")
        for k in range(20)
    }
    assert len(rows) == len(keys) * len(arms)
    values = {}
    for r in rows:
        key = (int(r["seed"]), r["mode"], int(r["map_seed"]))
        arm = r["arm"]
        assert arm in arms and key in keys and int(r["training"]) == 24
        group = values.setdefault(arm, {})
        assert key not in group and int(r["cpu_us"]) > 0
        assert int(r["win"]) in (0, 1) and 1 <= int(r["steps"]) <= 240
        assert not int(r["win"]) or int(r["steps"]) == 240
        assert 0 <= int(r["completed"]) <= int(r["calls"])
        assert 0 <= int(r["chains"]) <= int(r["calls"])
        if arm != "classic5":
            assert 0 <= int(r["nodes"]) <= 32 * int(r["steps"])
        if arm not in ("growth", "adaptive"):
            assert int(r["calls"]) == 0
        group[key] = r
    for arm, n in zip(arms, expected, strict=True):
        group = values[arm]
        assert group.keys() == keys
        wins = sum(int(r["win"]) for r in group.values())
        assert wins == n
        ticks = sum(int(r["steps"]) for r in group.values())
        print(
            path,
            arm,
            wins,
            ticks / len(keys),
            round(sum(int(r["cpu_us"]) for r in group.values()) / ticks, 2),
        )
    return values


def paired(values, a, b):
    one, two = values[a], values[b]
    diff = [int(one[k]["win"]) - int(two[k]["win"]) for k in one]
    return diff.count(1), diff.count(-1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    x = verify(
        "paired.csv",
        range(240000, 280000, 10000),
        ["newborn", "shallow", "classic5", "planner", "growth", "adaptive"],
        [0, 125, 134, 153, 149, 147],
    )
    assert paired(x, "planner", "classic5") == (23, 4)
    assert paired(x, "growth", "planner") == (4, 8)
    assert sum(int(r["chains"]) for r in x["adaptive"].values()) == 0
    y = verify(
        "guidance.csv",
        range(340000, 380000, 10000),
        ["planner", "guided", "landmarks"],
        [143, 144, 144],
    )
    assert paired(y, "guided", "planner") == (7, 6)
    assert sum(int(r["hints"]) for r in y["guided"].values()) == 4095
    for k, r in y["guided"].items():
        assert all(
            r[c] == y["landmarks"][k][c]
            for c in ("win", "steps", "blocked", "harvest", "nodes")
        )
    with (ROOT / "retention.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 48
    assert {(int(r["age"]), r["mode"], int(r["map_seed"])) for r in rows} == {
        (age, mode, 301100 + k)
        for age in (8, 24, 48)
        for mode in ("grove", "islands")
        for k in range(8)
    }
    assert all(
        r["arm"] == "growth" and int(r["win"]) == 1 and int(r["steps"]) == 240
        for r in rows
    )
    print("Retention 16/16 at each age")
