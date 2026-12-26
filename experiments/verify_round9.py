"""Regenerate controlled regression evidence. Run at repository root in Python 3.12."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests_research")]
import test_eighth_round as eighth
import test_seventh_round as seventh
import test_representation as rep
from test_joint_research import episodes
from ywm_research.memory import Memory
from ywm_research.stage_runtime import StageStep, run_stages
from ywm_research.stage_tasks import TaskGoal, suggest_plan
from ywm_research.world import World
from dataclasses import replace


def cli(*args):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-E", "-S", "-B", "-m", "ywm_research", *args], cwd=ROOT
        )
    )


def recursive(root, cross):
    previous = None
    records = []
    for turn in range(2 if cross else 3):
        if cross:
            keys = ["ab", "uv"][turn]
            req = dict(
                names=list("xy"),
                tasks=list(seventh.tasks(turn, keys)),
                domain=["inventory", "knowledge"][turn],
                schema=dict.fromkeys(keys, "1"),
                budget=64,
            )
        else:
            req = dict(
                names=list("uv"),
                tasks=list(eighth.RecursiveTests.batch(turn)),
                budget=65,
            )
        p = root / "req.json"
        p.write_text(json.dumps(dict(req, expected=previous)))
        out = cli(
            "recursive-advance",
            "--store",
            root / f"generation-{cross}.sqlite",
            "--request",
            p,
        )
        previous = out["digest"]
        for row, task in zip(out["reports"], req["tasks"], strict=True):
            assert row["verified"]
            if cross and turn:
                assert row["parent_domains"] == ["inventory"]
            if not cross and turn == 2:
                assert row["screening"]["supplement"]
            row["validation_targets"] = [y for _, y in task[3]]
        records.append(out)
    return records


def discovery(root, paired):
    make = eighth.paired if paired else episodes
    fields = "cd" if paired else "ab"
    db = root / (fields + ".sqlite")
    args = [
        "publish-offline",
        "--store",
        db,
        "--source",
        fields,
        "--context",
        fields,
        "--budget",
        "48",
        "--fields",
        *fields,
    ]
    if paired:
        args.extend(["--changed", "a", "--grow"])
    for i, role in enumerate(["train", "validation", "final", "fresh"]):
        path = root / (role + ".jsonl")
        path.write_text(make(i).to_jsonl())
        args.extend(["--" + role, path])
    receipt = cli(*args)
    assert receipt["published"]
    goal = TaskGoal.from_step(StageStep.from_record(receipt["step"]))
    # Entirely separate fifth batch. Calculate truth from raw futures.
    rows = make(10).observations
    index = {(o.episode, o.entity, o.time): o for o in rows}
    queries = []
    expected = []
    for o in rows:
        if o.time or o.entity == "treatment":
            continue
        after = index[o.episode, o.entity, 1].attributes
        if paired:
            t = index[o.episode, "treatment", 0]
            o = replace(o, attributes={**o.attributes, "treated.a": t.attributes["a"]})
            result = index[o.episode, "treatment", 1].attributes
            dc = result["c"].value - after["c"].value
            dd = result["d"].value - after["d"].value
            y = dc - receipt["identity"]["ratio"] * dd
        else:
            y = after["a"].value - after["b"].value
        queries.append(o)
        expected.append(y)
    q = World(o.domain, queries)
    with Memory(db) as memory:
        plan = suggest_plan(memory, q, goal)
        assert plan["release_ids"] == [receipt["release_id"]]
        runs = run_stages(memory, plan["plan"], q)["executions"]
    forecasts = [
        dict(id=o.id, target=y, prediction=r["output"]["value"])
        for o, y, r in zip(queries, expected, runs, strict=True)
    ]
    assert (
        forecasts and max(abs(x["prediction"] - x["target"]) for x in forecasts) < 1e-7
    )
    return dict(receipt=receipt, forecasts=forecasts)


def representation():
    spec = rep.spec()
    fit = rep.fit_representation(
        rep.windows(spec, 64, 41, "train"),
        rep.windows(spec, 24, 51, "validation"),
        spec=spec,
        latent_dim=2,
        seed=7,
        epochs=350,
        require_superiority=True,
    )
    assert fit.model is None and fit.reason == "no_strong_baseline_gain"
    return dict(
        reason=fit.reason,
        candidate=fit.selection.normalized_mse,
        comparison=fit.comparison,
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        result = dict(
            recursive=recursive(root, False),
            domains=recursive(root, True),
            relation=discovery(root, False),
            paired=discovery(root, True),
            representation=representation(),
        )
        print(
            json.dumps(
                result, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2
            )
        )
