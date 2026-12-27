import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import test_stage_tasks as fixtures
import test_eighth_round as eighth
import test_seventh_round as seventh
import test_representation as rep
from test_joint_research import episodes
from ywm_research.memory import Memory
from ywm_research.offline_tasks import publish_offline
from ywm_research.stage_runtime import run_stages, StageStep
from ywm_research.stage_tasks import (
    learn_stage_task,
    revalidate_downstream,
    suggest_plan,
    TaskGoal,
)
from ywm_research.world import World, Value
from ywm_research.recursive_store import advance


class Integration(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path = Path(t.name) / "test.db"

    def test_conflicting_known_field_is_atomic(self):
        setup = fixtures.StageTaskTests()
        setup.setUp()
        self.addCleanup(setup.doCleanups)

        def data(name, rows, bad):
            q, o = fixtures.dataset(
                name, rows, target="available", law=lambda a, b, c: a - b
            )
            return q, World(
                q.domain,
                [
                    replace(
                        r,
                        attributes=dict(
                            r.attributes,
                            opening=Value("number", row[0] + 1000 * bad, "items"),
                        ),
                    )
                    for r, row in zip(o.observations, rows)
                ],
            )

        with Memory(self.path) as m:
            before = m.status()
            for split in ("train", "validation", "none"):
                args = (
                    m,
                    setup.producer,
                    *data("train", fixtures.TRAIN, split == "train"),
                    *data("validation", fixtures.VALID, split == "validation"),
                )
                if split == "none":
                    self.assertTrue(learn_stage_task(*args, source="real")["published"])
                else:
                    with self.assertRaisesRegex(ValueError, "inconsistent"):
                        learn_stage_task(*args, source="real")
                    self.assertEqual(before, m.status())

    def test_replacement_requires_new_evidence(self):
        s = fixtures.StageTaskTests()
        s.setUp()
        self.addCleanup(s.doCleanups)
        with Memory(self.path) as m:
            old = s.learn_producer(m)
            task = s.consumer(old)
            rid = s.learn_consumer(m, task)["release_id"]
            new = s.learn_producer(m, "updated", bias=1)

            def data(tag, rows):
                return fixtures.dataset(
                    tag, rows, target="projected", law=lambda a, b, c: a - b + c + 1
                )

            q, _ = data("query", fixtures.EVAL)
            goal = TaskGoal.from_step(task)
            self.assertEqual(suggest_plan(m, q, goal)["status"], "unresolved")
            with self.assertRaises(ValueError):
                revalidate_downstream(
                    m,
                    rid,
                    {old: new},
                    *data("consumer-t", fixtures.TRAIN),
                    *data("consumer-v", fixtures.VALID),
                )
            before = m.status()
            with self.assertRaisesRegex(ValueError, "stage-migrate"):
                s.learn_consumer(m, s.consumer(new), tag="duplicate")
            self.assertEqual(m.status(),before)
            r = revalidate_downstream(
                m,
                rid,
                {old: new},
                *data("t", fixtures.TRAIN),
                *data("v", fixtures.VALID),
            )
            self.assertTrue(r["published"])
            self.assertEqual(m.get(rid)["status"], "retired")
            self.assertEqual([row["id"] for row in m.active(context=task.context)], [r["release_id"]])
            with self.assertRaisesRegex(ValueError, "stale producers"):
                m.activate(rid, "stale-route")
            plan = suggest_plan(m, q, goal)
            self.assertEqual(plan["release_ids"], [new, r["release_id"]])
            self.assertEqual(run_stages(m, plan["plan"], q)["status"], "completed")

    def test_discovery_restart_and_fourth_split(self):
        for make, changed, fields in (
            (episodes, None, "ab"),
            (eighth.paired, "a", "cd"),
        ):
            opts = dict(
                source=fields,
                context=fields,
                changed=changed,
                fields=list(fields),
                budget=48,
                grow=True,
            )
            worlds = [make(i) for i in range(4)]
            with Memory(self.path) as m:
                start = m.status()
                with self.assertRaises(ValueError):
                    publish_offline(m, *worlds[:3], worlds[1], **opts)
                self.assertEqual(start, m.status())
                r = publish_offline(m, *worlds, **opts)
                self.assertTrue(r["published"])
                self.assertEqual(r, publish_offline(m, *worlds, **opts))
            with Memory(self.path) as m:
                step = StageStep.from_record(r["step"])
                rows = make(10).observations
                query = rows[0]
                if changed:
                    query = replace(
                        query,
                        attributes={
                            **query.attributes,
                            "treated.a": rows[1].attributes["a"],
                        },
                    )
                q = World(query.domain, [query])
                plan = suggest_plan(m, q, TaskGoal.from_step(step))
                self.assertEqual(plan["release_ids"], [r["release_id"]])
                out = run_stages(m, plan["plan"], q)["executions"][0]["output"]["value"]
                if changed:

                    def label(o):
                        return (
                            o.attributes["c"].value
                            - r["identity"]["ratio"] * o.attributes["d"].value
                        )

                    target = label(rows[3]) - label(rows[2])
                else:
                    target = (
                        rows[1].attributes["a"].value - rows[1].attributes["b"].value
                    )
                self.assertAlmostEqual(out, target)

    def test_new_labels_veto(self):
        with Memory(self.path) as m:
            r = publish_offline(
                m,
                episodes(0),
                episodes(1),
                episodes(2),
                episodes(4, disrupt=True),
                source="s",
                context="r",
                fields=["a", "b"],
                budget=48,
            )
            self.assertFalse(r["published"])
            self.assertFalse(m.active())

    def test_recursive_cross_process(self):
        previous = None
        for turn in range(3):
            request = self.path.with_suffix(".json")
            request.write_text(
                json.dumps(
                    dict(
                        expected=previous,
                        names=["u", "v"],
                        budget=65,
                        tasks=list(eighth.RecursiveTests.batch(turn)),
                    )
                )
            )
            row = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-E",
                        "-S",
                        "-B",
                        "-m",
                        "ywm_research",
                        "recursive-advance",
                        "--store",
                        str(self.path),
                        "--request",
                        str(request),
                    ]
                )
            )
            previous = row["digest"]
            for item in row["reports"]:
                self.assertTrue(item["verified"])
                self.assertEqual(len(item["predictions"]["validation"]), 12)
                self.assertEqual(bool(item["screening"]["supplement"]), turn == 2)
        with sqlite3.connect(self.path) as db:
            db.execute("update recursive_generations set body='{}' where seq=1")
        with self.assertRaises(ValueError):
            advance(self.path, [], names=["u", "v"], expected=previous)

    def test_different_domain(self):
        r = advance(
            self.path,
            seventh.tasks(0, "ab"),
            names=list("xy"),
            domain="inventory",
            schema=dict.fromkeys("ab", "1"),
            budget=64,
        )
        opts = dict(
            names=list("xy"),
            domain="knowledge",
            schema=dict.fromkeys("uv", "1"),
            budget=64,
        )
        with self.assertRaises(ValueError):
            advance(self.path, seventh.tasks(1, "uv"), **opts)
        new = advance(self.path, seventh.tasks(1, "uv"), expected=r["digest"], **opts)
        self.assertTrue(
            all(
                i["verified"] and i["parent_domains"] == ["inventory"]
                for i in new["reports"]
            )
        )

    def test_linear_baseline_veto(self):
        spec = rep.spec()
        r = rep.fit_representation(
            rep.windows(spec, 64, 41, "train"),
            rep.windows(spec, 24, 51, "validation"),
            spec=spec,
            latent_dim=2,
            seed=7,
            epochs=350,
        )
        self.assertIsNone(r.model)
        self.assertEqual(r.reason, "no_strong_baseline_gain")
        self.assertLess(
            r.comparison["normalized_mse"]["linear"], r.selection.normalized_mse
        )
