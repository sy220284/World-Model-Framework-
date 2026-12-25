import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from benchmark_v10 import inputs, world
from ywm_runtime import Runtime
from ywm_continual import process, revert, cycle, arrays
from ywm_capabilities import empty, publish, graph, abstractions, bind, synthesize
from ywm_normalize import normal
from ywm_program import Expr, EXTENDED, execute, V


def batch(name, seed, context="stream"):
    x = inputs(np.random.default_rng(seed), 2, 36)
    return dict(
        context=context,
        inputs={k: v.tolist() for k, v in x.items()},
        targets=world(name, x).tolist(),
    )


class Continuous(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "library.json"

    def test_normal(self):
        x, y = Expr("position"), Expr("velocity")
        self.assertEqual(normal(Expr("add", (x, y))), normal(Expr("add", (y, x))))
        self.assertIsNone(normal(Expr("sub", (x, x))))
        self.assertEqual(normal(Expr("select", (x, y, y))), y)
        for op, (kinds, _) in EXTENDED.items():
            args = tuple(x if k == V else Expr("age") for k in kinds)
            node = Expr(op, args)
            simpler = normal(node)
            actual = dict(position=np.array([[-2.0, 0.0, 4.0]]), age=np.array([[2.0]]))
            np.testing.assert_allclose(
                execute((node,), actual)[0],
                0 if simpler is None else execute((simpler,), actual)[0],
            )

    def test_graph_macro(self):
        m = empty()
        x, y = Expr("position"), Expr("velocity")
        sub = Expr("sub", (x, y))
        a = publish(m, "a", sub, "compose")
        b = publish(m, "b", Expr("neg", (sub,)), "compose")
        self.assertEqual(m["nodes"][b]["parents"], [a])
        template = next(iter(abstractions(graph(m))))
        self.assertIn(Expr("sub", (y, x)), list(bind(template, [x, y])))
        m["nodes"][a]["parents"].append(b)
        with self.assertRaises(ValueError):
            graph(m)

    def test_stream(self):
        row = batch("blend", 1)
        r = process(self.path, row)
        self.assertEqual(r["status"], "admitted")
        new = batch("blend", 2)
        self.assertEqual(process(self.path, new)["status"], "reused")
        before = self.path.read_bytes()
        del new["targets"]
        self.assertEqual(process(self.path, new)["status"], "predicted")
        self.assertEqual(before, self.path.read_bytes())
        change = batch("demand", 3)
        self.assertEqual(process(self.path, change)["status"], "admitted")
        revert(self.path)
        self.assertEqual(process(self.path, new)["key"], r["key"])
        with self.assertRaises(ValueError):
            process(self.path, change)

    def test_abstain(self):
        process(self.path, batch("blend", 4))
        self.assertEqual(process(self.path, batch("nonlinear", 5))["status"], "abstain")
        self.assertFalse(Runtime(self.path).status()["continual"]["active"])
        bad = batch("blend", 16)
        bad["inputs"]["horizon"][0] = [0]
        with self.assertRaises(ValueError):
            process(self.path, bad)
        with self.assertRaises(ValueError):
            arrays({"velocity": [[float("nan")]]})

    def test_budget_and_audit_isolation(self):
        rng = np.random.default_rng(100)
        x, pool, audit = [inputs(rng, 2, n) for n in (10, 20, 16)]
        calls = []

        def observe(i):
            calls.append(i.tolist())
            return world("blend", pool)[i]

        states = [empty(), empty()]
        for j, m in enumerate(states):
            event = cycle(
                m,
                "gap",
                (x, world("blend", x)),
                pool,
                observe,
                (audit, world("blend", audit) + j),
                180,
            )
            self.assertLessEqual(event["spent"], 180)
            self.assertEqual(event["status"], "abstain" if j else "admitted")
        self.assertEqual(states[0]["credit"], states[1]["credit"])
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(len(set(calls[0])), 4)
        for arm in "ABCDE":
            for n in (16, 84):
                self.assertLessEqual(
                    synthesize(empty(), x, world("travel", x), n, arm)[1]["spent"], n
                )

    def test_jsonl(self):
        source = self.path.with_suffix(".jsonl")
        source.write_text(
            json.dumps(batch("blend", 10)) + "\n" + json.dumps(batch("blend", 11))
        )
        result = Runtime(self.path).execute("stream", source=source)
        self.assertEqual(result["checkpoint"]["continual"]["revision"], 2)
        self.assertEqual(result["checkpoint"]["version"], "10.0")
        self.assertEqual(Runtime(self.path).execute("revert")["revision"], 3)

    def test_interactive_probe(self):
        r = batch("balance", 30)
        r["pool"] = batch("balance", 31)["inputs"]
        q = process(self.path, r)
        self.assertEqual(q["status"], "query")
        self.assertEqual(len(set(q["indices"])), 4)
        self.assertFalse(self.path.exists())
        r["pool"].pop("velocity")
        with self.assertRaises(ValueError):
            process(self.path, r)

    def test_domain_migration_and_retention(self):
        from demo_v10 import examples

        a, b, c, d, e, f = list(examples())
        first = process(self.path, a, 320)
        process(self.path, b, 320)
        migrated = process(self.path, c, 320)
        self.assertTrue(migrated["source"].startswith("macro:"))
        expected = d.pop("targets")
        np.testing.assert_allclose(process(self.path, d)["output"], expected)
        e["targets"] = (
            np.array(e["inputs"]["ego"])
            - np.array(e["inputs"]["offset"]) * np.array(e["inputs"]["age"])
        ).tolist()
        changed = process(self.path, e, 320)
        self.assertTrue(changed["source"].startswith("edit:"))
        f["targets"] = np.sin(f["inputs"]["ego"]).tolist()
        self.assertEqual(process(self.path, f, 320)["status"], "abstain")
        self.assertEqual(process(self.path, d)["status"], "abstain")
        a.pop("targets")
        self.assertEqual(process(self.path, a)["key"], first["key"])
        revert(self.path)
        self.assertEqual(process(self.path, d)["key"], changed["key"])
