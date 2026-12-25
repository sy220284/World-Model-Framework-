import unittest
import numpy as np
import torch

from benchmark import Wind, base, collect, GOAL
from ywm_env import Environment
from ywm_graph import Gate, Graph, Node
from ywm_learning import learn
from ywm_system import System
from ywm_emergence import Emergence, experiment


class Governance(unittest.TestCase):
    def setUp(self):
        self.graph = Graph()
        self.graph.register(Node("first", "a", "b", lambda x: x + 1))
        self.graph.register(Node("second", "b", "c", lambda x: x * 2))
        self.args = ("a", "c", [(1, (1, 4))], [(2, (2, 6))])

    def test_no_baseline_does_not_approve_any_finite_loss(self):
        for error in (999, float("nan"), float("inf"), -2):
            self.setUp()
            self.assertIsNone(self.graph.discover(*self.args, lambda x, y: error))
        self.assertEqual(len(self.graph.nodes), 2)

    def test_reserve_audit(self):
        loss = lambda a, b: abs(a - b)
        self.assertIsNone(self.graph.discover(*self.args, loss, budget=3))
        n = self.graph.discover(*self.args, loss, budget=4)
        self.assertEqual(self.graph.spent, 4)
        self.assertEqual(n.depth, 1)
        with self.assertRaises(ValueError):
            self.graph.retire("first")
        self.graph.retire(n.name)
        self.assertNotIn(n.name, self.graph.nodes)

    def test_equivalent_wrapper(self):
        self.graph.register(Node("base", "a", "c", lambda x: 2 * x + 2))
        self.assertIsNone(self.graph.discover(*self.args, lambda a, b: abs(a - b)))
        self.assertEqual(self.graph.spent, 3)  # baseline + wrapper, no audit needed

    def test_previous_holdout_is_reserved(self):
        self.graph.discover(*self.args, lambda x, y: abs(x - y))
        with self.assertRaisesRegex(ValueError, "previous holdout"):
            self.graph.discover("a", "c", self.args[3], [(3, (3, 8))], lambda x, y: 0)

    def test_reject_repeated_cases(self):
        with self.assertRaises(ValueError):
            self.graph.discover("a", "c", self.args[2], self.args[2], lambda x, y: 0)


class Growth(unittest.TestCase):
    def test_seed_and_budget(self):
        a = experiment()
        self.assertEqual(a, experiment())
        self.assertLess(a["True"]["test_mse"], a["linear"]["test_mse"])
        self.assertTrue(all(v["cost_proxy"] <= 2000000 for v in a.values()))
        self.assertEqual(experiment(task="linear")["True"]["nodes"], 0)

    def test_invalid_targets(self):
        x = np.eye(2)
        with self.assertRaises(ValueError):
            Emergence(2, 1000).fit(x, x, (x, x * np.nan))
        with self.assertRaises(ValueError):
            Emergence(2, 1).fit(x, x, (x, x))

    def test_policy_identity_and_rng(self):
        s = System(base())
        rows = [(1, ((torch.zeros(2, 4), torch.zeros(2)), 0))]
        s.graph.register(Node("wrap", "state_goal", "state_goal", lambda x: x))
        state = s.rng.get_state()
        self.assertIsNone(s.discover_policy(rows, [(2, rows[0][1])], lambda x, y: 999))
        self.assertEqual(s.policy, "用.plan")
        self.assertTrue(torch.equal(state, s.rng.get_state()))

    def test_separation_and_retention(self):
        def batch(i, env=Wind, explore=True):
            return collect(System(base(), env(), i), range(i, i + 3), explore)

        train = batch(0)
        with self.assertRaises(ValueError):
            learn(base(), train, batch(10), train, batch(20), gate=Gate(0.01))
        cand, record = learn(
            base(),
            batch(0, explore=False),
            batch(10),
            batch(20),
            batch(30),
            gate=Gate(0.01),
        )
        self.assertIsNone(cand)
        self.assertEqual(record["reason"], "insufficient_interventions")
        cand, record = learn(
            base(), train, batch(10), batch(20), batch(30, Environment), gate=Gate(0.01)
        )
        self.assertIsNone(cand)
        self.assertEqual(record["reason"], "retention")

    def test_control_veto(self):
        from unittest.mock import patch

        s = System(base(), Wind())
        incumbent = s.model
        collect(s, range(6))

        def batch(i):
            return collect(System(base(), Wind(), i), range(i, i + 3))

        args = batch(10), batch(20), batch(30)
        with patch.object(
            System,
            "run",
            side_effect=[{"final_distance": 0.1}, {"final_distance": 0.5}],
        ):
            record = s.update(*args, gate=Gate(0.01), command=GOAL, control_cases=[60])
        self.assertEqual(record["reason"], "control")
        self.assertIs(s.model, incumbent)
        self.assertFalse(s.versions)

    def test_update_and_rollback(self):
        s = System(base(), Wind())
        incumbent = s.model
        collect(s, range(6))

        def batch(i):
            return collect(System(base(), Wind(), i), range(i, i + 3))

        args = batch(10), batch(20), batch(30)
        options = dict(gate=Gate(0.01), command=GOAL, control_cases=range(60, 66))
        record = s.update(*args, **options)
        self.assertTrue(record["accepted"], record)
        self.assertIsNot(s.model, incumbent)
        s.rollback()
        self.assertIs(s.model, incumbent)
        with self.assertRaises(ValueError):
            s.update(*args, **options)
        with self.assertRaises(ValueError):
            s.run(GOAL, seed=20)
