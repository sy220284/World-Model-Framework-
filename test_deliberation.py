import unittest
from copy import deepcopy
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from ywm_childhood import Life, birth, play
from ywm_deliberation import (
    Deliberate,
    choose_goal,
    finish,
    forecast_body,
    init_model,
    learn_programs,
)
from ywm_habitat import Sight
from ywm_infant import fresh, newborn
from ywm_store import Library


def known():
    m = newborn()
    m["motion"] = {"0": [-1, 0], "1": [1, 0]}
    m["effects"] = {f"{t}/{a}": [2, -2, -2] for t in (7, 8, 9) for a in (0, 1, 2)}
    m["effects"].update({"8/2": [2, 38, -2], "9/2": [2, -2, 38]})
    model = init_model(m)
    model["costs"] = [[1], [1]]
    return m


class Growth(unittest.TestCase):
    def test_goal_is_causal(self):
        mind = Deliberate(known(), "planner")
        sight = Sight(
            (1, 0), (45, 45), ((0, 0, 8), (1, 0, 7), (2, 0, 9)), (), (0, 1, 2)
        )
        for goal in [0, 1]:
            local = fresh()
            self.assertEqual(mind.act(sight, local, Random(2), override=goal)[0], goal)
            self.assertEqual(local["goal"], goal)
        self.assertEqual(choose_goal((40, 60), (1, 2)), 1)
        self.assertIsNone(forecast_body((2, 70), (1, 2), 2, (20, -2)))
        self.assertEqual(forecast_body((20, 60), (1, 2), 3, (20, -2)), (37, 52))

    def test_cross_map_dependency_and_failure(self):
        m = known()
        model = m["growth"]
        local = fresh()
        for ep in [1, 1, 1]:
            learn_programs(model, local, 8, 2, 0, ep, True, 0)
        self.assertFalse(any(p["active"] for p in model["programs"].values()))
        for ep in [2, 3, 4, 5, 6, 7]:
            local = fresh()
            learn_programs(model, local, 8, 2, 0, ep, True, 1)
            learn_programs(model, local, 9, 2, 1, ep, True, 3)
        self.assertTrue(
            any(
                p["kind"] == "chain" and p["active"] for p in model["programs"].values()
            )
        )
        mind = Deliberate(m, "growth")
        local = fresh()
        sight = Sight(
            (1, 0), (45, 45), ((0, 0, 8), (1, 0, 7), (2, 0, 9)), (), (0, 1, 2)
        )
        mind.act(sight, local, Random(2), override=0)
        self.assertIsNotNone(local["run"])
        self.assertEqual(len(local["calls"]), 3)
        finish(m, local, "blocked", True)
        finish(m, local, "blocked", True)
        self.assertEqual(model["outcomes"]["blocked"], 1)
        self.assertEqual(m["activations"], 1)

    def test_restart_and_budget(self):
        with TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            play(a, 550, 2, steps=1400, policy="growth", settle=5)
            play(b, 550, 2, steps=723, policy="growth", settle=5)
            out = play(b, steps=677)
            self.assertEqual(Library(a).data, Library(b).data)
            self.assertTrue(out["settled"])
            self.assertEqual(out["policy"], "growth")
            for p in out["people"]:
                self.assertLessEqual(p["growth"]["peak_nodes"], 32)
                self.assertEqual(
                    p["activations"],
                    sum(p["growth"]["outcomes"].values()) + int(p["growth"]["running"]),
                )
            with self.assertRaises(ValueError):
                play(a, steps=1, policy="planner")

    def test_frozen_does_not_teach(self):
        data = birth(708, 1, "grove", policy="growth")
        sim = Life(data)
        for _ in range(1300):
            sim.tick()
        state = birth(8002, 1, "islands", policy="growth")
        state["people"] = deepcopy(data["people"])
        frozen = Life(state, learning=False)
        for _ in range(85):
            frozen.tick()
        for k in ("costs", "programs", "recovery", "gains"):
            self.assertEqual(
                state["people"][0]["growth"][k], data["people"][0]["growth"][k]
            )

    def test_dependency_frozen_rejected_and_held_maps(self):
        from ywm_deliberation import _expand

        m = known()
        model = m["growth"]
        for i in range(1, 5):
            learn_programs(model, fresh(), 8, 2, 0, i, True, 0)
        p = model["programs"]
        key = "reach:8/2/0"
        self.assertEqual(_expand(p, key)[0][1]["action"], 2)
        p["act:8/2/0"]["active"] = False
        with self.assertRaises(ValueError):
            _expand(p, key)
        p[key]["children"] = [key]
        with self.assertRaises(ValueError):
            _expand(p, key)

    def test_retained_habitat_is_not_new_evidence(self):
        state = birth(371, 1, "grove", policy="growth", settle=1)
        life = Life(state)
        for _ in range(750):
            life.tick()
        self.assertEqual(state["episode"], 1)
        self.assertEqual(state["current"]["tick"], 750)
        self.assertFalse(
            any(x["active"] for x in state["people"][0]["growth"]["programs"].values())
        )

    def test_two_agents_publish_costs_and_resume(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint"
            db = Path(folder) / "costs.sqlite"
            play(path, 45000, 2, steps=900, policy="growth", research_store=db)
            state = Library(path).data["growth"]["childhood"]
            life = Life(state, research_store=db)
            for mind in life.minds:
                self.assertEqual(set(mind.metabolism), {0, 1})
                self.assertEqual(mind._costs((64, 64)), (1, 2))
                for item in mind.model["published"].values():
                    self.assertTrue(
                        {x[0] for x in item["train"]}.isdisjoint(
                            x[0] for x in item["validation"]
                        )
                    )
                    self.assertGreater(item["checked"], 0)
                    self.assertEqual(item["mismatches"], 0)
            from ywm_world_research import observe_costs

            s = deepcopy(state["current"])
            self.assertIsNotNone(s)
            prior = [((0, 0), (60, 60)), ((0, 0), (60, 60))]
            s["bodies"] = [[54, 58], [59, 58]]
            observe_costs(db, state, life.minds, s, prior)
            self.assertNotIn(0, life.minds[0].metabolism)
            self.assertTrue(life.minds[0].model["published"]["0"]["suspended"])
            self.assertIn(1, life.minds[0].metabolism)

    def test_paired_controls(self):
        from benchmark_world import benchmark, summarize

        with self.assertRaises(ValueError):
            list(benchmark([1, 2], 4, 1))
        rows = list(benchmark([35], 3, 1))
        self.assertEqual(len(rows), 12)
        self.assertEqual(summarize(rows)["planner"]["n"], 2)
        self.assertTrue(
            all(r["nodes"] is None or r["nodes"] <= 32 * r["steps"] for r in rows)
        )
        self.assertFalse(
            any(
                r["calls"]
                for r in rows
                if r["arm"] in ("planner", "shallow", "classic5", "newborn")
            )
        )

    def test_classic_exit_ledger(self):
        from ywm_infant import end_option, record

        m = known()
        local = fresh()
        local.update(tiles={"1,0": 7}, option="route", queue=[1, 2])
        s = Sight((1, 0), (55, 55), ((1, 0, 7),), (), (0, 1, 2))
        record(m, local, s, 1, s, 1)
        end_option(m, local, "death")
        self.assertEqual(m["option_outcomes"], {"blocked": 1})

    def test_guidance_confined_to_fallback(self):
        m = known()
        for i in range(1, 5):
            learn_programs(m["growth"], fresh(), 8, 2, 0, i, True, 0)
        mind = Deliberate(m, "guided", learning=False)
        local = fresh()
        local["tiles"]["8,0"] = 8
        s = Sight((1, 0), (45, 60), ((0, 0, 7), (1, 0, 7), (2, 0, 7)), (), (0, 1, 2))
        self.assertEqual(mind.act(s, local, Random(2)), (1, "hint"))
        self.assertEqual(local["target"], "8,0")
        near = Sight((1, 0), (45, 60), ((0, 0, 9), (1, 0, 7), (2, 0, 7)), (), (0, 1, 2))
        self.assertEqual(mind.act(near, local, Random(2)), (0, "plan"))
        self.assertEqual(m["growth"]["hints"], 1)
        self.assertFalse(local["calls"])

    def test_adaptive_exploration_stops_when_frozen(self):
        m = known()
        m["growth"]["programs"]["test"] = {"success": 0, "failed": 0, "kind": "chain"}
        self.assertTrue(Deliberate(m, "adaptive")._trusted("test"))
        self.assertFalse(Deliberate(m, "adaptive", learning=False)._trusted("test"))
