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

    def test_arrival_scores_original_plan_instead_of_last_revision(self):
        mind = Deliberate(known(), "planner")
        local = fresh()
        cells = ((0, 0, 8), (1, 0, 7), (2, 0, 9))
        def view(pos, body):
            return Sight((pos, 0), body, cells, (), (0, 1, 2))

        start, arrived = view(1, (45, 45)), view(0, (40, 43))
        action, _ = mind.act(start, local, Random(2), override=0)
        prediction = list(local["prediction"])
        mind.observe(local, start, action, arrived, 1)
        action, _ = mind.act(arrived, local, Random(2), override=0)
        self.assertNotEqual(prediction, local["prediction"])
        end = view(0, tuple(local["prediction"]))
        mind.observe(local, arrived, action, end, 1)
        audit = mind.model["forecast_audit"]
        self.assertEqual((audit["started"], audit["scored"]), (1, 1))
        self.assertEqual(audit["absolute_error"], sum(abs(x-y) for x,y in zip(prediction, end.body)))
        self.assertEqual(audit["timing_error"], 0)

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
                audit = p["growth"]["plan_forecasts"]
                self.assertGreater(audit["scored"], 0)
                self.assertEqual(
                    audit["started"],
                    audit["scored"] + sum(audit["interrupted"].values()) + audit["pending"],
                )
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

    def test_quarantine_revokes_cached_forecasts_before_next_decision(self):
        from ywm_research.memory import Memory

        with TemporaryDirectory() as folder:
            path = Path(folder) / "models.sqlite"
            state = birth(45000, 2, "grove", "planner")
            life = Life(state, research_store=path)
            for _ in range(180):
                life.tick()
            before = deepcopy(state)
            motion = state["research"]
            mind = life.minds[0]
            cost = mind.model["published"]["0"]
            with Memory(path) as db:
                db.quarantine(motion["release"], "stop-motion")
                db.quarantine(cost["release"], "stop-cost")

            def revoked(*args):
                self.fail("used a quarantined release")

            mind.forecast = mind.metabolism[0] = revoked
            for _ in range(50):
                life.tick()
            self.assertEqual(motion["suspended"], before["research"]["release"])
            self.assertTrue(cost["suspended"])
            for checkpoint in (state, before):
                restored = Life(checkpoint, research_store=path)
                self.assertIsNone(restored.minds[0].forecast)
                self.assertEqual(set(restored.minds[0].metabolism), {1})
                restored.tick()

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


class ChangingRules(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "research.sqlite"
        self.data = birth(19, 1, "grove", "planner", rules="variable")
        self.life = Life(self.data, research_store=self.db)

    def observe(self, seed, levels, cost):
        from ywm_world_research import observe_costs

        for t, level in enumerate(levels):
            sample = dict(seed=seed, tick=t+1, positions=[[1, 0]],
                          bodies=[[level-cost(level), 0]])
            observe_costs(self.db, self.data, self.life.minds, sample,
                          [((0, 0), (level, 1))])
        return self.life.minds[0].model["published"]["0"]

    def test_dynamic_reachability(self):
        self.assertIsNotNone(forecast_body((90, 8), (1, 1), 4, (-1, 47)))
        step = lambda b: (1, 3 if b[1]<=6 else 1)
        self.assertIsNone(forecast_body((90, 8), (1, 1), 4, (-1, 47), transition=step))
        self.assertEqual(forecast_body((90, 8), (1, 1), 2, (-1, 47), transition=step),
                         (87, 53))

    def test_shadow_survives_restart_and_external_revocation(self):
        from ywm_research.memory import Memory
        from ywm_world_research import refresh_pins

        cost = lambda x: 3 if x<=50 else 1
        self.observe(21, range(45, 57), cost)
        state = self.observe(22, (20, 21, 22, 71, 72, 73), cost)
        self.assertTrue(state["shadow"])
        self.life = Life(self.data, research_store=self.db)
        mind = self.life.minds[0]
        self.assertNotIn(0, mind.metabolism)
        self.assertEqual(mind.shadow_costs[0](37), 3)
        self.assertEqual(mind.shadow_costs[0](59), 1)
        with Memory(self.db) as db:
            db.quarantine(state["release"], "manual-hold")
        refresh_pins(self.db, self.data, self.life.minds)
        self.assertFalse(mind.shadow_costs)
        self.observe(23, range(15, 35), cost)
        self.assertEqual(state["reason"], "external")
        self.assertNotIn("release", state)

    def test_drift_fresh_labels_and_restart(self):
        from ywm_research.memory import Memory
        self.observe(21, range(45, 57), lambda _: 1)
        state = self.observe(22, range(70, 76), lambda _: 1)
        old = state["release"]
        self.observe(23, range(50, 70), lambda _: 3)
        self.assertFalse(state["train"])
        self.assertNotIn(0, self.life.minds[0].metabolism)
        self.life = Life(self.data, research_store=self.db)
        self.observe(24, range(45, 57), lambda _: 3)
        self.observe(25, range(70, 76), lambda _: 3)
        self.assertEqual(state["recoveries"], 1)
        self.assertNotEqual(old, state["release"])
        self.assertEqual(self.life.minds[0].metabolism[0](75), 3)
        with Memory(self.db) as db:
            self.assertEqual(db.get(old)["status"], "retired")
            self.assertEqual([r["id"] for r in db.active()], [state["release"]])

    def test_explicit_rules_cannot_change_on_resume(self):
        path = self.db.with_suffix(".json")
        play(path, seed=13, steps=4, rules="mixed", policy="planner")
        with self.assertRaises(ValueError):
            play(path, steps=4, rules="fixed")
        self.assertEqual(play(path, steps=4)["rules"], "mixed")
