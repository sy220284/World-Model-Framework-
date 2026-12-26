import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
from ywm_childhood import Life, birth, play
from ywm_habitat import habitat, Habitat
from ywm_store import Library
from ywm_runtime import Runtime


class Childhood(unittest.TestCase):
    def test_no_rule_at_birth(self):
        d = birth(1, 1, "grove")
        m = d["people"][0]
        self.assertFalse(m["skills"] or m["motion"] or m["effects"])
        life = Life(d)
        for _ in range(45):
            life.tick()
        self.assertTrue(m["effects"])
        self.assertFalse(any(v["active"] for v in m["skills"].values()))

    def test_observation_and_simultaneous_occupancy(self):
        s = habitat(7, "grove", 2)
        s["positions"] = [[1, 1], [3, 1]]
        s["grid"][1][1:4] = [1, 1, 1]
        env = Habitat(s)
        self.assertLessEqual(len(env.sense(0).cells), 25)
        env.advance([1, 3])
        self.assertEqual(s["positions"], [[1, 1], [3, 1]])
        env.advance([1, 4])
        env.advance([3, 3])
        self.assertEqual(s["positions"], [[1, 1], [3, 1]])

    def test_restart_and_isolation(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "a"
            q = Path(d) / "b"
            html = Path(d) / "replay.html"
            play(p, 100, 2, steps=500)
            play(q, 100, 2, steps=137, replay=html)
            self.assertNotIn("__FRAMES__", html.read_text())
            Runtime(q).execute("world", steps=363)
            self.assertEqual(Library(p).data, Library(q).data)
            self.assertTrue(Runtime(q).status()["world"]["people"][0]["position_model"])
            with self.assertRaises(ValueError):
                play(q, 99)
            with self.assertRaises(ValueError):
                play(q, replay=q)

    def test_frozen_transfer(self):
        d = birth(111, 1, "grove")
        life = Life(d)
        for _ in range(700):
            life.tick()
        m = d["people"][0]
        self.assertTrue(
            any(x["active"] and x["origin"] != x["last"] for x in m["skills"].values())
        )
        other = birth(9001, 1, "islands")
        other["people"][0] = deepcopy(m)
        agent = Life(other, learning=False)
        for _ in range(90):
            agent.tick()
        for key in ("model", "motion", "effects", "crossings", "skills", "peers"):
            self.assertEqual(other["people"][0][key], m[key])

    def test_research_motion_survives_restart(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "garden.json"
            db = Path(folder) / "research.sqlite"
            with self.assertRaises(ValueError):
                play(p, 34500, research_store=p)
            first = play(p, 34500, steps=650, research_store=db)["research"]
            self.assertTrue(first["release"])
            self.assertTrue(
                {x[0] for x in first["train"]}.isdisjoint(
                    x[0] for x in first["validation"]
                )
            )
            with self.assertRaises(ValueError):
                play(p, steps=1)
            second = play(p, steps=150, research_store=db)["research"]
            self.assertEqual(first["release"], second["release"])
            self.assertGreater(second["predictions"], first["predictions"])
            self.assertEqual(second["mismatches"], 0)
