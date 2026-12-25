import unittest
import torch
from ywm_system import System
from benchmark import GOAL, Wind, base
from ywm_planning import Planner


class PlanningTests(unittest.TestCase):
    def test_deadline(self):
        results = []
        for deadline in [False, True]:
            planner = Planner(deadline=deadline)
            results.append(
                sum(
                    System(base(), Wind(seed=i), i, planner=planner).run(GOAL, 10)[
                        "final_distance"
                    ]
                    for i in range(5)
                )
            )
        self.assertLess(results[1], results[0])

    def test_modes_and_risk(self):
        for method in ("shoot", "cem", "mppi"):
            s = System(
                base(),
                planner=Planner(method, candidates=24, risk=0.1),
                alternatives=[base()],
            )
            r = s.run(GOAL, 4, mode="track", velocity=(0.01, 0.02))
            self.assertGreater(r["energy"], 0)
            self.assertLessEqual(s.replay.items[-1][1].abs().max(), 0.1)
            self.assertTrue(
                torch.isfinite(
                    torch.tensor(list(s.run(GOAL, 3, mode="hold").values()))
                ).all()
            )
        with self.assertRaises(ValueError):
            System(base(), planner=Planner(risk=1)).run(GOAL, 1)
