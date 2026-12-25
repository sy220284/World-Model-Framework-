from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from ywm_practice import exercises, mine, mutations, pack, restore
from ywm_program import Expr
from ywm_store import Library
from ywm_transfer import enabled, signature
from ywm_v3 import current
from ywm_v4 import grow, slots
from ywm_v5 import improve, undo


def frame(t, visible=True):
    return dict(
        tick=t,
        peak=[64 + t, 64] if visible else None,
        observed=[True, visible],
        state=[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        horizon=5,
    )


class PracticeTest(unittest.TestCase):
    def test_delayed_observations_only(self):
        sequence = [frame(0), frame(1), frame(2), frame(3, False), frame(4)]
        self.assertIsNone(exercises([sequence[:4], sequence[4:]]))
        a = exercises([sequence])
        self.assertEqual(a.observations.horizon[:, 0].tolist(), [3, 2])
        self.assertEqual(a.support(np.array([True, True])), 1)
        sequence[-1] = frame(4, False)
        self.assertIsNone(exercises([sequence]))

    def test_macro_rebinding(self):
        diff = Expr("sub", (Expr("position"), Expr("ego")))
        other = Expr("sub", (Expr("position"), Expr("offset")))
        original = {"数": (diff,)}
        self.assertEqual(mine([original, original]), [])
        templates = mine([original, {"象": (other,)}])
        self.assertEqual(len(templates), 1)
        self.assertTrue(
            any(
                r.describe() == "sub(velocity,offset)"
                for r, _ in mutations(Expr("ego"), "理", templates)
            )
        )

    def test_promotion_isolation_and_restore(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "library"
            grow(path, 100000)
            grow(path, 101000)
            lib = Library(path)
            data, bank = slots(lib)
            route = dict(regime="dynamic", rule_id=0, active_weight=0, key="test")
            lib.data["routes"]["dynamic"] = 0
            lib.data["rules"].append(
                dict(
                    rule=dict(
                        radius=8,
                        scale=9,
                        local=False,
                        weights=[0.98, 1, 0.025, 0, 0.018],
                        frequency=0.6,
                    )
                )
            )
            route["alternatives"] = []
            lib.data["audit"].append(dict(event="bridge", route=route))
            lib.save()
            bad = pack(bank)
            bad["象"] = bad["用"]
            with self.assertRaises(ValueError):
                restore(bad)
            candidate = dict(bank)
            candidate["理"] = (Expr("offset"),)

            class Batch:
                def features(self):
                    return dict(speed=np.ones((6, 1)))

                def support(self, mask):
                    return 3

                def errors(self, b):
                    return np.full(6, 1.0 if b == candidate else 2.0)

            def run(*a, **kw):
                new = kw["modules"] is not None
                # Win the delayed exercise but lose the actual control check.
                distance = 0.2 if new else 0.1
                return dict(
                    status="executed",
                    frames=[],
                    success=True,
                    proposals=2,
                    mean_distance=distance,
                    final_distance=distance,
                )

            gap = dict(feature="speed", threshold=0, above=True)
            with (
                patch("ywm_v5.trial", side_effect=run),
                patch("ywm_v5.exercises", return_value=Batch()),
                patch("ywm_v5.propose", return_value=(candidate, dict(gap=gap))),
            ):
                report = improve(path, 105000, 2)
            self.assertTrue(report["advanced"])
            self.assertFalse(report["accepted"])
            lib = Library(path)
            data, original = slots(lib)
            self.assertEqual(original, bank)
            self.assertIsNone(enabled(lib, current(lib), None))
            self.assertNotIn("test", data["events"][-1])
            self.assertEqual(restore(data["practice"]["champion"]), candidate)
            with self.assertRaises(ValueError):
                improve(path, 105001)
            data["camera"] = dict(
                seed=105000,
                signature=signature(data, route),
                bank=pack(candidate),
                accepted=True,
            )
            lib.save()
            self.assertEqual(enabled(Library(path), route, None), candidate)
            self.assertEqual(undo(path)["remaining"], 0)
            self.assertIsNone(enabled(Library(path), route, None))
            with self.assertRaises(ValueError):
                undo(path)
