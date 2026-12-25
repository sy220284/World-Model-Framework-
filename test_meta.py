import tempfile, unittest
from unittest.mock import patch
from ywm_store import Library
from ywm_meta import update_generator, propose_policy


class MetaTests(unittest.TestCase):
    def test_history_and_rollback(self):
        success = dict(wins={"add": 1}, attempts={"add": 3}, passed=True, cost=3)
        self.assertGreater(propose_policy([success])["add"], 0)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("ywm_meta.attempt", return_value=success),
            patch("ywm_meta.compare", side_effect=[(False, []), (True, [])]),
        ):
            path = tmp + "/model"
            lin = Library(path).lineage
            lin.data["events"].append(
                dict(event="capability", loss=0.0, wins={"neg": 1}, attempts={"neg": 2})
            )
            r = update_generator(lin, 0)
            self.assertFalse(r["accepted"])
            self.assertEqual(r["prior_searches"], 1)
            self.assertGreater(r["proposal"]["neg"], 0.0)
            self.assertEqual(lin.data["policy"], {})
            self.assertTrue(update_generator(lin, 100)["accepted"])
            lin = Library(path).lineage
            self.assertGreater(lin.data["policy"]["add"], 0)
            lin.rollback()
            self.assertEqual(Library(path).lineage.data["policy"], {})
            with self.assertRaises(ValueError):
                update_generator(lin, 100)
