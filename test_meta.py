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
            self.assertFalse(update_generator(lin, 0)["accepted"])
            self.assertEqual(lin.data["policy"], {})
            self.assertTrue(update_generator(lin, 100)["accepted"])
            lin = Library(path).lineage
            self.assertGreater(lin.data["policy"]["add"], 0)
            lin.rollback()
            self.assertEqual(Library(path).lineage.data["policy"], {})
            with self.assertRaises(ValueError):
                update_generator(lin, 100)
