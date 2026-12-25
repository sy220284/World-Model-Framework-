import tempfile
import unittest
from pathlib import Path
from ywm_rules import sample, search
from ywm_suite import Arena
from ywm_store import Library


class StoreTests(unittest.TestCase):
    def test_reload_reject_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "library.json"
            lib = Library(path)
            batch = lambda i: [sample(Arena("wind", i), i)]
            rule, _ = search(batch(0), batch(1))
            args = ("wind", rule, batch(0) + batch(1), batch(2), {}, ([1], [0.1]), [3])
            self.assertTrue(lib.promote(*args)["accepted"])
            lib = Library(path)
            self.assertIsNotNone(lib.retrieve(batch(4)))
            self.assertIsNone(lib.retrieve([sample(Arena("normal", 4), 4)]))
            with self.assertRaises(ValueError):
                lib.retrieve(batch(2))
            with self.assertRaises(ValueError):
                lib.promote(*args)
            rejected = lib.promote(
                "new", rule, batch(5), batch(6), {"wind": batch(7)}, ([0.1], [1]), [8]
            )
            self.assertFalse(rejected["accepted"])
            self.assertNotIn("new", Library(path).data["routes"])
            lib.rollback()
            self.assertIsNone(Library(path).retrieve(batch(9)))
