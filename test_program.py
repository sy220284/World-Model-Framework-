import unittest, tempfile, json
from pathlib import Path
from ywm_program import Expr, encode, decode, execute
from ywm_store import Library


class Programs(unittest.TestCase):
    def test_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lib"
            lib = Library(p)
            x = Expr("position")
            y = Expr("neg", (x,))
            z = Expr("sub", (x, y))
            ev = {"accepted": True}
            lib.lineage.publish("a", (y,), ev)
            lib = Library(p)
            key = lib.lineage.publish("b", (z, y), ev)
            self.assertEqual(len(lib.lineage.data["catalog"][key]["parents"]), 1)
            self.assertEqual(
                execute(Library(p).lineage.roots()[key], {"position": 3}, 3), (6, -3)
            )
            with self.assertRaises(ValueError):
                execute((z, y), {"position": 3}, 2)
            lib.lineage.rollback()
            self.assertNotIn(key, Library(p).lineage.roots())
            data = json.loads(p.read_text())
            data["growth"]["catalog"][key]["parents"] = ["missing"]
            p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                Library(p)
            del data["growth"]
            p.write_text(json.dumps(data))
            self.assertFalse(Library(p).lineage.roots())

    def test_integrity(self):
        with self.assertRaises(ValueError):
            Expr("neg", (Expr("age"),))
        key, data = encode((Expr("neg", (Expr("ego"),)),))
        data["nodes"][1][1] = [1]
        with self.assertRaises(ValueError):
            decode(key, data)
