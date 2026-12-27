import copy
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

BASE = pathlib.Path(__file__).resolve().parents[1]
DATA = json.loads((BASE / "evidence.json").read_text(encoding="utf-8"))

class EvidenceTests(unittest.TestCase):
    def audit(self, data):
        import audit
        return audit.validate(data)
    
    def test_catalog(self):
        result = self.audit(DATA)
        self.assertEqual(result["sources"], 8)
        self.assertEqual(len(result["comparisons"]), 12)
        self.assertEqual(len(result["observations"]), 41)

    def test_gain_and_loss_not_netted(self):
        result = self.audit(DATA)
        item = next(x for x in result["comparisons"] if x["id"] == "j-regroup")
        self.assertEqual((item["gained"], item["lost"], item["net"]), (24, 16, 8))

    def test_invalid_margins(self):
        data = copy.deepcopy(DATA)
        data["comparisons"][0]["gained"] += 1
        with self.assertRaises(ValueError):
            self.audit(data)

    def test_invalid_overlap(self):
        data = copy.deepcopy(DATA)
        data["comparisons"][0].update(gained=200, lost=85)
        with self.assertRaises(ValueError):
            self.audit(data)

    def test_unknown_source(self):
        data = copy.deepcopy(DATA)
        data["comparisons"][0]["source"] = "missing"
        with self.assertRaises(ValueError):
            self.audit(data)

    def test_duplicate_record(self):
        data = copy.deepcopy(DATA)
        data["comparisons"].append(data["comparisons"][0])
        with self.assertRaises(ValueError):
            self.audit(data)

    def test_bad_blob(self):
        data = copy.deepcopy(DATA)
        data["sources"][0]["blob"] = "not-a-hash"
        with self.assertRaises(ValueError):
            self.audit(data)

    def test_boolean_is_not_count(self):
        data = copy.deepcopy(DATA)
        data["comparisons"][0]["total"] = True
        with self.assertRaises(ValueError):
            self.audit(data)

    def test_all_sources_covered(self):
        data = copy.deepcopy(DATA)
        data["observations"] = [r for r in data["observations"] if r["source"] != "early"]
        with self.assertRaises(ValueError):
            self.audit(data)

    def test_invalid_fraction(self):
        data = copy.deepcopy(DATA)
        data["observations"][0]["metrics"]["development"] = [21, 20]
        with self.assertRaises(ValueError):
            self.audit(data)

    def test_nonfinite_measurement(self):
        data = copy.deepcopy(DATA)
        data["observations"][0]["metrics"]["cpu_seconds"] = float("nan")
        with self.assertRaises(ValueError):
            self.audit(data)

    def test_invalid_cost(self):
        data = copy.deepcopy(DATA)
        data["comparisons"][0]["reported_cost"]["value"] = float("inf")
        with self.assertRaises(ValueError):
            self.audit(data)

    def test_archive_recount_distinct(self):
        result = self.audit(DATA)
        rows = [r for r in result["comparisons"] if r["evidence_kind"] == "archive_recount"]
        self.assertEqual([(r["baseline"], r["candidate"], r["gained"], r["lost"]) for r in rows],
                         [(247, 289, 42, 0), (241, 288, 47, 0)])

    def test_pairing_counts(self):
        import audit
        baseline = {("s", 1, 0): True, ("s", 1, 1): False, ("s", 1, 2): True}
        candidate = {("s", 1, 0): False, ("s", 1, 1): True, ("s", 1, 2): True}
        self.assertEqual(audit.paired_counts(baseline, candidate),
                         {"total": 3, "baseline": 2, "candidate": 2, "gained": 1, "lost": 1})

    def test_pairing_missing_row(self):
        import audit
        with self.assertRaises(ValueError):
            audit.paired_counts({("s", 1, 0): True}, {})

    def test_archive_hash_mismatch(self):
        import audit
        with self.assertRaisesRegex(ValueError, "blob"):
            audit.recount_archive(b"invalid", "0" * 40)

    def test_cli_in_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, "-E", "-S", "-B", str(BASE/"audit.py")],
                                    cwd=tmp, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["sources"], 8)

if __name__ == "__main__":
    unittest.main()
