"""Behavioral contract for the standalone benign-data research ledger."""

import tempfile
import unittest
from pathlib import Path

from ywm_research.memory import Memory, CapacityError, canonical_hash


SIG = {"input": ["units"], "output": "units"}


def sample(event, value=1.0, *, source="inventory-ledger", episode=None):
    return {"source": source, "episode": episode or str(event),
            "sample_id": str(event), "payload": {"units": value}}


def ref(record):
    return {k: record[k] for k in ("source", "episode", "sample_id")}


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "research.sqlite"
        self.mem = Memory(self.path)
        self.addCleanup(self.mem.close)

    def evidence(self, tag, passed=True):
        row = sample(tag)
        self.mem.record_samples([row], "validation", "data-" + tag)
        return {"passed": passed, "validation": [ref(row)], "mse": 0.0 if passed else 1.0}

    def make(self, tag, program, dependencies=(), context="inventory"):
        return self.mem.publish(context, SIG, program, dependencies,
                                self.evidence(tag), "publish-" + tag)["id"]

    def test_scalar_canonicalization(self):
        self.assertEqual(canonical_hash({"x": -0.0}), canonical_hash({"x": 0}))
        self.assertEqual(canonical_hash([1.0, -2.0]), canonical_hash([1, -2]))
        self.assertNotEqual(canonical_hash(True), canonical_hash(1))
        self.assertNotEqual(canonical_hash(2**53 + 1), canonical_hash(float(2**53 + 1)))
        with self.assertRaises(ValueError):
            canonical_hash(float("nan"))

    def test_event_identity_and_immutable_group_split(self):
        a = sample("a", 0.0, episode="stock-count-week-3")
        equivalent = sample("a", -0.0, episode="stock-count-week-3")
        self.assertEqual(self.mem.record_samples([a], "train", "r1"),
                         self.mem.record_samples([equivalent], "train", "r1"))
        with self.assertRaises(ValueError):
            self.mem.record_samples([equivalent], "train", "r2")
        with self.assertRaises(ValueError):
            self.mem.record_samples([sample("b", episode=a["episode"])], "blind", "r3")
        # Separate independently sourced events may have the same numeric value.
        b = sample("b", -0.0, episode="stock-count-week-4")
        self.mem.record_samples([b], "validation", "r4")
        self.assertEqual(self.mem.status()["samples"], 2)

    def test_batch_is_atomic(self):
        a = sample("a")
        self.mem.record_samples([a], "train", "a")
        self.assertRaises(ValueError, self.mem.record_samples,
                          [sample("b"), a], "train", "bad")
        self.assertEqual(self.mem.status()["samples"], 1)
        self.assertIsNone(self.mem.receipt("bad"))
        self.mem.record_samples([sample("b")], "train", "retry")

    def test_stage_validate_activate_and_dependency_protection(self):
        base = self.mem.stage("inventory", SIG, {"formula": "sum"}, receipt="stage")["id"]
        with self.assertRaises(ValueError):
            self.mem.activate(base, "bad-activation")
        self.mem.validate(base, self.evidence("v1"), "validate")
        self.mem.activate(base, "activate")
        child = self.make("v2", {"formula": "sum_adj"}, (base,), "inventory-summary")
        self.assertEqual(self.mem.get(child)["dependencies"], [base])
        with self.assertRaises(ValueError):
            self.mem.quarantine(base, "bad-q")
        self.mem.quarantine(child, "q-child")
        self.mem.quarantine(base, "q-base")
        self.assertEqual(self.mem.active(), [])
        self.assertEqual(self.mem.get(base)["status"], "quarantined")
        with self.assertRaises(ValueError):
            self.mem.activate(base, "bad-revive")

    def test_validation_rejects_blind_and_reuse(self):
        row = sample("sealed")
        self.mem.record_samples([row], "blind", "sealed-data")
        invalid = {"passed": True, "validation": [ref(row)]}
        with self.assertRaises(ValueError):
            self.mem.publish("inventory", SIG, {"formula": "a"}, evidence=invalid, receipt="bad")
        self.assertEqual(self.mem.status()["capabilities"], 0)
        evidence = self.evidence("good")
        self.mem.publish("inventory", SIG, {"formula": "a"}, evidence=evidence, receipt="good")
        with self.assertRaises(ValueError):
            self.mem.publish("inventory", SIG, {"formula": "b"}, evidence=evidence, receipt="double")
        self.assertEqual(self.mem.status()["capabilities"], 1)

    def test_rejected_validation_remains_inactive_and_consumes_evidence(self):
        bad = self.mem.stage("inventory", SIG, {"formula": "guess"}, receipt="stage")["id"]
        evidence = self.evidence("failure", False)
        val = self.mem.validate(bad, evidence, "reject")
        self.assertEqual(val["status"], "quarantined")
        self.assertEqual(self.mem.active(), [])
        other = self.mem.stage("inventory", SIG, {"formula": "guess2"}, receipt="stage2")["id"]
        with self.assertRaises(ValueError):
            self.mem.validate(other, evidence, "retry")

    def test_atomic_publish_and_monotonic_rollback(self):
        a = self.make("a", {"formula": "sum"})
        b = self.make("b", {"formula": "mean"})
        self.assertEqual(self.mem.get(a)["status"], "retired")
        self.assertEqual(self.mem.active("inventory", SIG)[0]["id"], b)
        self.assertEqual(self.mem.rollback("inventory", SIG, "rb")["id"], a)
        self.assertEqual(self.mem.active("inventory", SIG)[0]["id"], a)
        self.assertEqual(self.mem.get(b)["status"], "retired")
        self.assertEqual(self.mem.status()["samples"], 2)
        with self.assertRaises(ValueError):
            self.mem.record_samples([sample("b")], "train", "rb-leak")
        self.assertEqual(self.mem.rollback("inventory", SIG, "rb")["id"], a)
        self.assertEqual(self.mem.rollback("inventory", SIG, "rb2")["id"], None)
        with self.assertRaises(ValueError):
            self.mem.rollback("inventory", SIG, "rb3")

    def test_receipt_resume_and_collision(self):
        r = self.mem.record_samples([sample("event")], "train", "first")
        self.mem.close()
        self.mem = Memory(self.path)
        self.addCleanup(self.mem.close)
        self.assertEqual(r, self.mem.receipt("first"))
        self.assertEqual(r, self.mem.record_samples([sample("event")], "train", "first"))
        with self.assertRaises(ValueError):
            self.mem.record_samples([sample("other")], "train", "first")
        self.assertEqual([e["receipt"] for e in self.mem.events()], ["first"])
        self.assertEqual(self.mem.events(after=self.mem.events()[0]["seq"]), [])

    def test_capacity_fail_closed(self):
        with Memory(Path(self.tmp.name) / "limited.sqlite", max_capabilities=1, max_samples=1) as small:
            small.record_samples([sample("one")], "validation", "register")
            with self.assertRaises(CapacityError):
                small.record_samples([sample("two")], "train", "register2")
            one = small.stage("inventory", SIG, {"formula": "one"}, receipt="stage")["id"]
            with self.assertRaises(CapacityError):
                small.stage("inventory", SIG, {"formula": "two"}, receipt="stage2")
            small.quarantine(one, "q")
            with self.assertRaises(CapacityError):
                small.stage("inventory", SIG, {"formula": "two"}, receipt="stage3")
        with Memory(Path(self.tmp.name) / "limited.sqlite") as reopened:
            self.assertEqual(reopened.status()["max_capabilities"], 1)
            self.assertEqual(reopened.status()["capabilities"], 1)

    def test_reject_legacy_non_sqlite_file(self):
        old = Path(self.tmp.name) / "unrelated.json"
        raw = b'{"other_application": 1}'
        old.write_bytes(raw)
        with self.assertRaises(ValueError):
            Memory(old)
        self.assertEqual(old.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
