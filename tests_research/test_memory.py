"""Behavioral contract for the standalone benign-data research ledger."""

import multiprocessing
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


def _writer(path, records, split, receipt, barrier, results):
    """A fresh process with its own SQLite connection—not a shared mock."""
    try:
        with Memory(path) as mem:
            barrier.wait(timeout=15)
            try:
                results.put(("ok", mem.record_samples(records, split, receipt)))
            except ValueError as exc:
                results.put(("rejected", str(exc)))
    except Exception as exc:
        results.put(("unexpected", repr(exc)))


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

    def _race(self, left, right):
        ctx = multiprocessing.get_context("spawn")
        barrier, results = ctx.Barrier(2), ctx.Queue()
        workers = [ctx.Process(target=_writer, args=(self.path, *args, barrier, results))
                   for args in (left, right)]
        try:
            for worker in workers:
                worker.start()
            values = [results.get(timeout=25) for _ in workers]
            for worker in workers:
                worker.join(15)
                self.assertEqual(worker.exitcode, 0)
            self.assertNotIn("unexpected", [r[0] for r in values])
            return values
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                worker.join()
                worker.close()
            results.close()
            results.join_thread()

    def test_independent_processes_retry_same_receipt_exactly_once(self):
        a = ([sample("a", 0.0)], "train", "shared-receipt")
        b = ([sample("a", -0.0)], "train", "shared-receipt")
        first, second = self._race(a, b)
        self.assertEqual(first[0], "ok")
        self.assertEqual(first, second)
        self.assertEqual(self.mem.status()["samples"], 1)
        self.assertEqual(len(self.mem.events()), 1)

    def test_independent_processes_conflicting_receipt_is_atomic(self):
        first, second = self._race(([sample("a")], "train", "same"),
                                   ([sample("b")], "train", "same"))
        self.assertCountEqual([first[0], second[0]], ["ok", "rejected"])
        self.assertIn("different request", next(x[1] for x in (first, second) if x[0] == "rejected"))
        self.assertEqual(self.mem.status()["samples"], 1)
        self.assertEqual(len(self.mem.events()), 1)

    def test_independent_processes_cannot_split_same_episode(self):
        first, second = self._race(([sample("a", episode="group")], "train", "r-a"),
                                   ([sample("b", episode="group")], "blind", "r-b"))
        self.assertCountEqual([first[0], second[0]], ["ok", "rejected"])
        self.assertIn("immutable splits", next(x[1] for x in (first, second) if x[0] == "rejected"))
        self.assertEqual(self.mem.status()["samples"], 1)
        self.assertEqual(len(self.mem.events()), 1)

    def test_validation_claim_survives_rollback_and_reopen(self):
        self.make("initial", {"formula": "sum"})
        evidence = self.evidence("new")
        self.mem.publish("inventory", SIG, {"formula": "mean"}, evidence=evidence, receipt="publication")
        self.mem.rollback("inventory", SIG, "rollback")
        self.mem.close()
        self.mem = Memory(self.path)
        self.addCleanup(self.mem.close)
        before = self.mem.status()
        with self.assertRaisesRegex(ValueError, "already consumed"):
            self.mem.publish("inventory", SIG, {"formula": "new-rule"}, evidence=evidence, receipt="new")
        self.assertEqual(self.mem.status(), before)
        self.assertIsNone(self.mem.receipt("new"))

    def test_sample_id_cannot_be_reassigned_to_another_episode(self):
        self.mem.record_samples([sample("a", episode="train-week")], "train", "first")
        with self.assertRaisesRegex(ValueError, "already exposed"):
            self.mem.record_samples([sample("a", episode="next-week")], "blind", "second")
        self.assertEqual(self.mem.status()["samples"], 1)

    def test_whitespace_identifiers_rejected_not_treated_as_distinct(self):
        with self.assertRaises(ValueError):
            self.mem.record_samples([sample("a ")], "train", "bad")
        with self.assertRaises(ValueError):
            self.mem.record_samples([sample("a", episode=" group")], "train", "bad")
        self.assertEqual(self.mem.status()["samples"], 0)

    def test_byte_limit_blocks_entire_publication_without_claim(self):
        row = sample("v")
        with Memory(":memory:") as budget_probe:
            budget_probe.record_samples([row], "validation", "data")
            limit = budget_probe.status()["charged_bytes"]
        with Memory(":memory:", max_bytes=limit) as small:
            small.record_samples([row], "validation", "data")
            before = small.status()
            with self.assertRaises(CapacityError):
                small.publish("inventory", SIG, {"formula":"sum"},
                              evidence={"passed":True,"validation":[ref(row)]}, receipt="pub")
            self.assertEqual(before, small.status())
            self.assertIsNone(small.receipt("pub"))

    def test_governance_survives_admission_byte_limit(self):
        def seed(mem):
            ids = []
            for tag in ("a", "b"):
                row = sample(tag)
                mem.record_samples([row], "validation", "data-" + tag)
                val = {"passed": True, "validation": [ref(row)]}
                ids.append(mem.publish("inventory", SIG, {"formula": tag}, evidence=val,
                                       receipt="publish-" + tag)["id"])
            return ids
        with Memory(":memory:") as probe:
            seed(probe)
            limit = probe.status()["charged_bytes"]
        # Same exact payloads fill the entire logical admission budget.
        with Memory(":memory:", max_bytes=limit) as full:
            a, b = seed(full)
            self.assertEqual(full.status()["charged_bytes"], limit)
            full.retire(b, "retire")
            self.assertEqual(full.rollback("inventory", SIG, "rollback")["id"], a)
            self.assertEqual(full.quarantine(a, "quarantine")["status"], "quarantined")
            self.assertTrue(full.status()["over_capacity"])
            self.assertEqual(full.active(), [])
            self.assertGreater(full.status()["charged_bytes"], limit)
            with self.assertRaises(CapacityError):
                full.record_samples([sample("fresh")], "train", "fresh-data")
            with self.assertRaises(CapacityError):
                full.stage("inventory", SIG, {"formula": "fresh"}, receipt="fresh")
            with self.assertRaises(CapacityError):
                full.activate(b, "reactivate")

    def test_reject_legacy_non_sqlite_file(self):
        old = Path(self.tmp.name) / "unrelated.json"
        raw = b'{"other_application": 1}'
        old.write_bytes(raw)
        with self.assertRaises(ValueError):
            Memory(old)
        self.assertEqual(old.read_bytes(), raw)


    def test_active_identical_release_revalidates_without_replacing_history(self):
        first = self.evidence("first")
        active = self.mem.publish("inventory", SIG, {"formula":"sum"},
                                  evidence=first, receipt="first")
        passed = self.evidence("next")
        again = self.mem.publish("inventory", SIG, {"formula":"sum"},
                                 evidence=passed, receipt="next")
        self.assertEqual(active["id"], again["id"])
        self.assertTrue(again["validation_passed"])
        self.assertTrue(again["revalidated"])
        failed = self.evidence("failure", False)
        result = self.mem.publish("inventory", SIG, {"formula":"sum"},
                                  evidence=failed, receipt="failed")
        self.assertFalse(result["validation_passed"])
        self.assertEqual(result["status"], "retired")
        self.assertEqual(self.mem.active("inventory", SIG), [])
        self.assertEqual(self.mem.get(active["id"])["evidence"], first)
        self.assertEqual(self.mem.status()["validation_claims"], 3)
        self.assertEqual(self.mem.receipt("failed")["latest_validation"], failed)
        with self.assertRaises(ValueError):
            self.mem.publish("inventory", SIG, {"formula":"other"},
                             evidence=failed, receipt="reuse-failure")


if __name__ == "__main__":
    unittest.main()
