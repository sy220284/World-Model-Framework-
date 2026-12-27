"""Transactional evidence and immutable capability versions for benign data research.

This ledger invokes the verified numeric resolver for protected replacements. It records
sample identities, fact hashes and numeric validation inputs for retention checks. Explicit stage learning feedback retains only its
numeric training projection, observed target and execution provenance in bounded
ledger events; it never retains the raw world. Trustworthy source and episode
identities and genuinely independent data must be supplied by the experiment owner.

Every mutation requires a unique receipt. An identical retry returns the original
result; a changed request with that receipt fails. Validation references are consumed
once, including on failed validation. A rollback changes the active version only; it
never releases exposure or validation claims. Retired versions remain available as
immutable validated dependencies. Quarantined versions cannot be used or reactivated.
"""

from contextlib import contextmanager
import hashlib
import json
import math
import sqlite3


class CapacityError(ValueError):
    """A retention limit would be exceeded; nothing was committed."""


SPLITS = ("train", "validation", "blind")
STATES = ("candidate", "validated", "active", "retired", "quarantined")
VALIDATED = ("validated", "active", "retired")
DEFAULTS = {"max_capabilities": 256, "max_samples": 100_000,
            "max_bytes": 64 * 1024 * 1024}
APPLICATION_ID = 0x59574D52  # YWMR, distinct from all other stores
SCHEMA = 1


def _clean(value):
    """Canonical JSON values: equal representable numeric values have equal hashes."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
        # Also canonicalizes both signs of zero; never round nonintegral values.
        return int(value) if value.is_integer() else value
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {k: _clean(v) for k, v in value.items()}
    raise ValueError("expected JSON data with string object keys")


def _json(value):
    try:
        return json.dumps(_clean(value), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (RecursionError, TypeError, OverflowError) as exc:
        raise ValueError("invalid or cyclic JSON data") from exc


def _size(value):
    return len(_json(value).encode("utf-8"))


def canonical_hash(value):
    """Hash finite JSON content without conflating identity and numeric equality."""
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _text(value, name):
    if (not isinstance(value, str) or not value.strip() or value != value.strip()
            or len(value) > 256 or "\0" in value):
        raise ValueError(f"invalid {name}")
    return value


def _sample_ref(item):
    fields = {"source", "episode", "sample_id"}
    if not isinstance(item, dict) or set(item) != fields:
        raise ValueError("sample reference needs source, episode and sample_id")
    return {k: _text(item[k], k) for k in ("source", "episode", "sample_id")}


def stage_label_id(identity):
    """Stable logical observed label identity, scoped by the ledger's source.

    A different predictor, input route, query ID, horizon or outcome record ID
    does not create a new observation of the same target at the same instant.
    """
    keys={"domain","episode","entity","target","meaning","target_time"}
    if not isinstance(identity,dict) or set(identity)!=keys:
        raise ValueError("invalid stage logical label identity")
    for name in keys-{"target_time"}:
        _text(identity[name],name)
    if type(identity["target_time"]) is not int or identity["target_time"]<0:
        raise ValueError("invalid logical label time")
    return "stage-label:v1:"+canonical_hash(identity)


def _verify_stage_label_proof(signature,proof,train,validation):
    """Check the durable logical-identity projection; never invent old labels."""
    if "label_identity_version" not in proof:
        return False
    if type(proof["label_identity_version"]) is not int or proof["label_identity_version"]!=1:
        raise ValueError("unsupported stage label evidence identity version")
    numeric=signature["numeric_contract"]
    task=signature["task_contract"]
    horizon=task["timing"]["horizon"]
    for role,refs in (("train",train),("validation",validation)):
        part=proof.get(role)
        labels=part.get("labels") if isinstance(part,dict) else None
        if not isinstance(labels,list) or len(labels)!=len(refs):
            raise ValueError("stage logical label evidence count mismatch")
        for label,ref in zip(labels,refs,strict=True):
            if not isinstance(label,dict) or set(label)!={"identity","query_id","outcome_id",
                    "query_time","horizon","query_hash","outcome_hash"}:
                raise ValueError("invalid stage logical label evidence")
            identity=label["identity"]
            if (stage_label_id(identity)!=ref["sample_id"] or identity["episode"]!=ref["episode"]
                    or identity["domain"]!=numeric["domain"] or identity["target"]!=numeric["target"]
                    or identity["meaning"]!=task["meaning"]
                    or type(label["query_time"]) is not int or label["query_time"]<0
                    or type(label["horizon"]) is not int or label["horizon"]!=horizon
                    or identity["target_time"]!=label["query_time"]+horizon):
                raise ValueError("stage logical label identity or timing mismatch")
            for key in ("query_id","outcome_id"):
                _text(label[key],key)
            for key in ("query_hash","outcome_hash"):
                value=label[key]
                if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
                    raise ValueError("invalid stage source observation digest")
    return True


DDL = (
    "CREATE TABLE settings (name TEXT PRIMARY KEY, value INTEGER NOT NULL)",
    """CREATE TABLE sample_groups (
        source TEXT NOT NULL, episode TEXT NOT NULL,
        split TEXT NOT NULL CHECK(split IN ('train','validation','blind')),
        PRIMARY KEY(source,episode), UNIQUE(source,episode,split))""",
    """CREATE TABLE samples (
        source TEXT NOT NULL, episode TEXT NOT NULL, sample_id TEXT NOT NULL,
        split TEXT NOT NULL, payload_hash TEXT NOT NULL,
        PRIMARY KEY(source,sample_id),
        FOREIGN KEY(source,episode,split) REFERENCES sample_groups(source,episode,split))""",
    """CREATE TABLE capabilities (
        id TEXT PRIMARY KEY, context TEXT NOT NULL, sig_key TEXT NOT NULL,
        signature TEXT NOT NULL, program TEXT NOT NULL, evidence TEXT,
        status TEXT NOT NULL CHECK(status IN
            ('candidate','validated','active','retired','quarantined')))""",
    """CREATE UNIQUE INDEX one_active ON capabilities(context,sig_key)
        WHERE status='active'""",
    """CREATE TABLE dependencies (
        capability_id TEXT NOT NULL REFERENCES capabilities(id),
        parent_id TEXT NOT NULL REFERENCES capabilities(id), position INTEGER NOT NULL,
        PRIMARY KEY(capability_id,parent_id), UNIQUE(capability_id,position))""",
    "CREATE INDEX dependency_parent ON dependencies(parent_id)",
    """CREATE TABLE validation_claims (
        source TEXT NOT NULL, sample_id TEXT NOT NULL,
        capability_id TEXT NOT NULL REFERENCES capabilities(id),
        PRIMARY KEY(source,sample_id),
        FOREIGN KEY(source,sample_id) REFERENCES samples(source,sample_id))""",
    """CREATE TABLE activations (
        seq INTEGER PRIMARY KEY, context TEXT NOT NULL, sig_key TEXT NOT NULL,
        previous_id TEXT REFERENCES capabilities(id),
        new_id TEXT NOT NULL REFERENCES capabilities(id),
        popped INTEGER NOT NULL DEFAULT 0 CHECK(popped IN (0,1)))""",
    "CREATE INDEX route_stack ON activations(context,sig_key,popped,seq)",
    """CREATE TABLE events (
        seq INTEGER PRIMARY KEY, receipt TEXT NOT NULL UNIQUE, kind TEXT NOT NULL,
        request_hash TEXT NOT NULL, result TEXT NOT NULL)""",
)


class InactiveVersionError(ValueError):
    """An immutable candidate cannot be published again under a new receipt."""


class Memory:
    """SQLite-backed, single-transaction mutations of a standalone research ledger.

    Capacity is a persisted admission limit on retained sample/capability count and
    cumulative serialized bytes charged for data and receipts, not an exact SQLite
    page size. Limits fail closed for expansion; no samples or referenced versions
    are silently evicted. Retire, quarantine and rollback can exceed the byte limit
    to preserve recoverability, with explicit over_capacity reporting; they cannot
    admit new samples or versions. Omitted limits on reopen retain their original
    values. A new independent database is required for a different budget. Fresh
    validation is distinct from external blind
    evaluation, which the learning path cannot attach as evidence.
    """

    def __init__(self, path, max_capabilities=None, max_samples=None, max_bytes=None):
        requested = {"max_capabilities": max_capabilities, "max_samples": max_samples,
                     "max_bytes": max_bytes}
        if any(v is not None and (type(v) is not int or v <= 0)
               for v in requested.values()):
            raise ValueError("retention limits must be positive integers")
        self._db = sqlite3.connect(str(path), timeout=10, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA foreign_keys=ON")
            with self._transaction():
                app = self._db.execute("PRAGMA application_id").fetchone()[0]
                schema = self._db.execute("PRAGMA user_version").fetchone()[0]
                if app == 0 and schema == 0 and not self._db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') LIMIT 1"
                ).fetchone():
                    for statement in DDL:
                        self._db.execute(statement)
                    self._db.execute(f"PRAGMA application_id={APPLICATION_ID}")
                    self._db.execute(f"PRAGMA user_version={SCHEMA}")
                    settings = {k: requested[k] if requested[k] is not None else v
                                for k, v in DEFAULTS.items()}
                    self._db.executemany("INSERT INTO settings VALUES (?,?)",
                                         [*settings.items(), ("charged_bytes", 0)])
                elif app != APPLICATION_ID or schema != SCHEMA:
                    raise ValueError("not a compatible independent research database")
                # Additive migration. Never reconstruct unobserved historical facts.
                self._db.execute("""CREATE TABLE IF NOT EXISTS observed_facts (
                    identity TEXT PRIMARY KEY, digest TEXT NOT NULL)""")
                self._db.execute("""CREATE TABLE IF NOT EXISTS retention_inputs (
                    release_id TEXT NOT NULL REFERENCES capabilities(id),
                    digest TEXT NOT NULL, inputs TEXT NOT NULL,
                    PRIMARY KEY(release_id,digest))""")
                self._limits = {k: self._setting(k) for k in DEFAULTS}
                for key, value in requested.items():
                    if value is not None and value != self._limits[key]:
                        raise ValueError("retention limits are persisted and immutable")
        except sqlite3.DatabaseError as exc:
            self.close()
            raise ValueError("invalid research database or concurrent open failed") from exc
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @contextmanager
    def _transaction(self):
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._db.execute("COMMIT")
        except BaseException:
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
            raise

    def _setting(self, name):
        row = self._db.execute("SELECT value FROM settings WHERE name=?", (name,)).fetchone()
        if row is None or type(row[0]) is not int:
            raise ValueError("invalid research database settings")
        return row[0]

    def _charge(self, value, *, recovery=False):
        amount = self._setting("charged_bytes") + _size(value)
        if amount > self._limits["max_bytes"] and not recovery:
            raise CapacityError("serialized retention budget exceeded")
        self._db.execute("UPDATE settings SET value=? WHERE name='charged_bytes'", (amount,))

    def _mutate(self, kind, receipt, request, mutation):
        receipt = _text(receipt, "receipt")
        digest = canonical_hash({"kind": kind, "request": request})
        with self._transaction():
            previous = self._db.execute(
                "SELECT request_hash,result FROM events WHERE receipt=?", (receipt,)
            ).fetchone()
            if previous is not None:
                if previous["request_hash"] != digest:
                    raise ValueError("receipt already used for a different request")
                return json.loads(previous["result"])
            result = _clean(mutation())
            # An exhausted intake budget must never prevent invalidation or rollback.
            # Only these finite safety/lifecycle operations may overshoot it.
            self._charge({"receipt": receipt, "kind": kind, "hash": digest, "result": result},
                         recovery=kind in ("retire", "quarantine", "rollback"))
            self._db.execute("INSERT INTO events(receipt,kind,request_hash,result) VALUES (?,?,?,?)",
                             (receipt, kind, digest, _json(result)))
            return result

    def receipt(self, receipt):
        row = self._db.execute("SELECT result FROM events WHERE receipt=?", (receipt,)).fetchone()
        return None if row is None else json.loads(row[0])

    def events(self, after=0):
        if type(after) is not int or after < 0:
            raise ValueError("invalid event cursor")
        rows = self._db.execute("SELECT * FROM events WHERE seq>? ORDER BY seq", (after,))
        return [{**dict(row), "result": json.loads(row["result"])} for row in rows]

    @staticmethod
    def _sample_request(samples, split):
        if split not in SPLITS or not isinstance(samples, (list, tuple)) or not 1 <= len(samples) <= 4096:
            raise ValueError("invalid sample batch or split")
        request = []
        for item in samples:
            if not isinstance(item, dict) or set(item) != {"source", "episode", "sample_id", "payload"}:
                raise ValueError("invalid sample record")
            ref = _sample_ref({k: item[k] for k in ("source", "episode", "sample_id")})
            request.append({**ref, "payload_hash": canonical_hash(item["payload"])})
        if len({(r["source"], r["sample_id"]) for r in request}) != len(request):
            raise ValueError("duplicate sample in batch")
        return request

    def _insert_samples(self, request, split):
        total = self._db.execute("SELECT count(*) FROM samples").fetchone()[0]
        if total + len(request) > self._limits["max_samples"]:
            raise CapacityError("sample retention capacity exceeded")
        for ref in request:
            source, episode, sample_id = (ref[k] for k in ("source", "episode", "sample_id"))
            if self._db.execute("SELECT 1 FROM samples WHERE source=? AND sample_id=?",
                                (source, sample_id)).fetchone():
                raise ValueError("sample already exposed; use original receipt to resume")
            group = self._db.execute("SELECT split FROM sample_groups WHERE source=? AND episode=?",
                                     (source, episode)).fetchone()
            if group is not None and group[0] != split:
                raise ValueError("episode cannot span immutable splits")
            if group is None:
                self._db.execute("INSERT INTO sample_groups VALUES (?,?,?)", (source, episode, split))
                self._charge({"source": source, "episode": episode, "split": split})
            self._db.execute("INSERT INTO samples VALUES (?,?,?,?,?)",
                             (source, episode, sample_id, split, ref["payload_hash"]))
            self._charge({**ref, "split": split})

    def _verify_training_samples(self, refs):
        for ref in refs:
            row = self._db.execute("""SELECT episode,split,payload_hash FROM samples
                WHERE source=? AND sample_id=?""", (ref["source"], ref["sample_id"])).fetchone()
            if row is None or tuple(row) != (ref["episode"], "train", ref["payload_hash"]):
                raise ValueError("training composition requires identical previously exposed train data")

    def _record_facts(self, source, records):
        """Compare all known raw attributes, independently of projection and task."""
        for row in records:
            owner = [source,row["domain"],row["episode"],row["entity"],row["time"]]
            for field, value in row["attributes"].items():
                if value["kind"]=="unknown":
                    continue
                key = canonical_hash([*owner,field])
                digest = canonical_hash(value)
                current = self._db.execute(
                    "SELECT digest FROM observed_facts WHERE identity=?", (key,)).fetchone()
                if current is None:
                    self._db.execute("INSERT INTO observed_facts VALUES (?,?)",(key,digest))
                    self._charge([key,digest])
                elif current[0]!=digest:
                    raise ValueError("inconsistent observed fact across tasks or releases")

    def _remember_inputs(self, release_id, validation):
        for x,_ in validation:
            raw = _json(x)
            digest = canonical_hash(x)
            if self._db.execute("INSERT OR IGNORE INTO retention_inputs VALUES (?,?,?)",
                                (release_id,digest,raw)).rowcount:
                self._charge([release_id,digest,x])

    def _retention_inputs(self, release_id):
        for digest,raw in self._db.execute(
                "SELECT digest,inputs FROM retention_inputs WHERE release_id=?", (release_id,)):
            x = json.loads(raw)
            if canonical_hash(x)!=digest:
                raise ValueError("retention input mismatch")
            yield x

    def record_samples(self, samples, split, receipt):
        """Register exposed event IDs and hashes. Raw data/labels are never retained."""
        request = self._sample_request(samples, split)

        def write():
            self._insert_samples(request, split)
            for sample in samples:
                row = sample["payload"]
                if isinstance(row,dict) and {"id","domain","episode","entity","time","attributes"} <= row.keys():
                    from .world import Observation
                    self._record_facts(sample["source"],[Observation.from_record(row).to_record()])
            return {"status": "recorded", "count": len(request), "split": split, "samples": request}

        return self._mutate("record_samples", receipt, {"split": split, "samples": request}, write)

    def stage_feedback_records(self, stream):
        """Read verified numeric learning records in ledger registration order.

        They are training projections, not world observations or chronological
        sensor records. No history predating these explicit events is fabricated.
        """
        prefix = "stage-feedback:" + canonical_hash(stream) + ":"
        records = []
        for row in self._db.execute("""SELECT receipt,request_hash,result FROM events
                WHERE kind='stage_feedback' AND receipt LIKE ? ORDER BY seq""", (prefix + "%",)):
            event = json.loads(row["result"])
            if (not isinstance(event, dict) or set(event) != {"stream", "records"}
                    or event["stream"] != stream or not isinstance(event["records"], list)
                    or row["request_hash"] != canonical_hash({"kind": "stage_feedback", "request": event})
                    or row["receipt"] != prefix + canonical_hash(event["records"])):
                raise ValueError("corrupt stage feedback event")
            self._verify_training_samples(self._sample_request(
                [r["sample"] for r in event["records"]], "train"))
            records.extend(event["records"])
        if len(records) > 4096:
            raise CapacityError("stage feedback stream capacity exceeded")
        return records

    def _feedback_requirements(self, stream):
        if (not isinstance(stream, dict) or set(stream) != {"source", "prefix"}
                or not isinstance(stream["prefix"], list) or not 1 <= len(stream["prefix"]) <= 6):
            raise ValueError("invalid stage feedback stream")
        _text(stream["source"], "feedback source")
        required = []
        for entry in stream["prefix"]:
            if not isinstance(entry, dict) or set(entry) != {"context", "signature", "release_id", "content_id"}:
                raise ValueError("invalid stage feedback version")
            release = self.get(_text(entry["release_id"], "release"))
            if (release["status"] != "active" or release["context"] != entry["context"]
                    or release["signature"] != entry["signature"]):
                raise ValueError("stage feedback training manifest belongs to a stale target or prefix")
            _text(entry["content_id"], "content identity")
            required.append(release["id"])
        if len(set(required)) != len(required):
            raise ValueError("duplicate stage feedback release")
        target = stream["prefix"][-1]
        return {"stream_id": canonical_hash(stream), "context": target["context"],
                "signature": target["signature"], "required_active": required}

    def record_stage_feedback(self, stream, records, *, expected_revision, worlds=()):
        """Atomically retain new learning feedback and register its train rows.

        The caller must have replayed the exact validated stage prefix in the
        supplied ledger revision. The transaction refuses intervening changes.
        An identical retry replays the original intake outcome, including after
        reopening. Distinct batches cannot count exposed events again.
        """
        stream = _clean(stream)
        records = _clean(records)
        if (type(expected_revision) is not int or expected_revision < 0
                or not isinstance(records, list) or not 1 <= len(records) <= 4096):
            raise ValueError("invalid stage feedback batch")
        fields = {"sample", "query_id", "query_digest", "execution_hash",
                  "receipt_id", "prefix_receipt_id", "outcome_hash", "outcome_time", "prediction"}
        for r in records:
            if not isinstance(r, dict) or set(r) != fields:
                raise ValueError("invalid stage feedback record")
            for name in ("query_id", "query_digest", "execution_hash", "receipt_id", "prefix_receipt_id", "outcome_hash"):
                _text(r[name], name)
            if type(r["outcome_time"]) is not int or r["outcome_time"] < 0:
                raise ValueError("invalid observed outcome time")
            if type(r["prediction"]) not in (float, int):
                raise ValueError("invalid feedback prediction")
        refs = self._sample_request([r["sample"] for r in records], "train")
        request = {"stream": stream, "records": records}
        receipt = "stage-feedback:" + canonical_hash(stream) + ":" + canonical_hash(records)

        def write():
            if self.status()["revision"] != expected_revision:
                raise ValueError("ledger changed after feedback prefix replay; explicitly retry")
            self._feedback_requirements(stream)
            if any(ref["source"] != stream["source"] for ref in refs):
                raise ValueError("stage feedback source mismatch")
            previous = self.stage_feedback_records(stream)
            if len(previous) + len(records) > 4096:
                raise CapacityError("stage feedback stream capacity exceeded")
            # A projection must be unique at the same logical sample instant.
            instants = set()
            for event in (*previous, *records):
                p = event["sample"]["payload"]
                ident = (p["episode"], p["entity"], p["time"])
                if ident in instants:
                    raise ValueError("duplicate training projection instant")
                instants.add(ident)
            self._insert_samples(refs, "train")
            self._record_facts(stream["source"],(o.to_record() for w in worlds for o in w.observations))
            return request

        return self._mutate("stage_feedback", receipt, request, write)

    def compose_training_samples(self, samples, receipt, *, feedback_stream=None):
        """Prepare an exact train-only manifest without registering rows twice.

        A composed receipt has the same request identity as subsequent
        record_samples(..., 'train', receipt). Keep the manifest digest and
        count rather than copying a growing list of already-charged references.
        Feedback-created projections additionally bind their original release
        context and prefix; they cannot be composed as unbound training data.
        """
        refs = self._sample_request(samples, "train")

        def write():
            self._verify_training_samples(refs)
            result = {"status": "recorded", "count": len(refs), "split": "train",
                      "composed": True}
            if feedback_stream is not None:
                result["feedback"] = self._feedback_manifest(feedback_stream, refs)
            elif any(r["sample_id"].startswith("stage-feedback:") for r in refs):
                raise ValueError("stage feedback projections require a bound training manifest")
            return result

        # Match existing runtime.learn intake receipt exactly. The compact
        # result records the feedback binding, while request_hash binds refs.
        result = self._mutate("record_samples", receipt, {"split": "train", "samples": refs}, write)
        if feedback_stream is not None and result.get("feedback", {}).get("stream_id") != canonical_hash(feedback_stream):
            raise ValueError("existing receipt has no matching stage feedback binding")
        return result

    def _feedback_manifest(self, stream, refs):
        requirements = self._feedback_requirements(stream)
        recorded = self.stage_feedback_records(stream)
        allowed = {(r["source"], r["sample_id"], r["episode"], r["payload_hash"])
                   for r in self._sample_request([e["sample"] for e in recorded], "train")}
        selected = {(r["source"], r["sample_id"], r["episode"], r["payload_hash"]) for r in refs}
        if not selected <= allowed:
            raise ValueError("training manifest is not from this stage feedback stream")
        return requirements

    def verify_training_feedback(self, samples, intake):
        """Recheck a feedback manifest against its actual versioned event history.

        A receipt is not trusted to name a different active capability. Legacy
        hash-only stage exports with no such events retain their old semantics;
        new feedback must carry exactly its original binding.
        """
        binding = intake.get("feedback")
        if binding is None:
            projected = {(s["source"], s["sample_id"]) for s in samples
                         if s["sample_id"].startswith("stage-feedback:")}
            if projected:
                for row in self._db.execute("SELECT result FROM events WHERE kind='stage_feedback'"):
                    event = json.loads(row[0])
                    if any((r["sample"]["source"], r["sample"]["sample_id"]) in projected
                           for r in event["records"]):
                        raise ValueError("missing binding for retained stage feedback projection")
            return None
        stream_id = binding.get("stream_id") if isinstance(binding, dict) else None
        if (not isinstance(stream_id, str) or len(stream_id) != 64
                or any(c not in "0123456789abcdef" for c in stream_id)):
            raise ValueError("invalid feedback manifest binding")
        row = self._db.execute("""SELECT result FROM events WHERE kind='stage_feedback'
            AND receipt LIKE ? ORDER BY seq LIMIT 1""", ("stage-feedback:" + stream_id + ":%",)).fetchone()
        if row is None:
            raise ValueError("feedback manifest has no versioned learning history")
        stream = json.loads(row[0])["stream"]
        if canonical_hash(stream) != stream_id:
            raise ValueError("feedback manifest stream identity mismatch")
        expected = self._feedback_manifest(stream, self._sample_request(samples, "train"))
        if binding != expected:
            raise ValueError("feedback manifest binding differs from verified history")
        return expected

    def _record(self, row):
        return {"id": row["id"], "context": row["context"],
                "signature": json.loads(row["signature"]), "program": json.loads(row["program"]),
                "dependencies": [r[0] for r in self._db.execute(
                    "SELECT parent_id FROM dependencies WHERE capability_id=? ORDER BY position", (row["id"],))],
                "status": row["status"],
                "evidence": None if row["evidence"] is None else json.loads(row["evidence"])}

    @staticmethod
    def inactive_pins(path, ids):
        """Read all cached root statuses in one snapshot, never create a missing store."""
        from contextlib import closing
        from pathlib import Path
        ids = set(ids)
        if not ids:
            return set()
        uri = Path(path).resolve().as_uri()+"?mode=ro"
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=10)) as db:
                marks = ",".join("?" for _ in ids)
                statuses = dict(db.execute(
                    f"SELECT id,status FROM capabilities WHERE id IN ({marks})",tuple(ids)))
        except sqlite3.Error as exc:
            raise ValueError("cannot verify research store") from exc
        if ids != statuses.keys():
            raise ValueError("research store missing pinned release")
        return {rid for rid,status in statuses.items() if status!="active"}

    def get(self, capability_id):
        row = self._db.execute("SELECT * FROM capabilities WHERE id=?", (capability_id,)).fetchone()
        if row is None:
            raise ValueError("unknown capability")
        return self._record(row)

    def verify_validation_claims(self, capability_id, evidence):
        """Read-only integrity check of an immutable release's evidence links.

        Verify the references against the recorded validation split and actual
        claim owner. The ledger does not retain raw labels or re-evaluate them.
        """
        _text(capability_id, "capability id")
        refs = evidence.get("validation") if isinstance(evidence, dict) else None
        if (not isinstance(evidence, dict) or evidence.get("passed") is not True
                or not isinstance(refs, list) or not refs):
            raise ValueError("missing successful validation evidence")
        seen = set()
        for raw in refs:
            ref = _sample_ref(raw)
            key = (ref["source"], ref["sample_id"])
            row = self._db.execute(
                """SELECT s.episode,s.split,c.capability_id
                   FROM samples s JOIN validation_claims c
                   ON s.source=c.source AND s.sample_id=c.sample_id
                   WHERE s.source=? AND s.sample_id=?""", key).fetchone()
            if (key in seen or row is None or row["episode"] != ref["episode"]
                    or row["split"] != "validation" or row["capability_id"] != capability_id):
                raise ValueError("validation evidence is not claimed by this release")
            seen.add(key)
        return True

    def active(self, context=None, signature=None):
        query = "SELECT * FROM capabilities WHERE status='active'"
        args = []
        if context is not None:
            query += " AND context=?"
            args.append(_text(context, "context"))
        if signature is not None:
            query += " AND sig_key=?"
            args.append(canonical_hash(signature))
        return [self._record(row) for row in self._db.execute(query + " ORDER BY context,sig_key", args)]

    def _content(self, context, signature, program, dependencies):
        if signature is None or not isinstance(program, (dict, list)):
            raise ValueError("capability needs signature and JSON program data")
        if not isinstance(dependencies, (tuple, list)):
            raise ValueError("dependencies must be a sequence")
        deps = [_text(dep, "dependency") for dep in dependencies]
        if len(set(deps)) != len(deps):
            raise ValueError("duplicate dependency")
        return _clean({"context": _text(context, "context"), "signature": signature,
                       "program": program, "dependencies": deps})

    def _check_dependencies(self, dependencies):
        for dep in dependencies:
            if self.get(dep)["status"] not in VALIDATED:
                raise ValueError("dependency must have valid evidence and not be quarantined")

    def _stage(self, content):
        key = canonical_hash(content)
        if self._db.execute("SELECT 1 FROM capabilities WHERE id=?", (key,)).fetchone():
            raise ValueError("immutable version already exists")
        self._check_dependencies(content["dependencies"])
        count = self._db.execute("SELECT count(*) FROM capabilities").fetchone()[0]
        if count >= self._limits["max_capabilities"]:
            raise CapacityError("capability retention capacity exceeded")
        self._db.execute("INSERT INTO capabilities VALUES (?,?,?,?,?,NULL,'candidate')",
                         (key, content["context"], canonical_hash(content["signature"]),
                          _json(content["signature"]), _json(content["program"])))
        self._db.executemany("INSERT INTO dependencies VALUES (?,?,?)",
                             [(key, dep, i) for i, dep in enumerate(content["dependencies"])])
        self._charge({"id": key, **content})
        return self.get(key)

    def stage(self, context, signature, program, dependencies=(), receipt=None):
        """Persist a new unapproved candidate; never activate it implicitly."""
        if isinstance(signature,dict) and "task_contract" in signature:
            raise ValueError("versioned stage tasks require learn_stage_task with replayed evidence")
        content = self._content(context, signature, program, dependencies)
        return self._mutate("stage", receipt, content, lambda: self._stage(content))

    def _discovery_prior_requests(self):
        """Read immutable prior bridge admissions from this same ledger."""
        for row in self._db.execute("""SELECT receipt,request_hash,result FROM events
                                      WHERE kind='stage_task_publish'"""):
            event=json.loads(row["result"])
            request=event["request"]
            if "prior_exposures" not in request:
                if "discovery" in request["proof"]:
                    raise ValueError("discovery admission missing original exposure roles")
                continue
            if (row["receipt"]!="stage-task:"+canonical_hash(request)
                    or row["request_hash"]!=canonical_hash({"kind":"stage_task_publish","request":request})):
                raise ValueError("invalid discovery exposure history")
            yield request

    def _discovery_prior_exposures(self):
        for request in self._discovery_prior_requests():
            for role,refs in request["prior_exposures"].items():
                for ref in refs:
                    yield role,ref

    def _check_new_discovery_session(self,request):
        """A bridge must start with genuinely unexposed raw evidence.

        Check both directions across the logical stage label projection and
        original raw identities. A fully purchased pool can have no extra
        prior.train references; a different meaning or renamed episode cannot
        manufacture a fresh discovery. Exact retries bypass this write check.
        """
        source=request["proof"]["source"]
        frozen=request["proof"]["discovery"]["frozen_digest"]
        proposed=({r["episode"] for role in ("train","validation") for r in request[role]}
                    | {r["episode"] for refs in request["prior_exposures"].values() for r in refs})
        raw_ids=({label[key] for role in ("train","validation")
                  for label in request["proof"][role]["labels"] for key in ("query_id","outcome_id")}
                 | {r["sample_id"] for refs in request["prior_exposures"].values() for r in refs})
        discovery = request["proof"]["discovery"]
        proposed.update(discovery.get("fresh_episodes", []))
        raw_ids.update(discovery.get("fresh_ids", []))
        known_episodes={r[0] for r in self._db.execute("SELECT episode FROM sample_groups WHERE source=?",(source,))}
        known_ids={r[0] for r in self._db.execute("SELECT sample_id FROM samples WHERE source=?",(source,))}
        if proposed&known_episodes or raw_ids&known_ids:
            raise ValueError("discovery original raw identity or episode already exposed in ledger")
        for row in self._db.execute("""SELECT receipt,request_hash,result FROM events
                                      WHERE kind='stage_task_publish'"""):
            previous=json.loads(row["result"])["request"]
            proof=previous["proof"]
            if proof["source"]!=source:
                continue
            if (row["receipt"]!="stage-task:"+canonical_hash(previous)
                    or row["request_hash"]!=canonical_hash({"kind":"stage_task_publish","request":previous})):
                raise ValueError("invalid historical stage evidence")
            if proof.get("discovery",{}).get("frozen_digest")==frozen:
                raise ValueError("discovery frozen session already used by an admission")
            # Pre-upgrade task IDs are already included in known_ids; never
            # invent missing historical outcome identities.
            prior_raw={label[key] for role in ("train","validation")
                       for label in proof[role].get("labels",[]) for key in ("query_id","outcome_id")}
            prior_raw.update(proof.get("discovery",{}).get("fresh_ids", []))
            if raw_ids&prior_raw:
                raise ValueError("discovery raw identity already used in earlier logical stage evidence")

    def _claim_validation(self, capability_id, evidence):
        record = self.get(capability_id)
        if not isinstance(evidence, dict) or type(evidence.get("passed")) is not bool:
            raise ValueError("evidence requires an explicit passed boolean")
        refs = evidence.get("validation")
        if not isinstance(refs, list) or not refs:
            raise ValueError("nonempty independent validation references are required")
        seen = set()
        prior={(r["source"],r["episode"]) for role,r in self._discovery_prior_exposures()
               if role=="validation"}
        for item in refs:
            ref = _sample_ref(item)
            key = (ref["source"], ref["sample_id"])
            if (ref["source"],ref["episode"]) in prior:
                raise ValueError("discovery validation episode already consumed by its independent evaluation")
            row = self._db.execute("SELECT episode,split FROM samples WHERE source=? AND sample_id=?",
                                   key).fetchone()
            if row is None or row["split"] != "validation" or row["episode"] != ref["episode"]:
                raise ValueError("only registered validation events can support admission")
            if key in seen or self._db.execute(
                    "SELECT 1 FROM validation_claims WHERE source=? AND sample_id=?", key).fetchone():
                raise ValueError("validation event already consumed")
            seen.add(key)
        self._check_dependencies(record["dependencies"])
        self._db.executemany("INSERT INTO validation_claims VALUES (?,?,?)",
                             [(source, sample_id, capability_id) for source, sample_id in sorted(seen)])
    def _validate(self, capability_id, evidence):
        if self.get(capability_id)["status"] != "candidate":
            raise ValueError("only an unvalidated candidate accepts evidence")
        self._claim_validation(capability_id, evidence)
        status = "validated" if evidence["passed"] else "quarantined"
        self._db.execute("UPDATE capabilities SET evidence=?,status=? WHERE id=?",
                         (_json(evidence), status, capability_id))
        self._charge({"id": capability_id, "evidence": evidence})
        return self.get(capability_id)

    def validate(self, capability_id, evidence, receipt):
        """Record one independent validation decision, successful or failed."""
        return self._mutate("validate", receipt, {"id": capability_id, "evidence": evidence},
                            lambda: self._validate(capability_id, _clean(evidence)))

    def _active_row(self, context, sig_key):
        return self._db.execute("SELECT id FROM capabilities WHERE context=? AND sig_key=? AND status='active'",
                                (context, sig_key)).fetchone()

    def _activate(self, capability_id, *, paired=False):
        record = self.get(capability_id)
        if record["status"] not in ("validated", "retired"):
            raise ValueError("only a validated, nonactive version can be activated")
        self._check_dependencies(record["dependencies"])
        context, sig_key = record["context"], canonical_hash(record["signature"])
        row = self._active_row(context, sig_key)
        previous = None if row is None else row["id"]
        if previous is not None:
            if not paired and next(self._retention_inputs(previous),None) is not None:
                raise ValueError("protected numeric replacement requires paired evidence")
            self._db.execute("UPDATE capabilities SET status='retired' WHERE id=?", (previous,))
        self._db.execute("UPDATE capabilities SET status='active' WHERE id=?", (capability_id,))
        self._db.execute("INSERT INTO activations(context,sig_key,previous_id,new_id) VALUES (?,?,?,?)",
                         (context, sig_key, previous, capability_id))
        self._charge({"context": context, "signature": sig_key, "previous": previous, "id": capability_id})
        return self.get(capability_id)

    def activate(self, capability_id, receipt):
        def write():
            record = self.get(capability_id)
            self._check_restorable(record)
            return self._activate(capability_id)
        return self._mutate("activate", receipt, {"id": capability_id}, write)

    def _check_restorable(self, record):
        if isinstance(record["signature"],dict) and "task_contract" in record["signature"]:
            from .stage_tasks import _check_unique_binding
            _, roots = self.verify_stage_task_release(record["id"],record["evidence"])
            if any(self.get(rid)["status"]!="active" for rid in roots):
                raise ValueError("cannot restore task with stale producers")
            _check_unique_binding(self, record)

    def publish(self, context, signature, program, dependencies=(), evidence=None, receipt=None,
                *, require_active=(), examples=None):
        """Publish atomically, optionally requiring newly selected roots to remain active.

        ``require_active`` is separate from immutable dependency history: validated
        retired dependencies remain legitimate for earlier releases. A newly selected
        root (including an existing release being revalidated) must still be active
        in this publication transaction. Exact receipt retries return the historical
        outcome; they do not execute a new publication or renew its authorization.
        """
        if isinstance(signature,dict) and "task_contract" in signature:
            raise ValueError("versioned stage tasks require learn_stage_task with replayed evidence")
        content = self._content(context, signature, program, dependencies)
        if not isinstance(require_active, (tuple, list)):
            raise ValueError("require_active must be a sequence of release IDs")
        required = sorted(_text(rid, "required active release") for rid in require_active)
        if len(set(required)) != len(required):
            raise ValueError("duplicate required active release")
        # Preserve the historical request identity exactly when no new assertion
        # is requested, including for existing persisted receipt retries.
        request = {"content": content, "evidence": evidence}
        if examples is not None:
            request["examples_digest"] = canonical_hash(examples)
        if required:
            request["require_active"] = required

        return self._mutate("publish", receipt, request,
                            lambda: self._publish_content(content,evidence,required,examples))

    def _publish_content(self, content, evidence, required, examples=None):
        # The same write transaction verifies selected roots before either outcome.
        for rid in required:
            if self.get(rid)["status"] != "active":
                raise ValueError("required selected release is not active")
        previous = self._active_row(content["context"],canonical_hash(content["signature"]))
        if examples is not None and any(len({canonical_hash(x) for x,_ in split})<2
                                        for split in examples):
            raise ValueError("each split requires at least two distinct inputs")
        history = []
        if (previous and previous["id"] != canonical_hash(content)
                and isinstance(evidence,dict) and evidence.get("passed") is True):
            rid = previous["id"]
            history = list(self._retention_inputs(rid))
            if examples is None and history:
                raise ValueError("protected numeric replacement requires paired evidence")
            if examples is not None:
                from .growth_memory import replacement_check
                incumbent = self.get(rid)
                reason = replacement_check(self, incumbent, content, examples, history)
                if reason:
                    # Consume the fresh selection once, but never quarantine the
                    # incumbent or permanently blacklist the candidate formula.
                    self._claim_validation(rid, _clean(evidence))
                    return dict(incumbent,validation_passed=False,blocked_reason=reason,
                                challenger_id=canonical_hash(content))
        result = self._commit_content(content,evidence,paired=examples is not None)
        if examples is not None and result["status"]=="active" and evidence["passed"]:
            self._remember_inputs(result["id"],examples[1])
            self._remember_inputs(result["id"],((x,None) for x in history))
        return result

    def _commit_content(self, content, evidence, *, paired):
        key = canonical_hash(content)
        existing = self._db.execute("SELECT status FROM capabilities WHERE id=?", (key,)).fetchone()
        if existing is not None:
            if existing["status"] != "active":
                raise InactiveVersionError("immutable version already exists and is not active")
            fresh = _clean(evidence)
            # Preserve the original release evidence. Each subsequent
            # validation is an immutable event with fresh claims.
            self._claim_validation(key, fresh)
            if not fresh["passed"]:
                # Do not leave a route active after it fails new evidence.
                # The previously validated immutable dependency remains
                # available only in its prior proved context.
                self._db.execute("UPDATE capabilities SET status='retired' WHERE id=?", (key,))
            self._charge({"id": key, "revalidation": fresh})
            return {**self.get(key), "revalidated": True,
                    "validation_passed": fresh["passed"], "latest_validation": fresh}
        record = self._stage(content)
        record = self._validate(record["id"], _clean(evidence))
        if record["status"] == "validated":
            record = self._activate(record["id"], paired=paired)
        return record

    def _check_stage_task_exposure(self,request):
        """Check existing logical exposure inside the admission transaction.

        The existing sample primary key enforces single consumption of each new
        logical label. Earlier task events retain only query-ID based hashes;
        their known episodes cannot safely be reused as fresh stage evidence.
        A downstream validation episode must also be new to its upstream chain,
        including any later revalidation of the exact active producer.
        """
        source=request["proof"]["source"]
        proposed={r["episode"] for role in ("train","validation") for r in request[role]}
        validation={r["episode"] for r in request["validation"]}
        producers=set(request["require_active"])
        raw_ids={label[key] for role in ("train","validation")
                 for label in request["proof"][role]["labels"] for key in ("query_id","outcome_id")}
        if any(ref["source"]==source and (ref["episode"] in proposed or ref["sample_id"] in raw_ids)
               for _,ref in self._discovery_prior_exposures()):
            raise ValueError("fresh stage evidence overlaps an earlier discovery exposure raw identity or episode")
        for row in self._db.execute("""SELECT receipt,request_hash,result FROM events
                                      WHERE kind='stage_task_publish'"""):
            event=json.loads(row["result"])
            prior=event["request"]
            if prior["proof"]["source"]!=source:
                continue
            discovery = prior["proof"].get("discovery", {})
            if raw_ids.intersection(discovery.get("fresh_ids", [])) or proposed.intersection(discovery.get("fresh_episodes", [])):
                raise ValueError("stage overlaps a fresh discovery evaluation")
            old="label_identity_version" not in prior["proof"]
            upstream=event["release"]["id"] in producers
            if not old and not upstream:
                continue
            if (row["receipt"]!="stage-task:"+canonical_hash(prior)
                    or row["request_hash"]!=canonical_hash({"kind":"stage_task_publish","request":prior})
                    or canonical_hash(prior["content"])!=event["release"].get("challenger_id",event["release"]["id"])):
                raise ValueError("invalid historical stage exposure event")
            exposed={ref["episode"] for role in ("train","validation") for ref in prior[role]}
            if upstream and validation&exposed:
                raise ValueError("downstream validation episode already exposed to an upstream producer")
            if old and proposed&exposed:
                raise ValueError("legacy stage evidence has no recoverable logical label identity; use fresh episodes")

    def _legacy_stage_task_retry(self,request,train_samples,validation_samples):
        """Recognize an exact pre-upgrade receipt using caller-supplied worlds.

        Recompute its original identity only to look up an existing immutable
        event; do not register a legacy sample or manufacture missing metadata.
        """
        legacy={**request,"proof":{k:v for k,v in request["proof"].items()
                                   if k!="label_identity_version"}}
        for role,samples in (("train",train_samples),("validation",validation_samples)):
            legacy[role]=self._sample_request(
                [{**sample,"sample_id":sample["payload"]["query_id"]} for sample in samples],role)
            legacy["proof"][role]={k:v for k,v in request["proof"][role].items() if k!="labels"}
            legacy["proof"][role]["projection_digest"]=canonical_hash(legacy[role])
        receipt="stage-task:"+canonical_hash(legacy)
        row=self._db.execute("SELECT kind,request_hash,result FROM events WHERE receipt=?",(receipt,)).fetchone()
        if row is None:
            return None
        event=json.loads(row["result"])
        if (row["kind"]!="stage_task_publish"
                or row["request_hash"]!=canonical_hash({"kind":"stage_task_publish","request":legacy})
                or event.get("request")!=_clean(legacy)):
            raise ValueError("invalid legacy stage task retry event")
        return event

    def _publish_stage_task(self, context, signature, program, train_samples,
                            validation_samples, proof, passed, losses, require_active=(), *,
                            prior_exposures=None, worlds=()):
        """Internal stage-task admission. Projection replay is performed before
        this boundary; one transaction registers both splits and publishes.
        The versioned proof retains hashes and exact release IDs, not worlds.
        """
        content=self._content(context,signature,program,())
        train=self._sample_request(train_samples,"train")
        validation=self._sample_request(validation_samples,"validation")
        if (type(passed) is not bool or not isinstance(losses,dict)
                or set(losses)!={"mse","train_mse"} or not isinstance(signature,dict)
                or set(signature)!={"numeric_contract","stage","task_contract"}):
            raise ValueError("task requires exact versioned signature and explicit validation result")
        required=sorted(_text(rid,"required producer release") for rid in require_active)
        if len(set(required))!=len(required):
            raise ValueError("duplicate required producer")
        request={"content":content,"train":train,"validation":validation,
                 "proof":_clean(proof),"passed":passed,"losses":_clean(losses),
                 "require_active":required}
        if not _verify_stage_label_proof(signature,request["proof"],train,validation):
            raise ValueError("new stage task admission requires logical label evidence")
        for role,samples in (("train",train_samples),("validation",validation_samples)):
            for sample,label in zip(samples,request["proof"][role]["labels"],strict=True):
                payload=sample["payload"]
                if (not isinstance(payload,dict) or
                        any(payload.get(k)!=label[k] for k in ("query_id","outcome_id","query_hash","outcome_hash"))
                        or payload.get("outcome_time")!=label["identity"]["target_time"]):
                    raise ValueError("stage logical label proof differs from source projection")
        if prior_exposures is None and "discovery" in request["proof"]:
            raise ValueError("discovery admission requires its actual original exposure roles")
        if prior_exposures is not None:
            if not isinstance(prior_exposures,dict) or set(prior_exposures)!=set(SPLITS):
                raise ValueError("explicit prior discovery exposure roles required")
            request["prior_exposures"]={role:self._sample_request(prior_exposures[role],role)
                                        if prior_exposures[role] else [] for role in SPLITS}
            self._verify_discovery_admission(request)
            fresh={r["episode"] for r in validation}
            fresh_raw={label[key] for label in request["proof"]["validation"]["labels"]
                       for key in ("query_id","outcome_id")}
            if any(r["episode"] in fresh or r["sample_id"] in fresh_raw
                   for refs in request["prior_exposures"].values() for r in refs):
                raise ValueError("fresh stage admission evidence overlaps original discovery exposure")
        receipt="stage-task:"+canonical_hash(request)
        # Exact historical retry remains idempotent without rewriting receipts.
        legacy=self._legacy_stage_task_retry(request,train_samples,validation_samples) if prior_exposures is None else None
        if legacy is not None:
            return legacy

        def write():
            # All sample intake and publishing roll back together if a required
            # previously replayed producer was replaced or a role is invalid.
            if prior_exposures is not None:
                self._check_new_discovery_session(request)
            self._check_stage_task_exposure(request)
            if prior_exposures is not None:
                if self._active_row(context,canonical_hash(signature)) is not None:
                    raise ValueError("discovery admission cannot replace an existing active task release")
                for role,refs in request["prior_exposures"].items():
                    if refs:
                        self._insert_samples(refs,role)
            existing=self._db.execute("SELECT * FROM capabilities WHERE id=?",
                                      (canonical_hash(content),)).fetchone()
            if existing is not None and existing["status"]=="active":
                prior=self._record(existing)
                self.verify_stage_task_release(prior["id"],prior["evidence"])
            self._insert_samples(train,"train")
            self._insert_samples(validation,"validation")
            self._record_facts(proof["source"],(o.to_record() for w in worlds for o in w.observations))
            evidence={"passed":passed,"validation":[{k:r[k] for k in ("source","episode","sample_id")}
                for r in validation],"stage_task_receipt":receipt,**losses}
            examples = tuple([(r["payload"]["features"], r["payload"]["target"]) for r in group]
                             for group in (train_samples,validation_samples))
            from .stage_tasks import _check_unique_binding
            supersedes = proof.get("supersedes")
            _check_unique_binding(self, content, supersedes)
            if supersedes is not None:
                from .stage_tasks import _check_migration
                _check_migration(self, supersedes, content, proof["source"])
            release=self._publish_content(content,evidence,required,examples)
            if (supersedes is not None and passed and release["status"]=="active"
                    and release.get("validation_passed",True)):
                self._db.execute("UPDATE capabilities SET status='retired' WHERE id=?", (supersedes,))
            return {"release":release,"request":request}

        return self._mutate("stage_task_publish",receipt,request,write)

    def _verify_discovery_admission(self,request):
        """Bind the extra original exposure reservations to one task event."""
        prior=request["prior_exposures"]
        proof=request["proof"]
        discovery=proof.get("discovery")
        if (not isinstance(prior,dict) or set(prior)!=set(SPLITS)
                or not isinstance(discovery,dict)
                or discovery.get("prior_roles_digest")!=canonical_hash(prior)
                or discovery.get("program_hash")!=canonical_hash(request["content"]["program"])
                or any(not isinstance(refs,list) or any(r["source"]!=proof["source"] for r in refs)
                       for refs in prior.values())):
            raise ValueError("discovery admission proof does not bind the actual program and exposure roles")
        if "offline" in discovery:
            key = canonical_hash(discovery["offline"])
            confirmation = discovery["original_confirmation"]
            numeric = request["content"]["signature"]["numeric_contract"]
            task = request["content"]["signature"]["task_contract"]
            errors = discovery["max_absolute_errors"]
            passed = all(type(x) in (int, float) and 0 <= x <= 1e-8 for x in request["losses"].values())
            passed = passed and all(type(errors[k]) in (int, float) and 0 <= errors[k] <= 1e-4
                                    for k in ("train","validation"))
            if (confirmation.get("confirmed") is not True or key != discovery["contract_id"]
                    or task["meaning"] != "offline."+key or numeric["target"] != "estimate."+key
                    or task["timing"]["horizon"] != 1 or passed != request["passed"]
                    or not all(prior.values())):
                raise ValueError("invalid replayed offline discovery admission")
            return
        confirmation=discovery.get("original_confirmation")
        limits=discovery.get("limits")
        errors=discovery.get("max_absolute_errors")
        if (not isinstance(confirmation,dict) or confirmation.get("contract_id")!=discovery.get("contract_id")
                or type(confirmation.get("effective_discovery")) is not bool
                or (confirmation["effective_discovery"] and confirmation.get("admission")!="admitted")
                or not isinstance(limits,dict) or set(limits)!={"max_mse","max_abs_error"}
                or not isinstance(errors,dict) or set(errors)!={"train","validation"}):
            raise ValueError("invalid discovery confirmation or task tolerance proof")
        def finite_nonnegative(value):
            return type(value) in (int,float) and math.isfinite(value) and value>=0
        if (not finite_nonnegative(limits["max_mse"]) or limits["max_mse"]>1e-8
                or not finite_nonnegative(limits["max_abs_error"])):
            raise ValueError("discovery cannot relax the existing stage accuracy gate")
        scores=request["losses"]
        meets=(all(finite_nonnegative(v) and v<=limits["max_mse"] for v in scores.values())
               and all(finite_nonnegative(v) and v<=limits["max_abs_error"] for v in errors.values()))
        if request["passed"]!=(confirmation["effective_discovery"] and meets):
            raise ValueError("discovery confirmation and fresh stage validation do not support this admission")
        if (discovery.get("evaluation_exposures")!={role:len(prior[role]) for role in ("validation","blind")}
                or type(discovery.get("paid_learning_receipts")) is not int
                or type(discovery.get("unqueried_public_offers")) is not int
                or discovery["paid_learning_receipts"]<len(request["train"])
                or discovery["unqueried_public_offers"]<0
                or discovery["paid_learning_receipts"]+discovery["unqueried_public_offers"]!=
                       len(request["train"])+len(prior["train"])):
            raise ValueError("discovery evidence counts differ from original exposure manifest")

    def verify_stage_task_release(self, release_id, evidence):
        """Verify the versioned task's actual admission event and data roles.

        A hand-authored task signature and a generic passed Memory claim are
        insufficient. Evidence is still based on caller-supplied source facts.
        No raw query world, labels, or solver is reconstructed by this ledger.
        """
        receipt=evidence.get("stage_task_receipt") if isinstance(evidence,dict) else None
        if not isinstance(receipt,str) or not receipt.startswith("stage-task:"):
            raise ValueError("task release has no verified stage-task admission")
        row=self._db.execute("""SELECT kind,request_hash,result FROM events
            WHERE receipt=?""",(receipt,)).fetchone()
        if row is None or row["kind"]!="stage_task_publish":
            raise ValueError("task release lacks a real stage-task admission event")
        event=json.loads(row["result"])
        req=event.get("request") if isinstance(event,dict) else None
        if (not isinstance(req,dict) or set(req) not in (
                {"content","train","validation","proof","passed","losses","require_active"},
                {"content","train","validation","proof","passed","losses","require_active","prior_exposures"})
                or not isinstance(event.get("release"),dict)
                or canonical_hash({"kind":"stage_task_publish","request":req})!=row["request_hash"]
                or receipt!="stage-task:"+canonical_hash(req)
                or canonical_hash(req["content"])!=release_id or event["release"]["id"]!=release_id
                or req["passed"] is not True):
            raise ValueError("task admission event identity or result mismatch")
        if "discovery" in req["proof"] and "prior_exposures" not in req:
            raise ValueError("discovery admission lacks retained original exposures")
        if "prior_exposures" in req:
            self._verify_discovery_admission(req)
            for role,refs in req["prior_exposures"].items():
                for ref in refs:
                    stored=self._db.execute("""SELECT episode,split,payload_hash FROM samples
                        WHERE source=? AND sample_id=?""",(ref["source"],ref["sample_id"])).fetchone()
                    if stored is None or tuple(stored)!=(ref["episode"],role,ref["payload_hash"]):
                        raise ValueError("discovery prior exposure role or payload hash mismatch")
        # Ensure exact validation claim owners and actual recorded split hashes.
        proof=req["proof"]
        if not isinstance(proof,dict) or not isinstance(proof.get("source"),str):
            raise ValueError("invalid task admission provenance")
        for role in ("train","validation"):
            part=proof.get(role)
            refs=req[role]
            if (not isinstance(part,dict) or not isinstance(refs,list) or not refs
                    or part.get("count")!=len(refs)
                    or part.get("projection_digest")!=canonical_hash(refs)
                    or any(r["source"]!=proof["source"] for r in refs)):
                raise ValueError("task admission projection evidence does not match recorded split")
        _verify_stage_label_proof(req["content"]["signature"],proof,req["train"],req["validation"])
        if any(evidence.get(k)!=v for k,v in req["losses"].items()):
            raise ValueError("task admission scores differ from verified receipt")
        self._verify_training_samples(req["train"])
        validation=[{k:r[k] for k in ("source","episode","sample_id")} for r in req["validation"]]
        if validation!=evidence.get("validation"):
            raise ValueError("task admission validation evidence mismatch")
        self.verify_validation_claims(release_id,evidence)
        for ref in req["validation"]:
            stored=self._db.execute("""SELECT episode,split,payload_hash FROM samples
                WHERE source=? AND sample_id=?""",(ref["source"],ref["sample_id"])).fetchone()
            if stored is None or tuple(stored)!=(ref["episode"],"validation",ref["payload_hash"]):
                raise ValueError("task admission validation payload hash mismatch")
        return req["proof"],tuple(req["require_active"])

    def retire(self, capability_id, receipt):
        """Remove an active route without invalidating its immutable dependencies."""
        def write():
            if self.get(capability_id)["status"] != "active":
                raise ValueError("only active versions can be retired")
            self._db.execute("UPDATE capabilities SET status='retired' WHERE id=?", (capability_id,))
            return self.get(capability_id)

        return self._mutate("retire", receipt, {"id": capability_id}, write)

    def quarantine(self, capability_id, receipt):
        """Invalidate a version only after all nonquarantined dependents are handled."""
        def write():
            if self.get(capability_id)["status"] == "quarantined":
                raise ValueError("already quarantined")
            dependent = self._db.execute("""SELECT 1 FROM dependencies d JOIN capabilities c
                ON d.capability_id=c.id WHERE d.parent_id=? AND c.status!='quarantined' LIMIT 1""",
                                        (capability_id,)).fetchone()
            if dependent:
                raise ValueError("quarantine blocked by retained dependent; invalidate dependents first")
            self._db.execute("UPDATE capabilities SET status='quarantined' WHERE id=?", (capability_id,))
            return self.get(capability_id)

        return self._mutate("quarantine", receipt, {"id": capability_id}, write)

    def rollback(self, context, signature, receipt):
        """Restore the previous activation for a route; exposure/evidence remain spent."""
        context, sig_key = _text(context, "context"), canonical_hash(signature)

        def write():
            previous = self._db.execute("""SELECT seq,previous_id FROM activations
                WHERE context=? AND sig_key=? AND popped=0 ORDER BY seq DESC LIMIT 1""",
                                        (context, sig_key)).fetchone()
            if previous is None:
                raise ValueError("no previous activation")
            key = previous["previous_id"]
            if key is not None:
                record = self.get(key)
                if record["status"] not in VALIDATED:
                    raise ValueError("previous version is not valid")
                self._check_restorable(record)
                self._check_dependencies(record["dependencies"])
            row = self._active_row(context, sig_key)
            if row is not None:
                self._db.execute("UPDATE capabilities SET status='retired' WHERE id=?", (row["id"],))
            if key is not None:
                self._db.execute("UPDATE capabilities SET status='active' WHERE id=?", (key,))
            self._db.execute("UPDATE activations SET popped=1 WHERE seq=?", (previous["seq"],))
            return {"id": key, "status": "active" if key is not None else "empty"}

        return self._mutate("rollback", receipt, {"context": context, "signature": signature}, write)

    def status(self):
        """Count retained records, exposure by split, claims and immutable byte budget."""
        # Multi-query status is one snapshot even when other writers are active.
        own_snapshot = not self._db.in_transaction
        if own_snapshot:
            self._db.execute("BEGIN")
        try:
            counts = {state: 0 for state in STATES}
            counts.update(dict(self._db.execute("SELECT status,count(*) FROM capabilities GROUP BY status")))
            splits = {split: 0 for split in SPLITS}
            splits.update(dict(self._db.execute("SELECT split,count(*) FROM samples GROUP BY split")))
            charged = self._setting("charged_bytes")
            return {"schema": SCHEMA, "capabilities": sum(counts.values()), "states": counts,
                    "samples": sum(splits.values()), "splits": splits,
                    "validation_claims": self._db.execute("SELECT count(*) FROM validation_claims").fetchone()[0],
                    "revision": self._db.execute("SELECT coalesce(max(seq),0) FROM events").fetchone()[0],
                    "charged_bytes": charged, "over_capacity": charged > self._limits["max_bytes"],
                    **self._limits}
        finally:
            if own_snapshot:
                self._db.execute("COMMIT")
