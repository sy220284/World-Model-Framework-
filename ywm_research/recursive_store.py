"""Append-only, replay-verified generations. This ledger is distinct from task releases."""

import json
import sqlite3
from contextlib import closing
from .joint_transfer import TransferStudy
from .memory import canonical_hash


def _run(study, request):
    tasks = request["tasks"]
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= 32:
        raise ValueError("one to 32 generation tasks required")
    for source, family, train, valid in tasks:
        if any(
            not isinstance(v, str) or not v.strip() or v != v.strip()
            for v in (source, family)
        ):
            raise ValueError("explicit task and family identities required")
        if not train or not valid:
            raise ValueError("missing independent examples")
    # Old receipts nominated no extra donors. Replay the same nomination
    # set while still accumulating their validated witnesses for future use.
    shared = study.shared
    donors = request.get("donors", [])
    if "donors" in request and donors != study.donors():
        raise ValueError("mismatched frozen transfer donors")
    if request["domain"] is None:
        if request["schema"] is not None:
            raise ValueError("domain required for schema transfer")
        rows = study.generation(tasks, budget=request["budget"], donors=donors)
    else:
        rows = study.domain(
            request["domain"], request["schema"], tasks, budget=request["budget"], donors=donors
        )
    reports = []
    for row, (_, _, train, valid) in zip(rows, tasks, strict=True):
        cap = row["capability"]
        predictions = {}
        if cap:
            for split, examples in (("train", train), ("validation", valid)):
                predictions[split] = [cap.expr.evaluate(x) for x, _ in examples]
        reports.append(
            dict(
                row, capability=cap.to_json() if cap else None, predictions=predictions
            )
        )

    def lineage(modules):
        return [
            dict(
                program=m.capability.to_json(),
                id=m.capability.id,
                families=sorted(m.families),
                sources=sorted(m.sources),
            )
            for m in modules
        ]

    return dict(
        reports=reports,
        primary=lineage(study.modules),
        supplement=lineage(study.supplement),
        **({"shared_sources": lineage(shared)} if donors and shared else {}),
    )


def resume(db):
    study = None
    previous = None
    for expected, (seq, body, digest) in enumerate(
        db.execute("SELECT seq, body, digest FROM recursive_generations ORDER BY seq"),
        1,
    ):
        item = json.loads(body)
        if (
            not isinstance(item, dict)
            or set(item) != {"previous", "names", "request", "result"}
            or seq != expected
            or item["previous"] != previous
            or canonical_hash(item) != digest
        ):
            raise ValueError("invalid generation chain")
        if study is None:
            study = TransferStudy(item["names"], mode="recursive")
        if tuple(item["names"]) != study.names or canonical_hash(
            _run(study, item["request"])
        ) != canonical_hash(item["result"]):
            raise ValueError("generation witnesses no longer reproduce")
        previous = digest
    return study, previous


def advance(path, tasks, *, names, budget=96, domain=None, schema=None, expected=None):
    """Require a pinned head after creation. All persistent programs must replay."""
    if type(budget) != int or not 8 <= budget <= 512:
        raise ValueError("invalid search budget")
    request = dict(tasks=list(tasks), budget=budget, domain=domain, schema=schema)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS recursive_generations(seq INTEGER PRIMARY KEY, body TEXT NOT NULL, digest TEXT NOT NULL UNIQUE)"
        )
        study, previous = resume(db)
        if previous != expected:
            raise ValueError("wrong previous generation digest")
        if study is None:
            study = TransferStudy(names, mode="recursive")
        if tuple(sorted(names)) != study.names:
            raise ValueError("wrong initial interface")
        if study.donors():
            request["donors"] = study.donors()
        result = _run(study, request)
        item = dict(
            previous=previous, names=study.names, request=request, result=result
        )
        digest = canonical_hash(item)
        body = json.dumps(item, sort_keys=True, allow_nan=False)
        if len(body.encode()) > 16 * 1024 * 1024:
            raise ValueError("generation exceeds retention budget")
        seq = db.execute(
            "INSERT INTO recursive_generations(body,digest) VALUES(?,?)", (body, digest)
        ).lastrowid
        return dict(generation=seq, digest=digest, **result)
