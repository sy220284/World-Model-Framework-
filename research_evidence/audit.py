"""Read-only audit of published numerical research summaries.

No runtime imports, training, network access, or execution of source records.
"""
import argparse
from datetime import date
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import zlib

SHA = re.compile(r"[0-9a-f]{40}")
ID = re.compile(r"[a-z0-9][a-z0-9-]*")
OUTCOMES = {
    "reported_pass", "reported_negative", "cost_gate_not_met",
    "threshold_not_met", "no_gain", "historical_replay",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_json_object(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON object key: {key}")
        obj[key] = value
    return obj


def reject_nonfinite_constant(token):
    raise ValueError(f"nonfinite JSON number: {token}")


def finite_json_float(token):
    value = float(token)
    require(math.isfinite(value), f"nonfinite JSON number: {token}")
    return value


def load_json(text):
    return json.loads(text, object_pairs_hook=unique_json_object,
                      parse_constant=reject_nonfinite_constant,
                      parse_float=finite_json_float)


def unique_id(row, seen, kind):
    value = row.get("id")
    require(isinstance(value, str) and ID.fullmatch(value), f"invalid {kind} ID")
    require(value not in seen, f"duplicate {kind}: {value}")
    seen.add(value)
    return value


def finite_number(value):
    return type(value) in (int, float) and (type(value) is int or math.isfinite(value))


def check_measurement(value, label):
    if value is None or finite_number(value):
        return
    if isinstance(value, list) and len(value) == 2:
        a, b = value
        require(type(a) is int and type(b) is int and 0 <= a <= b and b > 0,
                f"{label}: invalid fraction")
        return
    raise ValueError(f"{label}: invalid measurement")


def _validate_sources(data):
    source_ids = set()
    source_paths = {}
    locations = set()
    sources = data.get("sources")
    require(isinstance(sources, list) and sources, "missing sources")
    for source in sources:
        require(isinstance(source, dict), "invalid source")
        sid = unique_id(source, source_ids, "source")
        for key in ("ref", "blob"):
            require(isinstance(source.get(key), str) and SHA.fullmatch(source[key]),
                    f"{sid}: invalid {key}")
        path = source.get("path")
        require(isinstance(path, str) and path and not path.startswith("/")
                and "\\" not in path and ".." not in PurePosixPath(path).parts
                and path == PurePosixPath(path).as_posix()
                and path.endswith((".md", ".json.gz")), f"{sid}: invalid source path")
        location = (source["ref"], path)
        require(location not in locations, f"{sid}: duplicate source location")
        locations.add(location)
        source_paths[sid] = path
    checked = data.get("source_check")
    require(isinstance(checked, dict) and type(checked.get("matched_sources")) is int
            and checked["matched_sources"] == len(source_ids), "missing source check metadata")
    for key in ("checked_at", "method"):
        require(isinstance(checked.get(key), str) and checked[key].strip(),
                f"missing source check {key}")
    raw_date = checked["checked_at"]
    require(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", raw_date),
            "invalid source check date")
    try:
        date.fromisoformat(raw_date)
    except ValueError as exc:
        raise ValueError("invalid source check date") from exc
    return source_paths


def _validate_comparison(row, source_paths, ids):
    require(isinstance(row, dict), "invalid comparison")
    rid = unique_id(row, ids, "comparison")
    require(isinstance(row.get("source"), str) and row["source"] in source_paths,
            f"{rid}: unknown source")
    require(row.get("evidence_kind") in ("reported_summary", "archive_recount")
            and isinstance(row.get("scope"), str) and row["scope"].strip(),
            f"{rid}: missing evidence scope")
    require(isinstance(row.get("reported_outcome"), str)
            and row["reported_outcome"] in OUTCOMES, f"{rid}: invalid outcome")
    require((row["evidence_kind"] == "archive_recount") ==
            source_paths[row["source"]].endswith(".json.gz"), f"{rid}: wrong source type")
    require(isinstance(row.get("qualification"), str) and row["qualification"].strip(),
            f"{rid}: missing qualification")
    cost = row.get("reported_cost")
    require(cost is None or (isinstance(cost, dict)
            and isinstance(cost.get("metric"), str) and cost["metric"].strip()
            and finite_number(cost.get("value"))), f"{rid}: invalid reported cost")
    if cost is not None and cost["metric"] in ("cpu_seconds", "wall_seconds"):
        require(cost["value"] >= 0, f"{rid}: negative duration")
    keys = ("total", "baseline", "candidate", "gained", "lost")
    require(all(type(row.get(k)) is int and row[k] >= 0 for k in keys),
            f"{rid}: invalid counts")
    n, b, c, g, l = (row[k] for k in keys)
    require(n > 0 and b <= n and c <= n
            and g <= n - b and l <= b and c == b + g - l,
            f"{rid}: inconsistent paired margins")
    return {**row, "net": g - l}


def _validate_observation(row, source_paths, ids):
    require(isinstance(row, dict), "invalid observation")
    rid = unique_id(row, ids, "record")
    require(isinstance(row.get("source"), str) and row["source"] in source_paths,
            f"{rid}: unknown source")
    require(row.get("evidence_kind") == "reported_summary"
            and source_paths[row["source"]].endswith(".md"), f"{rid}: wrong evidence kind")
    for key in ("scope", "group", "label"):
        require(isinstance(row.get(key), str) and row[key].strip(),
                f"{rid}: missing {key}")
    metrics = row.get("metrics")
    require(isinstance(metrics, dict) and metrics, f"{rid}: missing metrics")
    for key, value in metrics.items():
        require(isinstance(key, str) and key.strip(), f"{rid}: invalid measurement name")
        check_measurement(value, f"{rid}.{key}")
        if key in ("cpu_seconds", "wall_seconds") and value is not None:
            require(finite_number(value) and value >= 0, f"{rid}.{key}: invalid duration")
        if key in ("samples", "inventory_tasks", "knowledge_tasks") and value is not None:
            require(type(value) is int and value >= 0, f"{rid}.{key}: invalid count")
        if (key.endswith(("_nmse", "_nrmse")) or key == "max_absolute_error_upper_bound") and value is not None:
            require(finite_number(value) and value >= 0, f"{rid}.{key}: invalid error metric")


def validate(data):
    """Return separate per-comparison counts, never a cross-study total."""
    require(isinstance(data, dict) and type(data.get("schema_version")) is int
            and data["schema_version"] == 1, "unsupported schema")
    require(isinstance(data.get("baseline_commit"), str)
            and SHA.fullmatch(data["baseline_commit"]), "invalid baseline commit")
    require(isinstance(data.get("repository"), str)
            and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", data["repository"]),
            "invalid repository")
    source_paths = _validate_sources(data)
    ids = set()
    comparisons = data.get("comparisons")
    require(isinstance(comparisons, list) and comparisons, "missing comparisons")
    results = [_validate_comparison(row, source_paths, ids) for row in comparisons]
    observations = data.get("observations")
    require(isinstance(observations, list) and observations, "missing observations")
    for row in observations:
        _validate_observation(row, source_paths, ids)
    used_sources = {row["source"] for row in comparisons + observations}
    require(used_sources == set(source_paths), "unrepresented source")
    return {"sources": len(source_paths), "comparisons": results, "observations": observations,
            "verification": "record schema and summary arithmetic only; not a reproduction"}


def paired_counts(baseline, candidate):
    """Compare only boolean outcomes for exactly matching row identities."""
    require(bool(baseline) and baseline.keys() == candidate.keys(),
            "paired rows differ or are empty")
    require(all(type(v) is bool for v in baseline.values())
            and all(type(v) is bool for v in candidate.values()), "nonboolean outcome")
    return {"total": len(baseline), "baseline": sum(baseline.values()),
            "candidate": sum(candidate.values()),
            "gained": sum(not baseline[k] and candidate[k] for k in baseline),
            "lost": sum(baseline[k] and not candidate[k] for k in baseline)}


def _study_counts(study):
    arms = {"baseline": {}, "combined": {}}
    for run in study["records"]:
        if run["mode"] not in arms:
            continue
        rows = arms[run["mode"]]
        for i, generation in enumerate(run["records"][1:], 1):
            for j, row in enumerate(generation["group"]):
                key = (run["seed"], i, j)
                require(key not in rows, "duplicate paired row")
                rows[key] = row["passed"]
    return paired_counts(arms["baseline"], arms["combined"])


def recount_archive(raw, expected_blob):
    """Read frozen outcome flags; never deserialize executable objects or run code."""
    actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    require(actual == expected_blob, "archive blob mismatch")
    archive = load_json(gzip.decompress(raw))
    return {
        "cross-epoch-initial": _study_counts(archive),
        "cross-epoch-independent": _study_counts(archive["independent"]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path,
                        default=Path(__file__).with_name("evidence.json"))
    parser.add_argument("--archive", type=Path, help="optional frozen cross-epoch gzip data")
    args = parser.parse_args(argv)
    try:
        data = load_json(args.file.read_text(encoding="utf-8"))
        result = validate(data)
        if args.archive is not None:
            source = next(s for s in data["sources"] if s["id"] == "cross-epoch-archive")
            counts = recount_archive(args.archive.read_bytes(), source["blob"])
            expected = {r["id"]: {key: r[key] for key in
                                  ("total", "baseline", "candidate", "gained", "lost")}
                        for r in result["comparisons"]
                        if r["evidence_kind"] == "archive_recount"}
            require(counts == expected, "archive recount differs from registry")
            result["archive_recount_verified"] = counts
    except (ValueError, OSError, KeyError, TypeError, StopIteration, EOFError, RecursionError, zlib.error) as exc:
        print(f"audit error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
