"""Read-only audit of published numerical research summaries.

No runtime imports, training, network access, or execution of source records.
"""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import sys

SHA = re.compile(r"[0-9a-f]{40}")
ID = re.compile(r"[a-z0-9][a-z0-9-]*")
OUTCOMES = {
    "reported_pass", "reported_negative", "cost_gate_not_met",
    "threshold_not_met", "no_gain", "historical_replay",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_id(row, seen, kind):
    value = row.get("id")
    require(isinstance(value, str) and ID.fullmatch(value), f"invalid {kind} ID")
    require(value not in seen, f"duplicate {kind}: {value}")
    seen.add(value)
    return value


def validate(data):
    """Return separate per-comparison counts, never a cross-study total."""
    require(isinstance(data, dict) and type(data.get("schema_version")) is int
            and data["schema_version"] == 1, "unsupported schema")
    require(isinstance(data.get("baseline_commit"), str)
            and SHA.fullmatch(data["baseline_commit"]), "invalid baseline commit")
    require(isinstance(data.get("repository"), str)
            and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", data["repository"]),
            "invalid repository")
    source_ids = set()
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
                and PurePosixPath(path).suffix == ".md", f"{sid}: invalid source path")
    ids = set()
    comparisons = data.get("comparisons")
    require(isinstance(comparisons, list) and comparisons, "missing comparisons")
    results = []
    for row in comparisons:
        require(isinstance(row, dict), "invalid comparison")
        rid = unique_id(row, ids, "comparison")
        require(isinstance(row.get("source"), str) and row["source"] in source_ids,
                f"{rid}: unknown source")
        require(row.get("evidence_kind") == "reported_summary"
                and isinstance(row.get("scope"), str) and row["scope"].strip(),
                f"{rid}: missing evidence scope")
        require(isinstance(row.get("reported_outcome"), str)
                and row["reported_outcome"] in OUTCOMES, f"{rid}: invalid outcome")
        keys = ("total", "baseline", "candidate", "gained", "lost")
        require(all(type(row.get(k)) is int and row[k] >= 0 for k in keys),
                f"{rid}: invalid counts")
        n, b, c, g, l = (row[k] for k in keys)
        require(n > 0 and b <= n and c <= n
                and g <= n - b and l <= b and c == b + g - l,
                f"{rid}: inconsistent paired margins")
        results.append({**row, "net": g - l})
    return {"sources": len(source_ids), "comparisons": results,
            "verification": "summary arithmetic only; not a reproduction"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path,
                        default=Path(__file__).with_name("evidence.json"))
    args = parser.parse_args(argv)
    try:
        result = validate(json.loads(args.file.read_text(encoding="utf-8")))
    except (ValueError, OSError) as exc:
        print(f"audit error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
