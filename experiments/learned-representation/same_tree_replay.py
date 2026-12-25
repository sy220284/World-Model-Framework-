"""Re-run the unchanged frozen evaluator against the published equal-tree commit.

The original historical run has a local commit identity that differs from the
published GitHub commit. This entry is deliberately separate: it accepts only
the declared remote commit AND exact frozen tree in a clean checkout. It
replaces the frozen evaluator's Git identity check, not its corpus, fitting,
selection, scoring, resource collection, or decisions. Both execution IDs are
retained; this entry never edits the archived historical report or manifest.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
HISTORICAL_HEAD = "6f7986eeefed54e68cdc8a76e22908b4acbc33ad"
PUBLISHED_HEAD = "bde610b2c51d6ff1dd20125a3f72cecb49d17704"
EXACT_TREE = "e20461a172259b01ebcfbbe5e1bc48b5a32d5d06"
MANIFEST_SHA256 = "08282e0077eeb727dab3c49cd96b95fad497c4e235e01dad3b4c2f5929775040"


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_source(repo, expected_commit, expected_tree):
    """Check a real clean checkout. This helper also supports local test commits."""
    repo = Path(repo).resolve()
    if Path(_git(repo, "rev-parse", "--show-toplevel")).resolve() != repo:
        raise ValueError("source must be the checkout root")
    head = _git(repo, "rev-parse", "HEAD")
    tree = _git(repo, "rev-parse", "HEAD^{tree}")
    status = _git(repo, "status", "--porcelain", "--untracked-files=all")
    if head != expected_commit:
        raise ValueError("checkout is not the declared execution commit")
    if tree != expected_tree:
        raise ValueError("checkout source tree does not match the frozen tree")
    if status:
        raise ValueError("checkout must be clean")
    return {"actual_execution_commit":head, "actual_execution_tree":tree}


def check_published(repo):
    if _sha(ROOT / "frozen_manifest.json") != MANIFEST_SHA256:
        raise ValueError("historical manifest changed")
    manifest = json.loads((ROOT / "frozen_manifest.json").read_text())
    if (manifest["implementation_head"] != HISTORICAL_HEAD
            or manifest["implementation_tree"] != EXACT_TREE
            or _sha(ROOT / "evaluator.py") != manifest["files"]["evaluator.py"]):
        raise ValueError("historical evaluator or identity changed")
    actual = inspect_source(repo, PUBLISHED_HEAD, EXACT_TREE)
    return {
        "mode":"same_frozen_source_tree_rerun",
        **actual,
        "historical_frozen_commit":HISTORICAL_HEAD,
        "historical_frozen_tree":EXACT_TREE,
        "historical_manifest_sha256":MANIFEST_SHA256,
        "unchanged_evaluator_sha256":manifest["files"]["evaluator.py"],
        "identity_adapter_sha256":_sha(Path(__file__).resolve()),
        "identity_policy":"exact published commit + exact Git tree + clean checkout; "
                          "tree equivalence is verified instead of historical local commit ancestry",
    }


def _write_new(path, value):
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(value, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False) + "\n")


def run(repo, out):
    repo, out = Path(repo).resolve(), Path(out).resolve()
    identity = check_published(repo)
    if out.exists():
        raise FileExistsError(out)
    native_dir = out.parent / (out.stem + "-native")
    native_dir.mkdir()  # preserve all per-batch checkpoints, including on failure
    _write_new(native_dir / "execution-identity.json", identity)
    native = native_dir / "native-report.json"

    # This is the only adaptation to the original evaluator. Its frozen
    # manifest still binds HISTORICAL_HEAD; known equal-tree checking resolves
    # that reference to the published source, before/after and on every batch.
    # The native output therefore uses the original reference ID, not a claim
    # that the historical local commit was checked out in this new run.
    import evaluator
    original_check = evaluator.check_head
    def check_equivalent_tree(actual_repo, frozen_reference):
        if Path(actual_repo).resolve() != repo or frozen_reference != HISTORICAL_HEAD:
            raise ValueError("unexpected source binding in equal-tree rerun")
        if check_published(repo) != identity:
            raise ValueError("execution identity changed during equal-tree rerun")
    evaluator.check_head = check_equivalent_tree
    try:
        evaluator.execute(repo, HISTORICAL_HEAD, native)
    finally:
        evaluator.check_head = original_check

    if check_published(repo) != identity:
        raise ValueError("execution identity changed after equal-tree rerun")
    result = json.loads(native.read_text())
    if result["implementation_head"] != HISTORICAL_HEAD:
        raise ValueError("native result did not retain the frozen reference")
    result["implementation_head"] = identity["actual_execution_commit"]
    result["execution_identity"] = {
        **identity,
        "native_result_sha256":_sha(native),
        "native_result_note":"native-report.json keeps the original frozen-reference ID. "
                             "This outer report identifies the actual same-tree source execution.",
    }
    _write_new(out, result)
    return {"report":str(out), "sha256":_sha(out), **identity}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="clean checkout of the published source commit")
    parser.add_argument("--out", type=Path, help="new equal-tree rerun report, never the historical archive")
    parser.add_argument("--check-only", action="store_true", help="validate Git identity without running any model")
    args = parser.parse_args()
    if args.check_only:
        if args.out:
            parser.error("--check-only does not write a report")
        result = check_published(args.repo)
    else:
        if args.out is None:
            parser.error("--out is required for execution")
        result = run(args.repo, args.out)
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2))
