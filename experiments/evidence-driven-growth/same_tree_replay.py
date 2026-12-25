"""Independent published equal-tree reproduction, not a historical re-execution."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
ORIGINAL_HEAD="9a7c3d858176fff919034a200b801d009cc59c58"
PUBLISHED_HEAD="72c9314b5b968dbf3b3d9b807dc9fd182dd20493"
EXACT_TREE="bc2381876d5e285f84f342ff6b5dade4afbe83db"
MANIFEST_SHA="8712f9c008a20b3061e49a2844f8dc9093e9d63d20abc8ba5b478a6d429a7e7f"

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def git(repo,*args):return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()

def inspect_source(repo,expected_head,expected_tree):
    repo=Path(repo).resolve()
    if Path(git(repo,"rev-parse","--show-toplevel")).resolve()!=repo:raise ValueError("source checkout root required")
    actual,tree=git(repo,"rev-parse","HEAD"),git(repo,"rev-parse","HEAD^{tree}")
    if actual!=expected_head:raise ValueError("not the declared execution commit")
    if tree!=expected_tree:raise ValueError("not the frozen source tree")
    if git(repo,"status","--porcelain","--untracked-files=all"):raise ValueError("source checkout must be clean")
    return {"actual_execution_commit":actual,"actual_execution_tree":tree}

def identity(repo):
    path=ROOT/"frozen_manifest.json"
    if sha(path)!=MANIFEST_SHA:raise ValueError("historical frozen manifest changed")
    manifest=json.loads(path.read_text())
    if (manifest["implementation_head"]!=ORIGINAL_HEAD or manifest["implementation_tree"]!=EXACT_TREE
        or manifest["published_equal_tree_commit"]!=PUBLISHED_HEAD
        or sha(ROOT/"evaluator.py")!=manifest["files"]["evaluator.py"]):
        raise ValueError("historical source binding or frozen evaluator changed")
    return {"mode":"same_frozen_source_tree_rerun",**inspect_source(repo,PUBLISHED_HEAD,EXACT_TREE),
            "historical_frozen_commit":ORIGINAL_HEAD,"historical_frozen_tree":EXACT_TREE,
            "manifest_sha256":MANIFEST_SHA,"unchanged_evaluator_sha256":manifest["files"]["evaluator.py"],
            "identity_adapter_sha256":sha(Path(__file__).resolve())}

def write_new(path,value):
    with path.open("x",encoding="utf8") as f:f.write(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")

def replay(repo,out):
    repo,out=Path(repo).resolve(),Path(out).resolve()
    actual=identity(repo)
    if out.exists():raise FileExistsError(out)
    native_dir=out.parent/(out.stem+"-native");native_dir.mkdir()
    write_new(native_dir/"execution-identity.json",actual)
    native=native_dir/"native-report.json"
    import evaluator
    check=evaluator.source_check
    # Only the historical Git identity check changes. Exact published commit,
    # exact source tree and clean checkout are rechecked before every worker,
    # after execution, and on entry. The frozen runner/metrics are untouched.
    def same_tree_check(path,frozen_head,frozen_tree):
        if Path(path).resolve()!=repo or frozen_head!=ORIGINAL_HEAD or frozen_tree!=EXACT_TREE:
            raise ValueError("frozen source reference changed")
        if identity(repo)!=actual:raise ValueError("actual same-tree execution identity changed")
    evaluator.source_check=same_tree_check
    try:evaluator.execute(repo,ORIGINAL_HEAD,EXACT_TREE,native)
    finally:evaluator.source_check=check
    if identity(repo)!=actual:raise ValueError("execution identity changed after validation")
    result=json.loads(native.read_text())
    if result["implementation_head"]!=ORIGINAL_HEAD or result["implementation_tree"]!=EXACT_TREE:
        raise ValueError("unexpected frozen-reference result")
    result["implementation_head"]=actual["actual_execution_commit"]
    result["execution_identity"]={**actual,"native_result_sha256":sha(native),
        "native_result_note":"Native report keeps the original protocol reference; this outer report identifies the actual published equal-tree execution."}
    write_new(out,result)
    return {"same_tree_report":str(out),"sha256":sha(out),**actual}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True);p.add_argument("--out",type=Path)
    p.add_argument("--check-only",action="store_true")
    a=p.parse_args()
    if a.check_only:
        if a.out:p.error("--check-only does not write a report")
        r=identity(a.repo)
    else:
        if a.out is None:p.error("--out required")
        r=replay(a.repo,a.out)
    print(json.dumps(r,sort_keys=True,ensure_ascii=False,indent=2))
