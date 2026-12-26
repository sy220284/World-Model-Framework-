"""Replay B against its exact published equal-tree source, not its historical identity."""
import argparse,hashlib,json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
ORIGINAL_HEAD="d2aea13123946595652a56ca80e9eb2782d62a61"
PUBLISHED_HEAD="b578a8a4b9bdb9b9badec1b8eae91d6c84e871ac"
EXACT_TREE="9063382a16f78bd113f8321808aa1307d10e7a64"
MANIFEST_SHA="65366d9d9a0f2427ba5b928609d8461a5834ebfb45e361b33e9e1b334c034b17"
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def git(repo,*args):return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
def inspect_source(repo,expected_head,expected_tree):
    repo=Path(repo).resolve()
    if Path(git(repo,"rev-parse","--show-toplevel")).resolve()!=repo:raise ValueError("source checkout root required")
    head,tree=git(repo,"rev-parse","HEAD"),git(repo,"rev-parse","HEAD^{tree}")
    if head!=expected_head:raise ValueError("not the declared execution commit")
    if tree!=expected_tree:raise ValueError("not the frozen source tree")
    if git(repo,"status","--porcelain","--untracked-files=all"):raise ValueError("source checkout must be clean")
    return {"actual_execution_commit":head,"actual_execution_tree":tree}
def identity(repo):
    path=ROOT/"frozen-manifest-b.json"
    if sha(path)!=MANIFEST_SHA:raise ValueError("historical B manifest changed")
    m=json.loads(path.read_text())
    if (m["implementation_head"]!=ORIGINAL_HEAD or m["implementation_tree"]!=EXACT_TREE
        or m["published_equal_tree_commit"]!=PUBLISHED_HEAD or sha(ROOT/"evaluator_b.py")!=m["files"]["evaluator_b.py"]):
        raise ValueError("historical frozen B source binding or evaluator changed")
    return {"mode":"same_frozen_source_tree_rerun",**inspect_source(repo,PUBLISHED_HEAD,EXACT_TREE),
            "historical_frozen_commit":ORIGINAL_HEAD,"historical_frozen_tree":EXACT_TREE,
            "manifest_sha256":MANIFEST_SHA,"unchanged_evaluator_sha256":m["files"]["evaluator_b.py"],
            "identity_adapter_sha256":sha(Path(__file__).resolve())}
def write_new(path,value):
    with path.open("x",encoding="utf8") as f:f.write(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
def replay(repo,out):
    repo,out=Path(repo).resolve(),Path(out).resolve()
    actual=identity(repo)
    if out.exists():raise FileExistsError(out)
    native_dir=out.parent/(out.stem+"-native");native_dir.mkdir()
    write_new(native_dir/"execution-identity.json",actual);native=native_dir/"native-b-report.json"
    import evaluator_b
    original_check=evaluator_b.source_check
    def same_tree_check(path,head,tree):
        if Path(path).resolve()!=repo or head!=ORIGINAL_HEAD or tree!=EXACT_TREE:
            raise ValueError("unexpected frozen source reference")
        if identity(repo)!=actual:raise ValueError("published actual execution identity changed")
    evaluator_b.source_check=same_tree_check
    try:evaluator_b.execute(repo,ORIGINAL_HEAD,EXACT_TREE,native)
    finally:evaluator_b.source_check=original_check
    if identity(repo)!=actual:raise ValueError("execution identity changed after run")
    result=json.loads(native.read_text())
    assert result["implementation_head"]==ORIGINAL_HEAD and result["implementation_tree"]==EXACT_TREE
    result["implementation_head"]=actual["actual_execution_commit"]
    result["execution_identity"]={**actual,"native_result_sha256":sha(native),
        "note":"Native report retains original protocol reference; outer report identifies actual published equal-tree execution."}
    write_new(out,result)
    return {"same_tree_report_sha256":sha(out),**actual}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--out",type=Path);p.add_argument("--check-only",action="store_true")
    a=p.parse_args()
    if a.check_only:
        if a.out:p.error("--check-only does not write")
        r=identity(a.repo)
    else:
        if a.out is None:p.error("--out required")
        r=replay(a.repo,a.out)
    print(json.dumps(r,ensure_ascii=False,sort_keys=True,indent=2))
