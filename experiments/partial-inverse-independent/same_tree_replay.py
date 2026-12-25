"""Replay C against its exact published equal-tree source, not its historical identity."""
import argparse,hashlib,json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
ORIGINAL_HEAD="9c753283520e9e69a97da7e7fbed603867fed365"
PUBLISHED_HEAD="bbb8998a6b4db85d3a019a47c5ad908bab6f61b1"
EXACT_TREE="994e09f1aa0d36b9aa97c5fad64a2d9b9cdb7f6a"
MANIFEST_SHA="1666cfabce073228cd241f0e7fd503230492b8fc73cca1e7ad0b079fe9a91c67"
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
    path=ROOT/"frozen-manifest-c.json"
    if sha(path)!=MANIFEST_SHA:raise ValueError("historical C manifest changed")
    m=json.loads(path.read_text())
    if (m["implementation_head"]!=ORIGINAL_HEAD or m["implementation_tree"]!=EXACT_TREE
        or m["published_equal_tree_commit"]!=PUBLISHED_HEAD or sha(ROOT/"evaluator_c.py")!=m["files"]["evaluator_c.py"]):
        raise ValueError("historical frozen C source binding or evaluator changed")
    return {"mode":"same_frozen_source_tree_rerun",**inspect_source(repo,PUBLISHED_HEAD,EXACT_TREE),
            "historical_frozen_commit":ORIGINAL_HEAD,"historical_frozen_tree":EXACT_TREE,
            "manifest_sha256":MANIFEST_SHA,"unchanged_evaluator_sha256":m["files"]["evaluator_c.py"],
            "identity_adapter_sha256":sha(Path(__file__).resolve())}
def write_new(path,value):
    with path.open("x",encoding="utf8") as f:f.write(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
def replay(repo,out):
    repo,out=Path(repo).resolve(),Path(out).resolve()
    actual=identity(repo)
    if out.exists():raise FileExistsError(out)
    native_dir=out.parent/(out.stem+"-native");native_dir.mkdir()
    write_new(native_dir/"execution-identity.json",actual);native=native_dir/"native-c-report.json"
    import evaluator_c
    original_check=evaluator_c.source_check
    def same_tree_check(path,head,tree):
        if Path(path).resolve()!=repo or head!=ORIGINAL_HEAD or tree!=EXACT_TREE:
            raise ValueError("unexpected frozen source reference")
        if identity(repo)!=actual:raise ValueError("published actual execution identity changed")
    evaluator_c.source_check=same_tree_check
    try:evaluator_c.execute(repo,ORIGINAL_HEAD,EXACT_TREE,native)
    finally:evaluator_c.source_check=original_check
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
