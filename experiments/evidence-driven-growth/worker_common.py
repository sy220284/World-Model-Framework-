"""Worker-side typed bindings, with no access to blind labels or corpus formulas."""
import json
import math
from pathlib import Path
from time import perf_counter,process_time
from ywm_research.world import Observation,Value,World
from ywm_research.backends import NumericContract
from ywm_research.memory import canonical_hash
from ywm_research.structure import Expr,Capability,ProgramWitness,ValidationExample

ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/"protocol.json").read_text())
RULES=json.loads((ROOT/"binding_rules.json").read_text())

def start():
    return perf_counter(),process_time()

def elapsed(t):
    return {"wall_seconds":perf_counter()-t[0],"cpu_seconds":process_time()-t[1]}

def contract_for(task):
    return NumericContract(task["domain"],tuple((x["name"],x["unit"]) for x in task["features"]),
                           task["target"]["name"],task["target"]["unit"])

def data(rows):
    return tuple(r["features"] for r in rows),tuple(r["target"] for r in rows)

def by_ids(rows):return tuple(r["sample_id"] for r in rows)

def assert_blind_input(rows):
    if not rows or any(set(r)!={"sample_id","episode","features"} for r in rows):
        raise ValueError("blind payload must contain observation inputs only")

def refs(expr):
    return {expr.name} if expr.kind=="call" else set().union(*(refs(a) for a in expr.args))

def calls(expr):
    if expr.kind=="call":yield expr
    for arg in expr.args:yield from calls(arg)

def closure(expr,library):
    seen=set()
    def visit(e):
        for name in refs(e):
            if name not in seen:
                seen.add(name);visit(library[name].expr)
    visit(expr)
    return seen

def expand(expr,library):
    def sub(node,bindings):
        if node.kind=="var":return bindings.get(node.name,node)
        if node.args:return Expr(node.kind,name=node.name,args=tuple(sub(x,bindings) for x in node.args))
        return node
    if expr.kind=="call":
        cap=library[expr.name]
        return expand(sub(cap.expr,dict(zip(cap.params,expr.args,strict=True))),library)
    if expr.args:return Expr(expr.kind,name=expr.name,args=tuple(expand(x,library) for x in expr.args))
    return expr

def used_vars(expr):
    if expr.kind=="var":return {expr.name}
    return set().union(*(used_vars(a) for a in expr.args))

def witness(task,cap,lib,*,inline):
    tr=task["splits"]["train"];va=task["splits"]["validation"]
    expr=expand(cap.expr,lib) if inline else cap.expr
    which=used_vars(expr)
    train_sig=set()
    for r in tr:
        train_sig.add(ValidationExample.from_row(r["features"],r["target"]).signature)
        if which:
            train_sig.add(ValidationExample.from_row({k:r["features"][k] for k in which},r["target"]).signature)
    examples=tuple(ValidationExample.from_row(r["features"],r["target"]) for r in va)
    result=ProgramWitness(task["task_id"],task["family"],expr,examples,tuple(sorted(train_sig)))
    result.verify({} if inline else lib)
    if inline:
        for r in va:
            a=cap.evaluate(tuple(r["features"][p] for p in cap.params),lib)
            b=expr.evaluate(r["features"])
            if not math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-9):
                raise ValueError("validated full program differed from structural expansion")
    return result

def predictions(cap,lib,blind_rows):
    assert_blind_input(blind_rows)
    out=[]
    for r in blind_rows:
        try:
            y=cap.evaluate(tuple(r["features"][p] for p in cap.params),lib)
            out.append(y if math.isfinite(y) else None)
        except (ValueError,ArithmeticError,KeyError):
            out.append(None)
    return out

def world_for(domain,rows,unit_by_name,*,target=None,target_unit=None,outcome_key="target",time=0,overrides=None):
    records=[]
    for r in rows:
        fields={name:Value("number",val,unit_by_name[name]) if val is not None else Value("unknown",unit=unit_by_name[name])
                for name,val in r["features"].items()}
        if target is not None:
            fields[target]=Value("number",r[outcome_key],target_unit)
        if overrides:fields=overrides(r,fields)
        records.append(Observation(r["sample_id"],r["episode"],domain,r["episode"],time,fields))
    return World(domain,tuple(records))

def register(memory,source,rows,split,receipt):
    if split=="blind":assert_blind_input(rows)
    samples=[{"source":source,"episode":r["episode"],"sample_id":r["sample_id"],"payload":r} for r in rows]
    memory.record_samples(samples,split,receipt)
    return [{k:x[k] for k in ("source","episode","sample_id")} for x in samples]
