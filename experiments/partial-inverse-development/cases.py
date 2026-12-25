"""Predeclared public synthetic fixtures, not part of either search backend."""
import random
from ywm_research.structure import Expr

a,b,c,d,e,f=(Expr.var(k) for k in "abcdef")
z,o=Expr.const(0),Expr.const(1)
def op(name,*args):
    return Expr.call(name,*args)
def add(a,b): return op("add",a,b)
def sub(a,b): return op("sub",a,b)
def mul(a,b): return op("mul",a,b)
def div(a,b): return op("div",a,b)
def abs_(a): return op("abs",a)
def min_(a,b): return op("min",a,b)
def max_(a,b): return op("max",a,b)

# Same 12 cases and two seeds used in the preceding read-only diagnosis.
DEVELOPMENT=(
    ("inventory","remaining after two flows",max_(z,sub(add(a,b),add(c,d)))),
    ("inventory","capacity days plus safety reserve",add(mul(min_(a,b),max_(z,sub(c,d))),e)),
    ("inventory","normalized reconciliation",div(abs_(sub(add(a,b),add(c,d))),add(o,e))),
    ("inventory","two independent cap constraints",min_(max_(sub(a,b),z),max_(sub(c,d),z))),
    ("knowledge","normalized common-relation count",div(add(min_(a,b),c),add(o,abs_(sub(d,e))))),
    ("knowledge","two bounded link contributions",mul(max_(sub(a,b),z),min_(add(c,b),d))),
    ("knowledge","cross-relation imbalance",abs_(sub(mul(a,b),mul(c,d)))),
    ("knowledge","sum group capped by competing group",min_(add(max_(a,b),c),add(d,e))),
    ("puzzle","two-phase trigonometric combination",add(op("cos",mul(sub(a,b),add(c,d))),op("sin",mul(a,c)))),
    ("puzzle","saturation of distance and interaction",op("tanh",add(abs_(sub(a,b)),mul(c,d)))),
    ("puzzle","periodic mixed order statistics",op("sin",add(min_(a,b),max_(c,d)))),
    ("puzzle","stabilized signed interaction ratio",div(add(a,b),add(o,abs_(sub(mul(c,d),e)))))
)

# Public holdout frozen before implementation. Do not use these for tuning;
# unlike a third-party blind evaluation, the designer can see their mechanisms.
HOLDOUT=(
    ("inventory","competing stock flows less reserved units",sub(max_(add(a,b),sub(c,d)),min_(e,a))),
    ("knowledge","capped remaining links normalized by interaction",div(min_(max_(sub(a,b),z),c),add(o,mul(d,e)))),
    ("puzzle","product of bounded contrast terms",mul(max_(add(a,b),sub(c,d)),min_(abs_(sub(a,c)),add(o,abs_(e))))),
    ("puzzle","saturated difference of order statistics",op("tanh",sub(max_(a,b),min_(c,d))))
)
DEV_SEEDS=(24081,24082)
HOLDOUT_SEEDS=(35101,35102)
BUDGET=256
MAX_NODES=64
TRAIN_ROWS=96
VALIDATION_ROWS=32

def _walk(q):
    yield q
    for child in q.args:
        yield from _walk(child)

def data(case,seed,n=TRAIN_ROWS,v=VALIDATION_ROWS):
    domain,name,truth=case
    keys=sorted({q.name for q in _walk(truth) if q.kind=="var"})
    r=random.Random(seed)
    lo,hi=(-2.5,2.5) if domain=="puzzle" else (0.,10.)
    rows=[{k:r.uniform(lo,hi) for k in keys} for _ in range(n)]
    validation=[{k:r.uniform(lo-(hi-lo)*.1,hi+(hi-lo)*.1) for k in keys} for _ in range(v)]
    if domain!="puzzle":
        validation=[{k:max(x,0.) for k,x in row.items()} for row in validation]
    return rows,[truth.evaluate(row) for row in rows],validation,[truth.evaluate(row) for row in validation]
