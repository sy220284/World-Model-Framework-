"""Two-coordinate variable projection with inner/outer gain placement.

Only training columns are visible. Derivatives propose directions, never
candidates for admission. Every fitted readout goes through the regular AST
scorer. All gain denominators are positive on finite real inputs.
"""
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement
import math

from .joint import _Basis, _scaled, C, K
from .nested import _derivative, _inner
from .structure import Expr


@dataclass
class _State:
    loss: float
    residual: tuple
    column: list
    slope: list
    value: tuple


def _remove(values, axes, stats):
    for axis in axes:
        dot = math.sumprod(values, axis)
        values = [v-dot*a for v,a in zip(values, axis)]
        stats["orthogonalization_rows"] += len(values)
    return values


def _gain_terms(xs):
    for x in xs:
        yield C('add',K(1),C('mul',x,x))
        yield C('add',K(1),C('abs',x))
    for x,y in combinations(xs,2):
        for op in ('add','sub'):
            yield C('add',K(1),C('abs',C(op,x,y)))


def _run(search, stats):
    xs = tuple(map(Expr.var,search.names))
    cross = tuple(C('mul',x,y) for x,y in combinations_with_replacement(xs,2))
    factors = xs + cross
    basis = _Basis(search.targets,stats)
    predict = search.cache.predict
    cutoff = min(search.budget-8, search.trials+240)

    def ready():
        return search.ready() and search.trials < cutoff

    for expr in (K(1),*xs):
        projected = basis.project(predict(expr))
        if projected:
            basis.append((expr,False),projected)

    def step(op, inner, outer=None):
        if not ready():
            return None
        activated = C(op,inner)
        expr = C('div',activated,outer) if outer else activated
        values = predict(expr)
        proj = basis.project(values)
        if not proj:
            return None
        basis.append((expr,False),proj)
        try:
            search.coefficients += 1
            fitted = search.score(basis.expression(),expand=False)
        finally:
            for stack in (basis.q,basis.r,basis.qty,basis.terms):
                stack.pop()
        if not fitted:
            return None
        scale = proj[2]/proj[1][-1]
        derivative = _derivative(op,predict(inner),predict(activated))
        if outer:
            derivative = [v/d for v,d in zip(derivative,predict(outer))]
        residual = tuple(y-p for y,p in zip(search.targets,fitted.predictions))
        return _State(fitted.loss,residual,proj[0],[scale*d for d in derivative],values)

    def direction(state, column):
        stats['directions'] += 1
        return _remove(column, (*basis.q,state.column),stats)

    seeds = []
    for base in _inner(xs):
        for op in ('cos','sin','tanh'):
            state = step(op,base)
            if state:
                seeds.append((state,base,op))
    if not ready():
        return

    def optimize(op,u,v,p,q,den=None,out=False,steps=8):
        # Eliminate affine readout parameters at each point. Solve for both
        # remaining coefficients using projected, damped normal equations.
        a,b = predict(u),predict(v)
        if den and not out:
            d = predict(den)
            a,b = ([x/z for x,z in zip(col,d)] for col in (a,b))
        best = None
        for _ in range(steps):
            if not ready():
                break
            inner = C('add',_scaled(u,p),_scaled(v,q))
            if den and not out:
                inner = C('div',inner,den)
            s = step(op,inner,den if out else None)
            if not s or (best and s.loss >= best[0].loss):
                break
            best = s,p,q
            if not ready():
                break
            x,y = (direction(s,[t*g for t,g in zip(col,s.slope)]) for col in (a,b))
            xx,yy,xy = math.sumprod(x,x), math.sumprod(y,y), math.sumprod(x,y)
            determinant = xx*yy-xy*xy
            if determinant <= max(1e-30,1e-10*xx*yy):
                break
            dx,dy = math.sumprod(x,s.residual),math.sumprod(y,s.residual)
            dp,dq = (yy*dx-xy*dy)/determinant,(xx*dy-xy*dx)/determinant
            norm = math.hypot(dp,dq)
            if not math.isfinite(norm) or norm<1e-13:
                break
            p += dp/max(1.,norm)
            q += dq/max(1.,norm)
            stats['updates'] += 1
        return best

    pairs = []
    for s,u,op in sorted(seeds,key=lambda z:z[0].loss)[:6]:
        primary = direction(s,[g*a for g,a in zip(s.slope,predict(u))])
        length = math.hypot(*primary)
        if length < 1e-12:
            continue
        axis = [x/length for x in primary]
        ranks = []
        for v in factors:
            if u == v:
                continue
            col = direction(s,[g*b for g,b in zip(s.slope,predict(v))])
            col = _remove(col,(axis,),stats)
            denom = math.sumprod(col,col)
            if denom > 1e-18:
                dot = math.sumprod(col,s.residual)
                ranks.append((dot*dot/denom,v,max(-1.,min(1.,dot/denom))))
        for _,v,start in sorted(ranks,key=lambda z:-z[0])[:2]:
            if not ready():
                return
            found = optimize(op,u,v,1.,start,steps=7)
            if found:
                pairs.append((*found,u,v,op))

    # Rank possible gain locations by alignment of the residual with a
    # change in feature amplitude vs. a change in activation input.
    proposals = []
    for s,p,q,u,v,op in sorted(pairs,key=lambda z:z[0].loss)[:5]:
        argument = [p*a+q*b for a,b in zip(predict(u),predict(v))]
        for den in _gain_terms(xs):
            change = [1/d-1 for d in predict(den)]
            for out,signal in ((True,s.value),(False,[g*a for g,a in zip(s.slope,argument)])):
                col = [a*b for a,b in zip(change,signal)]
                norm = math.hypot(*col)
                stats['gain_probes'] += 1
                if norm > 1e-12:
                    fit = abs(math.sumprod(col,s.residual))/norm
                    rank = s.loss-fit*fit/len(col)
                    proposals.append((rank,op,u,v,p,q,den,out))
    for _,*args in sorted(proposals,key=lambda z:z[0])[:18]:
        if not ready():
            break
        optimize(*args,steps=9)


def refine_deep(search):
    if not (2 <= len(search.names) <= 5 and 16 <= len(search.rows) <= 512
            and search.budget >= 96):
        return
    stats = dict(projections=0,orthogonalization_rows=0,dependent=0,
                 directions=0,gain_probes=0,updates=0)
    search.begin("deep")
    original = search.tolerance
    search.tolerance = min(original,1e-22)
    try:
        _run(search,stats)
    except (ArithmeticError,ValueError):
        stats["numerical_failure"] = True
    finally:
        search.tolerance = original
        search.end()
        search.stages[-1].update(stats)
