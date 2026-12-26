"""Bounded variable projection for a hidden scalar nonlinearity.

Alternate a linear readout with a local Gauss-Newton update to a single
inner coefficient. Forward scores, including intermediate steps, always
consume the same candidate and expanded-node budgets as ordinary search.
"""
from itertools import combinations_with_replacement, permutations
import math

from .joint import C, K, _Basis, _scaled
from .structure import Expr


def _inner(xs):
    for a,b in combinations_with_replacement(xs,2):
        yield C('mul',a,b)
    for a,b in permutations(xs,2):
        yield C('div',a,C('add',K(1),C('mul',b,b)))


def _derivative(op, inputs, values):
    if op == "tanh":
        return [1-y*y for y in values]
    if op == "cos":
        return [-math.sin(x) for x in inputs]
    return list(map(math.cos,inputs))


def refine(search):
    n = len(search.rows)
    if not (12 <= n <= 512 and 2 <= len(search.names) <= 5 and search.budget >= 64):
        return
    xs = tuple(map(Expr.var,search.names))
    stats = dict(projections=0,orthogonalization_rows=0,dependent=0,linearizations=0)
    linear = _Basis(search.targets,stats)
    cutoff = min(search.budget*3//4, search.trials+192)
    original = search.tolerance
    search.begin("nested")
    search.tolerance = min(original,1e-20)
    try:
        for expr in (K(1),*xs):
            projected = linear.project(search.cache.predict(expr))
            if projected:
                linear.append((expr,False),projected)

        def step(inner,op):
            feature = C(op,inner)
            values = search.cache.predict(feature)
            projection = linear.project(values)
            if not projection:
                return None
            linear.append((feature,False),projection)
            try:
                search.coefficients += 1
                candidate = search.score(linear.expression(),expand=False)
                if not candidate:
                    return None
                scale = projection[2]/projection[1][-1]
                gradients = _derivative(op,search.cache.predict(inner),values)
                return candidate, [scale*d for d in gradients]
            finally:
                linear.q.pop()
                linear.r.pop()
                linear.qty.pop()
                linear.terms.pop()

        seeds = []
        for base in _inner(xs):
            for op in ("sin","cos","tanh"):
                if not search.ready() or search.trials >= cutoff:
                    return
                if search.trials >= cutoff//2:
                    break
                fitted = step(base,op)
                if fitted:
                    seeds.append((fitted[0].loss,base,op,fitted))
        for _,base,op,initial in sorted(seeds,key=lambda s:s[0])[:4]:
            for x in xs:
                current,derivative = initial
                theta = 0.
                for _ in range(8):
                    if not search.ready() or search.trials >= cutoff:
                        return
                    direction = [a*b for a,b in zip(derivative,search.cache.predict(x))]
                    # Project the parameter derivative off the fitted linear
                    # columns and the activation itself before computing a step.
                    h = linear.project(search.cache.predict(C(op,base if theta==0 else
                                              C('add',base,_scaled(x,theta)))))
                    if not h:
                        break
                    linear.q.append(h[0])
                    try:
                        jac = linear.project(direction)
                    finally:
                        linear.q.pop()
                    if not jac:
                        break
                    delta = jac[2]/jac[1][-1]
                    if not math.isfinite(delta) or abs(delta)<1e-13:
                        break
                    theta += max(-1., min(1.,delta))
                    stats["linearizations"] += 1
                    fitted = step(C("add",base,_scaled(x,theta)),op)
                    if not fitted or fitted[0].loss >= current.loss:
                        break
                    current,derivative = fitted
    except (ArithmeticError,ValueError):
        stats['numerical_failure'] = True
    finally:
        search.tolerance = original
        search.end()
        search.stages[-1].update(stats)
