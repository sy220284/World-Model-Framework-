"""Grow a small graph after the incumbent has exhausted its training search.

A bank of feature columns proposes edits. Only a full, charged AST evaluation
can replace an incumbent. All fitted subgraphs are inlined for size accounting.
"""
from dataclasses import dataclass, replace
from itertools import combinations_with_replacement
import math

from .birth import _TrainingColumns
from .joint import _Basis, C, K, _scaled
from .nested import _derivative
from .structure import Expr, OPS

UNARY = ('sin','cos','tanh')


class _VectorColumns(_TrainingColumns):
    """Same LRU and accounting on normalized floats, including invalid rows."""
    def _compute(self, expr):
        if expr.kind != 'op':
            return super()._compute(expr)
        columns = tuple(self.predict(arg) for arg in expr.args)
        op = OPS[expr.name][1]
        try:
            result = tuple(map(op, *columns))
        except ArithmeticError:
            result = ()
        if result and all(map(math.isfinite, result)):
            self.node_rows += len(result)
            # Match scalar zero normalization, including negative underflow.
            return result if 0. not in result else tuple(x or 0. for x in result)
        # Recover the exact prefix charge without revisiting child caches.
        for values in zip(*columns):
            self.node_rows += 1
            if not math.isfinite(op(*values)):
                raise ValueError("nonfinite column")
        raise ValueError("invalid training expression")


@dataclass(frozen=True, slots=True)
class Branch:
    op: str
    root: Expr
    add: Expr
    weight: float
    divisor: Expr | None = None
    gain: float = 0.

    def build(self):
        inner = C('add',self.root,_scaled(self.add,self.weight))
        act = C(self.op,inner)
        if self.divisor is None:
            return inner,act,None
        den = C('add',K(1),_scaled(self.divisor,self.gain))
        return inner,C('div',act,den),den


def _weights(basis):
    w = basis.qty.copy()
    for i in reversed(range(len(w))):
        w[i] /= basis.r[i][i]
        for j in range(i):
            w[j] -= w[i]*basis.r[i][j]
    return w


def _projected_energy(col, axes, residual):
    # A partial correlation is a screening statistic, not a model score.
    energy = math.sumprod(col,col)
    remaining = energy - math.fsum(math.sumprod(q,col)**2 for q in axes)
    if remaining <= max(1e-20,energy*1e-10):
        return 0.
    return math.sumprod(col,residual)**2/remaining


class _Growth:
    def __init__(self,search,stats):
        self.search = search
        self.stats = stats
        self.predict = search.cache.predict
        self.xs = tuple(map(Expr.var,search.names))
        self.cross = tuple(C('mul',a,b) for a,b in combinations_with_replacement(self.xs,2))
        self.words = self.xs+self.cross
        self.linear = _Basis(search.targets,stats)
        for term in (K(1),*self.xs):
            q = self.linear.project(self.predict(term))
            if q:
                self.linear.append((term,False),q)
        self.residual = search.targets
        for q,coef in zip(self.linear.q,self.linear.qty):
            self.residual = [v-a*coef for v,a in zip(self.residual,q)]
        self.bank = []

    def screen(self):
        # Start with products, sums and nonlinear wraps. Grow a second layer
        # from interactions, without supplying the target function or field roles.
        roots = list(self.words)
        roots.extend(C(op,node) for node in self.cross for op in UNARY)
        for base in roots:
            a = self.predict(base)
            for other in (self.words if base.kind=='var' else self.xs):
                if base==other:
                    continue
                b = self.predict(other)
                for weight in (-1.,-.5,.5,1.):
                    inner = [x+weight*y for x,y in zip(a,b)]
                    for op in UNARY:
                        col = tuple(map(OPS[op][1],inner))
                        energy = math.sumprod(col,col)
                        remain = energy-math.fsum(math.sumprod(col,q)**2 for q in self.linear.q)
                        if remain <= max(1e-20,energy*1e-10):
                            continue
                        value = math.sumprod(col,self.residual)**2/remain
                        self.stats['screened_columns'] += 1
                        if value>0 and math.isfinite(value):
                            self.bank.append((value,Branch(op,base,other,weight),col,remain))
        self.bank.sort(key=lambda z:-z[0])

    def evaluate(self, branches):
        basis = _Basis(self.search.targets,self.stats)
        for name in ('q','qty','terms','r'):
            setattr(basis,name,getattr(self.linear,name).copy())
        derivatives = []
        for branch in branches:
            inner,expr,den = branch.build()
            col = self.predict(expr)
            projection = basis.project(col)
            if not projection:
                return None
            basis.append((expr,False),projection)
            d = _derivative(branch.op,self.predict(inner),self.predict(C(branch.op,inner)))
            dx = [a*b for a,b in zip(d,self.predict(branch.add))]
            gradients = [dx]
            if den is not None:
                v = self.predict(den)
                gradients = [[a/b for a,b in zip(dx,v)],
                             [-a*b/z for a,b,z in zip(col,self.predict(branch.divisor),v)]]
            derivatives.append(gradients)
        self.search.coefficients += 1
        fitted = self.search.score(basis.expression(),expand=False)
        if fitted is None:
            return None
        residual = [a-b for a,b in zip(self.search.targets,fitted.predictions)]
        # Eliminate readout coefficients. Jointly refit all remaining nonlinear
        # parameters, including those of an older branch after a split.
        jac = _Basis(residual,self.stats)
        jac.q.extend(basis.q)
        jac.qty.extend([0.]*len(basis.q))
        jac.r.extend([[0.]*i+[1.] for i in range(len(basis.q))])
        for scale,columns in zip(_weights(basis)[-len(branches):],derivatives):
            for column in columns:
                q = jac.project([scale*v for v in column])
                if q is None:
                    return fitted,residual,basis.q,None
                jac.append((None,False),q)
        return fitted,residual,basis.q,_weights(jac)[len(basis.q):]

    def optimize(self,branches):
        best = None
        for _ in range(10):
            if not self.search.ready():
                break
            result = self.evaluate(branches)
            if result is None:
                break
            fitted,residual,axes,delta = result
            if best and fitted.loss>=best[0]:
                break
            best = fitted.loss,branches,residual,axes
            if not delta or math.hypot(*delta)<1e-12:
                break
            slope = iter(delta)
            updated = []
            for item in branches:
                w = item.weight+max(-.8,min(.8,next(slope)))
                g = item.gain
                if item.divisor is not None:
                    g = min(8.,max(.001,g+max(-1.,min(1.,next(slope)))))
                updated.append(replace(item,weight=w,gain=g))
            branches = tuple(updated)
            self.stats['joint_updates'] += 1
        return best

    def grow(self):
        self.screen()
        seeds = []
        seen = set()
        for _,branch,col,_ in self.bank:
            if not self.search.ready() or len(seeds)>=9:
                break
            key = (branch.op,branch.root,branch.add)
            if key in seen:
                continue
            seen.add(key)
            candidate = self.optimize((branch,))
            if candidate:
                seeds.append(candidate)
        if not self.search.ready():
            return
        gates = [C('mul',x,x) for x in self.xs]+[C('abs',x) for x in self.xs]
        edits = []
        for loss,branches,residual,axes in sorted(seeds,key=lambda v:v[0])[:6]:
            branch, = branches
            # Split off a second independent feature using the first fit's
            # residual. Do not assume a strong standalone correlation.
            ranked = []
            for _,other,col,remain in self.bank:
                # The affine axes are unchanged. Only the newly fitted column
                # needs to be removed for a conditional split.
                norm = remain-math.sumprod(axes[-1],col)**2
                if norm <= 1e-10*remain:
                    continue
                score = math.sumprod(col,residual)**2/norm
                self.stats['conditional_probes'] += 1
                ranked.append((score,other))
            for score,other in sorted(ranked,key=lambda z:-z[0])[:3]:
                edits.append((loss-score/len(residual),(branch,other)))
            # Compete a multiplicative edit against the additive split.
            feature = self.predict(branch.build()[1])
            for gate in gates:
                changed = [v/(1.+x) for v,x in zip(feature,self.predict(gate))]
                score = _projected_energy(changed,axes,residual)
                self.stats['conditional_probes'] += 1
                edits.append((loss-score/len(residual),(replace(branch,divisor=gate,gain=1.),)))
        for _,branches in sorted(edits,key=lambda item:item[0]):
            if not self.search.ready():
                return
            self.stats['splits' if len(branches)==2 else 'gates'] += 1
            self.optimize(branches)


def extend(search, allowance):
    """Reserve a separate, bounded tail. Never rerank a train-passing model."""
    if (search.best and search.best.loss<=search.tolerance) or not (
            2<=len(search.names)<=5 and 16<=len(search.rows)<=128):
        return
    incumbent = search.best
    search.budget = search.trials+allowance
    search.node_budget = search.nodes+allowance*search.max_nodes
    search.max_generated = search.generated+allowance*4
    original = search.tolerance
    search.tolerance = min(original,1e-22)
    stats = dict(projections=0,orthogonalization_rows=0,dependent=0,screened_columns=0,
                 conditional_probes=0,joint_updates=0,splits=0,gates=0)
    search.begin('residual_graph')
    try:
        _Growth(search,stats).grow()
    except (ArithmeticError,ValueError):
        stats['numerical_failure'] = True
    finally:
        # A partial improvement cannot evict the protected incumbent.
        if not search.best or search.best.loss>search.tolerance:
            search.best = incumbent
        search.tolerance = original
        search.end()
        search.stages[-1].update(stats,accepted=search.best is not incumbent)
