"""Training-only contextual proposal ranking with delayed subgraph credit.

Historical rewards are heuristics used to order a bounded training pool.
They never authorize reuse of labels or change a validation decision.
"""
from collections import Counter
from dataclasses import dataclass,field
from itertools import combinations
from math import hypot, sumprod
from .structure import Expr, _abstract
from .birth import _TrainingColumns, _mean


def _shape(values):
    mu = _mean(values)
    centered = tuple(x-mu for x in values)
    return centered, hypot(*centered)


def _agreement(left,right):
    if not left[1] or not right[1]:
        return 0.
    return min(1.,abs(sumprod(left[0],right[0])/left[1]/right[1]))


def variations(pool, *, depth_first=False):
    """Grow one more edge and recombine features of distinct origin."""
    from .joint_transfer import Proposal
    result = {p.feature.digest():p for p in pool}
    def add(expr,source,op,other=None):
        if expr.size()<=32:
            result.setdefault(expr.digest(),Proposal(expr,source,op,other))
    for p in pool[:36 if depth_first else 12]:
        for op in ('sin','cos','tanh','abs'):
            add(Expr.call(op,p.feature),p.parent,p.operation+'/'+op)
    for a,b in combinations(pool[:16],2):
        if len(result)>=192:
            break
        if a.parent!=b.parent:
            add(Expr.call('mul',a.feature,b.feature),a.parent,'recombine',b.parent)
    return tuple(result.values())[:192]


@dataclass
class Policy:
    attempts: Counter = field(default_factory=Counter)
    hits: Counter = field(default_factory=Counter)
    delayed: Counter = field(default_factory=Counter)
    ancestry: dict = field(default_factory=dict)
    epoch: int = 0

    def rank(self,pool,rows,targets,learn):
        if not pool:
            return (),{},{}
        # A small deterministic training sketch screens features. Full training
        # projection, forward scoring and independent admission still follow.
        subset = range(0,len(rows),max(1,len(rows)//20))[:20]
        cache = _TrainingColumns(tuple(rows[i] for i in subset),{})
        shape = _shape(tuple(targets[i] for i in subset))
        linear = max(_agreement(shape,_shape(cache.predict(Expr.var(k)))) for k in rows[0])
        ctx = (len(rows[0]),linear>.55)
        ranked, keys = [],{}
        for p in pool:
            try:
                alignment = _agreement(shape,_shape(cache.predict(p.feature)))
            except (ArithmeticError,ValueError):
                continue
            key = (ctx,p.operation,p.feature.size()//4)
            keys[p.feature.digest()] = key
            reward = (self.hits[key]+.5*self.delayed[key]+1)/(self.attempts[key]+4)
            value = alignment + (.20*min(1.,reward) if learn else 0.)
            ranked.append((value,p))
        ranked.sort(key=lambda item:-item[0])
        return tuple(p for score,p in ranked[:36]), keys, dict(
            sketch_node_rows=cache.node_rows,pool=len(pool),high_linear=ctx[1])

    def edit_order(self, mode, source):
        """Frozen before a batch. Counts never depend on admission or test errors."""
        from random import Random
        ops = ["sin", "cos", "tanh", "abs", "mul"]
        if mode == "random":
            Random(source).shuffle(ops)
        elif mode == "frequency":
            ops.sort(key=lambda op: -self.hits[op])
        elif mode == "learn":
            # Smoothed return per attempted edit with an exploration bonus.
            ops.sort(key=lambda op: -(self.hits[op]+1)/(self.attempts[op]+2))
        elif mode != "fixed":
            raise ValueError("invalid edit ordering")
        return tuple(ops)

    def advance(self,events,modules):
        """Update once, after all training nominations of a generation freeze."""
        pending = {}
        for key,p,win in events:
            self.attempts[key] += 1
            if not win:
                continue
            self.hits[key] += 1
            child = _abstract(p.feature)[0].id
            parents = tuple(k for k in (p.parent,p.other) if k)
            # Credit only a strict contained subgraph with an earlier origin.
            # Retain at most four hops. One ancestor can be paid once per win.
            stack = [(pid,1) for pid in parents]
            seen = set()
            while stack:
                pid,depth = stack.pop()
                if depth>4 or pid in seen or pid not in self.ancestry:
                    continue
                seen.add(pid)
                old,links,stamp = self.ancestry[pid]
                self.delayed[old] += .5**(self.epoch-stamp)
                stack.extend((link,depth+1) for link in links)
            pending.setdefault(child,(key,parents,self.epoch))
        for module in modules:
            cid = module.capability.id
            if cid in pending:
                self.ancestry.setdefault(cid,pending[cid])
        self.epoch += 1


def reserve_fit(search, priors, *, edits=None):
    """Use the final reserved score only after a failed primary training fit."""
    from itertools import combinations_with_replacement
    from .joint import _Basis
    from .residual_graph import _projected_energy
    if ((not priors and not edits) or not search.ready() or len(search.names)>4
            or not 16<=len(search.rows)<=128):
        return
    original = search.best
    stats = dict(projections=0,orthogonalization_rows=0,dependent=0,screened=0)
    search.begin('reserve')
    try:
        basis = _Basis(search.targets,stats)
        xs = tuple(map(Expr.var,search.names))
        products = (Expr.call('mul',a,b) for a,b in combinations_with_replacement(xs,2))
        for term in (Expr.const(1),*xs,*products):
            projected = basis.project(search.cache.predict(term))
            if projected:
                basis.append((term,False),projected)
        residual = search.targets
        for q,w in zip(basis.q,basis.qty):
            residual = [v-w*a for v,a in zip(residual,q)]
        best,score = None,0.
        ranked, seen, attempted = [], set(), Counter()

        def examine(prior, op=None):
            nonlocal best, score
            if edits:
                if prior in seen or prior.size()>32 or len(seen)>=192:
                    return
                seen.add(prior)
                if op:
                    attempted[op]+=1
            try:
                column = search.cache.predict(prior)
                gain = _projected_energy(column,basis.q,residual)
            except (ArithmeticError,ValueError):
                return
            stats['screened'] += 1
            if edits:
                ranked.append((gain,prior))
            if gain>score:
                best,score = (prior,column),gain
                if edits:
                    stats["edit"] = op

        if edits:
            from .joint import _nonlinear
            # Reuse the same extended score. No validation rows enter this bank.
            for prior in (*priors[:80],*_nonlinear(xs)):
                examine(prior)
            for limit in (158,192):
                roots = sorted(ranked,key=lambda pair:-pair[0])[:18]
                for op in edits:
                    for _,root in roots:
                        for other in (xs if op=="mul" else (None,)):
                            if len(seen)>=limit:
                                break
                            examine(Expr.call(op,root,other) if other else Expr.call(op,root),op)
            stats["attempted"] = dict(attempted)
            stats["generated"] = len(seen)
        else:
            for prior in priors:
                examine(prior)
        if best is not None:
            prior,column = best
            projected = basis.project(column)
            if projected:
                basis.append((prior,False),projected)
                stats['prior'] = prior.digest()
                search.coefficients += 1
                search.score(basis.expression(),expand=False)
    except (ArithmeticError,ValueError):
        stats['numerical_failure'] = True
    finally:
        if not search.best or search.best.loss>search.tolerance:
            search.best = original
        search.end()
        search.stages[-1].update(stats,accepted=search.best is not original)
