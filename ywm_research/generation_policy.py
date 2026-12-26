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


def variations(pool):
    """Grow one more edge and recombine features of distinct origin."""
    from .joint_transfer import Proposal
    result = {p.feature.digest():p for p in pool}
    def add(expr,source,op,other=None):
        if expr.size()<=32:
            result.setdefault(expr.digest(),Proposal(expr,source,op,other))
    for p in pool[:12]:
        for op in ('sin','cos','tanh','abs'):
            add(Expr.call(op,p.feature),p.parent,p.operation+'/'+op)
    for a,b in combinations(pool[:16],2):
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
