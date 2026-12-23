"""Bounded compositional discovery, not proof of autonomous emergence."""
from dataclasses import dataclass
from itertools import product

@dataclass(frozen=True)
class Capability:
    name: str
    fn: object
    parents: tuple=()
    depth: int=0
    cost: int=1

class Birth:
    def __init__(self,primitives):
        self.library={p.name:p for p in primitives}
        self.evaluations=0
    def discover(self,train,holdout,budget=100,max_cost=16):
        """Discover unary compositions matching supplied examples.
        Holdout is a promotion gate, not a search objective.
        """
        train=tuple(train);holdout=tuple(holdout)
        if not train or not holdout or budget<1: raise ValueError("invalid experiment")
        if {x for x,_ in train}&{x for x,_ in holdout}: raise ValueError("overlapping inputs")
        pool=tuple(self.library.values())
        self.evaluations=0
        def matches(fn,rows):
            return all(fn(x)==y for x,y in rows)
        if any(matches(p.fn,train) for p in pool): return None
        for a,b in product(pool,repeat=2):
            if a.cost+b.cost>max_cost: continue
            if self.evaluations>=budget: break
            self.evaluations+=1
            fn=lambda x,a=a,b=b:b.fn(a.fn(x))
            if not matches(fn,train): continue
            # One selected candidate gets independent validation.
            if not matches(fn,holdout): return None
            name=f"({a.name}|{b.name})"
            cap=Capability(name,fn,(a.name,b.name),1+max(a.depth,b.depth),a.cost+b.cost)
            self.library[name]=cap
            return cap
        return None
