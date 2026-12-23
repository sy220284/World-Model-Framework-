"""Typed executable capability graph. Explicit budgets and immutable lineage."""
from dataclasses import dataclass
from itertools import product

@dataclass(frozen=True)
class Node:
    name: str
    source: str
    target: str
    fn: object
    parents: tuple=()
    cost: int=1

class Graph:
    def __init__(self):
        self.nodes={}
    def register(self,node):
        if node.name in self.nodes or node.cost<1: raise ValueError("invalid node")
        self.nodes[node.name]=node
    def compose(self,a,b):
        if a.target!=b.source: raise ValueError("incompatible types")
        return Node(f"({a.name}|{b.name})",a.source,b.target,
                    lambda x:b.fn(a.fn(x)),(a.name,b.name),a.cost+b.cost)
    def execute(self,name,value,budget=64):
        node=self.nodes[name]
        if node.cost>budget: raise ValueError("execution budget exceeded")
        return node.fn(value)
    def discover(self,source,target,train,holdout,score,budget=128,max_cost=32):
        """Select by training score, validate once on independent cases.
        Cases and scoring are externally specified in this research prototype.
        """
        if not train or not holdout or budget<1: raise ValueError("invalid discovery")
        if {k for k,_ in train}&{k for k,_ in holdout}: raise ValueError("overlapping case ids")
        pool=tuple(self.nodes.values())
        base=[n for n in pool if n.source==source and n.target==target]
        def loss(n,rows): return sum(float(score(n.fn(x),y)) for _,(x,y) in rows)/len(rows)
        import math
        best=None;best_loss=min((loss(n,train) for n in base),default=float("inf"))
        used=0
        for a,b in product(pool,repeat=2):
            if a.source!=source or a.target!=b.source or b.target!=target: continue
            n=self.compose(a,b)
            if n.name in self.nodes or n.cost>max_cost: continue
            if used+n.cost*len(train)>budget: break
            used+=n.cost*len(train)
            value=loss(n,train)
            if math.isfinite(value) and value<best_loss: best,best_loss=n,value
        if best is None: return None
        validation=loss(best,holdout)
        reference=min((loss(n,holdout) for n in base),default=float("inf"))
        if not math.isfinite(validation) or validation>=reference: return None
        self.register(best)
        return best
