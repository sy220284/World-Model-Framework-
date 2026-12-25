"""Exact unary discovery compatibility API backed by the typed graph."""

from dataclasses import dataclass
from ywm_graph import Graph, Node


@dataclass(frozen=True)
class Capability:
    name: str
    fn: object
    parents: tuple = ()
    depth: int = 0
    cost: int = 1


class Birth:
    def __init__(self, primitives):
        self.graph = Graph()
        for p in primitives:
            self.graph.register(
                Node(p.name, "value", "value", p.fn, p.parents, p.cost, p.depth)
            )
        self.evaluations = 0

    @property
    def library(self):
        return {
            k: Capability(k, n.fn, n.parents, n.depth, n.cost)
            for k, n in self.graph.nodes.items()
        }

    def discover(self, train, holdout, budget=100, max_cost=16, *, work_budget=100000):
        if budget < 1:
            raise ValueError("invalid candidate limit")
        train, holdout = tuple(train), tuple(holdout)
        if {x for x, _ in train} & {x for x, _ in holdout}:
            raise ValueError("overlapping inputs")
        task = tuple(train)

        def rows(data):
            return [((task, x), (x, y)) for x, y in data]

        n = self.graph.discover(
            "value",
            "value",
            rows(train),
            rows(holdout),
            lambda x, y: float(x != y),
            budget=work_budget,
            max_cost=max_cost,
            limit=budget,
        )
        self.evaluations = self.graph.history[-1]["evaluations"]
        return self.library[n.name] if n else None
