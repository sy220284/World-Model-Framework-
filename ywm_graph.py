"""Bounded search over pure typed functions. Cost units are primitive calls."""

from dataclasses import dataclass, field
from itertools import product
from math import isfinite
from typing import Callable


@dataclass
class Budget:
    limit: int
    spent: int = field(default=0, init=False)

    def charge(self, amount):
        if type(amount) is not int or amount < 0 or self.spent + amount > self.limit:
            return False
        self.spent += amount
        return True

    @property
    def remaining(self):
        return self.limit - self.spent

    def __post_init__(self):
        if type(self.limit) is not int or self.limit < 1:
            raise ValueError("invalid budget")


@dataclass(frozen=True)
class Gate:
    maximum: float = 0.0
    margin: float = 0.0

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0 for x in (self.maximum, self.margin)):
            raise ValueError("invalid acceptance thresholds")

    def accepts(self, loss, reference):
        return (
            isfinite(loss)
            and 0 <= loss <= self.maximum
            and (
                reference is None
                or (isfinite(reference) and loss + self.margin < reference)
            )
        )


@dataclass(frozen=True)
class Node:
    name: str
    source: str
    target: str
    fn: Callable
    parents: tuple = ()
    cost: int = 1
    depth: int = 0


class Graph:
    def __init__(self, capacity=256):
        self.nodes = {}
        self.seen_cases = set()
        self.audit_cases = set()
        self.capacity = capacity
        self.history = []
        self.spent = 0

    def register(self, node):
        if (
            not node.name
            or node.name in self.nodes
            or type(node.cost) is not int
            or node.cost < 1
            or not callable(node.fn)
            or not node.source
            or not node.target
            or any(p not in self.nodes for p in node.parents)
        ):
            raise ValueError("invalid node")
        if len(self.nodes) >= self.capacity:
            raise ValueError("library full")
        self.nodes[node.name] = node

    def retire(self, name):
        if any(name in n.parents for n in self.nodes.values()):
            raise ValueError("active dependents")
        if not self.nodes[name].parents:
            raise ValueError("cannot retire a primitive")
        del self.nodes[name]

    def compose(self, a, b):
        if a.target != b.source:
            raise ValueError("incompatible types")
        return Node(
            f"({a.name}|{b.name})",
            a.source,
            b.target,
            lambda x: b.fn(a.fn(x)),
            (a.name, b.name),
            a.cost + b.cost,
            1 + max(a.depth, b.depth),
        )

    def execute(self, name, value, budget=64):
        node = self.nodes[name]
        if node.cost > Budget(budget).limit:
            raise ValueError("execution budget exceeded")
        return node.fn(value)

    def discover(
        self,
        source,
        target,
        train,
        holdout,
        score,
        budget=128,
        max_cost=32,
        *,
        gate=Gate(),
        limit=None,
    ):
        """IDs must identify independent episodes. Validate the training winner once."""
        train, holdout = tuple(train), tuple(holdout)
        if (
            not train
            or not holdout
            or len({k for k, _ in train + holdout}) != len(train) + len(holdout)
        ):
            raise ValueError("empty or repeated case ids")
        ledger = Budget(budget)
        if {k for k, _ in train} & self.audit_cases:
            raise ValueError("previous holdout cannot enter training")
        if {k for k, _ in holdout} & self.seen_cases:
            raise ValueError("holdout cases already exposed")
        self.seen_cases.update(k for k, _ in train)
        self.spent = 0
        trial = dict(status="searching", evaluations=0)
        self.history.append(trial)

        def finish(status):
            trial.update(status=status, spent=self.spent)

        def loss(node, rows):
            if not ledger.charge(node.cost * len(rows)):
                raise RuntimeError("budget accounting error")
            self.spent = ledger.spent
            values = [float(score(node.fn(x), y)) for _, (x, y) in rows]
            if not all(isfinite(v) and v >= 0 for v in values):
                return float("inf")
            return sum(values) / len(rows)

        pool = tuple(self.nodes.values())
        base = [n for n in pool if (n.source, n.target) == (source, target)]
        reserve = sum(n.cost for n in base) * len(holdout)
        if reserve + sum(n.cost for n in base) * len(train) > budget:
            finish("baseline_budget")
            return None
        baseline = [loss(n, train) for n in base]
        if not all(map(isfinite, baseline)):
            finish("invalid_baseline")
            return None
        best_loss = min(baseline, default=float("inf"))
        best = None
        for a, b in product(pool, repeat=2):
            if a.source != source or a.target != b.source or b.target != target:
                continue
            if limit is not None and trial["evaluations"] >= limit:
                break
            n = self.compose(a, b)
            if n.name in self.nodes or n.cost > max_cost:
                continue
            required = (
                n.cost * len(train)
                + reserve
                + max(n.cost, best.cost if best else 0) * len(holdout)
            )
            if self.spent + required > budget:
                continue
            trial["evaluations"] += 1
            value = loss(n, train)
            if value < best_loss:
                best, best_loss = n, value
                if value == 0:
                    break
        if best is None:
            finish("no_improvement")
            return None
        self.seen_cases.update(k for k, _ in holdout)
        self.audit_cases.update(k for k, _ in holdout)
        references = [loss(n, holdout) for n in base]
        validation = loss(best, holdout)
        reference = min(references, default=None)
        trial.update(
            name=best.name, train=best_loss, validation=validation, reference=reference
        )
        if not all(map(isfinite, references)) or not gate.accepts(
            validation, reference
        ):
            finish("rejected")
            return None
        self.register(best)
        finish("accepted")
        return best
