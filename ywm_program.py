"""Content-addressed, typed capability DAGs. Checkpoints contain data, never code."""

from dataclasses import dataclass
from hashlib import sha256
import json
import operator
from ywm_graph import Budget

V, T = "vector", "time"
INPUTS = {"position": V, "velocity": V, "ego": V, "offset": V, "horizon": T, "age": T}
OPS = {
    "add": ((V, V), operator.add),
    "sub": ((V, V), operator.sub),
    "neg": ((V,), operator.neg),
    "scale": ((V, T), operator.mul),
    "divide": ((V, T), operator.truediv),
}


# Keep V2's search alphabet fixed for reproducible historical budgets.
def choose_positive(condition, left, right):
    return (condition > 0) * left + (condition <= 0) * right


EXTENDED = {
    **OPS,
    "mean": ((V, V), lambda x, y: (x + y) * 0.5),
    "softsign": ((V,), lambda x: x / (1 + abs(x))),
    "select": ((V, V, V), choose_positive),
    "product": ((V, V), operator.mul),
}


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple = ()

    def __post_init__(self):
        if self.op in INPUTS:
            if self.args:
                raise ValueError("input has parents")
        elif (
            self.op not in EXTENDED
            or tuple(x.kind for x in self.args) != EXTENDED[self.op][0]
        ):
            raise ValueError("unknown operation or incompatible types")

        object.__setattr__(self, "_hash", hash((self.op, self.args)))

    def __hash__(self):
        return self._hash

    @property
    def kind(self):
        return INPUTS.get(self.op, V)

    def compute(self, inputs, cache):
        if self not in cache:
            cache[self] = (
                inputs[self.op]
                if not self.args
                else EXTENDED[self.op][1](
                    *(x.compute(inputs, cache) for x in self.args)
                )
            )
        return cache[self]

    def describe(self):
        return (
            self.op
            if not self.args
            else self.op + "(" + ",".join(x.describe() for x in self.args) + ")"
        )


def walk(roots):
    nodes = {}

    def visit(x):
        if x not in nodes:
            for a in x.args:
                visit(a)
            nodes[x] = len(nodes)

    for root in roots:
        visit(root)
    return nodes


def encode(roots):
    if not roots or any(x.kind != V for x in roots):
        raise ValueError("vector outputs required")
    ids = walk(roots)
    data = {
        "abi": 1,
        "nodes": [[x.op, [ids[y] for y in x.args]] for x in ids],
        "outputs": [ids[x] for x in roots],
    }
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest(), data


def decode(key, data, limit=128):
    nodes = []

    def get(i):
        if type(i) != int or not 0 <= i < len(nodes):
            raise ValueError("cycle or missing dependency")
        return nodes[i]

    if not 0 < len(data["nodes"]) <= limit:
        raise ValueError("invalid program size")
    for name, args in data["nodes"]:
        nodes.append(Expr(name, tuple(get(i) for i in args)))
    roots = tuple(get(i) for i in data["outputs"])
    if encode(roots) != (key, data):
        raise ValueError("corrupt or incompatible program")
    return roots


def execute(roots, inputs, budget=128):
    if not Budget(budget).charge(len(walk(roots))):
        raise ValueError("execution budget exceeded")
    cache = {}
    return tuple(x.compute(inputs, cache) for x in roots)
