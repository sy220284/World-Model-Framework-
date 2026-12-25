"""Discover a path from predicted object states to a target trajectory."""

import torch
from ywm_graph import Graph, Node, Gate
from ywm_rules import distinct


def primitives():
    g = Graph()
    for j in (0, 1):
        g.register(Node(f"slot{j}", "scene", "body", lambda x, i=j: x[:, i]))
    for j in (0, 1):
        g.register(Node(f"part{j}", "body", "point", lambda x, i=j: x.chunk(2, -1)[i]))
    for k in (1.0, -1.0, 0.5, 2.0):
        g.register(Node(f"gain{k}", "point", "reference", lambda x, k=k: x * k))
    return g


def generate(groups, labels, budget=512):
    """The task supplies examples of desired outputs, not a program."""
    distinct(*groups)
    if len(groups) != 4:
        raise ValueError("two independent splits per task required")
    g = primitives()
    lineage = []
    for stage, target in enumerate(("point", "reference")):

        def rows(group):
            return [(e.key, (e.states, labels(e, stage))) for e in group]

        node = g.discover(
            "scene",
            target,
            rows(groups[2 * stage]),
            rows(groups[2 * stage + 1]),
            lambda x, y: float((x - y).square().mean()),
            budget,
            gate=Gate(1e-8),
        )
        if node is None:
            raise ValueError("no validated program")
        lineage.append(
            dict(
                name=node.name,
                parents=node.parents,
                depth=node.depth,
                cost=node.cost,
                **{
                    "evidence": g.history[-1],
                    "ids": [
                        e.key
                        for group in groups[stage * 2 : stage * 2 + 2]
                        for e in group
                    ],
                },
            )
        )
    return lineage


def restore(lineage):
    g = primitives()
    for item in lineage:
        a, b = item["parents"]
        node = g.compose(g.nodes[a], g.nodes[b])
        if (
            node.name != item["name"]
            or node.cost != item["cost"]
            or node.depth != item["depth"]
        ):
            raise ValueError("invalid skill")
        g.register(node)
    if len(lineage) != 2 or node.target != "reference" or node.source != "scene":
        raise ValueError("incomplete skill")
    return node.fn
