"""Versioned capability and generator snapshots sharing the V1 library."""

from copy import deepcopy
import math
from ywm_program import decode, encode, walk, OPS


def initial():
    return dict(catalog={}, active={}, policy={}, history=[], events=[], used=[])


class Lineage:
    def __init__(self, library):
        self.library = library
        self.data = library.data["growth"]
        self.programs = {}
        for key, item in self.data["catalog"].items():
            roots = decode(key, item["program"])
            nodes = walk(roots)
            for dep in item["parents"]:
                if dep not in self.programs or not any(
                    x in nodes for x in self.programs[dep]
                ):
                    raise ValueError("missing or cyclic lineage")
            self.programs[key] = roots
        for snapshot in [self.data, *self.data["history"]]:
            if not set(snapshot["active"].values()) <= self.programs.keys():
                raise ValueError("missing capability")
            if not all(
                k in OPS and math.isfinite(v) for k, v in snapshot["policy"].items()
            ):
                raise ValueError("invalid generator")

    def snapshot(self):
        return {k: deepcopy(self.data[k]) for k in ("active", "policy")}

    def roots(self, omit=()):
        blocked = set(omit)
        for key, item in self.data["catalog"].items():
            if blocked.intersection(item["parents"]):
                blocked.add(key)
        return {
            k: self.programs[k]
            for k in self.data["active"].values()
            if k not in blocked
        }

    def publish(self, task, roots, evidence):
        key, program = encode(roots)
        if not evidence["accepted"] or key in self.roots():
            raise ValueError("unverified or duplicate program")
        nodes = walk(roots)
        parents = [
            k
            for k, outputs in self.roots().items()
            if any(x.args and x in nodes for x in outputs)
        ]
        self.data["history"].append(self.snapshot())
        self.data["catalog"].setdefault(
            key,
            dict(
                program=program,
                parents=parents,
                task=task,
                cost=len(nodes),
                evidence=deepcopy(evidence),
                version=len(self.data["catalog"]) + 1,
            ),
        )
        self.data["active"][task] = key
        self.programs[key] = roots
        self.library.save()
        return key

    def rollback(self):
        if not self.data["history"]:
            raise ValueError("no previous generation")
        self.data.update(self.data["history"].pop())
        self.data["events"].append(dict(event="rollback"))
        self.library.save()
