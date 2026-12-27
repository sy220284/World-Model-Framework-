"""Frozen maps are never returned to training. Keep peer experience fixed across ages."""

import csv
import sys
from copy import deepcopy

from benchmark_world import run
from ywm_childhood import Life, birth


def checkpoints(seed=301000):
    state = birth(seed, 2, "grove", policy="growth")
    world = Life(state)
    peer = None
    for stage in (8, 24, 48):
        while state["episode"] < stage or state["current"]:
            world.tick()
        if peer is None:
            peer = deepcopy(state["people"][1])
        first = state["people"][0]
        for mode in ("grove", "islands"):
            for i in range(8):
                yield dict(
                    age=stage, **run([first, peer], seed + 100 + i, mode, "growth")
                )


if __name__ == "__main__":
    rows = list(checkpoints())
    out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
