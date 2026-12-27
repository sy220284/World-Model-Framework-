"""Two seeded, partially observed habitats. Only observations cross into a learner."""

from dataclasses import dataclass
from typing import Protocol
from random import Random


@dataclass(frozen=True)
class Sight:
    position: tuple[int, int]
    body: tuple[int, int]
    cells: tuple[tuple[int, int, int], ...]
    peers: tuple[tuple[int, int], ...]
    actions: tuple[int, ...]


class Environment(Protocol):
    def sense(self, i: int) -> Sight: ...
    def advance(self, actions: list[int]) -> None: ...


def nearby(p, q):
    return abs(p[0] - q[0]) + abs(p[1] - q[1])


def at(p, d):
    return p[0] + d[0], p[1] + d[1]


MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0), (0, 0))
MODES = ("grove", "islands")


RULES = ("fixed", "variable", "drift", "mixed", "scarce")


def habitat(seed, mode="grove", agents=1, *, rules="fixed", origin=None):
    if rules not in RULES:
        raise ValueError("unknown habitat rules")
    if mode not in MODES or agents not in (1, 2) or seed < 0:
        raise ValueError("invalid habitat")
    rng = Random(seed)
    width, height = (15, 11) if mode == "grove" else (19, 13)
    grid = [[0] * width for _ in range(height)]
    floor = {(width // 2, height // 2)}
    # Grow one connected component, including narrow corridors.
    while len(floor) < int(
        (width - 2) * (height - 2) * (0.84 if mode == "grove" else 0.68)
    ):
        x, y = at(rng.choice(sorted(floor)), rng.choice(MOVES[:4]))
        if 0 < x < width - 1 and 0 < y < height - 1:
            floor.add((x, y))
    spaces = sorted(floor)
    rng.shuffle(spaces)
    for x, y in spaces:
        grid[y][x] = 1
    for n in range(len(spaces) // (16 if rules == "scarce" else 7)):
        x, y = spaces.pop()
        grid[y][x] = 2 + n % 2
    state = dict(
        seed=seed,
        mode=mode,
        grid=grid,
        positions=[list(spaces.pop()) for _ in range(agents)],
        bodies=[[90, 90] for _ in range(agents)],
        tick=0,
        cooldown=[],
        harvest=[0] * agents,
        blocked=[0] * agents,
    )

    if rules != "fixed":
        # Private simulation state. Sight has no access to the generating rules.
        start = seed if origin is None else origin
        r = Random(f"metabolism/{start}")
        state["rules"] = rules
        state["thresholds"] = [[r.randint(38, 68), r.randint(38, 68)]
                               for _ in range(agents)]
        state["shifted"] = rules == "drift" and seed-start >= 8
    return state


class Habitat:
    def __init__(self, state):
        self.s = state

    def sense(self, i):
        s = self.s
        x, y = p = s["positions"][i]
        # Night reduces the visible radius. Cell symbols have no meaning to the agent.
        r = 3 if s["tick"] % 48 < 32 else 2
        cells = tuple(
            (u, v, s["grid"][v][u])
            for v in range(max(0, y - r), min(len(s["grid"]), y + r + 1))
            for u in range(max(0, x - r), min(len(s["grid"][0]), x + r + 1))
            if nearby(p, (u, v)) <= r
        )
        peers = tuple(
            tuple(q)
            for j, q in enumerate(s["positions"])
            if i != j and nearby(p, q) <= r
        )
        return Sight(
            tuple(p), tuple(s["bodies"][i]), cells, peers, tuple(range(len(MOVES)))
        )

    def advance(self, actions):
        s = self.s
        if len(actions) != len(s["positions"]) or any(
            type(a) != int or not 0 <= a < len(MOVES) for a in actions
        ):
            raise ValueError("invalid joint action")
        old = list(s["positions"])
        intents = [list(at(p, MOVES[a])) for p, a in zip(old, actions)]
        for i, a in enumerate(actions):
            x, y = q = intents[i]
            b = s["bodies"][i]
            free = a != 4 and s["grid"][y][x] and q not in old and intents.count(q) == 1
            costs = (1, 2)
            if free and "rules" in s:
                if s["rules"] == "drift":
                    costs = (3, 1) if s["shifted"] else (1, 2)
                else:
                    costs = tuple(1 + (2+j) * (b[j] <= s["thresholds"][i][j])
                                  for j in range(2))
                    if s["rules"] == "mixed":
                        # Terrain, periodic scarcity and coupling are hidden.
                        costs = (costs[0] + int(x % 4 == 0 and s["tick"] % 16 < 6),
                                 costs[1] + int(b[0] < 20))
            b[0] = max(0, b[0] - costs[0])
            b[1] = max(0, b[1] - costs[1])
            cell = s["grid"][y][x]
            if a == 4:
                if cell > 1:
                    b[cell - 2] = min(100, b[cell - 2] + 48)
                    s["harvest"][i] += 1
                    s["grid"][y][x] = 1
                    s["cooldown"].append(
                        [s["tick"] + (22 if s["mode"] == "grove" else 36), x, y, cell]
                    )
            elif not free:
                s["blocked"][i] += 1
            else:
                # A simultaneous move cannot use another's original position.
                s["positions"][i] = q
        s["tick"] += 1
        while s["cooldown"] and s["cooldown"][0][0] <= s["tick"]:
            _, x, y, c = s["cooldown"].pop(0)
            s["grid"][y][x] = c
