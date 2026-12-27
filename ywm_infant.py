"""Experience-only policy. No simulator access, tile dictionary or action meanings."""

from collections import deque
from functools import lru_cache
from random import Random

import numpy as np

from ywm_capabilities import empty, graph
from ywm_continual import cycle
from ywm_program import execute


def newborn():
    return dict(
        age=0,
        motion={},
        effects={},
        crossings={},
        skills={},
        samples=[],
        model=empty(),
        peers={},
        activations=0,
        completions=0,
        updates=0,
    )


def fresh():
    return dict(
        tiles={},
        visits={},
        trail=[],
        queue=[],
        option=None,
        goal=None,
        previous_peer=None,
    )


def label(p):
    return f"{p[0]},{p[1]}"


def effect(c, a):
    return f"{c}/{a}"


def skill_id(c, actions):
    return f"{c}:" + ",".join(map(str, actions))


def learn_motion(m, p, d, q):
    # Discover position composition in V10 from unique successful observations.
    rows = m["samples"]
    if m["model"]["active"] or [list(p), list(d), list(q)] in rows:
        return
    rows.append([list(p), list(d), list(q)])
    if len(rows) < 36:
        return
    x, v, y = np.asarray(rows, dtype=float).transpose(1, 0, 2)

    def obs(i):
        return dict(position=x[i], offset=v[i])

    cycle(
        m["model"],
        "step",
        (obs(slice(12)), y[:12]),
        obs(slice(12, 24)),
        lambda i: y[12 + i],
        (obs(slice(24, None)), y[24:]),
        budget=180,
    )
    rows.clear()


@lru_cache(8192)
def project(root, p, d):
    if root is None:
        return (p[0] + d[0], p[1] + d[1])
    y = execute((root,), dict(position=np.array(p), offset=np.array(d)))[0]
    return tuple(map(int, y))


def end_option(m, local, reason):
    if not local.get("option"):
        return
    ledger = m.setdefault("option_outcomes", {})
    ledger[reason] = ledger.get(reason, 0) + 1
    local["queue"] = []
    local["option"] = None


def record(m, local, before, a, after, episode, learning=True, *, mine=True):
    p, q = before.position, after.position
    d = (q[0] - p[0], q[1] - p[1])
    c = local["tiles"][label(p)]
    gain = [b - a for a, b in zip(before.body, after.body)]
    if local["option"] and (not local["queue"] or p == q):
        if not local["queue"] and max(gain) > 0:
            m["completions"] += 1
        end_option(
            m,
            local,
            "blocked"
            if local["queue"]
            else "completed"
            if max(gain) > 0
            else "no_gain",
        )
    local["stuck"] = (
        local.get("stuck", 0) + 1 if p == q and str(a) in m["motion"] else 0
    )
    m["age"] += 1
    if not learning:
        return
    m["updates"] += 1
    if before.peers and after.peers:
        f, t = before.peers[0], after.peers[0]
        delta = label((t[0] - f[0], t[1] - f[1]))
        row = m["peers"].setdefault(str(local["tiles"][label(f)]), {})
        row[delta] = row.get(delta, 0) + 1
    if p != q:
        m["motion"][str(a)] = list(d)
        learn_motion(m, p, d, q)
    if str(a) in m["motion"]:
        dest = project(None, p, tuple(m["motion"][str(a)]))
        if dest not in before.peers and label(dest) in local["tiles"]:
            entry = m["crossings"].setdefault(str(local["tiles"][label(dest)]), [0, 0])
            entry[int(p != q)] += 1
    stats = m["effects"].setdefault(effect(c, a), [0, 0, 0])
    stats[0] += 1
    for j, z in enumerate(gain):
        stats[j + 1] += z
    if not mine:
        return
    # Mine contiguous motion suffixes followed by a positive local outcome.
    # A different map must independently reproduce the sequence before use.
    if p == q:
        history = local["trail"]
        for k in range(1, min(5, len(history)) + 1):
            seq = history[-k:] + [a]
            name = skill_id(c, seq)
            item = m["skills"].get(name)
            if item is None:
                if max(gain) <= 0:
                    continue
                item = m["skills"][name] = dict(
                    seq=seq,
                    tile=c,
                    origin=episode,
                    passes=0,
                    failures=0,
                    parent=skill_id(c, seq[1:]) if k > 1 else None,
                    active=False,
                    last=episode,
                )
            if episode != item["last"]:
                item["last"] = episode
                item["passes" if max(gain) > 0 else "failures"] += 1
        for item in m["skills"].values():
            parent = item["parent"]
            item["active"] = item["passes"] > item["failures"] and (
                not parent or m["skills"].get(parent, {}).get("active", False)
            )
        local["trail"] = []
    else:
        local["trail"] = (local["trail"] + [a])[-5:]


class Mind:
    def __init__(self, memory, skills=True, depth=2):
        self.depth = depth
        self.m = memory
        self.skills = skills
        self.forecast = None
        self.root = None
        self.index = None

    def act(self, s, local, rng: Random):
        m = self.m
        p = s.position
        tiles = local["tiles"]
        for x, y, t in s.cells:
            tiles[label((x, y))] = t
        visits = local["visits"]
        visits[label(p)] = visits.get(label(p), 0) + 1
        local["goal"] = min(range(len(s.body)), key=s.body.__getitem__)
        motion = {int(k): tuple(v) for k, v in m["motion"].items()}
        if self.root is None and m["model"]["active"]:
            self.root = graph(m["model"])[m["model"]["active"]["step"]]

        def step(pos, a):
            if self.forecast is not None and a in motion:
                return self.forecast(pos, motion[a])
            return project(self.root, pos, motion[a]) if a in motion else pos

        peers = set(s.peers)
        risk = set()
        for f in peers:
            hist = m["peers"].get(str(tiles[label(f)]), {})
            if hist:
                d = tuple(map(int, max(hist, key=hist.get).split(",")))
                risk.add(project(None, f, d))

        def accessible(q):
            t = tiles.get(label(q))
            bad, good = m["crossings"].get(str(t), (0, 0))
            return t is not None and q not in peers and bad < 2 + good * 3

        if local.get("stuck", 0) and rng.random() < 0.65:
            end_option(m, local, "preempted")
            options = [a for a in motion if accessible(step(p, a))]
            if options:
                return rng.choice(options), "explore"
        if local["queue"]:
            key = local["option"]
            seq = local["queue"]
            pos = p
            for a in seq[:-1]:
                pos = step(pos, a)
                if not accessible(pos):
                    break
            else:
                if tiles[label(pos)] == m["skills"][key]["tile"]:
                    return seq.pop(0), "skill"
            end_option(m, local, "unreachable")
        # Query untried actions in a newly encountered context.
        c = tiles[label(p)]
        unknown = [a for a in s.actions if effect(c, a) not in m["effects"]]
        if unknown:
            return rng.choice(unknown), "probe"

        def value(tile, a):
            n, *totals = m["effects"].get(effect(tile, a), [0, 0, 0])
            if not n:
                return 0
            return sum(
                min(max(v / n, 0), 100 - b) * (1 + (100 - b) / 25)
                for v, b in zip(totals, s.body)
            )

        # Bounded forward search through learned effects. Longer procedures
        # compete as single options, still checked at every primitive step.
        best = (-1.0, None, None)

        def offer(score, action, key=None):
            nonlocal best
            score += rng.random() * 0.01
            if score > best[0]:
                best = (score, action, key)

        queue = deque([(p, ())])
        seen = {p}
        while queue:
            pos, path = queue.popleft()
            tile = tiles[label(pos)]
            for a in s.actions:
                reward = value(tile, a)
                if reward > 0:
                    offer(reward / (1 + 0.15 * len(path)), path[0] if path else a)
                if a not in motion or len(path) >= self.depth:
                    continue
                dest = step(pos, a)
                if dest in seen or not accessible(dest):
                    continue
                seen.add(dest)
                branch = path + (a,)
                queue.append((dest, branch))
                info = sum(
                    effect(tiles[label(dest)], b) not in m["effects"] for b in s.actions
                )
                novelty = 4 / (1 + visits.get(label(dest), 0))
                offer(
                    (novelty + 1.5 * info) / (len(branch) ** 0.5)
                    - 0.5 * (dest in risk),
                    branch[0],
                )
        if self.skills:
            # Snapshot index is rebuilt when evidence changes.
            if self.index is None or self.index[0] != m["updates"]:
                self.index = (
                    m["updates"],
                    [(k, v) for k, v in m["skills"].items() if v["active"]],
                )
            rewards = {}
            for key, item in self.index[1]:
                seq = item["seq"]
                k = (item["tile"], seq[-1])
                if k not in rewards:
                    rewards[k] = value(*k)
                reward = rewards[k]
                if reward <= 0:
                    continue
                dest = p
                for a in seq[:-1]:
                    dest = step(dest, a)
                    if not accessible(dest) or dest in risk:
                        break
                else:
                    if tiles[label(dest)] == item["tile"]:
                        offer(reward / (1 + 0.14 * (len(seq) - 1)), seq[0], key)
        score, a, key = best
        if key:
            local["option"] = key
            local["queue"] = m["skills"][key]["seq"][1:]
            m["activations"] += 1
            return a, "skill"
        if a is None:
            return rng.choice(s.actions), "explore"
        return a, "plan" if score > 5 else "explore"
