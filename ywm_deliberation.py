"""Goal-directed planning on Sight alone. No map generator, tile or action dictionary."""

from collections import deque
from statistics import median

from ywm_capabilities import graph
from ywm_infant import Mind, effect, label, project, record

POLICIES = ("classic", "planner", "growth", "adaptive", "guided", "landmarks")
NODES = 32
DEPTH = 5


def init_model(m):
    if "growth" not in m:
        m["growth"] = {
            "costs": [[], []],
            "recovery": {},
            "gains": {},
            "programs": {},
            "outcomes": {},
            "nodes": 0,
            "peak_nodes": 0,
            "rollouts": 0,
            "chain_calls": 0,
            "changes": 0,
            "mae_sum": 0,
            "scored": 0,
        }
    return m["growth"]


def choose_goal(body, rates, *, deadlines=None):
    if deadlines is None:
        deadlines = [v / rate for v, rate in zip(body, rates, strict=True)]
    return min(range(len(deadlines)), key=deadlines.__getitem__)


def forecast_body(body, rates, distance, net, *, transition=None):
    if transition is not None:
        for _ in range(distance):
            rates = transition(body)
            body = tuple(v-cost for v,cost in zip(body,rates,strict=True))
            if min(body)<=0:
                return None
        distance = 0

    a, b = body[0] - rates[0] * distance, body[1] - rates[1] * distance
    if min(a, b, a + net[0], b + net[1]) <= 0:
        return None
    return (min(100, a + net[0]), min(100, b + net[1]))


def _propose(model, key, kind, children, episode, **params):
    programs = model["programs"]
    if not all(
        programs[k]["active"] and programs[k]["admitted"] != episode for k in children
    ):
        return False
    if key not in programs:
        if len(programs) >= 128:
            return False
        programs[key] = dict(
            kind=kind,
            children=children,
            origin=episode,
            admitted=None,
            active=False,
            success=0,
            failed=0,
            **params,
        )
    item = programs[key]
    if episode != item["origin"] and not item["active"]:
        item.update(active=True, admitted=episode)
    return item["active"]


def learn_programs(model, local, tile, action, axis, episode, moved, age):
    """Induce a small callable DAG from observed positive transitions.
    A child must have passed on a previous map before construction of a parent.
    """
    token = f"{tile}/{action}/{axis}"
    leaf = "act:" + token
    reach = "reach:" + token
    _propose(model, leaf, "apply", [], episode, tile=tile, action=action, axis=axis)
    if not moved or not _propose(model, reach, "reach", [leaf], episode, axis=axis):
        return
    prev = local.get("last_reach")
    if prev and prev[0] != reach and 0 < age - prev[1] <= 16:
        _propose(
            model,
            prev[0] + ">" + reach,
            "chain",
            [prev[0], reach],
            episode,
            axis=model["programs"][prev[0]]["axis"],
        )
    local["last_reach"] = [reach, age]


def _expand(programs, key, stack=()):
    """Resolve live children, including the second call of a sequence."""
    if key in stack or len(stack) >= 3:
        raise ValueError("cyclic or excessive skill depth")
    p = programs[key]
    if not p["active"]:
        raise ValueError("inactive skill")
    if p["kind"] == "apply":
        return [(key, p)]
    return [
        leaf for k in p["children"] for leaf in _expand(programs, k, stack + (key,))
    ]


def close_forecast(m, local, reason, observed=None):
    """Score the first forecast for an uninterrupted target, never its last revision."""
    plan = local.pop("pending_forecast", None)
    if plan is None:
        return
    audit = m["growth"]["forecast_audit"]
    if observed is None:
        counts = audit["interrupted"]
        counts[reason] = counts.get(reason, 0) + 1
        return
    audit["scored"] += 1
    audit["absolute_error"] += sum(
        abs(v - y) for v, y in zip(plan["body"], observed, strict=True)
    )
    audit["timing_error"] += abs(m["age"] + 1 - plan["due"])


def finish(m, local, reason, learning):
    run = local.pop("run", None)
    if run is None:
        return
    model = m["growth"]
    outcomes = model["outcomes"]
    outcomes[reason] = outcomes.get(reason, 0) + 1
    if reason == "completed":
        m["completions"] += 1
    if learning:
        p = model["programs"][run["key"]]
        p["success" if reason == "completed" else "failed"] += 1
    local["last_result"] = reason


def _sample(rows, value):
    rows.append(value)
    del rows[:-31]


class Deliberate(Mind):
    def __init__(self, memory, policy, learning=True, depth=DEPTH):
        super().__init__(memory, policy in ("growth", "adaptive"))
        if policy not in POLICIES[1:] or depth not in (2, DEPTH):
            raise ValueError("invalid planning policy")
        self.policy = policy
        self.guide = policy in ("guided", "landmarks")
        self.learning = learning
        self.depth = depth
        self.model = init_model(memory)
        self.metabolism = {}
        self.shadow_costs = {}

    def _costs(self, body):
        return tuple(
            self.metabolism[j](v)
            if j in self.metabolism
            else median(self.model["costs"][j])
            if self.model["costs"][j]
            else 1
            for j, v in enumerate(body)
        )

    def _register(self, s, local):
        tiles = local["tiles"]
        lost = local.setdefault("lost", {})
        for x, y, t in s.cells:
            k = f"{x},{y}"
            if k in lost:
                typ, at, last = lost[k]
                if t == typ:
                    # Ignore interval-censored returns outside our view.
                    if self.learning and last == self.m["age"] - 1:
                        _sample(
                            self.model["recovery"].setdefault(str(t), []),
                            self.m["age"] - at,
                        )
                    del lost[k]
                else:
                    lost[k][2] = self.m["age"]
            tiles[k] = t
        k = label(s.position)
        local["visits"][k] = local["visits"].get(k, 0) + 1
        for k in list(local.setdefault("avoid", {})):
            if local["avoid"][k] <= self.m["age"]:
                del local["avoid"][k]

    def _routes(self, s, local, rates, rng):
        """Single bounded breadth-first frontier shared by all program choices."""
        m = self.m
        tiles = local["tiles"]
        motion = [(int(a), tuple(d)) for a, d in m["motion"].items()]
        if self.root is None and m["model"]["active"]:
            self.root = graph(m["model"])[m["model"]["active"]["step"]]
        peers = set(s.peers)
        risk = set()
        for f in peers:
            hist = m["peers"].get(str(tiles[label(f)]), {})
            if hist:
                risk.add(
                    project(
                        None, f, tuple(map(int, max(hist, key=hist.get).split(",")))
                    )
                )
        outcomes = {}
        for key, (n, x, y) in m["effects"].items():
            if max(x, y) > 0:
                t, a = map(int, key.split("/"))
                net = self.model["gains"].get(key, [x / n, y / n])
                outcomes.setdefault(t, []).append((a, net))
        unknown = {}
        # Cache by depth for level-only models. Re-evaluate every transition,
        # including intermediate failure, before allowing a longer prefix.
        arrivals = [s.body]
        if self.metabolism:
            for _ in range(self.depth):
                current = arrivals[-1]
                nxt = forecast_body(current, rates, 1, (0,0), transition=self._costs)
                if nxt is None:
                    break
                arrivals.append(nxt)
        queue = deque([(s.position, 0, None)])
        seen = {s.position}
        frontier = []
        best = (-1, None)
        choices = []
        count = 0
        while queue and count < NODES:
            p, d, first = queue.popleft()
            count += 1
            k = label(p)
            t = tiles[k]
            if d:
                if t not in unknown:
                    unknown[t] = sum(
                        effect(t, b) not in m["effects"] for b in s.actions
                    )
                info = unknown[t]
                score = (
                    4 / (1 + local["visits"].get(k, 0)) + 1.5 * info
                ) / d**0.5 + rng.random() * 0.01
                if self.guide:
                    frontier.append((p, d, first, score))
                if score > best[0]:
                    best = score, first
            anticipated = False
            if k in local["lost"] and d:
                old, start, _ = local["lost"][k]
                periods = self.model["recovery"].get(str(old), [])
                if len(periods) >= 2 and self.m["age"] + d - start >= median(periods):
                    t = old
                    anticipated = True
            for a, net in outcomes.get(t, ()):
                if self.metabolism:
                    future = forecast_body(arrivals[d], rates, 0, net)
                else:
                    future = forecast_body(s.body, rates, d, net)
                self.model["rollouts"] += 1
                if future is None:
                    continue
                j = int(net[1] > net[0])
                improvement = (future[j]-arrivals[d][j] if self.metabolism
                               else future[j] - s.body[j] + d * rates[j])
                if improvement <= 0:
                    continue
                # Improvement over not interacting at arrival, weighted by urgency.
                urgency = 1 + (100 - s.body[j]) / 25
                value = (
                    improvement
                    * urgency
                    * (1.5 if j == local["goal"] else 1)
                    / (1 + 0.15 * d)
                )
                if anticipated:
                    value *= 0.7
                choices.append((value, k, t, a, j, a if not d else first, d, future))
            if (
                d >= self.depth
                or (d+1 >= len(arrivals) if self.metabolism
                    else min(s.body[j] - rates[j] * (d + 1) for j in (0, 1)) <= 0)
            ):
                continue
            for action, delta in motion:
                q = (
                    self.forecast(p, delta)
                    if self.forecast
                    else project(self.root, p, delta)
                )
                if q in seen or q in peers or (d == 0 and q in risk):
                    continue
                dest = label(q)
                if dest not in tiles or dest in local["avoid"]:
                    continue
                bad, good = m["crossings"].get(str(tiles[dest]), (0, 0))
                if bad >= 2 + good * 3:
                    continue
                seen.add(q)
                queue.append((q, d + 1, action if first is None else first))
                if len(seen) >= NODES:
                    break
            if len(seen) >= NODES:
                # Evaluate the remaining queued cells, never expand beyond the cap.
                motion = []
        self.model["nodes"] += count
        self.model["peak_nodes"] = max(self.model["peak_nodes"], count)
        return choices, best, frontier

    def _hint(self, s, local, frontier):
        """One advisory move toward a remembered outcome, using only existing frontier nodes.
        The model-only ablation obtains identical bindings without program induction.
        """
        if not frontier:
            return None
        if self.policy == "guided":
            bindings = {}
            for key, p in self.model["programs"].items():
                if p["kind"] == "reach" and p["active"]:
                    leaf = _expand(self.model["programs"], key)[0][1]
                    bindings[leaf["tile"]] = (key, leaf["axis"])
        else:
            bindings = {
                int(k.split("/")[0]): (None, int(v[1] > v[0]))
                for k, v in self.model["gains"].items()
            }
        px, py = s.position
        best = None
        for k, t in local["tiles"].items():
            wait = 0
            if k in local["lost"]:
                t, start, _ = local["lost"][k]
                periods = self.model["recovery"].get(str(t), [])
                if len(periods) < 2:
                    continue
                wait = max(0, median(periods) + start - self.m["age"])
            if t not in bindings or k in local["avoid"]:
                continue
            key, axis = bindings[t]
            x, y = map(int, k.split(","))
            dist = abs(px - x) + abs(py - y)
            # A lower bound only. Never assume the unseen route is traversable.
            if dist == 0 or max(dist, wait) >= local["deadline"] or wait > dist + 2:
                continue
            for (u, v), d, first, novelty in frontier:
                remaining = abs(u - x) + abs(v - y)
                if remaining >= dist:
                    continue
                eta = max(wait, d + remaining)
                score = (
                    (1.5 if axis == local["goal"] else 1) / (1 + eta)
                    + 0.007 * novelty
                    - 0.005 * remaining
                )
                if best is None or score > best[0]:
                    best = (score, first, k, key)
        return best

    def _start(self, local, choice, choices):
        _, _, tile, a, axis, _, distance, _ = choice
        if not distance:
            return
        programs = self.model["programs"]
        key = f"reach:{tile}/{a}/{axis}"
        if not programs.get(key, {}).get("active"):
            return
        if self.policy == "adaptive" and not self._trusted(key):
            return
        # Compose only a demonstrated ordered pair with both subgoals available.
        for _, _, t, b, j, _, _, _ in sorted(choices, reverse=True):
            chain = key + f">reach:{t}/{b}/{j}"
            if (
                j != axis
                and programs.get(chain, {}).get("active")
                and self._trusted(chain)
            ):
                key = chain
                self.model["chain_calls"] += 1
                break
        local["run"] = {"key": key, "index": 0, "left": 2 * (self.depth + 1)}
        self.m["activations"] += 1

    def _trusted(self, key):
        p = self.model["programs"][key]
        # Only online training may probe an untested or previously rejected program.
        # Frozen evaluation must use the unchanged posterior.
        if self.learning and (
            p["success"] + p["failed"] < 3 or self.m["age"] % 41 == 0
        ):
            return True
        return self.policy != "adaptive" or (p["success"] + 1) / (
            p["success"] + p["failed"] + 2
        ) >= (2 / 3 if p["kind"] == "chain" else 0.5)

    def act(self, s, local, rng, override=None):
        self._register(s, local)
        m = self.m
        rates = self._costs(s.body)
        deadlines = [v/rate for v,rate in zip(s.body,rates,strict=True)]
        for axis,model in self.metabolism.items():
            if hasattr(model,"deadline"):
                deadlines[axis]=model.deadline(s.body[axis])
        goal = choose_goal(s.body, rates, deadlines=deadlines) if override is None else override
        if local["goal"] is not None and local["goal"] != goal:
            self.model["changes"] += 1
        local.update(
            goal=goal,
            deadline=deadlines[goal],
            calls=[],
            target=None,
            prediction=None,
            alternative=None,
            expected=None,
        )
        c = local["tiles"][label(s.position)]
        unknown = [a for a in s.actions if effect(c, a) not in m["effects"]]
        if unknown and not local.get("run"):
            return rng.choice(unknown), "probe"
        choices, best, frontier = self._routes(s, local, rates, rng)
        pick = max(choices, default=None)
        if pick and pick[0] <= best[0]:
            pick = None
        # A feasible current plan always wins. Advice does not lock the next step.
        if self.guide and not pick:
            hint = self._hint(s, local, frontier)
            if hint:
                _, a, k, key = hint
                local["target"] = k
                if key:
                    local["calls"] = [key]
                    self.model["hints"] = self.model.get("hints", 0) + 1
                return a, "hint"
        run = local.get("run")
        if run:
            parts = _expand(self.model["programs"], run["key"])
            _, leaf = parts[run["index"]]
            # Re-plan against current observations. An urgent competing goal can preempt.
            options = [
                v
                for v in choices
                if (v[2], v[3], v[4]) == (leaf["tile"], leaf["action"], leaf["axis"])
            ]
            if not options or run["left"] <= 0:
                finish(
                    m, local, "unreachable" if not options else "timeout", self.learning
                )
            elif (
                pick
                and pick[4] != leaf["axis"]
                and pick[4] == goal
                and local["deadline"] <= self.depth + 2
            ):
                finish(m, local, "preempted", self.learning)
            else:
                pick = max(options)
        if pick:
            if self.skills and not run:
                self._start(local, pick, choices)
            run = local.get("run")
            if run:
                root = run["key"]
                children = self.model["programs"][root]["children"]
                leaf_key, leaf = _expand(self.model["programs"], root)[run["index"]]
                local["calls"] = (
                    [root]
                    + ([children[run["index"]]] if len(children) > 1 else [])
                    + [leaf_key]
                )
                run["left"] -= 1
                if not pick[6]:
                    pick = (*pick[:5], leaf["action"], *pick[6:])
            local.update(target=pick[1], prediction=list(pick[7]), expected=pick[4])
            target = list(pick[1:5])
            pending = local.get("pending_forecast")
            if not pending or pending["target"] != target:
                close_forecast(m, local, "replanned")
                audit = self.model.setdefault(
                    "forecast_audit",
                    dict(started=0, scored=0, interrupted={}, absolute_error=0, timing_error=0),
                )
                audit["started"] += 1
                local["pending_forecast"] = dict(
                    target=target, body=list(pick[7]), due=m["age"] + pick[6] + 1
                )
            alt = max((v for v in choices if v[1] != pick[1]), default=None)
            if alt:
                local["alternative"] = [alt[1], list(alt[7])]
            return pick[5], "skill" if run else "plan"
        return best[1] if best[1] is not None else rng.choice(s.actions), "explore"

    def observe(self, local, before, a, after, episode):
        m = self.m
        model = self.model
        moved = before.position != after.position
        walking = str(a) in m["motion"]
        tile = local["tiles"][label(before.position)]
        pending = local.get("pending_forecast")
        if pending:
            if local.get("target") is None:
                close_forecast(m, local, "replanned")
            elif walking and not moved:
                close_forecast(m, local, "blocked")
            elif pending["target"][:3] == [label(before.position), tile, a]:
                close_forecast(m, local, "executed", after.body)
        gain = [v - u for u, v in zip(before.body, after.body)]
        j = int(gain[1] > gain[0])
        if walking and not moved:
            dest = label(project(None, before.position, tuple(m["motion"][str(a)])))
            local["avoid"][dest] = m["age"] + 4
        run = local.get("run")
        if run:
            if walking and not moved:
                finish(m, local, "blocked", self.learning)
            elif not moved:
                if gain[local["expected"]] <= 0:
                    finish(m, local, "no_gain", self.learning)
                elif run["index"] + 1 == len(_expand(model["programs"], run["key"])):
                    finish(m, local, "completed", self.learning)
                else:
                    run["index"] += 1
        if moved:
            rates = self._costs(before.body)
            model["mae_sum"] += sum(abs(v + rate) for v, rate in zip(gain, rates))
            model["scored"] += 2
            if self.learning:
                for axis, v in enumerate(gain):
                    if v < 0 and after.body[axis] > 0:
                        _sample(model["costs"][axis], -v)
            local["walked"] = True
        elif gain[j] > 0:
            local["lost"][label(before.position)] = [tile, m["age"], m["age"]]
            if self.learning:
                k = effect(tile, a)
                prior = model["gains"].get(k)
                if not prior or gain[j] > prior[j]:
                    model["gains"][k] = gain
                learn_programs(
                    model,
                    local,
                    tile,
                    a,
                    j,
                    episode,
                    local.get("walked", False),
                    m["age"],
                )
            local["walked"] = False
        record(m, local, before, a, after, episode, self.learning, mine=False)
