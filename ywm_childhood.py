"""V11. Persist the learner AND its current life. No wall clock in decisions."""

import json
from copy import deepcopy
from pathlib import Path
from random import Random
from time import sleep

from ywm_deliberation import POLICIES, Deliberate, close_forecast, finish
from ywm_habitat import Environment, Habitat, habitat
from ywm_infant import Mind, end_option, fresh, newborn, record
from ywm_store import Library


def birth(seed, agents, mode, policy="classic", settle=None, rules="fixed"):
    from ywm_habitat import RULES
    if rules not in RULES or policy not in POLICIES or (
        settle is not None and (type(settle) != int or settle < 1)
    ):
        raise ValueError("invalid policy or settlement episode")
    return dict(
        abi=1,
        **({"rules": rules} if rules != "fixed" else {}),
        policy=policy,
        settle=settle,
        seed=seed,
        agents=agents,
        mode=mode,
        age=0,
        episode=0,
        people=[newborn() for _ in range(agents)],
        recent=[],
        current=None,
    )


def interact(env: Environment, minds, locals_, episode, rng, learning=True):
    seen = [env.sense(i) for i in range(len(minds))]
    decisions = [
        mind.act(view, local, Random(rng.getrandbits(64)))
        for mind, view, local in zip(minds, seen, locals_, strict=True)
    ]
    env.advance([a for a, _ in decisions])
    for i, mind in enumerate(minds):
        if isinstance(mind, Deliberate):
            mind.observe(locals_[i], seen[i], decisions[i][0], env.sense(i), episode)
            continue
        record(
            mind.m,
            locals_[i],
            seen[i],
            decisions[i][0],
            env.sense(i),
            episode,
            learning,
        )
    return decisions


def growth_report(data, i):
    m = data["people"][i]
    g = m["growth"]
    local = data["local"][i]
    audit = g.get("forecast_audit", {})
    scored = audit.get("scored", 0)
    return dict(
        peak_nodes=g["peak_nodes"],
        nodes=g["nodes"],
        rollouts=g["rollouts"],
        body_mae=g["mae_sum"] / g["scored"] if g["scored"] else None,
        plan_forecasts=dict(
            started=audit.get("started", 0),
            scored=scored,
            interrupted=audit.get("interrupted", {}),
            pending=bool(local.get("pending_forecast")),
            body_mae=audit["absolute_error"] / (2 * scored) if scored else None,
            timing_mae=audit["timing_error"] / scored if scored else None,
        ),
        active={
            kind: sum(p["kind"] == kind and p["active"] for p in g["programs"].values())
            for kind in ("apply", "reach", "chain")
        },
        outcomes=g["outcomes"],
        running=bool(local.get("run")),
        chain_calls=g["chain_calls"],
        hints=g.get("hints", 0),
        goal=local["goal"],
        deadline=local.get("deadline"),
        target=local.get("target"),
        calls=local.get("calls"),
        prediction=local.get("prediction"),
        alternative=local.get("alternative"),
        published={
            key: {
                k: row.get(k) for k in ("release", "suspended", "checked", "mismatches", "reason", "recoveries", "shadow")
            }
            for key, row in g.get("published", {}).items()
        },
        recovery_samples={k: len(v) for k, v in g["recovery"].items()},
    )


def summary(data):
    if not data:
        return None
    return dict(
        research=data.get("research"),
        **({"rules": data["rules"]} if "rules" in data else {}),
        policy=data.get("policy", "classic"),
        settled=bool(data.get("settle") and data["episode"] >= data["settle"]),
        age=data["age"],
        episode=data["episode"],
        mode=data["mode"],
        people=[
            dict(
                age=m["age"],
                motions=len(m["motion"]),
                rules=len(m["effects"]),
                position_model=bool(m["model"]["active"]),
                growth=growth_report(data, i)
                if "growth" in m and data.get("local")
                else None,
                proposed=len(m.get("growth", {}).get("programs", m["skills"])),
                active=sum(
                    x["active"]
                    for x in m.get("growth", {}).get("programs", m["skills"]).values()
                ),
                option_outcomes=m.get("option_outcomes", {}),
                activations=m["activations"],
                completed=m["completions"],
                peer_contexts=len(m["peers"]),
            )
            for i, m in enumerate(data["people"])
        ],
        recent=data["recent"][-5:],
    )


class Life:
    def __init__(self, data, learning=True, skills=True, research_store=None):
        self.data = data
        self.learning = learning
        policy = data.get("policy", "classic")
        self.minds = [
            Mind(m, skills) if policy == "classic" else Deliberate(m, policy, learning)
            for m in data["people"]
        ]
        self.locals = data.get("local", [])
        self.research_store = research_store
        if research_store:
            from ywm_world_research import refresh_pins

            refresh_pins(research_store, data, self.minds)
        if data.get("research") and not research_store:
            raise ValueError("resume this world with --research-store")
        if (
            research_store
            and policy != "classic"
            and any(m.model.get("published") for m in self.minds)
        ):
            from ywm_world_research import restore_costs

            restore_costs(research_store, self.minds)
        if data.get("research", {}).get("release"):
            from ywm_world_research import predictor

            self.minds[0].forecast = predictor(research_store, data["research"])

    def tick(self):
        data = self.data
        if self.research_store:
            from ywm_world_research import refresh_pins

            refresh_pins(self.research_store, data, self.minds)
        if not data["current"]:
            seed = data["seed"] + data["episode"]
            data["current"] = habitat(seed, data["mode"], data["agents"],
                                      rules=data.get("rules", "fixed"), origin=data["seed"])
            self.locals = data["local"] = [fresh() for _ in self.minds]
            data["episode"] += 1
        s = data["current"]
        rng = Random(f"{s['seed']}/{s['tick']}")
        settled = bool(data.get("settle") and data["episode"] >= data["settle"])
        if self.research_store:
            bodies = [
                (tuple(p), tuple(b))
                for p, b in zip(s["positions"], s["bodies"], strict=True)
            ]
            before = tuple(s["positions"][0])
            moves = dict(self.minds[0].m["motion"])
        decisions = interact(
            Habitat(s), self.minds, self.locals, s["seed"], rng, self.learning
        )
        if self.research_store:
            from ywm_world_research import observe, predictor

            if self.learning and isinstance(self.minds[0], Deliberate):
                from ywm_world_research import observe_costs

                observe_costs(self.research_store, data, self.minds, s, bodies)
            shift = moves.get(str(decisions[0][0]))
            first = self.minds[0]
            if first.forecast is None and self.learning:
                observe(self.research_store, data, s, before, shift)
                if data["research"].get("release"):
                    first.forecast = predictor(self.research_store, data["research"])
            elif first.forecast and shift and tuple(s["positions"][0]) != before:
                data["research"]["predictions"] += 1
                if first.forecast(before, shift) != tuple(s["positions"][0]):
                    data["research"]["mismatches"] += 1
                    raise ValueError(
                        "research motion disagreed with observed free step"
                    )
        data["age"] += 1
        dead = any(min(b) <= 0 for b in s["bodies"])
        if dead or s["tick"] % 240 == 0:
            if dead or not settled:
                for agent, local in zip(self.minds, self.locals, strict=True):
                    reason = "death" if dead else "map_end"
                    close_forecast(agent.m, local, reason)
                    finish(agent.m, local, reason, self.learning)
                    end_option(agent.m, local, "death" if dead else "map_end")
            row = {
                k: deepcopy(s[k])
                for k in ("seed", "tick", "bodies", "harvest", "blocked")
            }
            row["survived"] = all(min(b) > 0 for b in s["bodies"])
            if settled:
                row["elapsed_since_reset"] = s["tick"] - data.get("last_reset", 0)
                row["survived"] = not dead and row["elapsed_since_reset"] >= 240
                if dead:
                    data["last_reset"] = s["tick"]
            data["recent"].append(row)
            del data["recent"][:-100]
            if not settled:
                data["current"] = None
            elif dead:
                # Preserve the running world's clock, positions, resources and cooldowns.
                data["current"] = dict(s, bodies=[[90, 90] for _ in self.minds])
                for local in self.locals:
                    local.pop("last_reach", None)
                    local.update(trail=[], walked=False, stuck=0)
        return s, decisions


def frame(life, s, decisions):
    m = life.minds[0].m
    return dict(
        age=m["age"],
        episode=life.data["episode"],
        tick=s["tick"],
        grid=deepcopy(s["grid"]),
        positions=deepcopy(s["positions"]),
        body=list(s["bodies"][0]),
        view=[(x, y) for x, y, _ in Habitat(s).sense(0).cells],
        decision=decisions[0],
        goal=life.locals[0]["goal"],
        motions=len(m["motion"]),
        effects=len(m["effects"]),
        skills=sum(
            i["active"]
            for i in m.get("growth", {}).get("programs", m["skills"]).values()
        ),
        policy=life.data.get("policy", "classic"),
        deadline=life.locals[0].get("deadline"),
        target=life.locals[0].get("target"),
        calls=life.locals[0].get("calls", []),
        settled=bool(
            life.data.get("settle") and life.data["episode"] >= life.data["settle"]
        ),
        uses=m["activations"],
        completed=m["completions"],
        harvest=s["harvest"][0],
        position_model=bool(m["model"]["active"]),
    )


def display(f):
    grid = [["▦", "·", "●", "◆"][i] for row in f["grid"] for i in row]
    w = len(f["grid"][0])
    for i, (x, y) in enumerate(f["positions"]):
        grid[y * w + x] = "◎" if i == 0 else "△"
    print(
        "\033[H\033[J",
        f"YWM  {f['age']} 步  第 {f['episode']} 轮  体力/水分 {f['body']}  技能 {f['skills']}",
    )
    print(
        "\n".join(" ".join(grid[i : i + w]) for i in range(0, len(grid), w)), flush=True
    )


def play(
    path,
    seed=None,
    agents=None,
    mode=None,
    steps=600,
    replay=None,
    live=False,
    research_store=None,
    policy=None,
    settle=None,
    rules=None,
):
    if not 1 <= steps <= 1000000 or (replay and steps > 10000):
        raise ValueError("invalid step count")
    if replay and Path(path).resolve() == Path(replay).resolve():
        raise ValueError("replay cannot replace checkpoint")
    lib = Library(path)
    growth = lib.data["growth"]
    if "childhood" not in growth:
        if seed is None or seed < 0:
            raise ValueError("new world needs a nonnegative seed")
        growth["childhood"] = birth(
            seed,
            1 if agents is None else agents,
            mode or "grove",
            policy or "classic",
            settle,
            rules or "fixed",
        )
    data = growth["childhood"]
    if (
        policy is not None
        and policy != data.get("policy", "classic")
        or settle is not None
        and settle != data.get("settle")
    ):
        raise ValueError("cannot change policy or settlement of an existing checkpoint")
    if rules is not None and rules != data.get("rules", "fixed"):
        raise ValueError("cannot change rules of an existing checkpoint")
    if data["abi"] != 1 or any(
        v is not None and data[k] != v
        for k, v in (("seed", seed), ("agents", agents), ("mode", mode))
    ):
        raise ValueError("incompatible world, use another checkpoint")
    if research_store and Path(research_store).resolve() in {
        Path(p).resolve() for p in (path, replay) if p
    }:
        raise ValueError("research store must be separate")
    life = Life(data, research_store=research_store)
    frames = []
    try:
        for i in range(steps):
            s, decisions = life.tick()
            if live or replay:
                f = frame(life, s, decisions)
                if replay:
                    frames.append(f)
                if live:
                    display(f)
                    sleep(0.1)
            if (i + 1) % 250 == 0:
                lib.save()
    except KeyboardInterrupt:
        # Only completed periodic checkpoints are safe if interrupted mid-step.
        return summary(Library(path).data["growth"].get("childhood"))
    lib.save()
    if replay:
        template = Path(__file__).with_name("childhood.html").read_text()
        Path(replay).write_text(
            template.replace(
                "__FRAMES__",
                json.dumps(frames, separators=(",", ":"), allow_nan=False).replace(
                    "<", "\\u003c"
                ),
            )
        )
    return summary(data)


def experiment(seed=5000, training=24, tests=20):
    if not 1 <= training <= 10000 or not 1 <= tests <= 10000:
        raise ValueError("invalid episodes")
    data = birth(seed, 2, "grove")
    life = Life(data)
    while data["episode"] < training or data["current"]:
        life.tick()
    results = {}
    for mode in ("grove", "islands"):
        results[mode] = {}
        for arm in ("newborn", "rules", "skills"):
            runs = []
            for k in range(tests):
                state = birth(seed + training + k, 2, mode)
                if arm != "newborn":
                    state["people"][0] = deepcopy(data["people"][0])
                # Identical frozen peer and unseen maps for all arms.
                state["people"][1] = deepcopy(data["people"][1])
                m = state["people"][0]
                initial = m["activations"]
                sim = Life(state, learning=False, skills=arm == "skills")
                sim.minds[1].skills = True
                while not state["recent"]:
                    sim.tick()
                r = state["recent"][0]
                runs.append(
                    dict(
                        seed=r["seed"],
                        steps=r["tick"],
                        team_survived=r["survived"],
                        harvest=r["harvest"][0],
                        blocked=r["blocked"][0],
                        uses=m["activations"] - initial,
                    )
                )
            results[mode][arm] = dict(
                mean_steps=sum(r["steps"] for r in runs) / tests,
                wins=sum(r["team_survived"] for r in runs),
                uses=sum(r["uses"] for r in runs),
                runs=runs,
            )
    return dict(
        seed=seed,
        training=training,
        tests=tests,
        learner=summary(data),
        results=results,
    )
