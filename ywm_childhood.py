"""V11. Persist the learner AND its current life. No wall clock in decisions."""

from copy import deepcopy
from random import Random
from time import sleep
from pathlib import Path
import json
from ywm_infant import Mind, newborn, fresh, record
from ywm_habitat import Habitat, Environment, habitat
from ywm_store import Library


def birth(seed, agents, mode):
    return dict(
        abi=1,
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


def summary(data):
    if not data:
        return None
    return dict(
        research=data.get("research"),
        age=data["age"],
        episode=data["episode"],
        mode=data["mode"],
        people=[
            dict(
                age=m["age"],
                motions=len(m["motion"]),
                rules=len(m["effects"]),
                position_model=bool(m["model"]["active"]),
                proposed=len(m["skills"]),
                active=sum(x["active"] for x in m["skills"].values()),
                activations=m["activations"],
                completed=m["completions"],
                peer_contexts=len(m["peers"]),
            )
            for m in data["people"]
        ],
        recent=data["recent"][-5:],
    )


class Life:
    def __init__(self, data, learning=True, skills=True, research_store=None):
        self.data = data
        self.learning = learning
        self.minds = [Mind(m, skills) for m in data["people"]]
        self.locals = data.get("local", [])
        self.research_store = research_store
        if data.get("research") and not research_store:
            raise ValueError("resume this world with --research-store")
        if data.get("research", {}).get("release"):
            from ywm_world_research import predictor

            self.minds[0].forecast = predictor(research_store, data["research"])

    def tick(self):
        data = self.data
        if not data["current"]:
            seed = data["seed"] + data["episode"]
            data["current"] = habitat(seed, data["mode"], data["agents"])
            self.locals = data["local"] = [fresh() for _ in self.minds]
            data["episode"] += 1
        s = data["current"]
        rng = Random(f"{s['seed']}/{s['tick']}")
        if self.research_store:
            before = tuple(s["positions"][0])
            moves = dict(self.minds[0].m["motion"])
        decisions = interact(
            Habitat(s), self.minds, self.locals, s["seed"], rng, self.learning
        )
        if self.research_store:
            from ywm_world_research import observe, predictor

            shift = moves.get(str(decisions[0][0]))
            first = self.minds[0]
            if first.forecast is None:
                observe(self.research_store, data, s, before, shift)
                if data["research"]["release"]:
                    first.forecast = predictor(self.research_store, data["research"])
            elif shift and tuple(s["positions"][0]) != before:
                data["research"]["predictions"] += 1
                if first.forecast(before, shift) != tuple(s["positions"][0]):
                    data["research"]["mismatches"] += 1
                    raise ValueError(
                        "research motion disagreed with observed free step"
                    )
        data["age"] += 1
        if any(min(b) <= 0 for b in s["bodies"]) or s["tick"] >= 240:
            row = {
                k: deepcopy(s[k])
                for k in ("seed", "tick", "bodies", "harvest", "blocked")
            }
            row["survived"] = all(min(b) > 0 for b in s["bodies"])
            data["recent"].append(row)
            del data["recent"][:-100]
            data["current"] = None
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
        skills=sum(i["active"] for i in m["skills"].values()),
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
            seed, 1 if agents is None else agents, mode or "grove"
        )
    data = growth["childhood"]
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
