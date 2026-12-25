"""Integrated research prototype: perception, dynamics, planning, replay."""

from collections import deque
from dataclasses import replace
from ywm_planning import Planner
from ywm_clock import advance, roll
from copy import deepcopy
import math
import torch
from ywm_env import Environment, Perception, parse_goal
from ywm_memory import Replay
from ywm_graph import Graph, Node, Gate
from ywm_learning import learn
from ywm_state import result


class System:
    def __init__(self, model, env=None, seed=7, *, planner=Planner(), alternatives=()):
        self.tick = 0
        self.planner = planner
        self.alternatives = tuple(alternatives)
        self.model = model
        self.env = env or Environment()
        self.perception = Perception()
        self.replay = Replay(seed=seed)
        self.rng = torch.Generator().manual_seed(seed)
        self.graph = Graph()
        self.graph.register(
            Node(
                "象.observe",
                "image",
                "state",
                lambda image: self.perception.observe(image),
            )
        )
        self.graph.register(
            Node(
                "变.transition",
                "transition_input",
                "state",
                lambda pair: advance(self.model, *pair, self.tick)[0],
            )
        )
        self.graph.register(
            Node(
                "势.rollout",
                "rollout_input",
                "future",
                lambda pair: roll(self.model, *pair, self.tick)[0],
            )
        )
        self.graph.register(
            Node("用.plan", "state_goal", "action", lambda pair: self.action(*pair))
        )
        self.graph.register(Node("用.goal", "command", "goal", parse_goal))
        self.policy = "用.plan"
        self.versions = deque(maxlen=8)
        self.audit = []
        self.exposed = set()
        self.used_audits = set()

    def discover_policy(self, train, holdout, score, budget=128, *, gate=Gate()):
        # Keep evaluation draws isolated from the generator used for live planning.

        state = self.rng.get_state()
        self.evaluation_state = state
        try:
            candidate = self.graph.discover(
                "state_goal", "action", train, holdout, score, budget, gate=gate
            )
        finally:
            self.rng.set_state(state)
            del self.evaluation_state
        if candidate is not None:
            self.versions.append((self.model, self.policy))
            self.policy = candidate.name
        return candidate

    def update(
        self, selection, audit, retention, *, gate, control_cases, command, **kwargs
    ):
        """Require paired control checks against the incumbent on fresh seeds."""
        parse_goal(command)
        control_cases = tuple(control_cases)
        if not control_cases or len(set(control_cases)) != len(control_cases):
            raise ValueError("independent control seeds required")
        selection, audit, retention = map(tuple, (selection, audit, retention))
        train = tuple(self.replay.episodes.values())
        ids = {f"env:{seed}" for seed in control_cases}
        if (ids | {e.key for e in audit}) & self.exposed:
            raise ValueError("previously exposed audit or control seed")
        if ids & (
            self.used_audits
            | {e.key for group in (train, selection, audit, retention) for e in group}
        ):
            raise ValueError("overlapping control episodes")
        if any(
            e.key in self.used_audits
            for group in (train, selection, audit, retention)
            for e in group
        ):
            raise ValueError("used audit episode")
        if self.policy != "用.plan":
            raise ValueError("custom policy needs a matching control evaluator")
        candidate, record = learn(
            self.model, train, selection, audit, retention, gate=gate, **kwargs
        )
        self.exposed.update(
            e.key for group in (train, selection, retention) for e in group
        )
        if "audit_after" in record:
            self.used_audits.update(e.key for e in audit)
        if candidate is not None:
            self.used_audits.update(ids)

            def evaluate(model):
                outcomes = [
                    System(
                        model,
                        deepcopy(self.env),
                        seed,
                        planner=self.planner,
                        alternatives=self.alternatives,
                    ).run(command, steps=10, seed=seed)
                    for seed in control_cases
                ]
                return [
                    r["final_distance"] + 1000 * r.get("contacts", 0) for r in outcomes
                ]

            old, new = evaluate(self.model), evaluate(candidate)
            record.update(
                control_before=old,
                control_after=new,
                control_seeds=control_cases,
                command=command,
            )
            if not all(map(math.isfinite, old + new)) or sum(new) >= sum(old):
                record.update(accepted=False, reason="control")
            else:
                self.versions.append((self.model, self.policy))
                self.model = candidate
        self.audit.append(record)
        return record

    def rollback(self):
        if not self.versions:
            raise ValueError("no previous version")
        self.model, self.policy = self.versions.pop()
        self.audit.append({"reason": "rollback", "policy": self.policy})

    @torch.no_grad()
    def action(self, x, goal, horizon=None, candidates=None):
        if hasattr(self, "evaluation_state"):
            self.rng.set_state(self.evaluation_state)
        planner = replace(
            self.planner,
            horizon=self.planner.horizon if horizon is None else horizon,
            candidates=self.planner.candidates if candidates is None else candidates,
        )
        if isinstance(goal, tuple):
            mode, targets = goal
        else:
            mode, targets = "move", goal.expand(planner.horizon, 2)
        return planner.choose(
            lambda pair: self.graph.execute("势.rollout", pair),
            self.rng,
            x,
            targets,
            mode,
            self.alternatives,
            tick=self.tick,
            obstacle=getattr(self.env, "obstacle_radius", None),
        )

    def run(
        self,
        command,
        steps=20,
        control=True,
        *,
        seed=None,
        explore=False,
        mode="move",
        velocity=(0.0, 0.0),
    ):
        if steps < 1:
            raise ValueError("invalid steps")
        if seed is not None:
            self.env.seed = seed
        if f"env:{self.env.seed}" in self.used_audits:
            raise ValueError("audit seed cannot enter replay")
        goal = self.graph.execute("用.goal", command)
        speed = torch.as_tensor(velocity, dtype=goal.dtype)
        if (
            mode not in ("move", "hold", "track")
            or speed.shape != (2,)
            or not torch.isfinite(speed).all()
            or (mode != "track" and speed.any())
        ):
            raise ValueError("invalid target")
        targets = (
            goal + torch.arange(1, steps + self.planner.horizon + 1)[:, None] * speed
        )
        distances = []
        invalid_frames = 0
        self.env.reset()
        self.perception.reset()
        x = self.graph.execute("象.observe", self.env.render())
        states = [x]
        actions = []
        initial = float((self.env.state[0, :2] - goal).norm())
        for t in range(steps):
            self.tick = t
            h = (
                min(self.planner.horizon, steps - t)
                if self.planner.deadline
                else self.planner.horizon
            )
            objective = (mode, targets[t : t + h]) if self.policy == "用.plan" else goal
            if self.policy != "用.plan" and mode != "move":
                raise ValueError("custom policy only supports move")
            if explore:
                a = torch.empty(len(x), 2).uniform_(-0.08, 0.08, generator=self.rng)
            else:
                a = (
                    self.graph.execute(self.policy, (x, objective))
                    if control
                    else torch.zeros(len(x), 2)
                )
            with torch.no_grad():
                self.perception.prior = roll(self.model, x[None], a[None, None], t)[0][
                    0, 0
                ]
            self.env.step(a)
            self.tick = t + 1
            distances.append(float((self.env.state[0, :2] - targets[t]).norm()))
            x = self.graph.execute("象.observe", self.env.render())
            invalid_frames += int(not self.perception.belief.valid.all())
            states.append(x)
            actions.append(a)
        trajectory = torch.stack(states)
        controls = torch.stack(actions)
        key = f"env:{self.env.seed}"
        self.exposed.add(key)
        self.replay.add(
            trajectory[None], controls[None], key=key, skip=1, valid=not invalid_frames
        )
        return dict(
            initial_distance=initial,
            invalid_frames=invalid_frames,
            energy=float(controls.square().sum()),
            jitter=float(controls.diff(dim=0).square().sum()),
            **result(
                distances,
                float(self.env.state[0, 2:].norm()),
                getattr(self.env, "contacts", 0),
                mode,
            ),
        )
