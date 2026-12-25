"""Integrated research prototype: perception, dynamics, planning, replay."""

from collections import deque
from copy import deepcopy
import math
import torch
from ywm_env import Environment, Perception, parse_goal
from ywm_memory import Replay
from ywm_graph import Graph, Node, Gate
from ywm_learning import learn, Episode


class System:
    def __init__(self, model, env=None, seed=7):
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
                lambda pair: self.model(*pair)[0],
            )
        )
        self.graph.register(
            Node(
                "势.rollout",
                "rollout_input",
                "future",
                lambda pair: self.model.rollout(*pair)[0],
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
                return [
                    System(model, deepcopy(self.env), seed).run(
                        command, steps=10, seed=seed
                    )["final_distance"]
                    for seed in control_cases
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
    def action(self, x, goal, horizon=5, candidates=128):
        if candidates < 2 or horizon < 1:
            raise ValueError("invalid planning budget")
        if hasattr(self, "evaluation_state"):
            self.rng.set_state(self.evaluation_state)
        a = torch.zeros(candidates, horizon, len(x), 2)
        a[:, :, 0] = torch.randn(candidates, horizon, 2, generator=self.rng) * 0.08
        a[0] = 0
        a[1, :, 0] = (goal - x[0, :2] - x[0, 2:] * horizon).clamp(-0.1, 0.1) / horizon
        a = a.clamp(-0.1, 0.1)
        y = self.graph.execute("势.rollout", (x[None].expand(candidates, -1, -1), a))
        cost = (y[:, -1, 0, :2] - goal).square().sum(-1) + 0.01 * a.square().sum(
            (1, 2, 3)
        )
        return a[cost.argmin(), 0]

    def run(self, command, steps=20, control=True, *, seed=None, explore=False):
        if steps < 1:
            raise ValueError("invalid steps")
        if seed is not None:
            self.env.seed = seed
        if f"env:{self.env.seed}" in self.used_audits:
            raise ValueError("audit seed cannot enter replay")
        goal = self.graph.execute("用.goal", command)
        self.env.reset()
        self.perception.reset()
        x = self.graph.execute("象.observe", self.env.render())
        states = [x]
        actions = []
        initial = float((self.env.state[0, :2] - goal).norm())
        for _ in range(steps):
            if explore:
                a = torch.empty(len(x), 2).uniform_(-0.08, 0.08, generator=self.rng)
            else:
                a = (
                    self.graph.execute(self.policy, (x, goal))
                    if control
                    else torch.zeros(len(x), 2)
                )
            self.env.step(a)
            x = self.graph.execute("象.observe", self.env.render())
            states.append(x)
            actions.append(a)
        trajectory = torch.stack(states)
        controls = torch.stack(actions)
        self.replay.add(trajectory[None], controls[None])
        # Velocity becomes observable after the first pair of frames.
        if steps >= 2:
            key = f"env:{self.env.seed}"
            self.exposed.add(key)
            self.replay.episodes[key] = Episode(key, trajectory[1:], controls[1:])
            if len(self.replay.episodes) > self.replay.capacity:
                del self.replay.episodes[next(iter(self.replay.episodes))]
        return dict(
            initial_distance=initial,
            final_distance=float((self.env.state[0, :2] - goal).norm()),
        )
