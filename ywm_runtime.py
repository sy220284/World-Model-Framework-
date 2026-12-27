"""Public V10 entry point. All stages share one checkpoint and one live route."""

import argparse
import json
from pathlib import Path

import torch

from ywm_childhood import play, summary
from ywm_continual import describe, process, revert
from ywm_store import Library
from ywm_transfer import camera, enabled
from ywm_v3 import build, current, deploy, iterate
from ywm_v4 import grow, rollback, slots
from ywm_v5 import improve, undo


class Runtime:
    def __init__(self, path):
        self.path = Path(path)

    def status(self):
        lib = Library(self.path)
        data, _ = slots(lib)
        route = next(
            (
                e["route"]
                for e in reversed(lib.data["audit"])
                if e.get("event") in ("bridge", "bridge_fallback")
            ),
            None,
        )
        active = False
        if route:
            key = route["key"]
            program = (
                lib.lineage.roots().get(key)
                if lib.lineage.data["active"].get("occluded") == key
                else None
            )
            active = route["rule_id"] == lib.data["routes"].get(
                route["regime"]
            ) and bool(enabled(lib, route, program))
        return dict(
            version="10.0",
            world=summary(lib.data["growth"].get("childhood")),
            continual=describe(lib),
            level=data["level"],
            regime=route["regime"] if route else None,
            camera_enabled=active,
            practice_versions=len(data.get("practice", {}).get("history", [])),
            reserved=lib.data["reserved"],
        )

    def run(self, start, count=5, rounds=1, dimension=3):
        """Bootstrap if needed. Resume existing releases without retraining them."""
        if (
            not 2 <= count <= 50
            or not 1 <= rounds <= 20
            or start < 0
            or dimension not in (2, 3)
        ):
            raise ValueError("invalid experiment size")
        steps = []
        seed = start
        if not self.path.exists() or (
            self.status()["regime"] is None
            and (self.status()["continual"]["revision"] or self.status()["world"])
        ):
            event = build(self.path, seed, count, attach=self.path.exists())
            steps.append(dict(stage="model", status=event["status"]))
            if event["status"] != "evaluated":
                return dict(status="abstain", steps=steps, evidence=event)
            seed += 2000
        lib = Library(self.path)
        route = current(lib)
        if route["rule_id"] != lib.data["routes"].get(route["regime"]):
            return dict(status="abstain", reason="rule changed")
        state = self.status()
        for _ in range(2 - state["level"]):
            result = grow(self.path, seed)
            steps.append(
                dict(
                    stage="grow",
                    level=result["level"],
                    event=result["event"],
                    modules=result["modules"],
                )
            )
            if result["event"] != "promote":
                return dict(status="abstain", steps=steps)
            seed += 1000
        if not self.status()["camera_enabled"]:
            result = camera(self.path, seed, count)
            steps.append(
                dict(
                    stage="camera",
                    accepted=result["accepted"],
                    checks=result["checks"],
                    test=result["test"],
                )
            )
            seed += 1000
        for _ in range(rounds):
            result = improve(self.path, seed, count)
            steps.append(dict(stage="practice", **result))
            seed += 1000
        execution = deploy(self.path, seed, dimension)
        return dict(
            status=execution["status"],
            success=execution.get("success", False),
            steps=steps,
            execution=execution,
            checkpoint=self.status(),
        )

    def execute(
        self,
        mode,
        seed=None,
        count=5,
        rounds=1,
        dimension=3,
        source=None,
        budget=320,
        steps=600,
        agents=None,
        habitat=None,
        replay=None,
        live=False,
        research_store=None,
        policy=None,
        settle=None,
        rules=None,
    ):
        if mode == "world":
            return play(
                self.path,
                seed,
                agents,
                habitat,
                steps,
                replay,
                live,
                research_store,
                policy,
                settle,
                rules,
            )
        if mode == "revert":
            return revert(self.path)
        if mode == "stream":
            if not source:
                raise ValueError("stream needs --source JSONL")
            if Path(source).resolve() == self.path.resolve():
                raise ValueError("source cannot be checkpoint")
            events = []
            with open(source, encoding="utf-8") as f:
                for line, text in enumerate(f, 1):
                    if not text.strip():
                        continue
                    try:
                        event = process(self.path, json.loads(text), budget)
                    except (TypeError, KeyError, ValueError) as exc:
                        raise ValueError(f"record {line}: {exc}") from exc
                    events.append(event)
            return dict(events=events, checkpoint=self.status())

        if mode == "status":
            return self.status()
        if mode == "undo":
            return undo(self.path)
        if mode == "rollback":
            return rollback(self.path)
        if seed is None:
            raise ValueError("provide a fresh --seed")
        if mode == "run":
            return self.run(seed, count, rounds, dimension)
        if mode == "deploy":
            return deploy(self.path, seed, dimension)
        if mode == "grow":
            return grow(self.path, seed)
        if mode == "iterate":
            return iterate(self.path, seed, count)
        if mode == "camera":
            return camera(self.path, seed, count)
        if mode == "practice":
            return improve(self.path, seed, count)
        raise ValueError("unknown operation")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=(
            "world",
            "stream",
            "revert",
            "run",
            "deploy",
            "grow",
            "iterate",
            "camera",
            "practice",
            "status",
            "undo",
            "rollback",
        ),
    )
    parser.add_argument("checkpoint")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--dimension", type=int, choices=(2, 3), default=3)
    parser.add_argument("--source")
    parser.add_argument("--budget", type=int, default=320)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--agents", type=int, choices=(1, 2))
    parser.add_argument("--habitat", choices=("grove", "islands"))
    from ywm_deliberation import POLICIES

    from ywm_habitat import RULES
    parser.add_argument("--rules", choices=RULES)
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument(
        "--settle", type=int, help="Keep this map and its clock starting with episode N"
    )
    parser.add_argument("--research-store")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--replay")
    args = vars(parser.parse_args())
    try:
        result = Runtime(args.pop("checkpoint")).execute(**args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
