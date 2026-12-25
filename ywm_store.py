"""Single-writer JSON memory. Never load executable code from a checkpoint."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from ywm_lineage import initial, Lineage
from ywm_rules import Rule, loss, distinct


class Library:
    def __init__(self, path):
        self.path = Path(path)
        self.data = {
            "schema": 1,
            "growth": initial(),
            "reserved": [],
            "rules": [],
            "routes": {},
            "versions": [],
            "skills": {},
            "audit": [],
            "used": [],
        }
        if self.path.exists():
            data = json.loads(self.path.read_text())
            data.setdefault("growth", initial())
            if data.keys() != self.data.keys() or data["schema"] != 1:
                raise ValueError("unknown checkpoint schema")
            self.data = data
            for item in data["rules"]:
                Rule(**item["rule"])
            for routes in [data["routes"], *data["versions"]]:
                if any(
                    type(i) != int or not 0 <= i < len(data["rules"])
                    for i in routes.values()
                ):
                    raise ValueError("broken rule dependency")

        self.lineage = Lineage(self)

    def save(self):
        raw = json.dumps(self.data, allow_nan=False, indent=2)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=self.path.parent, delete=False) as f:
            f.write(raw)
        Path(f.name).replace(self.path)

    def get(self, context):
        i = self.data["routes"][context]
        return Rule(**self.data["rules"][i]["rule"])

    def retrieve(self, probe, limit=1e-7):
        if not probe or {e.key for e in probe}.intersection(self.data["used"]):
            raise ValueError("invalid probe")
        scored = [
            (loss(Rule(**self.data["rules"][i]["rule"]), probe), i)
            for i in sorted(set(self.data["routes"].values()))
        ]
        if scored:
            error, i = min(scored)
            if error <= limit:
                return Rule(**self.data["rules"][i]["rule"])
        return None

    def promote(
        self, context, rule, seen, audit, retention, controls, control_seeds, limit=1e-5
    ):
        # Re-evaluate each active route on fresh episodes from its original environment.
        if set(retention) != set(self.data["routes"]):
            raise ValueError("missing retention context")
        distinct(seen, audit, *retention.values())
        keys = [e.key for rows in [seen, audit, *retention.values()] for e in rows]
        keys.extend(f"env:{i}" for i in control_seeds)
        if (
            not control_seeds
            or len(set(keys)) != len(keys)
            or set(keys) & set(self.data["used"])
        ):
            raise ValueError("exposed episodes")
        old, new = controls
        if (
            len(old) != len(new)
            or len(old) != len(control_seeds)
            or not all(math.isfinite(v) and v >= 0 for v in [*old, *new])
        ):
            raise ValueError("invalid control trials")
        metrics = {}
        for name, rows in retention.items():
            prior = self.get(name)
            before = loss(prior, rows)
            after = loss(rule if name == context else prior, rows)
            metrics[name] = [before, after]
        value = loss(rule, audit)
        ok = (
            math.isfinite(value)
            and value <= limit
            and sum(new) <= sum(old) + 1e-7
            and all(b <= a * 1.05 + 1e-12 for a, b in metrics.values())
        )
        if context in retention:
            ok = ok and value < loss(self.get(context), audit)
        self.data["used"].extend(keys)
        record = dict(
            context=context,
            accepted=ok,
            mse=value,
            control=[old, new],
            retention=metrics,
            keys=keys,
        )
        self.data["audit"].append(record)
        if ok:
            self.data["versions"].append(self.data["routes"].copy())
            self.data["rules"].append(
                dict(rule=rule.export(), evidence=len(self.data["audit"]) - 1)
            )
            self.data["routes"][context] = len(self.data["rules"]) - 1
        self.save()
        return record

    def rollback(self):
        if not self.data["versions"]:
            raise ValueError("no previous version")
        self.data["routes"] = self.data["versions"].pop()
        self.data["audit"].append({"event": "rollback"})
        self.save()
