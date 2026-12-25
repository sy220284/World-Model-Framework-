"""Independent camera admission. Synthetic interception scores grant no camera rights."""

from ywm_bridge import gate, trial
from ywm_rules import Rule
from ywm_store import Library


def signature(data, route):
    # Evaluation metadata changes even when a challenger loses.
    identity = {
        k: route[k]
        for k in ("regime", "rule_id", "active_weight", "alternatives")
        if k in route
    }
    if route["active_weight"]:
        identity["key"] = route["key"]
    return dict(
        keys={k: s["active"][k] for k, s in data["slots"].items()}, route=identity
    )


def enabled(lib, route, program):
    data = lib.data["growth"].get("six")
    if not data or data["level"] != 2 or (route["active_weight"] and not program):
        return None
    record = data.get("camera", {})
    if record.get("accepted") and record["signature"] == signature(data, route):
        from ywm_v4 import slots

        baseline = slots(lib)[1]
        if "bank" in record:
            from ywm_practice import restore

            return restore(record["bank"])
        return baseline
    return None


def camera(path, start, count):
    from ywm_v4 import slots
    from ywm_v3 import current, reserve

    lib = Library(path)
    route = current(lib)
    name = route["regime"]
    data, bank = slots(lib)
    if data["level"] != 2 or not 1 <= count <= 100:
        raise ValueError("need a second-generation release and 1 to 100 trials")
    if route["rule_id"] != lib.data["routes"].get(name):
        raise ValueError("rule changed")
    weight = route["active_weight"]
    key = route["key"]
    if weight and lib.lineage.data["active"].get("occluded") != key:
        raise ValueError("program changed")
    program = lib.lineage.roots()[key] if weight else None
    incumbent = enabled(lib, route, program)
    reserve(lib, start)
    rule = lib.get(name)
    alternatives = [Rule(**r) for r in route["alternatives"]]

    def pairs(base):
        return {
            str(d): [
                [
                    trial(
                        rule,
                        alternatives,
                        name,
                        s,
                        d,
                        program,
                        weight=weight,
                        modules=m,
                    )
                    for m in (incumbent, bank)
                ]
                for s in range(base, base + count)
            ]
            for d in (2, 3)
        }

    checks = pairs(start)
    accepted = gate(checks) and all(
        b["proposals"] for pairs_ in checks.values() for a, b in pairs_
    )
    record = dict(
        event="camera",
        seed=start,
        count=count,
        accepted=accepted,
        signature=signature(data, route),
        checks=checks,
    )
    if accepted or incumbent is None:
        data["camera"] = record
    data["events"].append(record)
    lib.save()
    return dict(**record, test=pairs(start + 500))
