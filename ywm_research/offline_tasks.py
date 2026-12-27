"""Explicit publication of a replayed offline discovery. Reports alone grant no rights."""

from .backends import NumericContract
from .discovery_bridge import _strict_score
from .interventions import discover_interventions, _pairs
from .joint_transfer import _bind
from .memory import canonical_hash
from .relation_discovery import discover_relations, _value
from .runtime import _content
from .stage_runtime import StageStep
from .stage_tasks import InputBinding, TaskContract, _project
from .structure import Capability, Expr
from .world import Observation, Value, World, is_unpadded_text


def _examples(world, names, hit, target, changed):
    """Project paired differences, never exposing either future as a predictor."""
    index = {(o.episode, o.entity, o.time): o for o in world.observations}
    queries, labels = [], []
    for o in world.observations:
        if changed:
            if o.entity != "control" or o.time != 0:
                continue
            other = index[o.episode, "treatment", 0]
            if other.attributes[changed] == o.attributes[changed]:
                continue
            after = index[o.episode, "control", 1]
            treated = index[o.episode, "treatment", 1]
            attrs = {k: o.attributes[k] for k in names}
            attrs["treated." + changed] = other.attributes[changed]

            def response(k):
                return treated.attributes[k].value - after.attributes[k].value

            y = response(hit["left"])
            if hit["right"]:
                y -= hit["ratio"] * response(hit["right"])
        else:
            after = index.get((o.episode, o.entity, o.time + 1))
            if after is None:
                continue
            attrs = {k: o.attributes[k] for k in names}
            y = _value(dict(after.numeric_features(names)), hit["fields"])
        queries.append(Observation(o.id, o.episode, o.domain, o.entity, o.time, attrs))
        labels.append(
            Observation(
                after.id,
                o.episode,
                o.domain,
                o.entity,
                after.time,
                {target: Value("number", y, hit["unit"])},
            )
        )
    return World(world.domain, queries), World(world.domain, labels)


def publish_offline(
    memory,
    train,
    validation,
    final,
    fresh,
    *,
    source,
    context,
    fields,
    changed=None,
    budget=96,
    grow=False,
):
    """Reconstruct a unique nominated expression, then test on a fourth split."""
    worlds = (train, validation, final, fresh)
    if any(w.domain != train.domain or w.schema != train.schema for w in worlds):
        raise ValueError("incompatible discovery schema")
    if (
        not is_unpadded_text(source)
        or not isinstance(fields, (list, tuple))
        or not 1 <= len(fields) <= 2
    ):
        raise ValueError("explicit field selector and source required")
    if changed:
        report = discover_interventions(train, validation, final, grow=grow)
        names = tuple(train.schema)
        extra = "treated." + changed
        if extra in names:
            raise ValueError("ambiguous treatment column")
        hits = [
            h
            for h in report["responses"]
            if h["changed"] == changed
            and [k for k in (h["left"], h["right"]) if k is not None] == list(fields)
        ]
        seen = (set(), set(), set())
        for w in worlds:
            pairs = _pairs(w, names, seen)
        if len(pairs.get(changed, ())) < 12:
            raise ValueError("insufficient fresh interventions")
    else:
        report = discover_relations(train, validation, final, budget=budget)
        names = report["inputs"]
        hits = [h for h in report["relations"] if h["fields"] == list(fields)]
    if len(hits) != 1 or not hits[0]["confirmed"]:
        raise ValueError("selected discovery not independently confirmed")
    hit = hits[0]
    features = {k: train.schema[k][1] for k in names}
    if changed:
        expr = Expr.from_json(hit["expression"])
        features[extra] = features[changed]
        treated = _bind(
            expr, {k: Expr.var(extra if k == changed else k) for k in names}
        )
        cap = Capability(tuple(sorted(features)), Expr.call("sub", treated, expr))
    else:
        cap = Capability.from_json(hit["model"])
    cap.expr.validate({}, allowed_vars=features)
    if set(cap.params) != set(features):
        raise ValueError("incomplete predictor binding")
    identity = dict(
        scope=report["scope"],
        fields=list(fields),
        changed=changed,
        ratio=hit.get("ratio"),
    )
    key = canonical_hash(identity)
    target = "estimate." + key
    if target in train.schema:
        raise ValueError("reserved target")
    step = StageStep(
        "势",
        context,
        NumericContract(train.domain, tuple(features.items()), target, hit["unit"]),
        TaskContract(
            "offline." + key, tuple(InputBinding(k, "observed") for k in features), 1
        ),
    )
    prior = {}
    for w, role in zip(worlds[:3], ("train", "validation", "blind"), strict=True):
        prior.setdefault(role, []).extend(
            dict(
                source=source, episode=o.episode, sample_id=o.id, payload=o.to_record()
            )
            for o in w.observations
        )
    # Retain original learning, selection and final raw identities. Fresh
    # outcomes belong only to admission, and may not overlap the original pool.
    used = set()
    projections = []
    for w in worlds:
        q, o = _examples(w, names, hit, target, changed)
        if w is fresh and (
            len(q.observations) < 8 or len({r.episode for r in q.observations}) < 2
        ):
            raise ValueError("need fresh independent episodes")
        for row in q.observations:
            signature = tuple(row.attributes[k].value for k in sorted(features))
            if signature in used:
                raise ValueError("duplicate predictor input")
            used.add(signature)
        if w is train or w is fresh:
            projections.append(
                _project(
                    memory,
                    step,
                    q,
                    o,
                    source,
                    (),
                    None,
                    "train" if w is train else "validation",
                )
            )
    if {r.id for r in fresh.observations} & {
        r.id for w in worlds[:3] for r in w.observations
    } or {r.episode for r in fresh.observations} & {
        r.episode for w in worlds[:3] for r in w.observations
    }:
        raise ValueError("fresh observations already exposed")
    (x, y, t, tp), (vx, vy, v, vp) = projections
    a, b = _strict_score(cap, x, y)
    c, d = _strict_score(cap, vx, vy)
    passed = all(z is not None and z <= 1e-8 for z in (a, c)) and max(b, d) <= 1e-4
    program = _content(cap)
    refs = {role: memory._sample_request(rows, role) for role, rows in prior.items()}
    proof = dict(
        version=1,
        source=source,
        label_identity_version=1,
        step_hash=canonical_hash(step.to_record()),
        producer_release_ids=[],
        train=tp,
        validation=vp,
        discovery=dict(
            offline=identity,
            contract_id=key,
            original_confirmation=hit,
            frozen_digest=canonical_hash(report["worlds"]),
            program_hash=canonical_hash(program),
            prior_roles_digest=canonical_hash(refs),
            fresh_digest=fresh.digest(),
            fresh_ids=[r.id for r in fresh.observations],
            fresh_episodes=sorted({r.episode for r in fresh.observations}),
            max_absolute_errors=dict(train=b, validation=d),
        ),
    )
    event = memory._publish_stage_task(
        context,
        step.signature(),
        program,
        t,
        v,
        proof,
        passed,
        dict(train_mse=a, mse=c),
        prior_exposures=prior,
        worlds=worlds,
    )
    rid = event["release"]["id"]
    return dict(
        published=passed and memory.get(rid)["status"] == "active",
        release_id=rid,
        step=step.to_record(),
        identity=identity,
        program=program,
        validation_mse=c,
    )
