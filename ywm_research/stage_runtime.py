"""Execute verified, explicitly composed stages on immutable tabular facts.

Stages are authored numeric transformations/estimates/scores in the standalone
research domains. A stage label is part of the validated release contract, not
an inferred role or permission to control anything. Derived results are local
to one observation in one execution and never become observations themselves.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from .backends import NumericContract
from .memory import Memory, canonical_hash
from .runtime import _resolve_release
from .stage_tasks import TaskContract, verify_task_admission
from .world import SixStage, Value, World


ABI = 1
SCOPE = "offline_derived_numeric_facts"
TASK_SCOPE = "offline_versioned_task_estimates"
MAX_OBSERVATIONS = 4096


@dataclass(frozen=True, slots=True)
class StageStep:
    """One declared stage, context, and exact numeric field/unit contract."""

    stage: SixStage | str
    context: str
    contract: NumericContract
    task_contract: TaskContract | None = None

    def __post_init__(self):
        try:
            stage = SixStage(self.stage)
        except (ValueError, TypeError) as exc:
            raise ValueError("unknown semantic stage") from exc
        if (not isinstance(self.context, str) or not self.context.strip()
                or self.context != self.context.strip() or len(self.context) > 256
                or "\0" in self.context):
            raise ValueError("invalid stage capability context")
        if not isinstance(self.contract, NumericContract):
            raise ValueError("stage requires a numeric contract")
        if self.task_contract is not None:
            if not isinstance(self.task_contract,TaskContract):
                raise ValueError("invalid optional stage task contract")
            self.task_contract.validate(self.contract,stage)
        object.__setattr__(self, "stage", stage)

    def signature(self):
        return {"numeric_contract": self.contract.to_record(),
                "stage": self.stage.value,
                **({"task_contract":self.task_contract.to_record()} if self.task_contract else {})}

    def to_record(self):
        return {"context":self.context,**self.signature()}

    @classmethod
    def from_record(cls, record):
        if not isinstance(record, dict) or set(record) not in (
            {"stage","context","numeric_contract"},{"stage","context","numeric_contract","task_contract"}
        ):
            raise ValueError("stage step requires stage, context and numeric_contract")
        return cls(record["stage"], record["context"],
                   NumericContract.from_record(record["numeric_contract"]),
                   TaskContract.from_record(record["task_contract"]) if "task_contract" in record else None)


def _steps(steps):
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)) or not 1 <= len(steps) <= 6:
        raise ValueError("provide one to six ordered stage steps")
    plan = tuple(s if isinstance(s, StageStep) else StageStep.from_record(s) for s in steps)
    if any(s.task_contract is not None for s in plan) and any(s.task_contract is None for s in plan):
        raise ValueError("versioned task plans cannot mix legacy manual stages")
    order = tuple(SixStage)
    indices = tuple(order.index(s.stage) for s in plan)
    if any(a >= b for a, b in zip(indices, indices[1:])):
        raise ValueError("stage order must follow 象→数→理→变→势→用 without duplicates")
    if len({s.contract.target for s in plan}) != len(plan):
        raise ValueError("two stages cannot claim the same derived field")
    return plan


def _plan(steps):
    """Decode a release-pinned suggestion or a legacy dynamically routed array."""
    if not isinstance(steps,dict):
        return _steps(steps),None
    if (set(steps)!={"version","steps","release_ids"} or type(steps["version"]) is not int
            or steps["version"]!=ABI or not isinstance(steps["release_ids"],list)):
        raise ValueError("invalid versioned stage plan envelope")
    plan=_steps(steps["steps"])
    ids=tuple(steps["release_ids"])
    if (not all(step.task_contract is not None for step in plan) or len(ids)!=len(plan)
            or any(not isinstance(rid,str) or len(rid)!=64 or
                   any(c not in "0123456789abcdef" for c in rid) for rid in ids)
            or len(set(ids))!=len(ids)):
        raise ValueError("stage plan must pin every selected versioned release")
    return plan,ids


def _resolve(memory, step):
    signature = step.signature()
    active = memory.active(context=step.context, signature=signature)
    if len(active) != 1:
        raise ValueError(f"{step.stage.value}: no exact active stage release")
    release = active[0]
    if (release["status"] != "active" or release["context"] != step.context
            or release["signature"] != signature or not isinstance(release["evidence"], dict)
            or release["evidence"].get("passed") is not True):
        raise ValueError(f"{step.stage.value}: stage release lacks exact validated evidence")
    if step.task_contract is not None:
        # The normal numeric/reuse resolver intentionally excludes this more
        # restrictive task ABI. Reuse its immutable-content and claim checks,
        # then require genuine task admission and a standalone expression.
        from .growth_memory import _verified_record
        _,_,deps,cap,_=_verified_record(memory,release["id"],True)
        if deps:
            raise ValueError("versioned task currently requires a standalone symbolic program")
        cap.expr.validate({},allowed_vars=cap.params)
        verify_task_admission(memory,step,release)
        library={}
    else:
        cap, library = _resolve_release(memory, release["id"])
    if set(cap.params) != set(step.contract.feature_names):
        raise ValueError(f"{step.stage.value}: expression parameters do not match stage contract")
    return release, cap, library


def run_stages(memory: Memory, steps, world: World):
    """Return a complete, deterministic receipt of exact active capabilities.

    The ledger and world are read-only here. A ledger revision change during
    execution rejects the batch instead of returning a mixed-version receipt.
    The receipt describes computations, not new facts, verified outcomes, or
    commands to an external environment.
    """
    if not isinstance(memory, Memory) or not isinstance(world, World):
        raise ValueError("stage execution requires Memory and an observed World")
    if not 1 <= len(world.observations) <= MAX_OBSERVATIONS:
        raise ValueError("stage execution requires a bounded nonempty world")
    plan,selected = _plan(steps)
    originals = {name for row in world.observations for name in row.attributes}
    for step in plan:
        if step.contract.domain != world.domain:
            raise ValueError(f"{step.stage.value}: stage contract and world domains differ")
        if step.contract.target in originals:
            raise ValueError(f"{step.stage.value}: derived target would overwrite an original observation")

    revision = memory.status()["revision"]
    try:
        resolved = tuple(_resolve(memory, step) for step in plan)
    except ValueError as exc:
        if selected is not None:
            raise ValueError(f"stale or invalid selected stage plan: {exc}; request a new plan") from exc
        raise
    if selected is not None and tuple(r["id"] for r,_,_ in resolved)!=selected:
        raise ValueError("stale stage plan: selected release changed; request a new plan")
    values = {row.id: {} for row in world.observations}
    provenance = {row.id: {} for row in world.observations}
    executions = []
    for step, (release, cap, library) in zip(plan, resolved, strict=True):
        contract = step.contract
        for row in world.observations:
            inputs, units, sources = {}, {}, {}
            for name, unit in contract.features:
                if name in row.attributes:
                    value = row.attributes[name]
                    sources[name] = {"kind": "observed", "observation_id": row.id}
                elif name in values[row.id]:
                    value = values[row.id][name]
                    sources[name] = dict(provenance[row.id][name])
                else:
                    raise ValueError(f"{step.stage.value}/{row.id}: required input missing: {name}")
                if step.task_contract is not None:
                    step.task_contract.binding(name).verify_source(sources[name])
                if value.kind != "number" or value.unit != unit:
                    raise ValueError(f"{step.stage.value}/{row.id}: unknown, nonnumeric or incompatible input: {name}")
                inputs[name] = value.value
                units[name] = unit
            contract.vector(inputs)
            try:
                output = Value("number",
                               cap.evaluate(tuple(inputs[p] for p in cap.params), library),
                               contract.target_unit)
            except (ArithmeticError, ValueError) as exc:
                raise ValueError(f"{step.stage.value}/{row.id}: stage computation rejected") from exc
            values[row.id][contract.target] = output
            provenance[row.id][contract.target] = {
                "kind": "derived", "stage": step.stage.value, "context": step.context,
                "release_id": release["id"], "content_id": cap.id,
                "observation_id": row.id,
                **({"signature_hash":canonical_hash(step.signature()),
                    "horizon":step.task_contract.horizon} if step.task_contract else {}),
            }
            executions.append({
                "stage": step.stage.value, "context": step.context,
                "release_id": release["id"], "content_id": cap.id,
                "dependency_release_ids": list(release["dependencies"]),
                "observation_id": row.id, "episode": row.episode,
                "entity": row.entity, "time": row.time,
                **({"signature_hash":canonical_hash(step.signature()),
                    "target_time":row.time+step.task_contract.horizon,
                    "outcome_timing":step.task_contract.to_record()["timing"]} if step.task_contract else {}),
                "inputs": inputs, "input_units": units, "input_sources": sources,
                "output": {"kind": "derived", "name": contract.target,
                           "value": output.value, "unit": output.unit},
            })
    payload = {"abi": ABI, "scope": TASK_SCOPE if plan[0].task_contract else SCOPE,
               "world_digest": world.digest(),
               "steps": [step.to_record() for step in plan], "executions": executions,
               "derived_values": {identity: {name: value.to_record() for name, value in fields.items()}
                                  for identity, fields in values.items()}}
    receipt_id = canonical_hash(payload)
    if selected is not None and any(
            r["release_id"]!=selected[i//len(world.observations)] for i,r in enumerate(executions)):
        raise ValueError("stale stage plan: actual execution differs from selected release")
    if memory.status()["revision"] != revision:
        raise ValueError("ledger changed during stage execution; explicitly retry")
    return {**payload, "receipt_id": receipt_id, "ledger_revision": revision,
            "status": "completed"}
