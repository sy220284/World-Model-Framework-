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
from .world import SixStage, Value, World


ABI = 1
SCOPE = "offline_derived_numeric_facts"
MAX_OBSERVATIONS = 4096


@dataclass(frozen=True, slots=True)
class StageStep:
    """One declared stage, context, and exact numeric field/unit contract."""

    stage: SixStage | str
    context: str
    contract: NumericContract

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
        object.__setattr__(self, "stage", stage)

    def signature(self):
        return {"numeric_contract": self.contract.to_record(),
                "stage": self.stage.value}

    def to_record(self):
        return {"stage": self.stage.value, "context": self.context,
                "numeric_contract": self.contract.to_record()}

    @classmethod
    def from_record(cls, record):
        if not isinstance(record, dict) or set(record) != {
            "stage", "context", "numeric_contract"
        }:
            raise ValueError("stage step requires stage, context and numeric_contract")
        return cls(record["stage"], record["context"],
                   NumericContract.from_record(record["numeric_contract"]))


def _steps(steps):
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)) or not 1 <= len(steps) <= 6:
        raise ValueError("provide one to six ordered stage steps")
    plan = tuple(s if isinstance(s, StageStep) else StageStep.from_record(s) for s in steps)
    order = tuple(SixStage)
    indices = tuple(order.index(s.stage) for s in plan)
    if any(a >= b for a, b in zip(indices, indices[1:])):
        raise ValueError("stage order must follow 象→数→理→变→势→用 without duplicates")
    if len({s.contract.target for s in plan}) != len(plan):
        raise ValueError("two stages cannot claim the same derived field")
    return plan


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
    plan = _steps(steps)
    originals = {name for row in world.observations for name in row.attributes}
    for step in plan:
        if step.contract.domain != world.domain:
            raise ValueError(f"{step.stage.value}: stage contract and world domains differ")
        if step.contract.target in originals:
            raise ValueError(f"{step.stage.value}: derived target would overwrite an original observation")

    revision = memory.status()["revision"]
    resolved = tuple(_resolve(memory, step) for step in plan)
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
            }
            executions.append({
                "stage": step.stage.value, "context": step.context,
                "release_id": release["id"], "content_id": cap.id,
                "dependency_release_ids": list(release["dependencies"]),
                "observation_id": row.id, "episode": row.episode,
                "entity": row.entity, "time": row.time,
                "inputs": inputs, "input_units": units, "input_sources": sources,
                "output": {"kind": "derived", "name": contract.target,
                           "value": output.value, "unit": output.unit},
            })
    payload = {"abi": ABI, "scope": SCOPE, "world_digest": world.digest(),
               "steps": [step.to_record() for step in plan], "executions": executions,
               "derived_values": {identity: {name: value.to_record() for name, value in fields.items()}
                                  for identity, fields in values.items()}}
    receipt_id = canonical_hash(payload)
    if memory.status()["revision"] != revision:
        raise ValueError("ledger changed during stage execution; explicitly retry")
    return {**payload, "receipt_id": receipt_id, "ledger_revision": revision,
            "status": "completed"}
