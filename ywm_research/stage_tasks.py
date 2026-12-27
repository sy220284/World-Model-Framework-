"""Explicit offline task semantics and verified stage planning.

Field spelling and units alone are not task equivalence. This optional contract
binds each slot's source and an exact logical target time. Only independently
validated tasks learned through replayed fact/label pairs are planning roots.
Caller-declared meanings and observation identities are not causal proof.
"""
from dataclasses import dataclass

from .backends import NumericContract
from .birth import DEFAULT_SCHEDULE
from .memory import Memory, canonical_hash, stage_label_id
from .world import SixStage, World, is_bounded_identifier

DOMAINS=frozenset(("inventory","knowledge","puzzle"))
VERSION=1


def _text(value):
    if not is_bounded_identifier(value):
        raise ValueError("expected bounded task identifier")
    return value


def _digest(value):
    if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected immutable SHA256 identity")
    return value


def _horizon(value):
    if type(value) is not int or not 0<=value<=1_000_000:
        raise ValueError("horizon must be nonnegative logical steps")
    return value


def _timing(horizon):
    return {"kind":"same_frame" if horizon==0 else "future","horizon":horizon,
            "unit":"logical_step"}


@dataclass(frozen=True,slots=True)
class ProducerRef:
    """An exact previously verified producer, not a field-name alias."""
    context:str
    stage:str
    signature_hash:str
    release_id:str

    def __post_init__(self):
        _text(self.context)
        object.__setattr__(self,"stage",SixStage(self.stage).value)
        _digest(self.signature_hash)
        _digest(self.release_id)

    def to_record(self):
        return {"context":self.context,"stage":self.stage,
                "signature_hash":self.signature_hash,"release_id":self.release_id}

    @classmethod
    def from_record(cls,record):
        if not isinstance(record,dict) or set(record)!={"context","stage","signature_hash","release_id"}:
            raise ValueError("invalid task producer reference")
        return cls(**record)


@dataclass(frozen=True,slots=True)
class InputBinding:
    field:str
    kind:str
    producer:ProducerRef|None=None

    def __post_init__(self):
        _text(self.field)
        if self.kind=="observed":
            if self.producer is not None:
                raise ValueError("observed input cannot declare a producer")
        elif self.kind=="derived":
            if not isinstance(self.producer,ProducerRef):
                raise ValueError("derived input requires an exact producer")
        else:
            raise ValueError("unknown task input source")

    def to_record(self):
        return {"field":self.field,"kind":self.kind,
                **({"producer":self.producer.to_record()} if self.producer else {})}

    @classmethod
    def from_record(cls,record):
        if not isinstance(record,dict) or set(record) not in ({"field","kind"},{"field","kind","producer"}):
            raise ValueError("invalid task input binding")
        return cls(record["field"],record["kind"],
                   ProducerRef.from_record(record["producer"]) if "producer" in record else None)

    def verify_source(self, source):
        if not isinstance(source,dict) or source.get("kind")!=self.kind:
            raise ValueError(f"{self.field}: actual task input source is not {self.kind}")
        if self.producer is not None:
            p=self.producer
            if (source.get("release_id")!=p.release_id or source.get("stage")!=p.stage
                    or source.get("context")!=p.context
                    or source.get("signature_hash")!=p.signature_hash or source.get("horizon")!=0):
                raise ValueError(f"{self.field}: actual producer version or same-frame timing differs")


@dataclass(frozen=True,slots=True)
class TaskContract:
    """Declared target meaning, exact sources and same-frame/future horizon."""
    meaning:str
    inputs:tuple[InputBinding,...]
    horizon:int=0

    def __post_init__(self):
        _text(self.meaning)
        _horizon(self.horizon)
        if (not isinstance(self.inputs,(list,tuple)) or not 1<=len(self.inputs)<=32
                or not all(isinstance(x,InputBinding) for x in self.inputs)
                or len({x.field for x in self.inputs})!=len(self.inputs)):
            raise ValueError("task requires unique exact input bindings")
        object.__setattr__(self,"inputs",tuple(sorted(self.inputs,key=lambda x:x.field)))

    def validate(self, contract, stage):
        if not isinstance(contract,NumericContract) or contract.domain not in DOMAINS:
            raise ValueError("versioned tasks restricted to inventory, knowledge, puzzle")
        if set(contract.feature_names)!={b.field for b in self.inputs}:
            raise ValueError("task binding must cover every numeric input slot")
        order=tuple(SixStage)
        for binding in self.inputs:
            if (binding.producer is not None
                    and order.index(SixStage(binding.producer.stage))>=order.index(SixStage(stage))):
                raise ValueError("task producer must precede consuming stage")

    def binding(self,name):
        return next(x for x in self.inputs if x.field==name)

    def to_record(self):
        return {"version":VERSION,"meaning":self.meaning,"timing":_timing(self.horizon),
                "inputs":[x.to_record() for x in self.inputs]}

    @classmethod
    def from_record(cls,record):
        if (not isinstance(record,dict) or set(record)!={"version","meaning","timing","inputs"}
                or type(record["version"]) is not int or record["version"]!=VERSION
                or not isinstance(record["timing"],dict) or not isinstance(record["inputs"],list)):
            raise ValueError("invalid versioned task contract")
        horizon=_horizon(record["timing"].get("horizon"))
        if record["timing"]!=_timing(horizon):
            raise ValueError("inconsistent task outcome timing")
        return cls(record["meaning"],tuple(InputBinding.from_record(x) for x in record["inputs"]),horizon)


@dataclass(frozen=True,slots=True)
class TaskGoal:
    """Explicit output identity; same meaning is never guessed from a name."""
    domain:str
    context:str
    target:str
    unit:str|None
    meaning:str
    horizon:int

    def __post_init__(self):
        if self.domain not in DOMAINS:
            raise ValueError("unsupported task goal domain")
        for x in (self.context,self.target,self.meaning):
            _text(x)
        if self.unit is not None:
            _text(self.unit)
        _horizon(self.horizon)

    @classmethod
    def from_step(cls,step):
        if step.task_contract is None:
            raise ValueError("legacy manual stage has no task goal identity")
        return cls(step.contract.domain,step.context,step.contract.target,step.contract.target_unit,
                   step.task_contract.meaning,step.task_contract.horizon)

    def to_record(self):
        return {"domain":self.domain,"context":self.context,"target":self.target,
                "unit":self.unit,"meaning":self.meaning,"horizon":self.horizon}

    @classmethod
    def from_record(cls,record):
        if not isinstance(record,dict) or set(record)!={"domain","context","target","unit","meaning","horizon"}:
            raise ValueError("invalid task goal")
        return cls(**record)


def _step(release):
    from .stage_runtime import StageStep
    sig=release["signature"]
    if not isinstance(sig,dict) or set(sig)!={"numeric_contract","stage","task_contract"}:
        raise ValueError("release has no versioned task contract")
    return StageStep.from_record({"context":release["context"],**sig})


def _verify_producer(binding, consumer, producer, release):
    ref=binding.producer
    if (ref is None or release["id"]!=ref.release_id or producer.context!=ref.context
            or producer.stage.value!=ref.stage or canonical_hash(producer.signature())!=ref.signature_hash
            or producer.task_contract is None or producer.task_contract.horizon!=0
            or producer.contract.domain!=consumer.contract.domain
            or producer.contract.target!=binding.field
            or producer.contract.target_unit!=dict(consumer.contract.features)[binding.field]):
        raise ValueError(f"{binding.field}: incompatible exact producer or future-as-current input")


def _closure(memory, step, *, include_target=None):
    """Return only exact transitive task producers, in stage order; no execution."""
    from .stage_runtime import _resolve, _steps
    found={}
    def visit(consumer):
        for binding in consumer.task_contract.inputs:
            if binding.producer is None:
                continue
            rid=binding.producer.release_id
            release=memory.get(rid)
            producer=_step(release)
            _verify_producer(binding,consumer,producer,release)
            active,_,_=_resolve(memory,producer)
            if active["id"]!=rid:
                raise ValueError(f"{binding.field}: exact producer is no longer active")
            if rid not in found:
                found[rid]=producer
                visit(producer)
    visit(step)
    if include_target is not None:
        found[include_target]=step
    order=tuple(SixStage)
    pairs=sorted(found.items(),key=lambda item:(order.index(item[1].stage),item[0]))
    steps=tuple(s for _,s in pairs)
    if steps:
        _steps(steps)
    return tuple(rid for rid,_ in pairs), steps


def _pair_outcomes(step, query, outcomes):
    if (not isinstance(query,World) or not isinstance(outcomes,World)
            or query.domain!=step.contract.domain or outcomes.domain!=query.domain
            or not 1<=len(query.observations)<=4096 or len(outcomes.observations)!=len(query.observations)):
        raise ValueError("task requires bounded matched fact and outcome worlds")
    from .facts import check_facts
    check_facts(query,outcomes)
    expected={(q.episode,q.entity,q.time+step.task_contract.horizon) for q in query.observations}
    index={(o.episode,o.entity,o.time):o for o in outcomes.observations}
    if set(index)!=expected:
        raise ValueError("task outcome episode, entity or exact logical target time mismatch")
    pairs=[]
    for q in query.observations:
        if step.contract.target in q.attributes:
            raise ValueError("task query must not contain its output label")
        o=index[(q.episode,q.entity,q.time+step.task_contract.horizon)]
        label=o.attributes.get(step.contract.target)
        if label is None or label.kind!="number" or label.unit!=step.contract.target_unit:
            raise ValueError("task outcome must be known numeric with exact unit")
        pairs.append((q,o,label.value))
    return pairs


def _project(memory,step,query,outcomes,source,steps,receipt,split):
    from .stage_runtime import run_stages
    pairs=_pair_outcomes(step,query,outcomes)
    proven={}
    if steps:
        current=run_stages(memory,steps,query)
        keys=("abi","scope","world_digest","steps","executions","derived_values")
        if (not isinstance(receipt,dict) or receipt.get("status")!="completed"
                or not all(k in receipt for k in keys)
                or canonical_hash({k:receipt[k] for k in keys})!=receipt.get("receipt_id")
                or receipt["receipt_id"]!=current["receipt_id"]):
            raise ValueError("task projection requires exact independently replayed producer receipt")
        for run in current["executions"]:
            proven[(run["observation_id"],run["output"]["name"])]=run
        receipt_id=current["receipt_id"]
    else:
        if receipt is not None:
            raise ValueError("observed-only task does not take producer receipt")
        receipt_id=None
    rows,targets,samples,labels=[],[],[],[]
    for q,o,target in pairs:
        features,origins={},{}
        for name,unit in step.contract.features:
            binding=step.task_contract.binding(name)
            if binding.kind=="observed":
                value=q.attributes.get(name)
                if value is None or value.kind!="number" or value.unit!=unit:
                    raise ValueError(f"{name}: missing or incompatible observed task field")
                features[name]=value.value
                origins[name]={"kind":"observed","observation_id":q.id}
            else:
                if name in q.attributes:
                    raise ValueError(f"{name}: derived task slot cannot be relabelled as an observation")
                run=proven.get((q.id,name))
                if run is None or run["output"]["unit"]!=unit:
                    raise ValueError(f"{name}: missing verified derived task input")
                origins[name]={"kind":"derived","release_id":run["release_id"],
                    "context":run["context"],"stage":run["stage"],"signature_hash":run.get("signature_hash"),
                    "horizon":run.get("target_time",q.time)-q.time,
                    "observation_id":q.id,"execution_hash":canonical_hash(run)}
                binding.verify_source(origins[name])
                features[name]=run["output"]["value"]
        step.contract.vector(features)
        rows.append(features); targets.append(target)
        # The ledger stores only each projection's hash, not this raw data.
        payload={"query_hash":canonical_hash(q.to_record()),"outcome_hash":canonical_hash(o.to_record()),
                 "query_id":q.id,"outcome_id":o.id,"outcome_time":o.time,"features":features,
                 "target":target,"origins":origins,"producer_receipt":receipt_id,
                 "task_signature_hash":canonical_hash(step.signature())}
        label_identity={"domain":q.domain,"episode":q.episode,"entity":q.entity,
                        "target":step.contract.target,"meaning":step.task_contract.meaning,
                        "target_time":o.time}
        samples.append({"source":source,"episode":q.episode,"sample_id":stage_label_id(label_identity),
                        "payload":payload})
        labels.append({"identity":label_identity,"query_id":q.id,"outcome_id":o.id,
                       "query_time":q.time,"horizon":step.task_contract.horizon,
                       "query_hash":payload["query_hash"],"outcome_hash":payload["outcome_hash"]})
    proof={"query_digest":query.digest(),"outcomes_digest":outcomes.digest(),
           "producer_receipt":receipt_id,"count":len(samples),
           "projection_digest":canonical_hash(memory._sample_request(samples,split)),"labels":labels}
    return rows,targets,samples,proof


def learn_stage_task(memory,step,train_query,train_outcomes,validation_query,validation_outcomes,
                     *,source,budget=100,producer_steps=(),train_receipt=None,validation_receipt=None,
                     _supersedes=None, schedule=DEFAULT_SCHEDULE):
    """Fit a task from separate raw fact/outcome pairs; re-run all producer evidence.

    No exported derived table by itself can admit a task. Future labels are
    paired by exact logical time, entity and episode; the candidate search
    sees only the training input vectors and their training outcomes.
    """
    from .stage_runtime import StageStep, _plan
    from .birth import fit
    from .runtime import _mse, _content
    if not isinstance(memory,Memory):
        raise ValueError("task learning requires the durable research ledger")
    _text(source)
    step=step if isinstance(step,StageStep) else StageStep.from_record(step)
    if step.task_contract is None:
        raise ValueError("stage task learning requires a versioned task contract")
    revision=memory.status()["revision"]
    required,expected_steps=_closure(memory,step)
    if isinstance(producer_steps,dict):
        actual,selected=_plan(producer_steps)
        if selected!=required:
            raise ValueError("stale producer plan: selected releases differ from exact declared closure")
    else:
        if not isinstance(producer_steps,(tuple,list)):
            raise ValueError("provide explicit producer steps")
        actual=tuple(s if isinstance(s,StageStep) else StageStep.from_record(s) for s in producer_steps)
    if actual!=expected_steps:
        raise ValueError("training producer plan must match the exact declared closure")
    x,y,train,tproof=_project(memory,step,train_query,train_outcomes,source,actual,train_receipt,"train")
    vx,vy,validation,vproof=_project(memory,step,validation_query,validation_outcomes,source,actual,validation_receipt,"validation")
    train_ids={r["payload"][key] for r in train for key in ("query_id","outcome_id")}
    validation_ids={r["payload"][key] for r in validation for key in ("query_id","outcome_id")}
    if ({r["episode"] for r in train}&{r["episode"] for r in validation}
            or train_ids&validation_ids
            or {canonical_hash(row) for row in x}&{canonical_hash(row) for row in vx}):
        raise ValueError("task training and validation data are not independent")
    if memory.status()["revision"]!=revision:
        raise ValueError("ledger changed during task projection replay; explicitly retry")
    if schedule not in ("fixed","increments"):
        raise ValueError("unsupported stage task schedule")
    candidate=fit(x,y,budget=budget,schedule=schedule)
    if candidate.capability is None:
        raise ValueError("no executable task training candidate")
    try:
        loss=_mse(candidate.capability,vx,vy)
    except (ArithmeticError,ValueError):
        loss=None
    passed=loss is not None and loss<=1e-8 and candidate.train_loss<=1e-8
    proof={"version":VERSION,"label_identity_version":1,"source":source,"step_hash":canonical_hash(step.to_record()),
           "producer_release_ids":list(required),"train":tproof,"validation":vproof}
    if _supersedes is not None:
        proof["supersedes"] = _digest(_supersedes)
    event=memory._publish_stage_task(step.context,step.signature(),_content(candidate.capability),
          train,validation,proof,passed,{"mse":loss,"train_mse":candidate.train_loss},require_active=required,
          worlds=(train_query,train_outcomes,validation_query,validation_outcomes))
    release=memory.get(event["release"]["id"])
    return {"published":release["status"]=="active" and event["request"]["passed"]
            and event["release"].get("validation_passed",True),
            **({"blocked_reason":event["release"]["blocked_reason"]} if "blocked_reason" in event["release"] else {}),
            "release_id":release["id"],"status":release["status"],"stage":step.stage.value,
            "task_contract":step.task_contract.to_record(),"train_mse":candidate.train_loss,
            "validation_mse":loss,"producer_release_ids":list(required),"trials":candidate.trials}


def verify_task_admission(memory,step,release):
    """Validate the genuine task admission linkage and declared direct lineage."""
    proof,required=memory.verify_stage_task_release(release["id"],release["evidence"])
    direct={b.producer.release_id for b in step.task_contract.inputs if b.producer}
    if (not isinstance(proof,dict) or proof.get("version")!=VERSION
            or proof.get("step_hash")!=canonical_hash(step.to_record())
            or set(proof.get("producer_release_ids",[]))!=set(required)
            or not direct<=set(required) or bool(direct)!=bool(required)):
        raise ValueError("task admission does not bind the declared producer lineage")
    for role in ("train","validation"):
        part=proof.get(role)
        if (not isinstance(part,dict) or type(part.get("count")) is not int or part["count"]<1
                or bool(part.get("producer_receipt"))!=bool(required)):
            raise ValueError("task admission has no independent projection replay proof")
        for key in ("query_digest","outcomes_digest","projection_digest"):
            _digest(part.get(key))
        if part["producer_receipt"] is not None:
            _digest(part["producer_receipt"])
    if any(memory.get(rid)["status"]!="active" for rid in required):
        raise ValueError("task admission producer has changed or is no longer active")
    return True


def suggest_plan(memory,world,goal):
    """Deterministic shortest verified path preview; no training or evaluation.

    Constraints are checked for every observed row and exact active producer.
    Ready means a typed structural plan, not yet successful numeric execution.
    """
    from .stage_runtime import _resolve
    if not isinstance(memory,Memory) or not isinstance(world,World):
        raise ValueError("task planning requires observed facts and Memory")
    goal=goal if isinstance(goal,TaskGoal) else TaskGoal.from_record(goal)
    if world.domain!=goal.domain or not 1<=len(world.observations)<=4096:
        raise ValueError("goal and nonempty bounded world must share domain")
    revision=memory.status()["revision"]
    candidates,blockers=[],[]
    original={name for row in world.observations for name in row.attributes}
    for release in memory.active(context=goal.context):
        try:
            step=_step(release)
        except ValueError:
            continue
        if TaskGoal.from_step(step)!=goal:
            continue
        try:
            verified,_,_=_resolve(memory,step)
            if verified["id"]!=release["id"]:
                raise ValueError("goal release changed")
            ids,steps=_closure(memory,step,include_target=release["id"])
            for s in steps:
                if s.contract.target in original:
                    raise ValueError(f"{s.contract.target}: derived target collides with observed fact")
                for name,unit in s.contract.features:
                    if s.task_contract.binding(name).kind=="observed":
                        if any(name not in row.attributes or row.attributes[name].kind!="number"
                               or row.attributes[name].unit!=unit for row in world.observations):
                            raise ValueError(f"{name}: required observed fact missing, unknown or wrong unit")
            candidates.append((ids,steps))
        except ValueError as exc:
            blockers.append({"release_id":release["id"],"reason":str(exc)})
    if memory.status()["revision"]!=revision:
        raise ValueError("ledger changed during task planning; explicitly retry")
    if not candidates:
        return {"status":"unresolved","goal":goal.to_record(),"plan":[],"release_ids":[],
                "blockers":sorted(blockers,key=lambda x:x["release_id"]) or
                    [{"reason":"no active verified versioned task with this exact output meaning and timing"}]}
    ids,steps=min(candidates,key=lambda c:(len(c[0]),c[0]))
    # Default execution consumes the selected versions, not dynamic routes.
    envelope={"version":VERSION,"steps":[s.to_record() for s in steps],"release_ids":list(ids)}
    return {"status":"ready","goal":goal.to_record(),"plan":envelope,
            "release_ids":list(ids),"scope":"typed_structure_preview_not_numeric_execution"}


def _check_unique_binding(memory, content, supersedes=None):
    """Changing a producer pin is a migration, not a second route."""
    current = _step(content)
    if not any(slot.producer for slot in current.task_contract.inputs):
        return

    def identity(step):
        return (step.stage, step.contract, TaskGoal.from_step(step), tuple(
            (slot.field, slot.kind, slot.producer.stage,
             TaskGoal.from_step(_step(memory.get(slot.producer.release_id))))
            if slot.producer else (slot.field, slot.kind)
            for slot in step.task_contract.inputs))

    expected = identity(current)
    for row in memory.active(context=current.context):
        if (row["id"] == supersedes or row["signature"] == content["signature"]
                or not isinstance(row["signature"],dict) or "task_contract" not in row["signature"]):
            continue
        if identity(_step(row)) == expected:
            raise ValueError("same downstream route already active, use stage-migrate")


def _check_migration(memory, prior_id, content, source):
    """Recheck the exact stale route under the publication write lock."""
    old = memory.get(prior_id)
    previous, current = _step(old), _step(content)
    proof, _ = memory.verify_stage_task_release(prior_id, old["evidence"])
    if (old["status"] != "active" or proof["source"] != source
            or previous.stage != current.stage or previous.contract != current.contract
            or TaskGoal.from_step(previous) != TaskGoal.from_step(current)):
        raise ValueError("downstream migration target changed")
    changed = False
    for slot in previous.task_contract.inputs:
        new = current.task_contract.binding(slot.field)
        if slot == new:
            continue
        if not slot.producer or not new.producer:
            raise ValueError("migration cannot change input kind")
        a, b = memory.get(slot.producer.release_id), memory.get(new.producer.release_id)
        if (a["status"] == "active" or b["status"] != "active"
                or slot.producer.stage != new.producer.stage
                or TaskGoal.from_step(_step(a)) != TaskGoal.from_step(_step(b))):
            raise ValueError("migration requires replacement of a stale producer")
        changed = True
    if not changed:
        raise ValueError("no producer changed")


def revalidate_downstream(memory, release_id, replacements, train_query, train_outcomes,
                          validation_query, validation_outcomes, *, budget=100):
    """Explicit migration of a single affected task, in dependency order."""
    from dataclasses import replace
    from .stage_runtime import run_stages

    old = memory.get(release_id)
    if old["status"] != "active" or not replacements:
        raise ValueError("require a blocked active task and explicit replacement IDs")
    proof, _ = memory.verify_stage_task_release(release_id, old["evidence"])
    step = _step(old)
    inputs, changed = [], set()
    for slot in step.task_contract.inputs:
        ref = slot.producer
        if ref and ref.release_id in replacements:
            previous = memory.get(ref.release_id)
            current = memory.get(replacements[ref.release_id])
            producer = _step(current)
            if (current["status"] != "active" or previous["status"] == "active"
                    or TaskGoal.from_step(_step(previous)) != TaskGoal.from_step(producer)
                    or producer.stage.value != ref.stage):
                raise ValueError("replacement must preserve meaning and replace an inactive producer")
            slot = replace(slot, producer=replace(ref, release_id=current["id"],
                                                  signature_hash=canonical_hash(producer.signature())))
            changed.add(ref.release_id)
        inputs.append(slot)
    if changed != set(replacements):
        raise ValueError("unexpected replacement")
    new = replace(step, task_contract=replace(step.task_contract, inputs=tuple(inputs)))
    _, producers = _closure(memory, new)
    result = learn_stage_task(memory, new, train_query, train_outcomes, validation_query,
                              validation_outcomes, source=proof["source"], budget=budget,
                              producer_steps=producers, _supersedes=release_id,
                              train_receipt=run_stages(memory, producers, train_query),
                              validation_receipt=run_stages(memory, producers, validation_query))
    return dict(result, previous=release_id, step=new.to_record())
