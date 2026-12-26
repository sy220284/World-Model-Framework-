"""Frozen predictive-representation transfer over independent numeric tables.

Every arm sees the same current context and the same downstream support labels.
The raw arm consumes the full normalized context (including missingness mask).
Latent and hybrid arms use the very same frozen encoder. Selection chooses among
a fixed linear and symbolic candidate set; test episodes never select or train.

This compares reusable downstream readouts, not new computational primitives.
Pretraining is charged once as shared research overhead; equal candidate limits
are not a claim of equal realized CPU or equal standalone production costs.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import math
from time import perf_counter, process_time
from typing import Mapping

from .birth import fit
from .representation import PredictiveRepresentation
from .structure import Capability, Expr
from .temporal import TemporalSample, TemporalSpec


_ARMS = ("raw", "latent", "hybrid")
_ROLES = {"train":"support", "validation":"selection", "blind":"test"}


def _text(value):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("nonempty unpadded identifier required")
    return value


def _number(value):
    if type(value) not in (float, int):
        raise ValueError("finite numeric scalar required")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("numeric scalar out of range") from exc
    if not math.isfinite(number) or (type(value) is int and number != value):
        raise ValueError("nonfinite or inexact numeric scalar")
    return 0.0 if number == 0.0 else number


def _schema(schema):
    result = tuple(tuple(column) for column in schema)
    if not result or any(len(column) != 2 for column in result):
        raise ValueError("ordered context name/unit schema required")
    for name, unit in result:
        _text(name)
        if unit is not None:
            _text(unit)
    if len({name for name, _ in result}) != len(result):
        raise ValueError("context names must be unique")
    return result


def _digest(payload):
    return sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                             separators=(",",":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class TransferTarget:
    name: str
    unit: str | None
    horizon_steps: int

    def __post_init__(self):
        _text(self.name)
        if self.unit is not None:
            _text(self.unit)
        if type(self.horizon_steps) is not int or self.horizon_steps < 1:
            raise ValueError("a positive future observation horizon is required")


@dataclass(frozen=True, slots=True)
class TransferSample:
    source: str
    episode: str
    sample_id: str
    role: str
    mechanism: str
    domain: str
    context_schema: tuple
    temporal_signature: str
    context: tuple
    context_mask: tuple
    target: float
    target_contract: TransferTarget
    observation_ids: tuple[str, ...]
    anchor_time: int
    future_time: int

    def __post_init__(self):
        for value in (self.source, self.episode, self.sample_id, self.mechanism,
                      self.domain, self.temporal_signature):
            _text(value)
        if self.role not in _ROLES.values():
            raise ValueError("transfer role must be support, selection or test")
        if not isinstance(self.target_contract, TransferTarget):
            raise ValueError("explicit downstream target contract required")
        if type(self.anchor_time) is not int or type(self.future_time) is not int or not 0 <= self.anchor_time < self.future_time:
            raise ValueError("target must occur strictly after the current anchor")
        schema = _schema(self.context_schema)
        context, mask = tuple(self.context), tuple(self.context_mask)
        if (len(context) != len(schema) or len(mask) != len(schema)
                or any(type(visible) is not bool for visible in mask) or not any(mask)):
            raise ValueError("context schema and observed mask must agree")
        values = []
        for value, visible in zip(context, mask, strict=True):
            if not visible and value is not None:
                raise ValueError("unobserved context must not contain hidden values")
            values.append(_number(value) if visible else None)
        observations = tuple(_text(value) for value in self.observation_ids)
        if not observations or len(set(observations)) != len(observations):
            raise ValueError("independent raw observation identities required")
        object.__setattr__(self,"context_schema",schema)
        object.__setattr__(self,"context",tuple(values))
        object.__setattr__(self,"context_mask",mask)
        object.__setattr__(self,"target",_number(self.target))
        object.__setattr__(self,"observation_ids",observations)

    @classmethod
    def from_temporal(cls, sample, temporal_spec, *, mechanism, target_index=0):
        """Extract a labeled downstream example without passing future values to the model."""
        if (not isinstance(sample, TemporalSample) or not isinstance(temporal_spec, TemporalSpec)
                or sample.signature != temporal_spec.signature()):
            raise ValueError("temporal sample contract mismatch")
        if sample.role not in _ROLES:
            raise ValueError("assign an explicit temporal split first")
        schema = temporal_spec.future_schema
        if (type(target_index) is not int or not 0 <= target_index < len(schema)
                or len(sample.future) != len(schema) or len(sample.future_mask) != len(schema)
                or sample.future_mask[target_index] is not True
                or sample.future[target_index] is None):
            raise ValueError("requested downstream target is not observed")
        name, unit = schema[target_index]
        return cls(
            sample.source, sample.episode, sample.sample_id, _ROLES[sample.role],
            mechanism, temporal_spec.domain, temporal_spec.context_schema,
            sample.signature, sample.context, sample.context_mask,
            sample.future[target_index], TransferTarget(name,unit,temporal_spec.ahead),
            (*sample.history_ids,sample.future_id), sample.anchor_time,sample.future_time,
        )


def _raw_names(width):
    return tuple([f"raw_value_{i}" for i in range(width)] +
                 [f"raw_mask_{i}" for i in range(width)])


def _raw(model, context, mask):
    width = len(model.spec.context_schema)
    vector = tuple(model.normalized_context(context,mask))
    if len(vector) != 2*width or tuple(vector[width:]) != tuple(float(x) for x in mask):
        raise ValueError("encoder normalized context/mask contract mismatch")
    return dict(zip(_raw_names(width),map(_number,vector),strict=True))


def _latent(model, context, mask):
    names = tuple(model.feature_names)
    vector = tuple(model.encode(context,mask))
    if len(names) != len(vector) or not names or len(set(names)) != len(names):
        raise ValueError("invalid anonymous latent interface")
    return dict(zip(names,map(_number,vector),strict=True))


def _row(model, context, mask, arm):
    if arm == "raw":
        return _raw(model,context,mask)
    if arm == "latent":
        return _latent(model,context,mask)
    if arm == "hybrid":
        raw, latent = _raw(model,context,mask), _latent(model,context,mask)
        if raw.keys() & latent.keys():
            raise ValueError("raw and latent feature names overlap")
        return {**raw,**latent}
    raise ValueError("unknown representation arm")


@dataclass(frozen=True, slots=True)
class TransferReadout:
    """Content-addressed executable downstream capability bound to one encoder."""
    arm: str
    domain: str
    context_schema: tuple
    encoder_digest: str
    temporal_signature: str
    target: TransferTarget
    latent_names: tuple[str, ...]
    capability: Capability

    def __post_init__(self):
        if self.arm not in _ARMS or not isinstance(self.capability,Capability) or not isinstance(self.target,TransferTarget):
            raise ValueError("invalid readout")
        for text in (self.domain,self.encoder_digest,self.temporal_signature):
            _text(text)
        schema = _schema(self.context_schema)
        latent = tuple(_text(name) for name in self.latent_names)
        if not latent or len(set(latent)) != len(latent):
            raise ValueError("invalid latent signature")
        raw = _raw_names(len(schema))
        if set(raw) & set(latent):
            raise ValueError("overlapping feature signatures")
        expected = raw if self.arm=="raw" else latent if self.arm=="latent" else (*raw,*latent)
        if set(expected) != set(self.capability.params):
            raise ValueError("capability does not cover its declared feature contract")
        self.capability.expr.validate(allowed_vars=self.capability.params)
        object.__setattr__(self,"context_schema",schema)
        object.__setattr__(self,"latent_names",latent)

    def signature(self):
        semantics = {}
        for i,(name,unit) in enumerate(self.context_schema):
            semantics[f"raw_value_{i}"] = {"kind":"train_normalized_observation",
                                           "coordinate":name,"unit_before_normalization":unit}
            semantics[f"raw_mask_{i}"] = {"kind":"observed_indicator","coordinate":name}
        for name in self.latent_names:
            semantics[name] = {"kind":"anonymous_learned_coordinate","encoder":self.encoder_digest}
        return {"domain":self.domain,"arm":self.arm,
                "encoder":self.encoder_digest,"encoder_temporal_signature":self.temporal_signature,
                "context_schema":[list(c) for c in self.context_schema],
                "target":asdict(self.target),
                "features":[{"name":key,**semantics[key]} for key in self.capability.params]}

    def semantic_digest(self):
        return _digest({"abi":1,"signature":self.signature(),"capability":self.capability.id})

    def to_record(self):
        return {"abi":1,"arm":self.arm,"domain":self.domain,
                "context_schema":[list(c) for c in self.context_schema],
                "encoder_digest":self.encoder_digest,"temporal_signature":self.temporal_signature,
                "target":asdict(self.target),"latent_names":list(self.latent_names),
                "capability":self.capability.to_json(),"digest":self.semantic_digest()}

    @classmethod
    def from_record(cls, record):
        expected = {"abi","arm","domain","context_schema","encoder_digest","temporal_signature",
                    "target","latent_names","capability","digest"}
        if not isinstance(record,dict) or set(record)!=expected or record["abi"]!=1:
            raise ValueError("unknown readout record")
        target = record["target"]
        if not isinstance(target,dict) or set(target)!={"name","unit","horizon_steps"}:
            raise ValueError("invalid downstream target record")
        out = cls(record["arm"],record["domain"],record["context_schema"],
                  record["encoder_digest"], record["temporal_signature"],
                  TransferTarget(**target),tuple(record["latent_names"]),
                  Capability.from_json(record["capability"]))
        if out.semantic_digest()!=record["digest"]:
            raise ValueError("readout content digest mismatch")
        return out

    def predict(self, model, context, mask):
        if (not isinstance(model,PredictiveRepresentation)
                or model.semantic_digest()!=self.encoder_digest
                or model.spec.domain!=self.domain
                or model.spec.temporal_signature!=self.temporal_signature
                or tuple(model.spec.context_schema)!=self.context_schema
                or tuple(model.feature_names)!=self.latent_names):
            raise ValueError("readout requires its original frozen encoder and context contract")
        row = _row(model,context,mask,self.arm)
        return _number(self.capability.expr.evaluate(row))


@dataclass(frozen=True, slots=True)
class ReadoutMetrics:
    mse: float | None
    evaluated: int
    observations: int


@dataclass(frozen=True, slots=True)
class CandidateReport:
    kind: str
    capability_id: str | None
    train_mse: float | None
    selection_mse: float | None
    trials: int
    training_cpu_seconds: float
    selection_cpu_seconds: float
    training_rows: int
    selection_rows: int
    training_node_row_proxy: int
    selection_node_rows: int


@dataclass(frozen=True, slots=True)
class ArmReport:
    arm: str
    readout: TransferReadout | None
    selected_kind: str | None
    candidates: tuple[CandidateReport,...]
    selection: ReadoutMetrics
    test: ReadoutMetrics
    test_by_mechanism: dict
    candidate_trials: int
    training_cpu_seconds: float
    selection_cpu_seconds: float
    test_cpu_seconds: float
    readout_training_cpu_seconds: float
    readout_selection_cpu_seconds: float
    readout_test_cpu_seconds: float
    test_node_rows: int

    def to_record(self):
        return {"arm":self.arm,"status":"evaluated" if self.test.mse is not None else "abstained",
                "readout":self.readout.to_record() if self.readout else None,
                "signature":self.readout.signature() if self.readout else None,
                "selected_kind":self.selected_kind,"candidates":[asdict(c) for c in self.candidates],
                "selection":asdict(self.selection),"test":asdict(self.test),
                "test_by_mechanism":self.test_by_mechanism,"candidate_trials":self.candidate_trials,
                "training_cpu_seconds":self.training_cpu_seconds,
                "selection_cpu_seconds":self.selection_cpu_seconds,
                "test_cpu_seconds":self.test_cpu_seconds,
                "standalone_incremental_cpu_seconds":self.training_cpu_seconds+self.selection_cpu_seconds+self.test_cpu_seconds,
                "readout_training_cpu_seconds":self.readout_training_cpu_seconds,
                "readout_selection_cpu_seconds":self.readout_selection_cpu_seconds,
                "readout_test_cpu_seconds":self.readout_test_cpu_seconds,
                "test_node_rows":self.test_node_rows}


@dataclass(frozen=True, slots=True)
class TransferReport:
    encoder_digest: str
    pretraining: dict
    arms: dict[str,ArmReport]
    extraction: dict
    reuse: dict
    budget: int
    symbolic_enabled: bool
    cpu_seconds: float
    wall_seconds: float

    def to_record(self):
        return {"version":1,"encoder_digest":self.encoder_digest,
                "pretraining":self.pretraining,
                "arms":{k:v.to_record() for k,v in self.arms.items()},
                "extraction":self.extraction,"reuse":self.reuse,
                "candidate_budget_per_arm":self.budget,
                "effective_candidate_limit_per_arm":self.budget if self.symbolic_enabled else 1,
                "readout_candidates":["linear","symbolic"] if self.symbolic_enabled else ["linear"],
                "symbolic_unavailable_reason":None if self.symbolic_enabled else
                    "At least one complete feature interface exceeds the fixed symbolic backend limit of 32; all arms use the same untruncated linear readout.",
                "incremental_comparison_cpu_seconds":self.cpu_seconds,
                "incremental_comparison_wall_seconds":self.wall_seconds,
                "pretraining_plus_comparison_cpu_seconds":self.pretraining["cpu_seconds"]+self.cpu_seconds,
                "limitations":[
                    "All arms share the training-only normalizer and the same downstream samples.",
                    "Pretraining is separately counted once; arm costs include each arm's feature preparation as if executed alone, and cannot be summed as actual comparison cost.",
                    "Every available readout candidate is trained only on support; selection chooses the winner; test never trains or selects.",
                    "Candidate caps do not equal CPU budgets; this exploratory mixed readout does not isolate a causal latent-representation benefit.",
                    "Anonymous latent coordinates and a reusable readout do not constitute new low-level computational primitives.",
                ]}


def _mse(predictions, targets):
    if any(value is None for value in predictions) or not predictions:
        return None
    try:
        result = math.fsum((a-b)**2 / len(targets) for a,b in zip(predictions,targets,strict=True))
    except (OverflowError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _evaluate(capability, rows, targets):
    predictions, attempts, visits = [],0,0
    for row in rows:
        if capability is None or row is None:
            predictions.append(None)
            continue
        attempts += 1
        visits += capability.expr.cost()
        try:
            predictions.append(_number(capability.expr.evaluate(row)))
        except (ArithmeticError, ValueError):
            predictions.append(None)
    return (ReadoutMetrics(_mse(predictions,targets),
                           sum(p is not None for p in predictions),len(rows)),
            tuple(predictions),attempts,visits)


def _mean(values):
    return math.fsum(x / len(values) for x in values)


def _dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b,strict=True))


def _linear(rows, targets):
    """One fixed small readout: rank-aware, scaled least squares with intercept."""
    names = tuple(sorted(rows[0]))
    ym = _mean(targets)
    y = tuple(t-ym for t in targets)
    qs, triangular, kept, means, scales = [],[],[],[],[]
    for name in names:
        values = tuple(row[name] for row in rows)
        center = _mean(values)
        centered = tuple(value-center for value in values)
        scale = math.hypot(*centered)
        if not math.isfinite(scale) or scale==0:
            continue
        vector = [v/scale for v in centered]
        projections = []
        for q in qs:
            alpha = _dot(vector,q)
            projections.append(alpha)
            vector = [v-alpha*u for v,u in zip(vector,q,strict=True)]
        norm = math.hypot(*vector)
        if norm < 1e-10:
            continue
        qs.append(tuple(v/norm for v in vector))
        triangular.append((*projections,norm))
        kept.append(name)
        means.append(center)
        scales.append(scale)
    weights = [_dot(q,y) for q in qs]
    for i in reversed(range(len(weights))):
        weights[i] = (weights[i]-math.fsum(triangular[j][i]*weights[j]
                      for j in range(i+1,len(weights))))/triangular[i][i]
    weights = [w/scale for w,scale in zip(weights,scales,strict=True)]
    intercept = _number(ym-_dot(weights,means))
    terms = []
    for name,weight in zip(kept,weights,strict=True):
        weight = _number(weight)
        if weight == 0:
            continue
        x=Expr.var(name)
        terms.append(x if weight==1 else Expr.call("mul",Expr.const(weight),x))
    if intercept!=0 or not terms:
        terms.append(Expr.const(intercept))
    # Balanced additive tree keeps full-width readouts executable under the
    # same bounded expression depth without dropping any observed coordinate.
    while len(terms)>1:
        terms=[Expr.call("add",terms[i],terms[i+1]) if i+1<len(terms) else terms[i]
               for i in range(0,len(terms),2)]
    return Capability(names,terms[0])


def _extract(model,samples):
    raw_rows,latent_rows,hybrid_rows = [],[],[]
    raw_cpu=latent_cpu=raw_wall=latent_wall=0.0
    for sample in samples:
        start,wall=process_time(),perf_counter()
        try:
            raw=_raw(model,sample.context,sample.context_mask)
        except (ArithmeticError,ValueError):
            raw=None
        raw_cpu+=process_time()-start; raw_wall+=perf_counter()-wall
        start,wall=process_time(),perf_counter()
        try:
            latent=_latent(model,sample.context,sample.context_mask)
        except (ArithmeticError,ValueError):
            latent=None
        latent_cpu+=process_time()-start; latent_wall+=perf_counter()-wall
        raw_rows.append(raw); latent_rows.append(latent)
        hybrid_rows.append({**raw,**latent} if raw is not None and latent is not None else None)
    return {"raw":raw_rows,"latent":latent_rows,"hybrid":hybrid_rows}, {
        "contexts":len(samples),"raw_valid":sum(row is not None for row in raw_rows),
        "latent_valid":sum(row is not None for row in latent_rows),
        "raw_cpu_seconds":raw_cpu,"latent_cpu_seconds":latent_cpu,
        "raw_wall_seconds":raw_wall,"latent_wall_seconds":latent_wall,
    }


def _feature_cpu(arm,cost):
    raw=cost["raw_cpu_seconds"] if arm in ("raw","hybrid") else 0
    latent=cost["latent_cpu_seconds"] if arm in ("latent","hybrid") else 0
    return raw+latent


def _isolation(model,partitions,target):
    episode_roles,observation_roles,ids = {},{},set()
    exposed_episodes=set(model.exposed_episodes)
    exposed_observations=set(model.exposed_observations)
    exposed_samples=set(model.exposed_samples)
    schema=tuple(model.spec.context_schema)
    for role,samples in partitions:
        if not samples or len(samples)>4096:
            raise ValueError("each downstream partition needs 1–4096 samples")
        for sample in samples:
            if (not isinstance(sample,TransferSample) or sample.role!=role
                    or sample.domain!=model.spec.domain or sample.context_schema!=schema
                    or sample.target_contract!=target):
                raise ValueError("downstream role/domain/context/target contract mismatch")
            ident=(sample.source,sample.sample_id)
            if ident in ids or ident in exposed_samples:
                raise ValueError("duplicate or pretrained downstream sample identity")
            ids.add(ident)
            episode=(sample.source,sample.episode)
            if episode in exposed_episodes or episode_roles.setdefault(episode,role)!=role:
                raise ValueError("pretraining or cross-partition episode exposure")
            for observation in sample.observation_ids:
                observed=(sample.source,observation)
                if observed in exposed_observations or observation_roles.setdefault(observed,role)!=role:
                    raise ValueError("pretraining or cross-partition raw observation exposure")


def _train_candidates(rows,targets,selection_rows,selection_targets,budget,symbolic_enabled):
    results=[]
    kinds=("linear","symbolic") if symbolic_enabled else ("linear",)
    for kind in kinds:
        capability=None
        train_mse=None
        trials=train_rows=node_proxy=0
        started=process_time()
        if all(row is not None for row in rows):
            if kind=="linear":
                trials=1
                try:
                    capability=_linear(rows,targets)
                    metrics,_,train_rows,node_proxy=_evaluate(capability,rows,targets)
                    train_mse=metrics.mse
                except (ArithmeticError,ValueError):
                    capability=None
            else:
                result=fit(rows,targets,budget=budget-1,schedule="fixed")
                capability=result.capability
                train_mse=result.train_loss
                trials=result.trials
                train_rows=result.row_evaluations
                node_proxy=result.node_row_cost
        train_cpu=process_time()-started
        started=process_time()
        usable=capability if train_mse is not None else None
        selected,_,selection_rows_count,selection_visits=_evaluate(usable,selection_rows,selection_targets)
        selection_cpu=process_time()-started
        report=CandidateReport(kind,capability.id if capability else None,train_mse,selected.mse,
                               trials,train_cpu,selection_cpu,train_rows,selection_rows_count,
                               node_proxy,selection_visits)
        results.append((report,usable,selected))
    return tuple(results)


def compare_transfer(representation_fit,support,selection,test,*,target,budget=48):
    """Evaluate readout transfer; train and selection happen before test extraction.

    The encoder fit must already have accepted a frozen representation. No
    downstream phase may reuse any exposed pretraining episode or raw observation.
    Unknown or numerically invalid readouts abstain and remain visible in reports.
    """
    started,wall=process_time(),perf_counter()
    model=getattr(representation_fit,"model",None)
    if not isinstance(model,PredictiveRepresentation) or representation_fit.status!="accepted":
        raise ValueError("an accepted frozen predictive representation is required")
    if not isinstance(target,TransferTarget) or type(budget) is not int or not 2<=budget<=4096:
        raise ValueError("explicit target and candidate budget in [2,4096] required")
    support,selection,test=tuple(support),tuple(selection),tuple(test)
    _isolation(model,(("support",support),("selection",selection),("test",test)),target)
    raw_names=_raw_names(len(model.spec.context_schema))
    latent_names=tuple(model.feature_names)
    if set(raw_names)&set(latent_names):
        raise ValueError("overlapping raw and latent names")
    max_width=len(raw_names)+len(latent_names)
    # The fixed symbolic engine accepts at most 32 variables. Use the exact
    # same linear-only candidate set in ALL arms when any interface is wider.
    # No coordinate truncation or exclusive search advantage for narrow latents.
    symbolic_enabled=max_width<=32
    if len(support)*max_width**2>30_000_000:
        raise ValueError("downstream linear fitting work limit exceeded for complete interface")
    encoder_digest=model.semantic_digest()
    pretraining={"status":representation_fit.status,"cpu_seconds":_number(representation_fit.cpu_seconds),
                 "wall_seconds":_number(representation_fit.wall_seconds),
                 "epochs":representation_fit.epochs,"training_samples":representation_fit.sample_count,
                 "exposed_episodes":len(model.exposed_episodes),
                 "exposed_observations":len(model.exposed_observations),"counted_once":True}
    if min(pretraining["cpu_seconds"],pretraining["wall_seconds"])<0:
        raise ValueError("invalid pretraining cost")
    support_rows,support_cost=_extract(model,support)
    selection_rows,selection_cost=_extract(model,selection)
    support_targets=tuple(s.target for s in support)
    selection_targets=tuple(s.target for s in selection)
    selected={}
    for arm in _ARMS:
        candidates=_train_candidates(support_rows[arm],support_targets,
                                     selection_rows[arm],selection_targets,budget,symbolic_enabled)
        valid=[item for item in candidates if item[1] is not None and item[2].mse is not None]
        winner=min(valid,key=lambda item:(item[2].mse,item[1].expr.cost(),item[0].kind,item[1].id)) if valid else None
        readout=None if winner is None else TransferReadout(
            arm, model.spec.domain, model.spec.context_schema, encoder_digest,
            model.spec.temporal_signature,target,latent_names,winner[1])
        selected[arm]=(candidates,winner,readout)
    # No test context or label is accessed by the feature extraction or readout
    # fitting above. Only immutable winners run on the now-prepared test rows.
    if model.semantic_digest()!=encoder_digest:
        raise ValueError("encoder changed before downstream test")
    test_rows,test_cost=_extract(model,test)
    test_targets=tuple(s.target for s in test)
    prior_mechanisms={s.mechanism for s in (*support,*selection)}
    result={}
    for arm,(candidates,winner,readout) in selected.items():
        start=process_time()
        metrics,predictions,_,visits=_evaluate(readout.capability if readout else None,
                                              test_rows[arm],test_targets)
        grouped={}
        for mechanism in sorted({s.mechanism for s in test}):
            index=[i for i,s in enumerate(test) if s.mechanism==mechanism]
            ps=tuple(predictions[i] for i in index)
            ys=tuple(test_targets[i] for i in index)
            grouped[mechanism]={"mse":_mse(ps,ys),"observations":len(index),
                                "evaluated":sum(p is not None for p in ps),
                                "unseen_mechanism":mechanism not in prior_mechanisms}
        test_cpu=process_time()-start
        reports=tuple(item[0] for item in candidates)
        train_cpu=sum(c.training_cpu_seconds for c in reports)
        selection_cpu=sum(c.selection_cpu_seconds for c in reports)
        result[arm]=ArmReport(
            arm,readout,winner[0].kind if winner else None,reports,
            winner[2] if winner else ReadoutMetrics(None,0,len(selection)),
            metrics,grouped,sum(c.trials for c in reports),
            train_cpu+_feature_cpu(arm,support_cost),
            selection_cpu+_feature_cpu(arm,selection_cost),
            test_cpu+_feature_cpu(arm,test_cost),
            train_cpu,selection_cpu,test_cpu,visits,
        )
    if model.semantic_digest()!=encoder_digest:
        raise ValueError("encoder changed during downstream evaluation")
    extraction={"support":support_cost,"selection":selection_cost,"test":test_cost}
    reuse={"encoder_artifacts":1,"pretraining_runs_charged":1,
           "encoding_attempts":sum(cost["contexts"] for cost in extraction.values()),
           "encoded_contexts":sum(cost["latent_valid"] for cost in extraction.values()),
           "latent_readout_arms":2,"selected_readouts":sum(r.readout is not None for r in result.values()),
           "evaluated_readouts":sum(r.test.mse is not None for r in result.values())}
    return TransferReport(encoder_digest,pretraining,result,extraction,reuse,budget,symbolic_enabled,
                          process_time()-started,perf_counter()-wall)

