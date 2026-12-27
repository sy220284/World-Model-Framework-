"""Evidence-based selection of independent table predictors.

Training receives no selection or holdout labels. A frozen symbolic candidate
and a frozen small learned candidate are evaluated on selection records only.
The cheapest measured projected lifecycle among candidates meeting *all*
declared accuracy, coverage and cost gates wins. Holdout evaluation is a
separate, read-only operation. It is not a statistical guarantee of future
accuracy or a substitute for a persistent cross-run data-exposure ledger.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from hashlib import sha256
import json
import math
from statistics import median
from time import perf_counter, process_time

from .backends import LearnedBackend, NumericContract, SymbolicBackend
from .birth import DEFAULT_SCHEDULE, SYMBOLIC_SCHEDULES as SCHEDULES, fit as symbolic_fit
from .world import World


ABI = 1
BACKENDS = ("symbolic", "learned")
STRATEGIES = ("eager", "staged")


def _number(value):
    if type(value) not in (float, int):
        raise ValueError("expected finite real number")
    try:
        n = float(value)
    except OverflowError as exc:
        raise ValueError("numeric overflow") from exc
    if not math.isfinite(n) or (type(value) is int and n != value):
        raise ValueError("nonfinite or inexact number")
    return 0.0 if n == 0 else n


def _record(data, names):
    if not isinstance(data, dict) or set(data) != set(names):
        raise ValueError("invalid routing record fields")
    return data


def _digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


def _valid_digest(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


@dataclass(frozen=True, slots=True)
class RoutingCriteria:
    """Absolute error gates on the task's target scale, not calibrated confidence.

    expected_predictions expresses the intended future workload. Time gates
    are measured post-operation; bounded training counts still constrain work.
    """

    max_mse: float
    max_abs_error: float
    expected_predictions: int = 100
    min_selection_rows: int = 4
    max_fit_seconds: float | None = None
    max_inference_seconds_per_row: float | None = None
    max_total_seconds: float | None = None

    def __post_init__(self):
        for name in ("max_mse", "max_abs_error", "max_fit_seconds",
                     "max_inference_seconds_per_row", "max_total_seconds"):
            value = getattr(self, name)
            if value is None and name in ("max_fit_seconds", "max_inference_seconds_per_row",
                                          "max_total_seconds"):
                continue
            value = _number(value)
            if value < 0 or (name.endswith("seconds") and value == 0) or (
                name == "max_inference_seconds_per_row" and value == 0
            ):
                raise ValueError(f"invalid criterion: {name}")
            object.__setattr__(self, name, value)
        if (type(self.expected_predictions) is not int or
                not 0 <= self.expected_predictions <= 1_000_000_000 or
                type(self.min_selection_rows) is not int or
                not 1 <= self.min_selection_rows <= 4096):
            raise ValueError("invalid prediction workload or evidence size")

    def to_record(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_record(cls, data):
        return cls(**_record(data, {f.name for f in fields(cls)}))


@dataclass(frozen=True, slots=True)
class CandidateEvidence:
    kind: str
    eligible: bool
    reasons: tuple[str, ...]
    fit_wall_seconds: float
    fit_cpu_seconds: float
    selection_wall_seconds: float
    inference_seconds_per_row: float | None
    projected_wall_seconds: float | None
    selection_mse: float | None
    selection_max_abs_error: float | None
    evaluated_rows: int
    failed_rows: int
    fit_counts: tuple[tuple[str, int], ...]
    model_digest: str | None

    def __post_init__(self):
        if self.kind not in BACKENDS or type(self.eligible) is not bool:
            raise ValueError("invalid backend evidence")
        if not isinstance(self.reasons, (list, tuple)) or any(
            not isinstance(x, str) or not x for x in self.reasons
        ):
            raise ValueError("invalid rejection reasons")
        object.__setattr__(self, "reasons", tuple(self.reasons))
        for name in ("fit_wall_seconds", "fit_cpu_seconds", "selection_wall_seconds",
                     "inference_seconds_per_row", "projected_wall_seconds",
                     "selection_mse", "selection_max_abs_error"):
            value = getattr(self, name)
            if value is None and name not in ("fit_wall_seconds", "fit_cpu_seconds",
                                              "selection_wall_seconds"):
                continue
            n = _number(value)
            if n < 0:
                raise ValueError("negative evidence metric")
            object.__setattr__(self, name, n)
        if any(type(n) is not int or n < 0 for n in (self.evaluated_rows, self.failed_rows)):
            raise ValueError("invalid evidence counts")
        if not isinstance(self.fit_counts, (list, tuple)):
            raise ValueError("invalid work counts")
        counts = {}
        for item in self.fit_counts:
            if (not isinstance(item, (list, tuple)) or len(item) != 2 or
                    not isinstance(item[0], str) or not item[0] or
                    item[0] in counts or type(item[1]) is not int or item[1] < 0):
                raise ValueError("invalid work counter")
            counts[item[0]] = item[1]
        object.__setattr__(self, "fit_counts", tuple(sorted(counts.items())))
        if self.model_digest is not None and not _valid_digest(self.model_digest):
            raise ValueError("invalid model digest")
        if (self.inference_seconds_per_row is None)!=(self.projected_wall_seconds is None):
            raise ValueError("incomplete cost evidence")
        if self.eligible != (not self.reasons):
            raise ValueError("eligibility contradicts rejection reasons")
        if self.eligible and (
            self.failed_rows or self.evaluated_rows == 0 or self.projected_wall_seconds is None
            or self.inference_seconds_per_row is None or self.selection_mse is None
            or self.selection_max_abs_error is None or self.model_digest is None
        ):
            raise ValueError("eligible candidate lacks evaluation evidence")

    def to_record(self):
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        data["reasons"] = list(self.reasons)
        data["fit_counts"] = [list(x) for x in self.fit_counts]
        return data

    @classmethod
    def from_record(cls, data):
        return cls(**_record(data, {f.name for f in fields(cls)}))


def _feature_hashes(world, contract):
    # Reject reused exact numeric inputs across splits conservatively, even if
    # their row IDs were renamed. Actual independent episode provenance remains
    # an external responsibility. Unknown features never get imputed here.
    hashes = set()
    for observation in world.observations:
        try:
            row = contract.observed_features(observation)
        except ValueError:
            continue
        hashes.add(_digest(dict(row)))
    return hashes


def _world_ids(world, contract):
    if not isinstance(world, World) or world.domain != contract.domain:
        raise ValueError("incompatible world domain")
    for name, unit in (*contract.features, (contract.target, contract.target_unit)):
        if name in world.schema and world.schema[name] != ("number", unit):
            raise ValueError(f"incompatible numeric field: {name}")
    return ({o.episode for o in world.observations},
            {o.id for o in world.observations},
            _feature_hashes(world, contract))


def _disjoint(first, second):
    if any(a & b for a,b in zip(first,second,strict=True)):
        raise ValueError("episode, observation or exact feature exposure crosses data partitions")


def _quality_reasons(criteria, mse, max_error, evaluated, failed):
    reasons = []
    if failed or mse is None or max_error is None:
        reasons.append("incomplete_or_nonfinite_predictions")
    if evaluated < criteria.min_selection_rows:
        reasons.append("insufficient_independent_rows")
    if mse is not None and mse > criteria.max_mse:
        reasons.append("mse_exceeds_limit")
    if max_error is not None and max_error > criteria.max_abs_error:
        reasons.append("worst_error_exceeds_limit")
    return reasons


def _measure(model, examples, repeats):
    # Measure prediction itself separately from label comparison. The repeated
    # timings also verify that these immutable predictors are deterministic.
    durations = []
    predictions = None
    unstable = False
    start = perf_counter()
    for _ in range(repeats):
        batch = []
        timed = perf_counter()
        for ex in examples:
            try:
                value = _number(model.predict(ex.features))
            except (ArithmeticError, TypeError, ValueError, KeyError):
                value = None
            batch.append(value)
        durations.append(perf_counter()-timed)
        if predictions is None:
            predictions = batch
        elif predictions != batch:
            unstable = True
    errors, failed = [], 0
    for predicted, ex in zip(predictions or (),examples,strict=True):
        if predicted is None:
            failed += 1
            continue
        try:
            e = abs(predicted-ex.target)
            if not math.isfinite(e) or not math.isfinite(e*e):
                raise ValueError("nonfinite residual")
        except (ArithmeticError, TypeError, ValueError):
            failed += 1
            continue
        errors.append(e)
    mse = maximum = None
    if unstable:
        failed = len(examples)
    if examples and not failed and len(errors)==len(examples):
        try:
            mse = _number(math.fsum(e*e/len(errors) for e in errors))
            maximum = max(errors)
        except (ArithmeticError, ValueError):
            failed = len(examples)
    elapsed = perf_counter()-start
    return mse,maximum,len(errors),failed,elapsed,median(durations)/max(1,len(examples))


def _candidate(kind, factory, selection, criteria):
    started, cpu = perf_counter(), process_time()
    counts = ()
    failure = None
    try:
        model, counts = factory()
    except (ArithmeticError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        model = None
        failure = f"{type(exc).__name__}: {exc}"
    fit_wall, fit_cpu = perf_counter()-started, process_time()-cpu
    reasons = []
    if model is None:
        reasons.append("training_failed" if failure else "no_executable_candidate")
        if failure:
            reasons.append(failure)
        return None, CandidateEvidence(kind, False, tuple(reasons), fit_wall, fit_cpu, 0.0,
                                       None, None, None, None, 0, 0, counts, None)
    mse, maximum, evaluated, failed, validation_time, rate = _measure(model,selection,3)
    reasons.extend(_quality_reasons(criteria,mse,maximum,evaluated,failed))
    if criteria.max_fit_seconds is not None and fit_wall > criteria.max_fit_seconds:
        reasons.append("fit_cost_exceeds_limit")
    if (criteria.max_inference_seconds_per_row is not None and
            rate > criteria.max_inference_seconds_per_row):
        reasons.append("inference_cost_exceeds_limit")
    cost = fit_wall + validation_time + criteria.expected_predictions*rate
    evidence = CandidateEvidence(kind, not reasons, tuple(reasons), fit_wall, fit_cpu,
                                 validation_time, rate, cost, mse, maximum, evaluated, failed,
                                 counts, _digest(model.to_record()))
    return model,evidence


@dataclass(frozen=True, slots=True)
class Route:
    """A frozen selection decision; later predictions/evaluations cannot retrain it."""

    contract: NumericContract
    criteria: RoutingCriteria
    model: SymbolicBackend | LearnedBackend | None
    candidates: tuple[CandidateEvidence, ...]
    status: str
    reason: str
    total_wall_seconds: float
    train_digest: str
    selection_digest: str
    exposed_episodes: tuple[str, ...]
    exposed_observations: tuple[str, ...]
    exposed_inputs: tuple[str, ...]
    strategy: str = "eager"
    shortcut_error_limit: float | None = None
    symbolic_schedule: str = DEFAULT_SCHEDULE

    def __post_init__(self):
        if self.strategy not in STRATEGIES or self.symbolic_schedule not in SCHEDULES:
            raise ValueError("invalid search or routing strategy")
        if self.shortcut_error_limit is not None:
            limit = _number(self.shortcut_error_limit)
            if self.strategy != "staged" or limit <= 0:
                raise ValueError("invalid staged exact-error threshold")
            object.__setattr__(self,"shortcut_error_limit",limit)
        if not isinstance(self.contract, NumericContract) or not isinstance(self.criteria, RoutingCriteria):
            raise ValueError("invalid route contract")
        if self.status not in ("selected","abstain") or not isinstance(self.reason,str) or not self.reason:
            raise ValueError("invalid route status")
        if (self.status=="selected")!=(self.model is not None):
            raise ValueError("selected status/model mismatch")
        if self.model is not None and (not isinstance(self.model,(SymbolicBackend,LearnedBackend))
                                       or self.model.contract!=self.contract):
            raise ValueError("model contract mismatch")
        if not isinstance(self.candidates,(tuple,list)) or any(
            not isinstance(e,CandidateEvidence) for e in self.candidates
        ) or len({e.kind for e in self.candidates})!=len(self.candidates):
            raise ValueError("invalid candidate reports")
        object.__setattr__(self,"candidates",tuple(self.candidates))
        elapsed=_number(self.total_wall_seconds)
        accounted = math.fsum(e.fit_wall_seconds+e.selection_wall_seconds for e in self.candidates)
        if elapsed<0 or elapsed+1e-12<accounted:
            raise ValueError("invalid route duration or unaccounted candidate time")
        object.__setattr__(self,"total_wall_seconds",elapsed)
        if not _valid_digest(self.train_digest) or not _valid_digest(self.selection_digest):
            raise ValueError("invalid data fingerprint")
        for name in ("exposed_episodes","exposed_observations","exposed_inputs"):
            values=getattr(self,name)
            if not isinstance(values,(list,tuple)) or any(not isinstance(x,str) or not x
                                                            for x in values):
                raise ValueError("invalid exposure ledger")
            if len(set(values))!=len(values) or (name=="exposed_inputs" and
                                                not all(map(_valid_digest,values))):
                raise ValueError("invalid exposure identifiers")
            object.__setattr__(self,name,tuple(sorted(values)))
        if self.model is not None:
            eligible=[e for e in self.candidates if e.eligible]
            if not eligible:
                raise ValueError("no eligible selection evidence")
            best=min(eligible,key=lambda e:(e.projected_wall_seconds,e.selection_mse,e.kind))
            if best.kind!=self.selected_backend or best.model_digest!=_digest(self.model.to_record()):
                raise ValueError("frozen model does not match selection decision")
            if (self.criteria.max_total_seconds is not None and
                    elapsed>self.criteria.max_total_seconds):
                raise ValueError("route exceeded total cost gate")
        skipped = [e for e in self.candidates if "skipped_exact_symbolic_under_cost_limit" in e.reasons]
        if skipped:
            symbolic = next((e for e in self.candidates if e.kind=="symbolic"),None)
            if (self.strategy!="staged" or len(skipped)!=1 or skipped[0].kind!="learned"
                    or symbolic is None or not symbolic.eligible or self.shortcut_error_limit is None
                    or symbolic.selection_max_abs_error>self.shortcut_error_limit
                    or self.criteria.max_inference_seconds_per_row is None
                    or skipped[0].fit_wall_seconds or skipped[0].fit_cpu_seconds
                    or skipped[0].selection_wall_seconds or skipped[0].model_digest is not None
                    or skipped[0].evaluated_rows or skipped[0].failed_rows or skipped[0].fit_counts
                    or skipped[0].projected_wall_seconds is not None
                    or (self.status=="selected" and self.reason!="exact_symbolic_satisfies_cost_gate")):
                raise ValueError("invalid staged-shortcut evidence")
        elif self.reason=="exact_symbolic_satisfies_cost_gate":
            raise ValueError("shortcut decision lacks skipped-model evidence")
        for evidence in self.candidates:
            if evidence.eligible and _quality_reasons(self.criteria,evidence.selection_mse,
                    evidence.selection_max_abs_error,evidence.evaluated_rows,evidence.failed_rows):
                raise ValueError("eligible evidence exceeds quality gate")
            if evidence.eligible and (
                (self.criteria.max_fit_seconds is not None and
                 evidence.fit_wall_seconds>self.criteria.max_fit_seconds) or
                (self.criteria.max_inference_seconds_per_row is not None and
                 evidence.inference_seconds_per_row>self.criteria.max_inference_seconds_per_row)
            ):
                raise ValueError("eligible evidence exceeds cost gate")
            if evidence.projected_wall_seconds is not None and not math.isclose(
                evidence.projected_wall_seconds, evidence.fit_wall_seconds+
                evidence.selection_wall_seconds+
                self.criteria.expected_predictions*evidence.inference_seconds_per_row,
                rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError("projected cost evidence mismatch")

    @property
    def selected_backend(self):
        if self.model is None:
            return None
        return "symbolic" if isinstance(self.model,SymbolicBackend) else "learned"

    def _selected(self):
        if self.model is None:
            raise ValueError(f"route abstained: {self.reason}")
        return self.model

    def predict(self, features: Mapping[str,float]):
        return self._selected().predict(features)

    def predict_observation(self, observation):
        return self._selected().predict_observation(observation)

    def predict_world(self, world):
        return self._selected().predict_world(world)

    def evaluate(self, holdout: World):
        """One independent report; neither model nor decision is modified."""
        holdout_ids=_world_ids(holdout,self.contract)
        _disjoint((set(self.exposed_episodes),set(self.exposed_observations),set(self.exposed_inputs)),
                  holdout_ids)
        report=dict(status="abstain",mse=None,max_abs_error=None,evaluated_rows=0,failed_rows=0,
                    inference_seconds_per_row=None,wall_seconds=0.0,holdout_digest=holdout.digest(),
                    reasons=[])
        if self.model is None:
            report["reasons"]=[self.reason]
            return report
        try:
            examples=holdout.examples(self.contract.feature_names,self.contract.target)
        except ValueError:
            report["reasons"]=["incomplete_holdout_observations"]
            return report
        if len(examples)<self.criteria.min_selection_rows:
            report["reasons"]=["insufficient_independent_rows"]
            return report
        mse, maximum, evaluated, failed, elapsed, rate=_measure(self.model,examples,1)
        reasons=_quality_reasons(self.criteria,mse,maximum,evaluated,failed)
        if (self.criteria.max_inference_seconds_per_row is not None and
                rate>self.criteria.max_inference_seconds_per_row):
            reasons.append("inference_cost_exceeds_limit")
        return dict(report,status="failed" if reasons else "passed",mse=mse,max_abs_error=maximum,
                    evaluated_rows=evaluated,failed_rows=failed,inference_seconds_per_row=rate,
                    wall_seconds=elapsed,reasons=reasons)

    def to_record(self):
        return {"abi":ABI,"contract":self.contract.to_record(),"criteria":self.criteria.to_record(),
                "model":self.model.to_record() if self.model else None,
                "candidates":[e.to_record() for e in self.candidates],"status":self.status,
                "reason":self.reason,"selected_backend":self.selected_backend,
                "total_wall_seconds":self.total_wall_seconds,"train_digest":self.train_digest,
                "selection_digest":self.selection_digest,"exposed_episodes":list(self.exposed_episodes),
                "exposed_observations":list(self.exposed_observations),
                "exposed_inputs":list(self.exposed_inputs),"strategy":self.strategy,
                "shortcut_error_limit":self.shortcut_error_limit,"symbolic_schedule":self.symbolic_schedule}

    @classmethod
    def from_record(cls, data):
        names={"abi","contract","criteria","model","candidates","status","reason","selected_backend",
               "total_wall_seconds","train_digest","selection_digest","exposed_episodes",
               "exposed_observations","exposed_inputs"}
        optional={"strategy","shortcut_error_limit","symbolic_schedule"}
        if not isinstance(data,dict) or not names<=data.keys()<=names|optional:
            raise ValueError("invalid routing record fields")
        if type(data["abi"]) is not int or data["abi"]!=ABI:
            raise ValueError("unknown route ABI")
        raw=data["model"]
        kind=data["selected_backend"]
        if raw is None and kind is None:
            model=None
        elif isinstance(raw,dict) and kind in BACKENDS and raw.get("kind")==kind:
            model=(SymbolicBackend if kind=="symbolic" else LearnedBackend).from_record(raw)
        else:
            raise ValueError("model selection mismatch")
        if not isinstance(data["candidates"],list):
            raise ValueError("invalid candidate evidence list")
        return cls(NumericContract.from_record(data["contract"]),RoutingCriteria.from_record(data["criteria"]),
                   model,tuple(CandidateEvidence.from_record(e) for e in data["candidates"]),
                   data["status"],data["reason"],data["total_wall_seconds"],data["train_digest"],
                   data["selection_digest"],data["exposed_episodes"],data["exposed_observations"],
                   data["exposed_inputs"],data.get("strategy","eager"),
                   data.get("shortcut_error_limit"),data.get("symbolic_schedule","fixed"))


def fit_route(train:World, selection:World, feature_names:Sequence[str], target:str, *,
              criteria:RoutingCriteria, symbolic_budget:int=96,
              learned_options:Mapping|None=None,strategy:str="eager",
              symbolic_schedule:str=DEFAULT_SCHEDULE)->Route:
    """Select once, without accepting holdout data.

    Eager compares both fitted models. Staged may skip the learned model only
    when the independent selection residuals of the symbolic model are within
    64 ULP of the target scale *and* a caller-declared inference ceiling and
    all other criteria pass. That shortcut satisfies the declared limits; it
    does not claim that a model which was never trained would be more costly.
    """
    started=perf_counter()
    if not isinstance(criteria,RoutingCriteria):
        raise ValueError("explicit routing criteria required")
    if strategy not in STRATEGIES or symbolic_schedule not in SCHEDULES:
        raise ValueError("invalid search or routing strategy")
    if type(symbolic_budget) is not int or not 1<=symbolic_budget<=4096:
        raise ValueError("symbolic budget must be in [1,4096]")
    if learned_options is not None and (not isinstance(learned_options,Mapping) or
            not set(learned_options)<={"seed","hidden","epochs","learning_rate"}):
        raise ValueError("invalid learned training options")
    options=dict(learned_options or {})
    contract=NumericContract.from_world(train,feature_names,target)
    train_ids,selection_ids=_world_ids(train,contract),_world_ids(selection,contract)
    _disjoint(train_ids,selection_ids)
    exposed=tuple(tuple(sorted(a|b)) for a,b in zip(train_ids,selection_ids,strict=True))
    shortcut_error_limit=None

    def finish(model,candidates,reason):
        train_digest,selection_digest=train.digest(),selection.digest()
        elapsed=perf_counter()-started
        if (candidates and criteria.max_total_seconds is not None and
                elapsed>criteria.max_total_seconds):
            model,reason=None,"total_cost_budget"
        return Route(contract,criteria,model,tuple(candidates),"selected" if model else "abstain",
                     reason,elapsed,train_digest,selection_digest,*exposed,strategy,
                     shortcut_error_limit,symbolic_schedule)

    if len(selection.observations)<criteria.min_selection_rows:
        return finish(None,(),"insufficient_independent_selection_rows")
    try:
        train_examples=train.examples(contract.feature_names,target)
        selected_examples=selection.examples(contract.feature_names,target)
    except ValueError:
        return finish(None,(),"incomplete_training_or_selection_observations")
    if not 2<=len(train_examples)<=4096 or len(selected_examples)>4096:
        raise ValueError("routing datasets exceed supported table size")
    if strategy=="staged":
        shortcut_error_limit=64*math.ulp(max(1.0,max(abs(e.target) for e in selected_examples)))

    def symbolic():
        # Use only training observations to produce a symbolic candidate.
        result=symbolic_fit([e.features for e in train_examples],[e.target for e in train_examples],
                            budget=symbolic_budget,tolerance=criteria.max_mse,schedule=symbolic_schedule)
        counts=(("candidate_trials",result.trials),("training_row_evaluations",result.row_evaluations),
                ("coefficient_fits",result.coefficient_fits),("node_row_cost",result.node_row_cost),
                ("adaptive_schedule",int(symbolic_schedule=="adaptive")))
        if result.capability is None:
            return None,counts
        return SymbolicBackend(contract,result.capability),counts

    def learned():
        model=LearnedBackend.fit(train,contract.feature_names,target,**options)
        counts=(("training_rows",len(train_examples)),("epochs",options.get("epochs",300)),
                ("hidden_units",len(model.weights)),
                ("trainable_parameters",len(model.weights)*(len(contract.feature_names)+2)
                 +len(model.skip)+1))
        return model,counts

    symbolic_model,symbolic_evidence=_candidate("symbolic",symbolic,selected_examples,criteria)
    if (strategy=="staged" and symbolic_evidence.eligible
            and criteria.max_inference_seconds_per_row is not None
            and symbolic_evidence.selection_max_abs_error<=shortcut_error_limit):
        skipped=CandidateEvidence("learned",False,("skipped_exact_symbolic_under_cost_limit",),
                                  0.0,0.0,0.0,None,None,None,None,0,0,(),None)
        return finish(symbolic_model,(symbolic_evidence,skipped),"exact_symbolic_satisfies_cost_gate")
    results=[(symbolic_model,symbolic_evidence),
             _candidate("learned",learned,selected_examples,criteria)]
    reports=[e for _,e in results]
    eligible=[(model,e) for model,e in results if e.eligible]
    if not eligible:
        return finish(None,reports,"no_candidate_meets_constraints")
    model,_=min(eligible,key=lambda item:(item[1].projected_wall_seconds,item[1].selection_mse,item[1].kind))
    return finish(model,reports,"lowest_projected_cost_among_eligible")
