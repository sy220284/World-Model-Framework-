"""Independent error-driven growth through explicitly authorized reusable modules.

The cold arm is the existing fixed symbolic search, with no library. The reuse
arm first runs a smaller fixed search, then uses training residuals to propose
actual reference compositions. Both have the same candidate-score ceiling.
Neither arm chooses a candidate using validation outcomes.

No physical control or legacy runtime is imported.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from time import perf_counter, process_time

from .backends import NumericContract
from .birth import EvidenceLedger, _Candidate, _affine, _data, _mse, _number, fit
from .structure import (
    Capability, Expr, ModuleStore, ValidationExample,
    _abstract, _nodes, mine_abstractions,
)


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",",":"),
                             allow_nan=False).encode()).hexdigest()


def _refs(expr):
    return tuple(sorted({node.name for node in _nodes(expr) if node.kind=="call"}))


def _closure(expr,library):
    pending=list(_refs(expr)); found=set()
    while pending:
        key=pending.pop()
        if key in found:
            continue
        if key not in library:
            raise ValueError("unknown referenced module")
        found.add(key)
        pending.extend(_refs(library[key].expr))
    return tuple(sorted(found))


def _signal(values):
    if not all(math.isfinite(value) for value in values):
        return None
    # A rounded residual match proposes a candidate; it never accepts one.
    return tuple(round(value,10) for value in values)


def _signal_signature(values):
    return ValidationExample.from_row({str(i):x for i,x in enumerate(values)},0).signature


@dataclass(frozen=True, slots=True)
class GrowthSearchArm:
    capability: Capability | None
    source: str | None
    train_loss: float | None
    validation_loss: float | None
    status: str
    trials: int
    generated_candidates: int
    invalid_trials: int
    coefficient_fits: int
    row_evaluations: int
    node_row_cost: int
    validation_evaluations: int
    validation_node_row_cost: int
    cpu_seconds: float
    wall_seconds: float
    validation_cpu_seconds: float
    validation_wall_seconds: float
    reference_ids: tuple[str,...]
    transitive_reference_ids: tuple[str,...]
    attempted_root_ids: tuple[str,...]
    reference_trials: int
    residual_probes: int
    stages: tuple[dict,...]
    candidate_records: tuple[dict,...]

    @property
    def spent(self):
        return self.trials

    def to_record(self):
        return {"capability":self.capability.to_json() if self.capability else None,
                "capability_id":self.capability.id if self.capability else None,
                "source":self.source,"train_loss":self.train_loss,
                "validation_loss":self.validation_loss,"status":self.status,
                "trials":self.trials,"generated_candidates":self.generated_candidates,
                "invalid_trials":self.invalid_trials,"coefficient_fits":self.coefficient_fits,
                "row_evaluations":self.row_evaluations,"node_row_cost":self.node_row_cost,
                "validation_evaluations":self.validation_evaluations,
                "validation_node_row_cost":self.validation_node_row_cost,
                "cpu_seconds":self.cpu_seconds,"wall_seconds":self.wall_seconds,
                "validation_cpu_seconds":self.validation_cpu_seconds,
                "validation_wall_seconds":self.validation_wall_seconds,
                "reference_ids":list(self.reference_ids),
                "transitive_reference_ids":list(self.transitive_reference_ids),
                "attempted_root_ids":list(self.attempted_root_ids),
                "reference_trials":self.reference_trials,"residual_probes":self.residual_probes,
                "stages":list(self.stages),"candidate_records":list(self.candidate_records)}


@dataclass(frozen=True, slots=True)
class GrowthComparison:
    cold: GrowthSearchArm
    reuse: GrowthSearchArm
    budget: int
    tolerance: float
    library_digest: str
    library_provenance: str
    eligible_roots: tuple[str,...]
    contract: dict | None
    contract_signature: str | None
    used_release_ids: tuple[str,...]
    library_verification_cpu_seconds: float
    library_verification_wall_seconds: float
    cpu_seconds: float
    wall_seconds: float

    @property
    def reuse_cpu_with_verification(self):
        return self.reuse.cpu_seconds+self.library_verification_cpu_seconds

    @property
    def outcome(self):
        a,b=self.cold.status=="admitted",self.reuse.status=="admitted"
        if a and b:
            return "both_admitted"
        if b:
            return "reuse_only_admitted"
        if a:
            return "cold_only_admitted"
        return "neither_admitted"

    def to_record(self):
        return {"version":1,"cold":self.cold.to_record(),"reuse":self.reuse.to_record(),
                "budget_per_arm":self.budget,"tolerance":self.tolerance,
                "library_digest":self.library_digest,
                "library_provenance":self.library_provenance,
                "eligible_roots":list(self.eligible_roots),"contract":self.contract,
                "contract_signature":self.contract_signature,
                "used_release_ids":list(self.used_release_ids),
                "library_verification_cpu_seconds":self.library_verification_cpu_seconds,
                "library_verification_wall_seconds":self.library_verification_wall_seconds,
                "reuse_cpu_with_verification":self.reuse_cpu_with_verification,
                "cpu_seconds":self.cpu_seconds,"wall_seconds":self.wall_seconds,
                "outcome":self.outcome,
                "admitted_with_actual_reference":self.reuse.status=="admitted" and bool(self.reuse.reference_ids),
                "candidate_trial_delta":self.reuse.trials-self.cold.trials,
                "cpu_delta_with_verification":self.reuse_cpu_with_verification-self.cold.cpu_seconds,
                "limitations":[
                    "One deterministic candidate-score ceiling per arm, not equal CPU seconds or FLOPs.",
                    "The cold arm is the existing full-budget fixed search. Reuse pays for its own shorter fixed baseline and any independent fallback; no cold result is borrowed.",
                    "Fixed stages expose their measured aggregate counters, not undocumented individual candidates. Additional reference candidates are individually recorded.",
                    "Only the final training winner in each arm is evaluated on the independent validation split. No validation scores select, correct or retry candidates.",
                    "The presence of a reference is not a gain; rejected cases and measured costs remain visible.",
                ]}


@dataclass(frozen=True, slots=True)
class GrowthReuseResult:
    reuse: GrowthSearchArm
    budget: int
    tolerance: float
    library_digest: str
    library_provenance: str
    eligible_roots: tuple[str,...]
    contract: dict | None
    contract_signature: str | None
    used_release_ids: tuple[str,...]
    library_verification_cpu_seconds: float
    library_verification_wall_seconds: float
    cpu_seconds: float
    wall_seconds: float

    def to_record(self):
        return {"version":1,"reuse":self.reuse.to_record(),"budget":self.budget,
                "tolerance":self.tolerance,"library_digest":self.library_digest,
                "library_provenance":self.library_provenance,
                "eligible_roots":list(self.eligible_roots),"contract":self.contract,
                "contract_signature":self.contract_signature,
                "used_release_ids":list(self.used_release_ids),
                "library_verification_cpu_seconds":self.library_verification_cpu_seconds,
                "library_verification_wall_seconds":self.library_verification_wall_seconds,
                "cpu_seconds":self.cpu_seconds,"wall_seconds":self.wall_seconds,
                "candidate_limit_is_not_cpu_limit":True}


def _witness_evidence(store, bindings):
    """Recheck active stores; preserve actual historical exposure boundaries."""
    active=dict(store.active_library)
    history=dict(store.library)
    validation,training=set(),set()
    projected={key:set() for key in bindings}
    for record in store.records:
        cap=record.capability
        for witness in record.evidence:
            validation.update(case.signature for case in witness.examples)
            validation.update(witness.effective_signatures())
            training.update(witness.training_signatures)
        if record.retired:
            continue
        # A restored dataclass is not itself evidence of prior validation.
        # Direct witnessed functions or a genuinely shared validated motif can
        # supply the record's independent evidence.
        direct=False
        for witness in record.evidence:
            witness.verify(history)
            if witness.expr.digest()==cap.expr.digest() and all(
                    set(cap.params)<=set(case.row) for case in witness.examples):
                direct=True
                if cap.id in projected:
                    for case in witness.examples:
                        projected[cap.id].add(_signal_signature(
                            tuple(case.row[name] for name in cap.params)))
        if not direct:
            supported=mine_abstractions(record.evidence,history)
            if not any(item.capability.id==cap.id for item in supported):
                raise ValueError("active module lacks matching validated evidence")
            if cap.id in projected:
                for witness in record.evidence:
                    for node in _nodes(witness.expr):
                        if node.kind!="op":
                            continue
                        abstract,bound=_abstract(node)
                        if abstract.id==cap.id:
                            for case in witness.examples:
                                projected[cap.id].add(_signal_signature(
                                    tuple(case.row[param.name] for param in bound)))
    return validation,training,projected


def _library_snapshot(store,library,bindings,names,contract):
    if store is not None and library is not None:
        raise ValueError("choose one module source")
    provenance="empty"
    release_ids={}
    retrieved=None
    if contract is not None and not isinstance(contract,NumericContract):
        raise ValueError("invalid declared numeric contract")
    if store is not None:
        if not isinstance(store,ModuleStore):
            raise ValueError("expected a validated ModuleStore")
        frozen=dict(store.active_library)
        provenance="rechecked_module_store"
    elif library is None:
        frozen={}
    elif isinstance(library,Mapping):
        frozen=dict(library)
        # A caller that has already passed the persistent publication/retrieval
        # gate may expose its snapshot explicitly. A bare map alone does not
        # authorize all its modules as candidates.
        provenance="externally_attested_snapshot"
    else:
        from .growth_memory import GrowthLibrary
        if not isinstance(library,GrowthLibrary):
            raise ValueError("expected a verified GrowthLibrary")
        frozen=dict(library.library)
        given=dict(library.bindings)
        if bindings is not None and dict(bindings)!=given:
            raise ValueError("retrieved semantic binding cannot be overridden")
        bindings=given
        retrieved=library
        release_ids=dict(library.release_ids)
        retrieved_contract=library._contract
        if contract is not None and contract!=retrieved_contract:
            raise ValueError("retrieved library belongs to a different numeric contract")
        contract=retrieved_contract
        provenance="memory_retrieved_snapshot"
    if contract is not None and tuple(contract.feature_names)!=tuple(names):
        raise ValueError("numeric contract does not match table columns")
    if bindings is None:
        if frozen:
            raise ValueError("explicit semantic root bindings required")
        bindings={}
    if not isinstance(bindings,Mapping):
        raise ValueError("bindings must be a module-to-feature map")
    roots={}
    for key,cap in frozen.items():
        if not isinstance(cap,Capability) or key!=cap.id:
            raise ValueError("invalid content-addressed library entry")
    for key,cap in frozen.items():
        cap.expr.validate(frozen,cap.params)
    for key,slots in bindings.items():
        if key not in frozen or not isinstance(slots,(tuple,list)):
            raise ValueError("binding references an unavailable root")
        slots=tuple(slots)
        if (len(slots)!=len(frozen[key].params)
                or any(type(name) is not str or name not in names for name in slots)):
            raise ValueError("invalid explicit parameter binding")
        roots[key]=slots
    history=(set(),set(),{})
    if store is not None:
        history=_witness_evidence(store,roots)
    return frozen,roots,provenance,history,contract,release_ids,retrieved


def _disjoint(rows,validation,targets,validation_targets,roots,history,
              evidence,train_ids,validation_ids):
    train_signatures={_signal_signature(tuple(row.values())) for row in rows}
    validation_signatures=[_signal_signature(tuple(row.values())) for row in validation]
    if len(validation_signatures)!=len(set(validation_signatures)):
        raise ValueError("duplicated independent validation inputs")
    if train_signatures.intersection(validation_signatures):
        raise ValueError("training/validation input overlap")
    historical_validation,historical_training,projected=history
    if (train_signatures.intersection(historical_validation)
            or set(validation_signatures).intersection(historical_validation|historical_training)):
        raise ValueError("historically exposed independent evidence")
    for root,prior in projected.items():
        slots=roots[root]
        for row in rows:
            if _signal_signature(tuple(row[s] for s in slots)) in prior:
                raise ValueError("replayed module validation inputs in training")
        for row in validation:
            projected_signature=_signal_signature(tuple(row[s] for s in slots))
            if projected_signature in prior or projected_signature in historical_training:
                raise ValueError("replayed module evidence in validation")
    if evidence is not None:
        if not isinstance(evidence,EvidenceLedger) or train_ids is None or validation_ids is None:
            raise ValueError("evidence ledger requires explicit role identities")
        evidence.reserve(train_ids,rows,targets,validation_ids,validation,validation_targets)
    elif train_ids is not None or validation_ids is not None:
        raise ValueError("explicit identities require an evidence ledger")


class _Run:
    def __init__(self,rows,targets,names,budget,tolerance,max_nodes,library):
        self.rows,self.targets,self.names=rows,targets,names
        self.budget,self.tolerance,self.max_nodes=budget,tolerance,max_nodes
        self.library=library
        self.best=None
        self.trials=self.generated=self.invalid=self.coefficients=0
        self.rows_evaluated=self.node_rows=self.reference_trials=self.residual_probes=0
        self.stages=[];self.candidates=[];self.attempted=[]
        self.seen=set()
        self.started,self.wall=process_time(),perf_counter()
        self.training_cpu=None
        self.training_wall=None

    def freeze_training(self):
        self.training_cpu=process_time()-self.started
        self.training_wall=perf_counter()-self.wall

    @property
    def remaining(self):
        return self.budget-self.trials

    def ready(self):
        return self.remaining>0 and (self.best is None or self.best[1]>self.tolerance)

    def choose(self,cap,loss,source):
        if cap is None or loss is None or not math.isfinite(loss):
            return
        # A reference never wins a tie merely because it is a reference.
        key=(loss,cap.expr.cost(self.library),cap.expr.size(),cap.id)
        if self.best is None or key<self.best[3]:
            self.best=(cap,loss,source,key)

    def fixed(self,allowance,source):
        if not self.ready():
            return
        ceiling=min(self.remaining,max(1,allowance))
        start,wall=process_time(),perf_counter()
        result=fit(self.rows,self.targets,budget=ceiling,tolerance=self.tolerance,
                   max_nodes=self.max_nodes,schedule="fixed")
        self.trials+=result.trials
        self.generated+=result.generated_candidates
        self.invalid+=result.invalid_trials
        self.coefficients+=result.coefficient_fits
        self.rows_evaluated+=result.row_evaluations
        self.node_rows+=result.node_row_cost
        self.choose(result.capability,result.train_loss,source)
        if result.capability:
            self.seen.add(result.capability.expr.digest())
        self.stages.append({"stage":source,"budget":ceiling,"trials":result.trials,
                            "row_evaluations":result.row_evaluations,
                            "node_row_cost":result.node_row_cost,
                            "coefficient_fits":result.coefficient_fits,
                            "generated_candidates":result.generated_candidates,
                            "winner_id":result.capability.id if result.capability else None,
                            "cpu_seconds":process_time()-start,"wall_seconds":perf_counter()-wall})

    def score(self,expr,source):
        if not self.ready():
            return None
        self.generated+=1
        key=expr.digest()
        if key in self.seen:
            return None
        self.seen.add(key)
        size=expr.cost(self.library)
        if size>self.max_nodes:
            return None
        self.trials+=1
        references=_refs(expr)
        self.reference_trials+=bool(references)
        predictions=[]
        attempts=0
        try:
            for row in self.rows:
                attempts+=1
                predictions.append(expr.evaluate(row,self.library))
            error=_mse(predictions,self.targets)
        except (ArithmeticError,ValueError):
            error=math.inf
        self.rows_evaluated+=attempts
        self.node_rows+=size*attempts
        loss=error if math.isfinite(error) else None
        self.candidates.append({"source":source,"expression_digest":key,
                                "references":list(references),"train_loss":loss,
                                "row_evaluations":attempts,"node_row_cost":size*attempts})
        if loss is None:
            self.invalid+=1
            return None
        self.choose(Capability(self.names,expr),loss,source)
        return _Candidate(expr,tuple(predictions),loss,size)

    def expand(self,roots):
        if not roots or not self.ready():
            return
        start,wall=process_time(),perf_counter()
        before=(self.trials,self.generated,self.rows_evaluated,self.node_rows,self.coefficients)
        columns=[_Candidate(Expr.var(name),tuple(row[name] for row in self.rows),0.,1)
                 for name in self.names]
        by_signal={_signal(c.predictions):c for c in columns}
        references=[]
        # Each root's parameter binding is explicit, and only roots may enter
        # proposal generation; referenced dependencies are evaluation-only.
        proposals=[(key,Expr.ref(key,*(Expr.var(name) for name in slots)))
                   for key,slots in roots.items()]
        proposals.sort(key=lambda v:(v[1].cost(self.library),v[0]))
        allowance=max(1,self.remaining//2)
        for key,expr in proposals[:allowance]:
            if not self.ready():
                break
            trials=self.trials
            candidate=self.score(expr,"direct_reference")
            if self.trials>trials:
                self.attempted.append(key)
            if candidate is not None:
                references.append(candidate)
                token=_signal(candidate.predictions)
                old=by_signal.get(token)
                if old is None or candidate.size<old.size:
                    by_signal[token]=candidate
        references.sort(key=lambda c:(c.loss,c.size,c.expr.digest()))

        # Residual matching uses only paid reference outputs and observed raw
        # columns. Each proposed expression still receives a full scored trial.
        for candidate in references:
            if not self.ready():
                break
            ps=candidate.predictions
            proposals=[
                ("add",False,lambda y,p:y-p),
                ("sub",False,lambda y,p:p-y),
                ("sub",True,lambda y,p:y+p),
                ("mul",False,lambda y,p:y/p),
                ("div",False,lambda y,p:p/y),
                ("div",True,lambda y,p:y*p),
            ]
            for op,reverse,transform in proposals:
                if not self.ready():
                    break
                self.residual_probes+=1
                try:
                    residual=_signal(tuple(transform(y,p) for y,p in zip(self.targets,ps,strict=True)))
                except (ArithmeticError,ValueError):
                    residual=None
                other=by_signal.get(residual)
                if other is None:
                    continue
                a,b=(other.expr,candidate.expr) if reverse else (candidate.expr,other.expr)
                self.score(Expr.call(op,a,b),"residual_composition")
        # Bounded affine correction with selected reusable columns, using the
        # *existing* coefficient fitter, not another unconstrained search.
        if self.ready() and references:
            for ref in references[:3]:
                if not self.ready():
                    break
                self.coefficients+=1
                try:
                    expr=_affine([*columns,ref],self.targets)
                except (ArithmeticError,ValueError):
                    continue
                self.score(expr,"reference_readout")
            if self.ready() and len(references)>1:
                self.coefficients+=1
                try:
                    expr=_affine([*columns,*references[:2]],self.targets)
                except (ArithmeticError,ValueError):
                    expr=None
                if expr is not None:
                    self.score(expr,"combined_reference_readout")
        self.stages.append({"stage":"authorized_reference_expansion",
                            "trials":self.trials-before[0],
                            "generated_candidates":self.generated-before[1],
                            "row_evaluations":self.rows_evaluated-before[2],
                            "node_row_cost":self.node_rows-before[3],
                            "coefficient_fits":self.coefficients-before[4],
                            "cpu_seconds":process_time()-start,"wall_seconds":perf_counter()-wall})

    def validate(self,rows,targets):
        # Sole admission test for the already frozen training winner. Training
        # timing is stopped before another arm runs, so no cross-arm waiting or
        # other-arm CPU enters this arm's measured cost.
        if self.training_cpu is None or self.training_wall is None:
            raise ValueError("training must be frozen before validation")
        start,wall=process_time(),perf_counter()
        cap,loss,source=(self.best[0],self.best[1],self.best[2]) if self.best else (None,None,None)
        attempts=node_rows=0
        validation_loss=None
        status="abstain"
        if cap is not None:
            predictions=[]
            count=cap.expr.cost(self.library)
            try:
                for row in rows:
                    attempts+=1
                    node_rows+=count
                    predictions.append(cap.expr.evaluate(row,self.library))
                error=_mse(predictions,targets)
                validation_loss=error if math.isfinite(error) else None
            except (ArithmeticError,ValueError):
                pass
            status=("admitted" if validation_loss is not None
                    and loss<=self.tolerance and validation_loss<=self.tolerance else "rejected")
        validation_cpu,validation_wall=process_time()-start,perf_counter()-wall
        return GrowthSearchArm(cap,source,loss,validation_loss,status,self.trials,
                               self.generated,self.invalid,self.coefficients,self.rows_evaluated,
                               self.node_rows,attempts,node_rows,self.training_cpu+validation_cpu,
                               self.training_wall+validation_wall,validation_cpu,validation_wall,
                               _refs(cap.expr) if cap else (),_closure(cap.expr,self.library) if cap else (),
                               tuple(self.attempted),self.reference_trials,self.residual_probes,
                               tuple(self.stages),tuple(self.candidates))


@dataclass(frozen=True,slots=True)
class _Prepared:
    rows: tuple
    targets: tuple
    names: tuple
    validation: tuple
    validation_targets: tuple
    budget: int
    tolerance: float
    max_nodes: int
    library: dict
    roots: dict
    provenance: str
    contract: NumericContract | None
    library_digest: str
    retrieved: object
    verify_cpu: float
    verify_wall: float

    @property
    def contract_signature(self):
        return self.contract.signature() if self.contract is not None else None

    @property
    def contract_record(self):
        return self.contract.to_record() if self.contract is not None else None

    def dependencies(self,arm):
        if self.retrieved is not None and arm.capability is not None:
            return tuple(self.retrieved.dependency_release_ids(arm.capability.expr))
        return ()


def _prepare(rows,targets,*,validation_rows,validation_targets,budget,
             store,library,bindings,contract,tolerance,max_nodes,evidence,train_ids,validation_ids):
    if type(budget) is not int or not 1<=budget<=100000:
        raise ValueError("invalid candidate trial budget")
    if type(max_nodes) is not int or not 1<=max_nodes<=128:
        raise ValueError("invalid expanded expression size limit")
    tolerance=_number(tolerance)
    if tolerance<0:
        raise ValueError("invalid verification tolerance")
    rows,targets,names=_data(rows,targets)
    validation,vy,vnames=_data(validation_rows,validation_targets)
    if len(rows)<2 or len(validation)<2 or names!=vnames:
        raise ValueError("matching training and independent validation tables need at least two rows each")
    verify_start,verify_wall=process_time(),perf_counter()
    lib,roots,provenance,history,contract,release_ids,retrieved=_library_snapshot(
        store,library,bindings,names,contract)
    _disjoint(rows,validation,targets,vy,roots,history,evidence,train_ids,validation_ids)
    library_digest=_digest({"modules":sorted(lib),"bindings":sorted(roots.items()),
                            "release_ids":sorted(release_ids.items()),
                            "contract":contract.signature() if contract else None})
    return _Prepared(rows,targets,names,validation,vy,budget,tolerance,max_nodes,
                     lib,roots,provenance,contract,library_digest,retrieved,
                     process_time()-verify_start,perf_counter()-verify_wall)


def _reuse_train(prepared):
    p=prepared
    reuse=_Run(p.rows,p.targets,p.names,p.budget,p.tolerance,p.max_nodes,p.library)
    if not p.roots:
        reuse.fixed(p.budget,"fixed_no_authorized_root")
    else:
        reuse.fixed(max(1,p.budget//3),"fixed_initial_baseline")
        reuse.expand(p.roots)
        if reuse.ready():
            # Independent ordinary-search fallback is charged even when it
            # repeats work. It cannot see validation or use the cold winner.
            reuse.fixed(reuse.remaining,"fixed_fallback")
    reuse.freeze_training()
    return reuse


def search_with_reuse(rows,targets,*,validation_rows,validation_targets,budget,
                      store=None,library=None,bindings=None,contract=None,tolerance=1e-8,max_nodes=64,
                      evidence=None,train_ids=None,validation_ids=None):
    """Run equal-capped cold and reuse search, followed by one independent gate.

    Pass a verified ModuleStore with explicit root bindings, the frozen
    GrowthLibrary from persistent retrieval, or its already-verified mapping
    WITH those bindings. A separately supplied mapping is an attestation by the
    caller that its contents and semantic bindings passed the durable gate;
    structural validation cannot establish provenance of a bare mapping.
    """
    start,wall=process_time(),perf_counter()
    p=_prepare(rows,targets,validation_rows=validation_rows,validation_targets=validation_targets,
               budget=budget,store=store,library=library,bindings=bindings,contract=contract,
               tolerance=tolerance,max_nodes=max_nodes,evidence=evidence,train_ids=train_ids,
               validation_ids=validation_ids)
    cold=_Run(p.rows,p.targets,p.names,p.budget,p.tolerance,p.max_nodes,{})
    cold.fixed(p.budget,"cold_fixed_full")
    cold.freeze_training()
    # Cold training results do not enter the separate reuse search.
    reuse=_reuse_train(p)
    cold_result=cold.validate(p.validation,p.validation_targets)
    reuse_result=reuse.validate(p.validation,p.validation_targets)
    used=p.dependencies(reuse_result)
    return GrowthComparison(cold_result,reuse_result,p.budget,p.tolerance,p.library_digest,
                            p.provenance,tuple(sorted(p.roots)),p.contract_record,
                            p.contract_signature,used,p.verify_cpu,p.verify_wall,
                            process_time()-start,perf_counter()-wall)


def search_reuse_only(rows,targets,*,validation_rows,validation_targets,budget,
                      store=None,library=None,bindings=None,contract=None,tolerance=1e-8,max_nodes=64,
                      evidence=None,train_ids=None,validation_ids=None):
    """Production or independently measured reuse arm; no cold search is run."""
    start,wall=process_time(),perf_counter()
    p=_prepare(rows,targets,validation_rows=validation_rows,validation_targets=validation_targets,
               budget=budget,store=store,library=library,bindings=bindings,contract=contract,
               tolerance=tolerance,max_nodes=max_nodes,evidence=evidence,train_ids=train_ids,
               validation_ids=validation_ids)
    arm=_reuse_train(p).validate(p.validation,p.validation_targets)
    used=p.dependencies(arm)
    return GrowthReuseResult(arm,p.budget,p.tolerance,p.library_digest,p.provenance,
                             tuple(sorted(p.roots)),p.contract_record,p.contract_signature,
                             used,p.verify_cpu,p.verify_wall,process_time()-start,perf_counter()-wall)


# The independent evaluation harness may use this descriptive spelling.
search_reuse_candidates=search_reuse_only

