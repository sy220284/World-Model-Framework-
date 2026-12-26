"""Evidence-gated, multi-round structural growth for independent scalar tasks.

The existing ModuleStore is the single authority for publication and
dependency validity. This workflow extracts reusable modules only if the
combined structural representation of all current programs and all existing
module definitions strictly shrinks. Execution visit counts are diagnostic,
not time or speed claims. Supplied witnesses are checked against their
labels and exposure fingerprints; external training provenance is a caller
responsibility, not inferred from source/family names.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from .structure import (
    ModuleStore, ProgramWitness, compress, mine_abstractions, _representation,
)

GROWTH_ABI = 1


@dataclass(frozen=True, slots=True)
class GrowthRewrite:
    source_id: str
    before_digest: str
    after_digest: str
    before_nodes: int
    after_nodes: int

    def to_record(self):
        return {"source_id":self.source_id, "before_digest":self.before_digest,
                "after_digest":self.after_digest, "before_nodes":self.before_nodes,
                "after_nodes":self.after_nodes}


@dataclass(frozen=True, slots=True)
class GrowthCheck:
    round_number: int
    capability_id: str
    status: str
    before_representation: int
    proposed_representation: int | None = None
    detail: str | None = None

    def to_record(self):
        return {"round":self.round_number, "capability_id":self.capability_id,
                "status":self.status, "before_representation":self.before_representation,
                "proposed_representation":self.proposed_representation, "detail":self.detail}


@dataclass(frozen=True, slots=True)
class GrowthRound:
    number: int
    action: str
    capability_id: str
    sources: tuple[str, ...]
    families: tuple[str, ...]
    dependencies: tuple[str, ...]
    before_representation: int
    after_representation: int
    before_execution: int
    after_execution: int
    validated_rows: int
    rewrites: tuple[GrowthRewrite, ...]

    def to_record(self):
        return {"round":self.number, "action":self.action, "capability_id":self.capability_id,
                "sources":list(self.sources), "families":list(self.families),
                "dependencies":list(self.dependencies),
                "before_representation":self.before_representation,
                "after_representation":self.after_representation,
                "before_execution":self.before_execution, "after_execution":self.after_execution,
                "validated_rows":self.validated_rows,
                "rewrites":[row.to_record() for row in self.rewrites]}


@dataclass(frozen=True, slots=True)
class GrowthResult:
    store: ModuleStore
    original_witnesses: tuple[ProgramWitness, ...]
    witnesses: tuple[ProgramWitness, ...]
    rounds: tuple[GrowthRound, ...]
    checks: tuple[GrowthCheck, ...]
    representation_before: int
    representation_after: int
    execution_before: int
    execution_after: int
    max_rounds: int
    candidate_budget: int
    stop_reason: str

    @property
    def candidates_examined(self):
        return len(self.checks)

    def to_record(self):
        return {
            "abi":GROWTH_ABI,
            "budget":{"max_rounds":self.max_rounds,"candidate_checks":self.candidate_budget},
            "cost_contract":{
                "representation":"expression occurrences plus every stored module body, parameters and module overhead",
                "execution":"expanded scalar interpreter visits across one invocation of each program",
                "candidate_checks":"candidate comparisons, not total CPU or time",
            },
            "stop_reason":self.stop_reason, "candidates_examined":self.candidates_examined,
            "representation_before":self.representation_before,
            "representation_after":self.representation_after,
            "execution_before":self.execution_before, "execution_after":self.execution_after,
            "rounds":[step.to_record() for step in self.rounds],
            "checks":[check.to_record() for check in self.checks],
            "programs":[{"source_id":old.source_id,"family":old.family,
                         "original_digest":old.expr.digest(),"final_digest":new.expr.digest()}
                        for old,new in zip(self.original_witnesses,self.witnesses)],
            "library":[{"capability_id":record.capability.id,"retired":record.retired,
                        "dependencies":sorted(record.dependencies),
                        "evidence_sources":[w.source_id for w in record.evidence],
                        "evidence_families":sorted({w.family for w in record.evidence})}
                       for record in self.store.records],
        }


def _storage_cost(witnesses, store):
    # Count retired definitions too: growth cannot claim a gain by concealing
    # existing archived modules. Use the core module's exact accounting rule.
    return _representation(tuple(w.expr for w in witnesses), store.library)


def _execution_cost(witnesses, library):
    return sum(w.expr.cost(library) for w in witnesses)


def _same_outputs(before, after, old_library, new_library):
    """Compare actual pre/post results, not merely each against a tolerant target."""
    if len(before) != len(after):
        return False
    for old,new in zip(before,after):
        if (old.source_id != new.source_id or old.family != new.family
                or old.examples != new.examples or old.training_signatures != new.training_signatures):
            return False
        for case in old.examples:
            if old.expr.evaluate(case.row,old_library) != new.expr.evaluate(case.row,new_library):
                return False
    return True


def grow_library(witnesses: Sequence[ProgramWitness], *, store: ModuleStore | None = None,
                 max_rounds: int = 8, candidate_budget: int = 128) -> GrowthResult:
    """Repeatedly choose the greatest checked strict representation saving.

    An active duplicate may be referenced without publishing another module;
    retired duplicate IDs cannot be reactivated implicitly. Each accepted
    round rewrites witnesses and checks the numerical results on every
    supplied independent validation row before committing a new immutable
    ModuleStore. max_rounds bounds accepted steps; candidate_budget bounds
    compared candidates, not the cost of mining or verification.
    """
    current = tuple(witnesses)
    if not current or not all(isinstance(w,ProgramWitness) for w in current):
        raise ValueError("growth requires nonempty ProgramWitness input")
    if (type(max_rounds) is not int or max_rounds < 0
            or type(candidate_budget) is not int or candidate_budget < 0):
        raise ValueError("growth budgets must be nonnegative integers")
    if store is None:
        store = ModuleStore()
    if not isinstance(store,ModuleStore):
        raise ValueError("growth requires the existing ModuleStore contract")

    original = current
    # Mining enforces independent source/sample checks even when a caller
    # supplies zero budget: invalid evidence is never silently admitted.
    candidates = mine_abstractions(current,store.active_library)
    representation_before = _storage_cost(current,store)
    execution_before = _execution_cost(current,store.active_library)
    rounds, checks = [], []

    while True:
        if len(rounds) >= max_rounds:
            stop = "round_budget_exhausted"
            break
        if len(checks) >= candidate_budget:
            stop = "candidate_budget_exhausted"
            break
        if not candidates:
            stop = "no_supported_abstractions"
            break

        before_cost = _storage_cost(current,store)
        active = store.active_library
        before_visits = _execution_cost(current,active)
        best = None
        round_number = len(rounds)+1

        for abstraction in candidates:
            if len(checks) >= candidate_budget:
                break
            cap = abstraction.capability
            existing = cap.id in active
            if not existing and cap.id in store.library:
                checks.append(GrowthCheck(round_number,cap.id,"retired_duplicate",before_cost))
                continue
            try:
                report = compress(current,abstraction,active)
                # compress counts active definitions; archived ones stay in
                # storage throughout this proposed change and are counted.
                proposed_cost = before_cost-report.before_representation+report.proposed_representation
                if not report.accepted or proposed_cost >= before_cost:
                    checks.append(GrowthCheck(round_number,cap.id,"no_positive_savings",
                                              before_cost,proposed_cost))
                    continue
                rewritten = tuple(replace(w,expr=expr) for w,expr in zip(current,report.expressions))
                proposal_library = dict(active)
                if not existing:
                    proposal_library[cap.id] = cap
                if not _same_outputs(current,rewritten,active,proposal_library):
                    checks.append(GrowthCheck(round_number,cap.id,"numeric_drift",before_cost,proposed_cost))
                    continue
                # Tie-breaking by expanded visits is a structural diagnostic
                # only; a lower visit count is not a measured runtime speedup.
                proposed_visits = _execution_cost(rewritten,proposal_library)
                action = "reuse" if existing else "publish"
                checks.append(GrowthCheck(round_number,cap.id,"eligible_"+action,before_cost,proposed_cost))
                key = (proposed_cost,proposed_visits,cap.id)
                if best is None or key < best[0]:
                    best = (key,abstraction,rewritten,action)
            except ValueError as exc:
                checks.append(GrowthCheck(round_number,cap.id,"verification_failed",
                                          before_cost,detail=str(exc)))

        if best is None:
            stop = "candidate_budget_exhausted" if len(checks) >= candidate_budget else "no_positive_savings"
            break

        (proposed_cost,_,_),abstraction,rewritten,action = best
        cap_id = abstraction.capability.id
        # Publish only the chosen candidate, through the existing evidence-
        # checking API. A reuse keeps precisely the old record and content ID.
        next_store = store if action=="reuse" else store.publish_abstraction(abstraction)
        after_cost = _storage_cost(rewritten,next_store)
        if (after_cost != proposed_cost or after_cost >= before_cost
                or not _same_outputs(current,rewritten,active,next_store.active_library)):
            raise ValueError("growth commitment failed strict cost or output preservation")
        record = next(r for r in next_store.records if r.capability.id==cap_id)
        rewrites = tuple(GrowthRewrite(old.source_id,old.expr.digest(),new.expr.digest(),
                                      old.expr.size(),new.expr.size())
                         for old,new in zip(current,rewritten))
        rounds.append(GrowthRound(
            round_number,action,cap_id,abstraction.sources,abstraction.families,
            tuple(sorted(record.dependencies)),before_cost,after_cost,
            before_visits,_execution_cost(rewritten,next_store.active_library),
            sum(len(w.examples) for w in current),rewrites,
        ))
        store,current = next_store,rewritten

        # Do not mine another round once its admission budget is exhausted.
        if len(rounds) >= max_rounds:
            stop = "round_budget_exhausted"
            break
        if len(checks) >= candidate_budget:
            stop = "candidate_budget_exhausted"
            break
        candidates = mine_abstractions(current,store.active_library)

    return GrowthResult(
        store,original,current,tuple(rounds),tuple(checks),
        representation_before,_storage_cost(current,store),
        execution_before,_execution_cost(current,store.active_library),
        max_rounds,candidate_budget,stop,
    )
