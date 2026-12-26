"""Public development workflow for learned program abstraction and reuse.

The deliberately recurring quadratic feature in these synthetic domains is a
public development fixture, not an unseen-world test. Every executable seed
program is learned by fixed ``birth.fit`` from rows, never authored by this
module. Validation may admit a program or module. Final holdout observations
are constructed only after the learning/growth continuation decisions freeze.
No earlier benchmark, sealed evaluator data, or physical-control path is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import random
from statistics import mean
from time import perf_counter, process_time
from typing import Callable

from .birth import EvidenceLedger, FitResult, fit
from .growth_library import grow_library
from .structure import ModuleStore, ProgramWitness, ValidationExample


SCOPE='public_development_demo_not_independent_blind_evaluation'
TOLERANCE=1e-14
_ROW_COUNTS={'train':32,'validation':14,'final':14}
_FEATURES={'inventory':('a_ledger_gap','b_reserved_delta'),
           'knowledge':('a_evidence_gap','b_review_delta'),
           'puzzle':('a_state_gap','b_clue_delta')}


@dataclass(frozen=True,slots=True)
class _Law:
    generation: int
    domain: str
    name: str
    label: Callable[[float,float],float]


# The evaluator alone computes labels. Simulated scores have deliberately
# recurring squared error components, plus distinct mechanisms and difficult
# cases. A training-only smoke motivated this public corpus; it never tunes
# the validation or final episodes. These are abstract scores, not claims about
# bookkeeping, evidence quality in real documents, or solving complete puzzles.
_LAWS=(
    _Law(0,'inventory','inventory-quadratic-risk',lambda a,b:a*a),
    _Law(0,'inventory','inventory-risk-plus-adjustment',lambda a,b:a*a+b),
    _Law(0,'inventory','inventory-risk-minus-adjustment',lambda a,b:a*a-b),
    _Law(0,'knowledge','knowledge-weighted-disagreement',lambda a,b:2*a*a+b),
    _Law(0,'knowledge','knowledge-dual-squared-disagreement',lambda a,b:a*a+b*b),
    _Law(0,'knowledge','knowledge-cross-evidence-score',lambda a,b:a*a+a*b),
    _Law(0,'puzzle','puzzle-absolute-clue-penalty',lambda a,b:a*a+abs(b)),
    _Law(0,'puzzle','puzzle-periodic-clue-penalty',lambda a,b:a*a+math.sin(b)),
    _Law(0,'puzzle','puzzle-mixed-quadratic-score',lambda a,b:a*a+.5*b*b+b),
    _Law(0,'inventory','inventory-nested-saturation-challenge',lambda a,b:math.tanh(math.tanh(a))+b),
    _Law(0,'knowledge','knowledge-nested-saturation-challenge',lambda a,b:math.tanh(math.tanh(a))*b),
    _Law(1,'inventory','inventory-combined-quadratic-adjustment',lambda a,b:a*a+1.5*b*b-.25*b),
    _Law(1,'inventory','inventory-normalized-quadratic-exposure',lambda a,b:a*a/(1+abs(b))),
    _Law(1,'knowledge','knowledge-quadratic-weighted-review',lambda a,b:a*a+a*b+.25*b),
    _Law(1,'knowledge','knowledge-modulated-squared-evidence',lambda a,b:a*a*b),
    _Law(1,'puzzle','puzzle-max-penalty',lambda a,b:max(a*a,b)),
    _Law(1,'puzzle','puzzle-discounted-absolute-clue',lambda a,b:a*a-abs(b)),
    _Law(2,'inventory','inventory-logical-double-square',lambda a,b:(a*a+b)**2),
    _Law(2,'knowledge','knowledge-composed-weighted-difference',lambda a,b:a*a*(1+b*b)),
    _Law(2,'puzzle','puzzle-composed-minute-score',lambda a,b:abs(a*a-b)+b*b),
)
_MAP={law.name:law for law in _LAWS}


def _digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _measure(operation):
    wall,cpu=perf_counter(),process_time()
    result=operation()
    return result,{'wall_seconds':perf_counter()-wall,'cpu_seconds':process_time()-cpu}


@dataclass(frozen=True,slots=True)
class GrowthExample:
    sample_id: str
    episode_id: str
    role: str
    values: tuple[tuple[str,float],...]
    observation: tuple[tuple[str,float],...]
    target: float

    def row(self):
        return dict(self.values)

    def to_record(self):
        return {'sample_id':self.sample_id,'episode_id':self.episode_id,'role':self.role,
                'features':self.row(),'observations':dict(self.observation),'target':self.target}


@dataclass(frozen=True,slots=True)
class GrowthTask:
    task_id: str
    generation: int
    domain: str
    mechanism: str
    features: tuple[str,...]
    seed: int

    def cases(self, role):
        """Whole independently simulated episode per observation; no adjacent split leakage."""
        if role not in _ROW_COUNTS:
            raise ValueError('choose train, validation or final explicitly')
        scale={'train':1.,'validation':1.1,'final':1.35}[role]
        law=_MAP[self.mechanism]
        result=[]
        for index in range(_ROW_COUNTS[role]):
            identity=_digest([self.task_id,role,index])
            rng=random.Random(int(identity,16))
            # Domain-specific raw table measurements create the two declared
            # standardized signals. They are continuous to avoid duplicate
            # effective input signatures on independent evidence episodes.
            gap=rng.uniform(-2.5,2.5)*scale
            delta=rng.uniform(-1.5,1.5)*scale
            if self.domain=='inventory':
                opening=rng.uniform(35,100); received=rng.uniform(2,15); fulfilled=rng.uniform(1,20)
                expected=opening+received-fulfilled
                counted=expected+5*gap
                reserved=rng.uniform(8,14); released=reserved-2*delta
                a,b=(counted-expected)/5,(reserved-released)/2
                raw={'opening_kg':opening,'received_kg':received,'fulfilled_kg':fulfilled,
                     'counted_kg':counted,'reserved_kg':reserved,'released_kg':released}
            elif self.domain=='knowledge':
                expected=rng.uniform(9,20); observed=expected+2*gap
                prior_review=rng.uniform(4,8); later_review=prior_review+delta
                a,b=(observed-expected)/2,later_review-prior_review
                raw={'expected_weighted_evidence':expected,'observed_weighted_evidence':observed,
                     'prior_review_score':prior_review,'observed_review_score':later_review}
            else:
                goal=rng.uniform(10,30); current=goal+gap
                prior_clue=rng.uniform(4,8); current_clue=prior_clue+delta
                a,b=current-goal,current_clue-prior_clue
                raw={'goal_weighted_state_score':goal,'observed_weighted_state_score':current,
                     'prior_clue_weight':prior_clue,'observed_clue_weight':current_clue}
            result.append(GrowthExample('sample:'+identity,'episode:'+identity,role,
                                        tuple(zip(self.features,(a,b),strict=True)),tuple(sorted(raw.items())),
                                        float(law.label(a,b))))
        return tuple(result)


def make_growth_plan(seed=17):
    if type(seed) is not int or seed<0:
        raise ValueError('seed must be a nonnegative integer')
    return tuple(GrowthTask(_digest(['ywm-public-growth-v1',seed,m.generation,m.name])[:24],
                            m.generation,m.domain,m.name,_FEATURES[m.domain],seed) for m in _LAWS)


def _parts(cases):
    return [c.row() for c in cases],[c.target for c in cases],[c.sample_id for c in cases]


def _evidence_manifest(cases):
    return {'samples':len(cases),'sample_ids':[c.sample_id for c in cases],
            'episode_ids':[c.episode_id for c in cases],
            'row_signatures':[ValidationExample.from_row(c.row(),c.target).signature for c in cases]}


def _variables(expr):
    if expr.kind=='var':
        return {expr.name}
    return set().union(*(_variables(arg) for arg in expr.args)) if expr.args else set()


def _witness(task,capability,train,validation,library):
    used=_variables(capability.expr)
    signatures=set()
    for c in train:
        signatures.add(ValidationExample.from_row(c.row(),c.target).signature)
        if used:
            signatures.add(ValidationExample.from_row({name:value for name,value in c.row().items() if name in used},c.target).signature)
    result=ProgramWitness(task.task_id,task.mechanism,capability.expr,
                          tuple(ValidationExample.from_row(c.row(),c.target) for c in validation),
                          tuple(sorted(signatures)))
    result.verify(library)
    return result


@dataclass(frozen=True,slots=True)
class SeedFit:
    task: GrowthTask
    fit: FitResult
    witness: ProgramWitness|None
    reason: str
    training: tuple[GrowthExample,...]
    validation: tuple[GrowthExample,...]
    fit_cost: dict
    witness_cost: dict


def fit_seed_task(task,budget=128,*,ledger=None):
    train,val=task.cases('train'),task.cases('validation')
    x,y,ids=_parts(train); vx,vy,vids=_parts(val)
    ledger=ledger if ledger is not None else EvidenceLedger()
    result,cost=_measure(lambda:fit(x,y,budget=budget,validation_rows=vx,validation_targets=vy,
                                   schedule='fixed',tolerance=TOLERANCE,evidence=ledger,
                                   train_ids=ids,validation_ids=vids))
    witness=None; reason=result.status; verify_cost={'cpu_seconds':0.,'wall_seconds':0.,'rows':0}
    if result.status=='admitted' and result.capability is not None:
        started,cpu=perf_counter(),process_time()
        try:
            witness=_witness(task,result.capability,train,val,{})
            reason='independently_verified_program'
        except ValueError as exc:
            reason='witness_rejected: '+str(exc)
        verify_cost={'cpu_seconds':process_time()-cpu,'wall_seconds':perf_counter()-started,
                     'rows':len(val),'count_scope':'validation rows presented for independent program verification'}
    return SeedFit(task,result,witness,reason,train,val,cost,verify_cost)


def _seed_record(result):
    fit=result.fit
    return {'task_id':result.task.task_id,'mechanism':result.task.mechanism,'domain':result.task.domain,
            'features':list(result.task.features),'training':_evidence_manifest(result.training),
            'validation':_evidence_manifest(result.validation),
            'fit':{'status':fit.status,'schedule':fit.schedule,'train_loss':fit.train_loss,
                   'validation_loss':fit.validation_loss,'trials':fit.trials,'row_evaluations':fit.row_evaluations,
                   'validation_evaluations':fit.validation_evaluations,'node_row_cost':fit.node_row_cost,
                   'execution_node_rows':fit.execution_node_rows,'coefficient_fits':fit.coefficient_fits,
                   'invalid_trials':fit.invalid_trials,'elapsed_seconds':fit.elapsed_seconds,
                   'validation_seconds':fit.validation_seconds,'stop_reason':fit.stop_reason,
                   'capability_id':fit.capability.id if fit.capability else None,
                   'capability':fit.capability.to_json() if fit.capability else None},
            'verified_witness':result.witness is not None,'witness_reason':result.reason,
            'witness_expression_digest':result.witness.expr.digest() if result.witness else None,
            'training_examples_preview':[c.to_record() for c in result.training[:2]],
            'cost':{'fit':result.fit_cost,'independent_witness':result.witness_cost}}


def _grow(witnesses,store,budget):
    if not witnesses:
        return store,tuple(witnesses),{'stop_reason':'no_verified_witnesses','candidates_examined':0,
                                      'rounds':[],'cost':{'cpu_seconds':0.,'wall_seconds':0.},
                                      'representation_before':None,'representation_after':None,
                                      'execution_before':None,'execution_after':None}
    result,cost=_measure(lambda:grow_library(tuple(witnesses),store=store,candidate_budget=budget))
    return result.store,result.witnesses,{**result.to_record(),'cost':cost}


def _bindings(task,store):
    # Fixed ordinal binding: p0 gets the declared primary signal, p1 the
    # secondary signal. This is supplied before fitting and never selected
    # from a target, a final outcome, or arbitrary feature permutations.
    return {key:tuple(task.features[:len(cap.params)]) for key,cap in store.active_library.items()
            if 0<len(cap.params)<=len(task.features)}


def search_with_reuse(*args,**kwargs):
    from .growth_search import search_with_reuse as execute
    return execute(*args,**kwargs)


@dataclass(frozen=True,slots=True)
class _Transfer:
    task: GrowthTask
    comparison: object
    witness: ProgramWitness|None
    store: ModuleStore
    record: dict


def _transfer_task(task,store,budget,ledger):
    train,val=task.cases('train'),task.cases('validation')
    x,y,ids=_parts(train); vx,vy,vids=_parts(val)
    bindings=_bindings(task,store)
    comparison,total_cost=_measure(lambda:search_with_reuse(x,y,budget=budget,
                       validation_rows=vx,validation_targets=vy,store=store,bindings=bindings,
                       tolerance=TOLERANCE,evidence=ledger,train_ids=ids,validation_ids=vids))
    def verify_arm(arm,library):
        witness=None; reason=arm.status
        check_cost={'wall_seconds':0.,'cpu_seconds':0.,'rows':0}
        if arm.status=='admitted' and arm.capability is not None:
            started,cpu=perf_counter(),process_time()
            try:
                witness=_witness(task,arm.capability,train,val,library)
                reason='independently_verified_program'
            except ValueError as exc:
                reason='witness_rejected: '+str(exc)
            check_cost={'wall_seconds':perf_counter()-started,'cpu_seconds':process_time()-cpu,'rows':len(val),
                        'count_scope':'validation rows presented for independent program verification'}
        return witness,reason,check_cost
    reuse=comparison.reuse
    # Both frozen winners face the same stricter row-wise witness gate. Only
    # the reuse winner's witness may feed a subsequent growth generation.
    cold_witness,cold_reason,cold_check_cost=verify_arm(comparison.cold,{})
    witness,reason,check_cost=verify_arm(reuse,store.active_library)
    overhead=max(0.,total_cost['cpu_seconds']-comparison.cold.cpu_seconds-reuse.cpu_seconds)
    record={'task_id':task.task_id,'mechanism':task.mechanism,'domain':task.domain,'features':list(task.features),
            'training':_evidence_manifest(train),'validation':_evidence_manifest(val),
            'binding_rule':'module argument ordinal to declared feature ordinal, no label-based rebinding',
            'bindings':{key:list(v) for key,v in bindings.items()},'comparison':comparison.to_record(),
            'verified_cold_witness':cold_witness is not None,'cold_witness_reason':cold_reason,
            'verified_reuse_witness':witness is not None,'witness_reason':reason,
            'actual_validated_reuse':bool(witness and reuse.reference_ids),
            'cost':{'paired_total':total_cost,'paired_overhead_cpu_charged_to_reuse':overhead,
                    'independent_cold_witness':cold_check_cost,'independent_reuse_witness':check_cost}}
    return _Transfer(task,comparison,witness,store,record)


def _transfer_summary(transfers,extra_growth_cpu):
    cold=[t.comparison.cold for t in transfers]; reuse=[t.comparison.reuse for t in transfers]
    cold_admitted=sum(a.status=='admitted' for a in cold); reuse_admitted=sum(a.status=='admitted' for a in reuse)
    verified_cold=sum(t.record['verified_cold_witness'] for t in transfers)
    verified=sum(t.witness is not None for t in transfers)
    actual=sum(t.record['actual_validated_reuse'] for t in transfers)
    cold_cpu=sum(a.cpu_seconds+t.record['cost']['independent_cold_witness']['cpu_seconds']
                 for a,t in zip(cold,transfers,strict=True))
    reuse_cpu=sum(a.cpu_seconds+t.record['cost']['paired_overhead_cpu_charged_to_reuse']+
                  t.record['cost']['independent_reuse_witness']['cpu_seconds'] for a,t in zip(reuse,transfers,strict=True))
    cold_trials=sum(a.trials for a in cold); reuse_trials=sum(a.trials for a in reuse)
    savings=(cold_cpu-reuse_cpu-extra_growth_cpu)/cold_cpu if cold_cpu else None
    # No final-label feedback: continue only when independent validation
    # actually admits a reference and shows more admissions, or equal success
    # with lower search counts and at least 10% net measured CPU savings.
    benefit=bool(actual and verified>=verified_cold and
                 (verified>verified_cold or (reuse_trials<cold_trials and savings is not None and savings>=.10)))
    return {'tasks':len(transfers),'cold_admitted':cold_admitted,'reuse_admitted':reuse_admitted,
            'verified_cold_programs':verified_cold,'verified_reuse_programs':verified,'actual_validated_reuse':actual,
            'cold_trials':cold_trials,'reuse_trials':reuse_trials,
            'cold_cpu_seconds':cold_cpu,'reuse_cpu_seconds_including_pair_overhead':reuse_cpu,
            'prior_growth_cpu_charged':extra_growth_cpu,'net_cpu_saving_fraction':savings,
            'validation_benefit':benefit,'continued':False}


def _score(expr,library,cases):
    if expr is None:
        return {'passed':False,'evaluated_rows':0,'mse':None,'status':'not_admitted',
                'cost':{'cpu_seconds':0.,'wall_seconds':0.},'outputs':[]}
    errors=[]; outputs=[]; invalid=0; all_close=True
    def evaluate():
        nonlocal invalid,all_close
        for case in cases:
            try:
                value=expr.evaluate(case.row(),library)
                error=(value-case.target)**2
                if not math.isfinite(error):
                    raise ValueError('nonfinite squared error')
                errors.append(error)
                outputs.append(value)
                all_close &= math.isclose(value,case.target,rel_tol=1e-9,abs_tol=1e-9)
            except (ArithmeticError,ValueError):
                invalid+=1;all_close=False;outputs.append(None)
    _,cost=_measure(evaluate)
    return {'passed':bool(all_close and not invalid and len(errors)==len(cases)),
            'evaluated_rows':len(cases),'invalid_rows':invalid,'mse':mean(errors) if errors else None,
            'status':'passed' if all_close and not invalid and len(errors)==len(cases) else 'failed',
            'cost':cost,'outputs':outputs}


def _finalize(seeds,current_witnesses,store,transfers):
    # Only this final evaluator requests any role='final' cases. No result
    # returns to grow_library, fit, bindings, or generation stopping logic.
    rewritten={w.source_id:w for w in current_witnesses}
    if len(rewritten)!=len(current_witnesses):
        raise ValueError("duplicate retained program source")
    retention=[]

    def compare(task,witness,cases,evidence,before,*,entered_growth):
        # Every historical admission, including a failed final score, remains
        # in the denominator. Earlier growth participants must be found in
        # the last rewritten snapshot; never silently fall back to an old
        # program and mask a missing historical admission.
        admitted=witness is not None
        retained=rewritten.get(task.task_id) if admitted else None
        if not admitted:
            mode='not_admitted'
        elif retained is not None:
            mode='growth_result'
        elif not entered_growth:
            # The final executed transfer group has no subsequent growth
            # round; replay its originally admitted witness in the final
            # library without pretending it underwent another rewrite.
            retained=witness
            mode='carry_forward'
        else:
            mode='missing'
        after=_score(retained.expr if retained else None,store.active_library,cases)
        if mode=='missing':
            after={**after,'status':'missing_retained_program'}
        outputs=before['outputs']
        same=bool(retained and len(outputs)==len(cases)
                  and all(value is not None for value in outputs)
                  and outputs==after['outputs'])
        retention.append({'task_id':task.task_id,'generation':task.generation,
                          'mechanism':task.mechanism,'domain':task.domain,'final':evidence,
                          'admitted_before_growth':admitted,'retention_mode':mode,
                          'retained_after_growth':retained is not None,
                          'outputs_unchanged':same,'before':before,'after':after})

    for seed in seeds:
        cases=seed.task.cases('final')
        evidence=_evidence_manifest(cases)
        before=_score(seed.witness.expr if seed.witness else None,{},cases)
        compare(seed.task,seed.witness,cases,evidence,before,entered_growth=True)
    for index,group in enumerate(transfers):
        entered_growth=index+1<len(transfers)
        for t in group:
            # One immutable set of independent final observations is shared by
            # cold, frozen reuse and latest-library retention checks.
            cases=t.task.cases('final')
            cold,reuse=t.comparison.cold,t.comparison.reuse
            evidence=_evidence_manifest(cases)
            t.record['final']={'evidence':evidence,
                               'cold':_score(cold.capability.expr if t.record['verified_cold_witness'] and cold.capability else None,{},cases),
                               'reuse':_score(t.witness.expr if t.witness else None,t.store.active_library,cases)}
            original=t.record['final']['reuse']
            t.record['final']['actual_reference_pass']=bool(reuse.reference_ids and original['passed'])
            compare(t.task,t.witness,cases,evidence,original,entered_growth=entered_growth)
    return {'scope':'all_executed_generations','planned_tasks':len(retention),
            'verified_seed_programs':sum(s.witness is not None for s in seeds),
            'verified_history_programs':sum(t['admitted_before_growth'] for t in retention),
            'before_passed':sum(t['before']['passed'] for t in retention),
            'after_passed':sum(t['after']['passed'] for t in retention),
            'retained_outputs_unchanged':sum(t['outputs_unchanged'] for t in retention),
            'missing_admitted_programs':sum(t['admitted_before_growth'] and not t['retained_after_growth'] for t in retention),
            'retained_program_regressions':sum(t['before']['passed'] and not t['after']['passed'] for t in retention),
            'tasks':retention}


def run_growth_demo(seed=17,budget=128,growth_budget=128,max_generations=3):
    if (type(budget) is not int or not 1<=budget<=10000 or type(growth_budget) is not int or
            not 0<=growth_budget<=10000 or type(max_generations) is not int or not 2<=max_generations<=3):
        raise ValueError('bounded positive search budget and two or three public generations required')
    pipeline_started,pipeline_cpu=perf_counter(),process_time()
    plan=make_growth_plan(seed); ledger=EvidenceLedger(); store=ModuleStore()
    seeds=tuple(fit_seed_task(task,budget,ledger=ledger) for task in plan if task.generation==0)
    initial_witnesses=tuple(s.witness for s in seeds if s.witness)
    store,current,growth=_grow(initial_witnesses,store,growth_budget)
    extra_growth_cpu=growth['cost']['cpu_seconds']
    generations=[{'generation':0,'role':'fixed_discovery_and_verified_abstraction','tasks':[_seed_record(s) for s in seeds],
                  'summary':{'tasks':len(seeds),'fixed_admitted':sum(s.fit.status=='admitted' for s in seeds),
                             'verified_witnesses':len(initial_witnesses),'active_modules':len(store.active_library),
                             'fixed_candidate_trials':sum(s.fit.trials for s in seeds),
                             'fixed_fit_cpu_seconds':sum(s.fit_cost['cpu_seconds'] for s in seeds)},'growth':growth}]
    groups=[]; stop='generation_limit'
    for number in range(1,max_generations):
        transfers=tuple(_transfer_task(task,store,budget,ledger) for task in plan if task.generation==number)
        groups.append(transfers)
        summary=_transfer_summary(transfers,extra_growth_cpu)
        record={'generation':number,'role':'new_mechanism_paired_transfer','tasks':[t.record for t in transfers],
                'summary':summary,'growth':None}
        generations.append(record)
        if not summary['validation_benefit']:
            stop='no_validated_reuse_benefit';break
        if number+1>=max_generations:
            break
        new_witnesses=tuple(t.witness for t in transfers if t.witness)
        store,current,next_growth=_grow((*current,*new_witnesses),store,growth_budget)
        extra_growth_cpu+=next_growth['cost']['cpu_seconds']
        record['growth']=next_growth;summary['continued']=True
    retention=_finalize(seeds,current,store,groups)
    for g,group in zip(generations[1:],groups,strict=True):
        g['summary'].update(final_cold_passed=sum(t.record['final']['cold']['passed'] for t in group),
                            final_reuse_passed=sum(t.record['final']['reuse']['passed'] for t in group),
                            final_actual_reference_passed=sum(t.record['final']['actual_reference_pass'] for t in group))
    # Seed discovery and its strict witness checks are shared by both arms.
    # Charge each independent search/verification and final scoring to its own
    # arm, and charge structural mining/publication solely to reuse, once.
    shared_seed_cpu=sum(s.fit_cost['cpu_seconds']+s.witness_cost['cpu_seconds'] for s in seeds)
    cold_transfer_cpu=sum(g['summary']['cold_cpu_seconds'] for g in generations[1:])
    reuse_transfer_cpu=sum(g['summary']['reuse_cpu_seconds_including_pair_overhead'] for g in generations[1:])
    seed_retention=[t for t in retention['tasks'] if t['generation']==0]
    transfer_retention_cpu=sum(t['after']['cost']['cpu_seconds'] for t in retention['tasks'] if t['generation']!=0)
    cold_holdout_cpu=sum(t['before']['cost']['cpu_seconds'] for t in seed_retention)+sum(t.record['final']['cold']['cost']['cpu_seconds'] for group in groups for t in group)
    # Transfer before scores are the same objects as final.reuse, counted
    # once. Evaluating their latest-library versions adds a real reuse cost.
    reuse_holdout_cpu=sum(t['after']['cost']['cpu_seconds'] for t in seed_retention)+sum(t.record['final']['reuse']['cost']['cpu_seconds'] for group in groups for t in group)+transfer_retention_cpu
    cold_pipeline_cpu=shared_seed_cpu+cold_transfer_cpu+cold_holdout_cpu
    reuse_pipeline_cpu=shared_seed_cpu+extra_growth_cpu+reuse_transfer_cpu+reuse_holdout_cpu
    costs={'includes_growth_and_holdout':True,'shared_seed_discovery_and_witness_cpu_seconds':shared_seed_cpu,
           'structure_growth_cpu_seconds':extra_growth_cpu,'cold_transfer_cpu_seconds':cold_transfer_cpu,
           'reuse_transfer_cpu_seconds_including_pair_overhead':reuse_transfer_cpu,
           'cold_holdout_cpu_seconds':cold_holdout_cpu,'reuse_holdout_cpu_seconds':reuse_holdout_cpu,
           'latest_library_transfer_retention_cpu_seconds':transfer_retention_cpu,
           'cold_pipeline_cpu_seconds':cold_pipeline_cpu,'reuse_pipeline_cpu_seconds':reuse_pipeline_cpu,
           'net_pipeline_cpu_saving_fraction':(cold_pipeline_cpu-reuse_pipeline_cpu)/cold_pipeline_cpu if cold_pipeline_cpu else None,
           'observed_whole_paired_run_cpu_seconds':process_time()-pipeline_cpu,
           'observed_whole_paired_run_wall_seconds':perf_counter()-pipeline_started,
           'allocation_scope':'Per-arm measured learning/verification/growth/final scoring; latest-library transfer retention is charged to reuse and frozen reuse scores are not double counted. Data preparation and report bookkeeping are reflected in whole paired run timing.'}
    return {'protocol':'ywm-public-learned-growth-v1','scope':SCOPE,
            'config':{'seed':seed,'candidate_budget_per_arm':budget,'growth_candidate_budget':growth_budget,
                      'max_generations':max_generations,'row_counts_per_task':dict(_ROW_COUNTS),
                      'discovery_schedule':'fixed','fit_mse_gate':TOLERANCE,
                      'witness_and_final_tolerance':'per-row 1e-9 relative and absolute'},
            'generations':generations,'retention':retention,'cost_accounting':costs,'stop_reason':stop,'final_active_modules':len(store.active_library),
            'module_ids':sorted(store.active_library),
            'limitations':['Inspectably synthetic public development mechanisms; intentionally recurring squared-error motifs. This is not a sealed blind test or evidence of spontaneous discovery in unknown real worlds.',
                           'Fixed learner receives rows/labels only; target formulas generate examples but never enter birth.fit. Explicit reuse bindings follow feature ordinal, not target-based selection.',
                           'A whole independent simulation episode per row; selection uses validation only. Final observations are first generated after all growth decisions stop, and never affect the resulting store.',
                           'Structured program verification, stored expression compression and successful reference-based transfer are separate outcomes. A smaller structure need not execute faster.',
                           'Per-arm candidate count is bounded, not identical actual compute; stage CPU/wall, validation and structural overhead are separately reported. Failed/abstained tasks remain denominators.',
                           'Continuation requires a verified reference and more verified programs than the equally verified cold count, or equal verified count with fewer trials and >=10% current transfer CPU saving after conservatively charging all prior growth costs; this is a public development continuation rule, not statistical acceptance.']}
