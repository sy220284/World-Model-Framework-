"""Bounded active evidence acquisition in offline scalar-table worlds.

The learner receives schema metadata, unlabelled measurement offers and a
budgeted query interface. It receives neither an answer formula nor an
evaluation provider. It discovers prediction contracts in a finite declared
observable space, not an unrestricted ontology. Committee disagreement is a
heuristic acquisition score, not calibrated mutual information.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from types import MappingProxyType
from collections import defaultdict
import json
import math
import random
from time import perf_counter, process_time

from .birth import fit
from .world import DOMAINS


ARMS = ('random-random', 'active-random', 'random-active', 'active-active')


def _digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                             ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def _identifier(value):
    if not isinstance(value,str) or not value or value!=value.strip() or len(value)>256:
        raise ValueError('expected a bounded nonempty identifier')
    return value


def _number(value):
    if type(value) not in (float,int):
        raise ValueError('expected a finite numeric value')
    try:
        result=float(value)
    except OverflowError as exc:
        raise ValueError('numeric value exceeds finite range') from exc
    if not math.isfinite(result) or abs(result)>1e9 or (type(value) is int and result!=value):
        raise ValueError('measurement outside supported numeric range')
    return 0.0 if result==0 else result


def _int(value,low,high):
    if type(value) is not int or not low<=value<=high:
        raise ValueError('integer outside bounded interval')
    return value


def _mean(values):
    return math.fsum(values)/len(values) if values else None


def _variance(values):
    if not values:
        return 0.
    mu=_mean(values)
    return math.fsum((x-mu)**2 for x in values)/len(values)


@dataclass(frozen=True,slots=True)
class ObservableField:
    name: str
    unit: str | None = None
    visible: bool = False
    horizons: tuple[int,...] = ()
    alias_group: str | None = None
    resolution: float = 1.

    def __post_init__(self):
        _identifier(self.name)
        if self.unit is not None:
            _identifier(self.unit)
        if type(self.visible) is not bool:
            raise ValueError('visible must be boolean')
        if not isinstance(self.horizons,tuple) or len(set(self.horizons))!=len(self.horizons):
            raise ValueError('query horizons must be unique')
        for h in self.horizons:
            _int(h,0,1)
        if self.alias_group is not None:
            _identifier(self.alias_group)
        if not 1e-8 <= _number(self.resolution):
            raise ValueError('measurement resolution is below the bounded numeric floor')

    def to_record(self):
        return {'name':self.name,'kind':'number','unit':self.unit,'visible':self.visible,
                'horizons':list(self.horizons),'alias_group':self.alias_group,
                'resolution':self.resolution}


@dataclass(frozen=True,slots=True)
class PredictionContract:
    domain: str
    target: str
    unit: str | None
    horizon: int
    features: tuple[str,...]
    feature_units: tuple[tuple[str,str | None],...]
    resolution: float

    @property
    def id(self):
        return _digest(self.to_record())

    def to_record(self):
        return {'domain':self.domain,'target':self.target,'unit':self.unit,
                'horizon':self.horizon,'features':list(self.features),
                'feature_units':[list(x) for x in self.feature_units],
                'resolution':self.resolution}


def enumerate_contracts(domain,fields,*,limit=6):
    """Generate target/horizon contracts from declared observability only."""
    if domain not in DOMAINS:
        raise ValueError('unsupported offline research domain')
    _int(limit,1,32)
    fields=tuple(fields)
    if not 1<=len(fields)<=32 or any(not isinstance(f,ObservableField) for f in fields):
        raise ValueError('expected bounded public numeric schema')
    if len({f.name for f in fields})!=len(fields):
        raise ValueError('duplicate schema field')
    candidates=[]
    aliases={f.name:('alias',f.alias_group) if f.alias_group is not None
             else ('field',f.name) for f in fields}
    units={f.name:f.unit for f in fields}
    # A same-time missing target, including its declared aliases, may never
    # occur in its predictor. An already observed value at t can legitimately
    # predict the same quantity at t+1 (the persistence comparator).
    for target in fields:
        for horizon in target.horizons:
            names=tuple(sorted(f.name for f in fields if f.visible and
                         (horizon==1 or aliases[f.name]!=aliases[target.name])))
            if names:
                candidates.append(PredictionContract(domain,target.name,target.unit,
                                                      horizon,names,tuple((name,units[name]) for name in names),
                                                      target.resolution))
    # Equivalent aliases of the same observable quantity are not two novel
    # tasks. Prefer a canonical typed name, not a label-fit result.
    unique={}
    for candidate in sorted(candidates,key=lambda c:(c.target,c.horizon)):
        key=(aliases[candidate.target],candidate.horizon,candidate.unit)
        unique.setdefault(key,candidate)
    return tuple(sorted(unique.values(),key=lambda c:c.id)[:limit])


@dataclass(frozen=True,slots=True)
class ObservationOffer:
    id: str
    episode: str
    anchor_time: int
    target_time: int
    target: str
    features: tuple[tuple[str,int,float],...]
    cost: int = 1

    def __post_init__(self):
        _identifier(self.id)
        _identifier(self.episode)
        _identifier(self.target)
        _int(self.anchor_time,0,1_000_000)
        _int(self.target_time,self.anchor_time,self.anchor_time+1)
        _int(self.cost,1,256)
        if not isinstance(self.features,tuple) or not 1<=len(self.features)<=32:
            raise ValueError('expected bounded anchor observations')
        normalized=[]
        names=set()
        for item in self.features:
            if not isinstance(item,tuple) or len(item)!=3:
                raise ValueError('feature must carry name, time and value')
            name,t,value=item
            _identifier(name)
            _int(t,0,self.anchor_time)
            if name in names:
                raise ValueError('duplicate feature')
            names.add(name)
            normalized.append((name,t,_number(value)))
        object.__setattr__(self,'features',tuple(sorted(normalized)))

    @property
    def horizon(self):
        return self.target_time-self.anchor_time

    @property
    def row(self):
        return {name:value for name,_,value in self.features}

    def to_record(self):
        return {'id':self.id,'episode':self.episode,'anchor_time':self.anchor_time,
                'target_time':self.target_time,'target':self.target,
                'features':[list(x) for x in self.features],'cost':self.cost}


@dataclass(frozen=True,slots=True)
class QueryReceipt:
    offer_id: str
    episode: str
    cost: int
    status: str
    value: float | None

    def to_record(self):
        return {'offer_id':self.offer_id,'episode':self.episode,'cost':self.cost,
                'status':self.status,'value':self.value}


class QueryLedger:
    """Single-session cost ledger; retries only return the already paid receipt."""

    def __init__(self,offers,*,budget,measure):
        self.budget=_int(budget,1,4096)
        if not callable(measure):
            raise ValueError('measurement callback required')
        self._offers={}
        episodes=set()
        for offer in offers:
            if not isinstance(offer,ObservationOffer) or offer.id in self._offers:
                raise ValueError('duplicate or invalid offer')
            key=(offer.episode,offer.target,offer.horizon)
            if key in episodes:
                raise ValueError('duplicate independent measurement episode')
            episodes.add(key)
            self._offers[offer.id]=offer
        self._measure=measure
        self._spent=0
        self._receipts={}
        self._frozen=False

    @property
    def spent(self):
        return self._spent

    @property
    def receipts(self):
        return tuple(self._receipts.values())

    def query(self,offer_id):
        if offer_id in self._receipts:
            return self._receipts[offer_id]
        if self._frozen:
            raise ValueError('learning session frozen')
        offer=self._offers.get(offer_id)
        if offer is None:
            raise ValueError('unknown measurement offer')
        if self._spent+offer.cost>self.budget:
            raise ValueError('query cost exceeds budget')
        # Charge even missing/failed results; they cannot supply a free search.
        self._spent+=offer.cost
        status,value='failed',None
        try:
            observed=self._measure(offer_id)
            if observed is None:
                status='unknown'
            else:
                value=_number(observed)
                status='observed'
        except Exception:
            # The learner cannot retry a failing provider for free. An opaque
            # local callback failure is a charged failed observation.
            status,value='failed',None
        result=QueryReceipt(offer.id,offer.episode,offer.cost,status,value)
        self._receipts[offer.id]=result
        return result

    def freeze(self):
        self._frozen=True
        return self.receipts


@dataclass
class _Task:
    contract: PredictionContract
    offers: list
    known: list = field(default_factory=list)
    acquired: int = 0
    primary: object | None = None
    previous: object | None = None
    committee: tuple = ()
    trained_count: int = 0
    improvements: list = field(default_factory=list)
    baseline_gains: list = field(default_factory=list)

    def values(self):
        return tuple(receipt.value for _,receipt in self.known)

    def scale(self):
        return max(self.contract.resolution, math.sqrt(_variance(self.values())))

    def task_priority(self):
        gain=max(0.,_mean(self.improvements[-8:]) or 0.)
        # Positive prequential gains reward learnability; diminishing exploration
        # and observed response rate discourage unobservable/noise-only targets.
        return (min(gain,3.)+0.6/math.sqrt(1+self.acquired)) * (
            (len(self.known)+1)/(self.acquired+1))


def _prediction(model,row,resources=None):
    if model is None:
        return None
    if resources is not None:
        resources['prediction_evaluations']+=1
    try:
        return _number(model.evaluate(tuple(row[p] for p in model.params)))
    except (ArithmeticError,ValueError,KeyError):
        return None


def _fit_model(samples,fit_budget,resources,*,committee=False):
    if not samples:
        return None
    t0=process_time()
    result=fit(tuple(offer.row for offer,_ in samples),
               tuple(receipt.value for _,receipt in samples),
               budget=fit_budget,schedule='fixed')
    resources['fit_cpu_seconds']+=process_time()-t0
    resources['committee_fits' if committee else 'training_fits']+=1
    resources['candidate_evaluations']+=result.trials
    resources['candidate_row_evaluations']+=result.row_evaluations
    resources['coefficient_fits']+=result.coefficient_fits
    resources['generated_candidates']+=result.generated_candidates
    resources['node_row_cost']+=result.node_row_cost
    resources['execution_node_rows']+=result.execution_node_rows
    return result.capability


def _retrain(state,*,seed,round_index,fit_budget,use_committee,resources):
    if not state.known or state.trained_count==len(state.known):
        return
    previous=state.primary
    state.primary=_fit_model(state.known,fit_budget,resources)
    state.previous=previous
    committee=[state.primary]
    if use_committee:
        for member in range(2):
            rng=random.Random(int(_digest([seed,state.contract.id,round_index,member]),16))
            subset=[rng.choice(state.known) for _ in state.known]
            committee.append(_fit_model(subset,fit_budget,resources,committee=True))
    state.committee=tuple(committee)
    state.trained_count=len(state.known)


def _coverage(state,row):
    if not state.known:
        return 1.
    samples=[offer.row for offer,_ in state.known]
    scales={name:max(1e-8,math.sqrt(_variance([s[name] for s in samples])))
            for name in state.contract.features}
    distance=min(math.sqrt(math.fsum(min(16.,((row[name]-sample[name])/scales[name])**2)
                          for name in row)/len(row)) for sample in samples)
    return min(4.,distance)


def _offer_score(state,offer,resources):
    row=offer.row
    predictions=[p for model in state.committee if (p:=_prediction(model,row,resources)) is not None]
    disagreement=_variance(predictions)/(state.scale()**2) if len(predictions)>1 else 0.
    resources['scored_offers']+=1
    return (math.log1p(min(100.,disagreement))+.15*_coverage(state,row))/offer.cost


def _choose(states,remaining,*,rng,task_active,sample_active,force_random,resources):
    available=[(state,[o for o in state.offers if o.cost<=remaining]) for state in states]
    available=[(state,choices) for state,choices in available if choices]
    if not available:
        return None
    if task_active and not force_random:
        state,offers=max(available,key=lambda pair:(pair[0].task_priority(),rng.random()))
        priority=state.task_priority()
    else:
        state,offers=rng.choice(available)
        priority=None
    if sample_active and not force_random:
        offer,score=max(((o,_offer_score(state,o,resources)) for o in offers),
                         key=lambda pair:(pair[1],rng.random()))
    else:
        offer,score=rng.choice(offers),None
    return state,offer,priority,score


def _acquire(state,offer,ledger,resources,decisions,*,round_index,mode,
             task_priority=None,score=None):
    # Predictions and normalization use the already paid data, before this label.
    row=offer.row
    current=_prediction(state.primary,row,resources)
    previous=_prediction(state.previous,row,resources)
    baseline=_mean(state.values())
    scale=state.scale()
    receipt=ledger.query(offer.id)
    state.offers.remove(offer)
    state.acquired+=1
    gain=improvement=None
    if receipt.status=='observed':
        y=receipt.value
        if current is not None and previous is not None:
            improvement=max(-10.,min(10.,(abs(y-previous)-abs(y-current))/scale))
            state.improvements.append(improvement)
        if current is not None and baseline is not None:
            gain=max(-10.,min(10.,(abs(y-baseline)-abs(y-current))/scale))
            state.baseline_gains.append(gain)
        state.known.append((offer,receipt))
    decisions.append({'offer_id':offer.id,'contract_id':state.contract.id,
                      'round':round_index,'mode':mode,
                      'task_priority':task_priority,'disagreement_coverage_proxy':score,
                      'prediction_before_query':current,'previous_prediction_before_query':previous,
                      'mean_baseline_before_query':baseline,
                      'scale_before_query':scale,'prequential_improvement':improvement,
                      'prequential_gain_over_mean':gain,
                      'receipt':receipt.to_record()})


@dataclass(frozen=True,slots=True)
class FrozenTask:
    contract: PredictionContract
    capability: object | None
    attempts: int
    known: int
    train_mean: float | None
    train_scale: float
    prequential_gain: float | None
    prequential_count: int
    learning_progress: float | None

    def to_record(self):
        return {'contract':self.contract.to_record(),'contract_id':self.contract.id,
                'capability':None if self.capability is None else self.capability.to_json(),
                'attempts':self.attempts,'known':self.known,'train_mean':self.train_mean,
                'train_scale':self.train_scale,'prequential_gain':self.prequential_gain,
                'prequential_count':self.prequential_count,
                'learning_progress':self.learning_progress}


@dataclass(frozen=True,slots=True)
class FrozenDiscovery:
    domain: str
    seed: int
    arm: str
    budget: int
    spent: int
    receipts: tuple
    decisions: tuple
    tasks: tuple[FrozenTask,...]
    nominations: tuple[str,...]
    pool_episodes: tuple[str,...]
    pool_offer_ids: tuple[str,...]
    pool_inputs: tuple[tuple[str,tuple[str,...]],...]
    pool_digest: str
    resources: object

    @property
    def digest(self):
        return _digest({'domain':self.domain,'seed':self.seed,'arm':self.arm,
                        'budget':self.budget,'spent':self.spent,
                        'pool_digest':self.pool_digest,
                        'receipts':[r.to_record() for r in self.receipts],
                        'tasks':[t.to_record() for t in self.tasks],
                        'nominations':list(self.nominations)})

    def to_record(self):
        return {'domain':self.domain,'seed':self.seed,'arm':self.arm,'budget':self.budget,
                'spent':self.spent,'frozen_digest':self.digest,
                'pool_digest':self.pool_digest,'pool_size':len(self.pool_offer_ids),
                'receipts':[r.to_record() for r in self.receipts],
                'decisions':[dict(d,receipt=dict(d['receipt'])) for d in self.decisions],
                'tasks':[t.to_record() for t in self.tasks],
                'nominations':list(self.nominations),'resources':dict(self.resources)}


def run_discovery(domain,fields,offers,measure,*,seed=17,arm='random-random',budget=64,
                  fit_budget=64,warmup_per_contract=4,rounds=4,max_nominations=2,
                  cpu_limit_seconds=30.):
    """Learn without access to validation/final labels; freeze one nomination list."""
    if arm not in ARMS:
        raise ValueError('unknown acquisition arm')
    _int(seed,0,2**63-1)
    _int(budget,1,4096)
    _int(fit_budget,1,512)
    _int(warmup_per_contract,1,8)
    _int(rounds,2,8)
    _int(max_nominations,1,2)
    cpu_limit_seconds=_number(cpu_limit_seconds)
    if not 0<cpu_limit_seconds<=600:
        raise ValueError('invalid post-stage CPU ceiling')
    wall0,cpu0=perf_counter(),process_time()
    def cpu_exhausted():
        return process_time()-cpu0>=cpu_limit_seconds
    contracts=enumerate_contracts(domain,fields)
    if not contracts:
        raise ValueError('no measurable numeric contract')
    offers=tuple(offers)
    if not offers or len(offers)>4096:
        raise ValueError('empty or excessive observation pool')
    states=[_Task(c,[]) for c in contracts]
    state_by_key={(s.contract.target,s.contract.horizon):s for s in states}
    for offer in offers:
        if not isinstance(offer,ObservationOffer):
            raise ValueError('expected unlabelled observation offer')
        state=state_by_key.get((offer.target,offer.horizon))
        if state is None or tuple(offer.row)!=state.contract.features:
            raise ValueError('offer contradicts the public observable contract')
        state.offers.append(offer)
    # Sort public evidence deterministically, independent of label contents.
    for state in states:
        state.offers.sort(key=lambda o:o.id)
    if not all(s.offers for s in states):
        raise ValueError('a declared measurement contract has no candidate observations')
    pool_inputs=tuple((s.contract.id,tuple(sorted({_digest(o.row) for o in s.offers})))
                      for s in states)
    ledger=QueryLedger(offers,budget=budget,measure=measure)
    task_active=arm.startswith('active-')
    sample_active=arm.endswith('-active')
    resources={k:0 for k in ('training_fits','committee_fits','candidate_evaluations',
                   'candidate_row_evaluations','coefficient_fits','generated_candidates',
                   'node_row_cost','execution_node_rows','prediction_evaluations','scored_offers')}
    resources.update(fit_cpu_seconds=0.,selection_cpu_seconds=0.)
    candidate_ceiling=(rounds+1)*len(states)*3*fit_budget
    decisions=[]
    rng=random.Random(int(_digest([seed,domain,'acquisition']),16))
    # Warmup uses exactly the same label-independent choices for every arm.
    warm={s.contract.id:sorted(s.offers,key=lambda o:_digest([seed,'warmup',o.id])) for s in states}
    for index in range(warmup_per_contract):
        for state in states:
            if cpu_exhausted():
                break
            order=warm[state.contract.id]
            if index<len(order) and order[index].cost<=budget-ledger.spent:
                _acquire(state,order[index],ledger,resources,decisions,round_index=0,mode='warmup')
    for state in states:
        if cpu_exhausted():
            break
        _retrain(state,seed=seed,round_index=0,fit_budget=fit_budget,
                 use_committee=sample_active,resources=resources)
    warming=ledger.spent
    for round_index in range(1,rounds+1):
        if cpu_exhausted():
            break
        batch_end=warming+(budget-warming)*round_index//rounds
        batch_count=0
        while ledger.spent<batch_end and not cpu_exhausted():
            # Two evenly scheduled random observations per batch protect
            # exploration from apparently informative but irreducibly noisy tasks.
            force_random=batch_count<2
            c0=process_time()
            selected=_choose(states,batch_end-ledger.spent,rng=rng,
                             task_active=task_active,sample_active=sample_active,
                             force_random=force_random,resources=resources)
            resources['selection_cpu_seconds']+=process_time()-c0
            if selected is None or cpu_exhausted():
                break
            state,offer,priority,score=selected
            _acquire(state,offer,ledger,resources,decisions,round_index=round_index,
                     mode='exploration' if force_random else 'policy',
                     task_priority=priority,score=score)
            batch_count+=1
        for state in states:
            if cpu_exhausted():
                break
            _retrain(state,seed=seed,round_index=round_index,fit_budget=fit_budget,
                     use_committee=sample_active,resources=resources)
    receipts=ledger.freeze()
    tasks=tuple(FrozenTask(s.contract,s.primary,s.acquired,len(s.known),
                           _mean(s.values()),s.scale(),_mean(s.baseline_gains),
                           len(s.baseline_gains),_mean(s.improvements)) for s in states)
    # A provisional learned predictor is not yet a discovered capability.
    # Only nominators with actual prequential evidence can reach admission.
    ranked=sorted((t for t in tasks if t.capability is not None and t.known>=6
                   and t.prequential_count>=2 and t.prequential_gain is not None
                   and t.prequential_gain>0),key=lambda t:(-t.prequential_gain,t.contract.id))
    nominations=tuple(t.contract.id for t in ranked[:max_nominations])
    prediction_ceiling=3*len(offers)*budget+2*budget
    measured_cpu=process_time()-cpu0
    resources.update(candidate_ceiling=candidate_ceiling,query_cost_ceiling=budget,
                     candidate_row_evaluation_ceiling=candidate_ceiling*budget,
                     prediction_evaluation_ceiling=prediction_ceiling,
                     cpu_time_ceiling_seconds=cpu_limit_seconds,
                     cpu_ceiling_preemptive=False,
                     training_fit_ceiling=(rounds+1)*len(states)*3,
                     per_fit_candidate_ceiling=fit_budget,
                     budget_violations=tuple(k for k,failed in (
                         ('query',ledger.spent>budget),
                         ('candidate',resources['candidate_evaluations']>candidate_ceiling),
                         ('candidate_rows',resources['candidate_row_evaluations']>candidate_ceiling*budget),
                         ('predictions',resources['prediction_evaluations']>prediction_ceiling),
                         ('cpu',measured_cpu>=cpu_limit_seconds),
                         ('fits',resources['training_fits']+resources['committee_fits']>
                          (rounds+1)*len(states)*3)) if failed),
                     cpu_seconds=measured_cpu,wall_seconds=perf_counter()-wall0)
    if resources['budget_violations']:
        nominations=()
    immutable_decisions=tuple(MappingProxyType(dict(d,receipt=MappingProxyType(d['receipt'])))
                              for d in decisions)
    return FrozenDiscovery(domain,seed,arm,budget,ledger.spent,receipts,immutable_decisions,
                           tasks,nominations,tuple(sorted({o.episode for o in offers})),
                           tuple(sorted(o.id for o in offers)),pool_inputs,
                           _digest([o.to_record() for o in sorted(offers,key=lambda o:o.id)]),
                           MappingProxyType(resources))


@dataclass(frozen=True,slots=True)
class EvaluationCase:
    id: str
    episode: str
    features: tuple[tuple[str,float],...]
    target_value: float | None

    def __post_init__(self):
        _identifier(self.id)
        _identifier(self.episode)
        if not isinstance(self.features,tuple) or not self.features:
            raise ValueError('evaluation requires explicit predictor values')
        row={}
        for name,value in self.features:
            _identifier(name)
            if name in row:
                raise ValueError('duplicate evaluation feature')
            row[name]=_number(value)
        object.__setattr__(self,'features',tuple(sorted(row.items())))
        if self.target_value is not None:
            object.__setattr__(self,'target_value',_number(self.target_value))

    @property
    def row(self):
        return dict(self.features)


def _checked_cases(provider,task,count,blocked_ids,blocked_episodes,blocked_rows):
    cases=tuple(provider(task.contract))
    if len(cases)!=count:
        raise ValueError('evaluation label budget does not match the declared split')
    ids,episodes,rows=set(),set(),set()
    for case in cases:
        if not isinstance(case,EvaluationCase) or tuple(case.row)!=task.contract.features:
            raise ValueError('evaluation case violates the frozen prediction contract')
        signature=_digest(case.row)
        if (case.id in blocked_ids or case.id in ids or case.episode in blocked_episodes
                or case.episode in episodes or signature in blocked_rows or signature in rows):
            raise ValueError('evaluation exposure overlaps learning or another split')
        ids.add(case.id); episodes.add(case.episode); rows.add(signature)
    return cases,ids,episodes,rows


def _score(task,cases,*,use_model):
    observed=[c for c in cases if c.target_value is not None]
    model_errors=[]
    mean_errors=[]
    persistence_errors=[]
    raw_predictor_errors=[]
    use_persistence=task.contract.horizon==1 and task.contract.target in task.contract.features
    predictions=0
    for case in observed:
        row,y=case.row,case.target_value
        model_value=_prediction(task.capability,row)
        if model_value is not None:
            model_errors.append((y-model_value)**2)
        if task.train_mean is not None:
            mean_errors.append((y-task.train_mean)**2)
        if use_persistence:
            persistence_errors.append((y-row[task.contract.target])**2)
        selected=model_value if use_model else (
            row[task.contract.target] if use_persistence else task.train_mean)
        if selected is not None:
            raw_predictor_errors.append((y-selected)**2)
            predictions+=1
    n=len(observed)
    model_loss=_mean(model_errors) if n and len(model_errors)==n else None
    mean_loss=_mean(mean_errors) if n and len(mean_errors)==n else None
    persistence_loss=_mean(persistence_errors) if n and len(persistence_errors)==n else None
    comparators=[x for x in (mean_loss,persistence_loss) if x is not None]
    best=min(comparators) if comparators else None
    sufficient=n>=max(2,math.ceil(.75*len(cases)))
    beats=bool(sufficient and model_loss is not None and best is not None and best>0
               and model_loss<=.8*best)
    selected_loss=_mean(raw_predictor_errors) if n and predictions==n else None
    return {'cases':len(cases),'observed':n,'missing':len(cases)-n,
            'model_predictions':len(model_errors),'selected_predictions':predictions,
            'model_mse':model_loss,'mean_mse':mean_loss,'persistence_mse':persistence_loss,
            'best_comparator_mse':best,'selected_mse':selected_loss,
            'selected_normalized_mse':None if selected_loss is None else selected_loss/task.train_scale**2,
            'sufficient_observations':sufficient,'beats_baselines':beats,
            'selected_predictor':'model' if use_model else 'persistence' if use_persistence else
                                 'training_mean' if task.train_mean is not None else 'abstain'}


def evaluate_discovery(frozen,validation_provider,final_provider,*,validation_count=8,final_count=24):
    """One admission pass and all-contract final scoring, after learning freezes.

    The providers are evaluator-owned; this pure evaluator does not call any
    learning method or update the frozen state. Identity checks are not process
    isolation against a malicious provider; use a separately held-out benchmark
    for scientific claims.
    """
    if not isinstance(frozen,FrozenDiscovery):
        raise ValueError('only frozen learning sessions can be evaluated')
    _int(validation_count,2,32)
    _int(final_count,2,128)
    if not callable(validation_provider) or not callable(final_provider):
        raise ValueError('independent evaluation providers required')
    wall0,cpu0=perf_counter(),process_time()
    before=frozen.digest
    pool_ids,pool_episodes=set(frozen.pool_offer_ids),set(frozen.pool_episodes)
    pool_inputs={contract:set(rows) for contract,rows in frozen.pool_inputs}
    validation={}
    validation_ids,validation_episodes=set(),set()
    validation_inputs=defaultdict(set)
    for task in frozen.tasks:
        if task.contract.id not in frozen.nominations:
            continue
        cases,ids,episodes,rows=_checked_cases(validation_provider,task,validation_count,
            pool_ids|validation_ids,pool_episodes,pool_inputs[task.contract.id])
        validation_ids.update(ids)
        validation_episodes.update(episodes)
        validation_inputs[task.contract.id].update(rows)
        validation[task.contract.id]=_score(task,cases,use_model=True)
    # Freeze admissions before even requesting any final data.
    admitted=frozenset(c for c,result in validation.items() if result['beats_baselines'])
    results=[]
    final_ids=set()
    for task in frozen.tasks:
        cid=task.contract.id
        cases,ids,_,_=_checked_cases(final_provider,task,final_count,
            pool_ids|validation_ids|final_ids,pool_episodes|validation_episodes,
            pool_inputs[cid]|validation_inputs[cid])
        final_ids.update(ids)
        chosen=cid in admitted
        final=_score(task,cases,use_model=chosen)
        results.append({'contract_id':cid,'target':task.contract.target,'horizon':task.contract.horizon,
            'admission':'admitted' if chosen else 'rejected' if cid in validation else 'not_nominated',
            'validation':validation.get(cid),'final':final,
            'effective_discovery':chosen and final['beats_baselines']})
    if frozen.digest!=before:
        raise ValueError('frozen learning state changed during evaluation')
    losses=[r['final']['selected_normalized_mse'] for r in results
            if r['final']['selected_normalized_mse'] is not None]
    return {'frozen_digest':before,'eligible_contracts':len(results),
            'nominated_contracts':len(frozen.nominations),'admitted_contracts':len(admitted),
            'effective_discoveries':sum(r['effective_discovery'] for r in results),
            'validation_labels':validation_count*len(validation),
            'validation_known_labels':sum(v['observed'] for v in validation.values()),
            'final_labels':final_count*len(results),
            'final_known_labels':sum(r['final']['observed'] for r in results),
            'normalized_mse_on_nonabstained_contracts':_mean(losses),
            'nonabstained_contracts':len(losses),
            'abstained_contracts':len(results)-len(losses),
            'cpu_seconds':process_time()-cpu0,'wall_seconds':perf_counter()-wall0,
            'tasks':results}
