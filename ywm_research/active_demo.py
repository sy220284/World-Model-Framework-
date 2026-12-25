"""Independent public active-discovery examples; never an independent blind test.

All fields in these synthetic inventory, document-count and numeric-puzzle worlds
are generated from independent episodes. The learner sees only the metadata,
currently observable features and the identities/costs of measurable cells.
The simulator's rule code and unqueried labels stay on the evaluator side of the
interface. Public rules are not a security boundary or proof of unrestricted
discovery; they exist to exercise the protocol end to end.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import random
from time import perf_counter, process_time

from .active_discovery import (
    ARMS, ObservableField, ObservationOffer, EvaluationCase,
    enumerate_contracts, run_discovery, evaluate_discovery,
)

SCOPE='public_development_not_independent_blind'
DOMAINS=('inventory','knowledge','puzzle')


def _hash(parts):
    return sha256(json.dumps(parts,separators=(',',':'),allow_nan=False).encode()).hexdigest()


# These are inventories of observability, not a library of candidate objectives.
# Any declared queryable numeric field can become a prediction target.
_FIELDS={
    'inventory':(
        ObservableField('opening','kg',visible=True),
        ObservableField('incoming','kg',visible=True),
        ObservableField('outgoing','kg',visible=True),
        ObservableField('reserved','kg',visible=True),
        ObservableField('available','kg',visible=True,horizons=(1,)),
        ObservableField('counted','kg',horizons=(0,)),
        ObservableField('adjustment','kg',horizons=(0,)),
        ObservableField('unlinked_sample','kg',horizons=(0,)),
    ),
    'knowledge':(
        ObservableField('declared_links','count',visible=True),
        ObservableField('source_count','count',visible=True),
        ObservableField('record_age','hours',visible=True),
        ObservableField('reviewed','count',visible=True,horizons=(1,)),
        ObservableField('verified','count',horizons=(0,)),
        ObservableField('unreviewed','count',horizons=(0,)),
        ObservableField('unlinked_sample','count',horizons=(0,)),
    ),
    'puzzle':(
        ObservableField('partial_sum','point',visible=True),
        ObservableField('clues','count',visible=True),
        ObservableField('adjacent_value','point',visible=True),
        ObservableField('row_error','point',visible=True,horizons=(1,)),
        ObservableField('hidden_measure','point',horizons=(0,)),
        ObservableField('constraint_cost','point',horizons=(0,)),
        ObservableField('unlinked_sample','point',horizons=(0,)),
    ),
}


def _episode(domain,seed,role,index):
    """Return a full simulator episode; not callable by acquisition policies."""
    identity=_hash(['active-demo-v1',domain,seed,role,index])
    rng=random.Random(int(identity,16))
    if domain=='inventory':
        opening=rng.uniform(25,95)
        incoming=rng.uniform(3,25)
        outgoing=rng.uniform(2,20)
        reserved=rng.uniform(0,8)
        available=opening+incoming-outgoing-reserved
        visible={'opening':opening,'incoming':incoming,'outgoing':outgoing,
                 'reserved':reserved,'available':available}
        labels={('available',1):available+.35*incoming-.2*outgoing,
                ('counted',0):opening+incoming-outgoing-.5*reserved,
                ('adjustment',0):abs(incoming-outgoing),
                ('unlinked_sample',0):rng.uniform(0,20)}
    elif domain=='knowledge':
        declared=rng.randint(5,30)
        sources=rng.randint(1,10)
        age=rng.uniform(.25,96)
        reviewed=rng.randint(0,declared)
        visible={'declared_links':declared,'source_count':sources,
                 'record_age':age,'reviewed':reviewed}
        labels={('reviewed',1):min(declared,reviewed+sources//2+1),
                ('verified',0):min(declared,2*sources+reviewed//2),
                ('unreviewed',0):declared-reviewed,
                ('unlinked_sample',0):rng.randint(0,30)}
    elif domain=='puzzle':
        partial=rng.uniform(-10,10)
        clues=rng.randint(1,8)
        adjacent=rng.uniform(-5,5)
        error=rng.uniform(0,8)
        visible={'partial_sum':partial,'clues':clues,
                 'adjacent_value':adjacent,'row_error':error}
        labels={('row_error',1):abs(error-.4*clues),
                ('hidden_measure',0):partial+2*adjacent-clues,
                ('constraint_cost',0):max(abs(partial+adjacent),error),
                ('unlinked_sample',0):rng.uniform(-10,10)}
    else:
        raise ValueError('unsupported public example')
    # Independent missing measurements still cost one query. The unlinked
    # output is an irreducible-noise control; it must not count as a discovery.
    labels={key:(None if rng.random()<.055 else float(value))
            for key,value in sorted(labels.items())}
    return identity,visible,labels


@dataclass(frozen=True,slots=True)
class PublicPool:
    domain: str
    fields: tuple[ObservableField,...]
    offers: tuple[ObservationOffer,...]
    measure: object


def make_public_pool(domain,*,seed=17,pool_size=96):
    if domain not in DOMAINS or type(seed) is not int or not 8<=pool_size<=512:
        raise ValueError('invalid public pool request')
    fields=_FIELDS[domain]
    contracts=enumerate_contracts(domain,fields)
    offers,answers=[],{}
    for index in range(pool_size):
        episode,visible,labels=_episode(domain,seed,'learning',index)
        for contract in contracts:
            identity=_hash(['offer',episode,contract.id])
            offer=ObservationOffer(identity,episode,0,contract.horizon,contract.target,
                                  tuple((name,0,visible[name]) for name in contract.features))
            offers.append(offer)
            answers[identity]=labels[(contract.target,contract.horizon)]
    # The capability-search strategy is not passed a simulator object with a
    # target matrix; only the restricted identity lookup sits behind its ledger.
    def measure(offer_id):
        return answers[offer_id]
    return PublicPool(domain,fields,tuple(offers),measure)


def _evaluation_provider(domain,seed,role,count):
    def provider(contract):
        result=[]
        for i in range(count):
            episode,visible,labels=_episode(domain,seed,role,i)
            result.append(EvaluationCase(
                _hash(['evaluation',role,episode,contract.id]),episode,
                tuple((field,visible[field]) for field in contract.features),
                labels[(contract.target,contract.horizon)],anchor_time=0,target_time=contract.horizon,
                feature_times=tuple((name,0) for name in contract.features),feature_units=contract.feature_units))
        return tuple(result)
    return provider


def _summarize(runs):
    groups={}
    for arm in ARMS:
        selected=[r for r in runs if r['discovery']['arm']==arm]
        d=[r['discovery'] for r in selected]
        e=[r['evaluation'] for r in selected]
        total_queries=sum(r['spent'] for r in d)
        valid_losses=[t['final']['selected_normalized_mse'] for r in e for t in r['tasks']
                      if t['final']['selected_normalized_mse'] is not None]
        groups[arm]={
            'runs':len(selected),'learning_query_cost':total_queries,
            'learning_receipts':sum(len(r['receipts']) for r in d),
            'unknown_or_failed_learning_receipts':sum(
                x['status']!='observed' for r in d for x in r['receipts']),
            'validation_label_requests':sum(r['validation_labels'] for r in e),
            'final_label_requests':sum(r['final_labels'] for r in e),
            'eligible_contracts':sum(r['eligible_contracts'] for r in e),
            'nominated_contracts':sum(r['nominated_contracts'] for r in e),
            'admitted_contracts':sum(r['admitted_contracts'] for r in e),
            'effective_discoveries':sum(r['effective_discoveries'] for r in e),
            'discoveries_per_100_query_cost':100*sum(r['effective_discoveries'] for r in e)/total_queries
                if total_queries else 0.,
            'nonabstained_contracts':len(valid_losses),
            'abstained_contracts':sum(r['abstained_contracts'] for r in e),
            'insufficient_coverage_contracts':sum(r['insufficient_coverage_contracts'] for r in e),
            'prediction_failure_contracts':sum(r['prediction_failure_contracts'] for r in e),
            'normalized_mse_on_nonabstained_contracts':
                math.fsum(valid_losses)/len(valid_losses) if valid_losses else None,
            'candidate_evaluations':sum(r['resources']['candidate_evaluations'] for r in d),
            'candidate_evaluation_ceiling':sum(r['resources']['candidate_ceiling'] for r in d),
            'candidate_row_evaluations':sum(r['resources']['candidate_row_evaluations'] for r in d),
            'execution_node_rows':sum(r['resources']['execution_node_rows'] for r in d),
            'coefficient_fits':sum(r['resources']['coefficient_fits'] for r in d),
            'training_fits':sum(r['resources']['training_fits'] for r in d),
            'committee_fits':sum(r['resources']['committee_fits'] for r in d),
            'prediction_evaluations':sum(r['resources']['prediction_evaluations'] for r in d),
            'scored_offers':sum(r['resources']['scored_offers'] for r in d),
            'budget_violation_runs':sum(bool(r['resources']['budget_violations']) for r in d),
            'learning_cpu_seconds':sum(r['resources']['cpu_seconds'] for r in d),
            'selection_cpu_seconds':sum(r['resources']['selection_cpu_seconds'] for r in d),
            'evaluation_cpu_seconds':sum(r['cpu_seconds'] for r in e),
            'total_measured_cpu_seconds':sum(r['run_cpu_seconds'] for r in selected),
            'total_measured_wall_seconds':sum(r['run_wall_seconds'] for r in selected),
        }
    return groups


def run_active_demo(*,seeds=(17,18),domains=DOMAINS,budget=64,fit_budget=64,pool_size=96,
                    validation_count=8,final_count=24):
    """Four paired arms with identical public pools and common warmup labels."""
    seeds,domains=tuple(seeds),tuple(domains)
    if not seeds or len(seeds)>20 or len(set(seeds))!=len(seeds):
        raise ValueError('require a bounded set of distinct development seeds')
    if not domains or len(set(domains))!=len(domains) or not set(domains)<=set(DOMAINS):
        raise ValueError('require distinct supported development domains')
    runs=[]
    pool_build_cpu=pool_build_wall=0.
    demo_cpu,demo_wall=process_time(),perf_counter()
    for seed in seeds:
        for domain in domains:
            pc,pw=process_time(),perf_counter()
            pool=make_public_pool(domain,seed=seed,pool_size=pool_size)
            pool_build_cpu+=process_time()-pc
            pool_build_wall+=perf_counter()-pw
            for arm in ARMS:
                rc,rw=process_time(),perf_counter()
                learned=run_discovery(domain,pool.fields,pool.offers,pool.measure,
                                      seed=seed,arm=arm,budget=budget,fit_budget=fit_budget)
                # No validation/final provider exists in the learning call.
                # These disjoint episodes are generated lazily after freezing.
                validation=_evaluation_provider(domain,seed,'validation',validation_count)
                final=_evaluation_provider(domain,seed,'final',final_count)
                assessment=evaluate_discovery(learned,validation,final,
                    validation_count=validation_count,final_count=final_count,expected_digest=learned.digest,
                    expected_offers=pool.offers,expected_fields=pool.fields)
                record={'seed':seed,'domain':domain,'discovery':learned.to_record(),
                        'evaluation':assessment}
                record['run_cpu_seconds']=process_time()-rc
                record['run_wall_seconds']=perf_counter()-rw
                runs.append(record)
    summary=_summarize(runs)
    baseline={(r['seed'],r['domain']):r for r in runs
              if r['discovery']['arm']=='random-random'}
    paired=[]
    for r in runs:
        b=baseline[(r['seed'],r['domain'])]
        paired.append({'seed':r['seed'],'domain':r['domain'],'arm':r['discovery']['arm'],
                       'effective_discovery_delta':r['evaluation']['effective_discoveries']-
                                                   b['evaluation']['effective_discoveries'],
                       'learning_query_cost_delta':r['discovery']['spent']-b['discovery']['spent'],
                       'learning_cpu_seconds_delta':r['discovery']['resources']['cpu_seconds']-
                                                    b['discovery']['resources']['cpu_seconds']})
    return {'scope':SCOPE,'seeds':list(seeds),'domains':list(domains),
            'learning_budget_per_run':budget,'fit_budget_per_model':fit_budget,
            'pool_episodes_per_domain_seed':pool_size,'validation_labels_per_nomination':validation_count,
            'final_labels_per_contract':final_count,'admission_improvement_required':.2,
            'active_sample_rule':'bootstrap_committee_disagreement_plus_coverage_per_query_cost',
            'active_task_rule':'observed_prequential_progress_and_diminishing_exploration',
            'cost_interpretation':'Equal learning-query and maximum candidate-evaluation ceilings; actual CPU and attempts differ. Validation/final labels charged separately as evaluator measurements.',
            'limits':'Finite typed contract discovery on public synthetic episodes with shared mechanisms, not an open ontology or an independently sealed mechanism holdout. No statistical superiority claim from this small run.',
            'shared_simulator_pool_build_cpu_seconds':pool_build_cpu,
            'shared_simulator_pool_build_wall_seconds':pool_build_wall,
            'whole_demo_cpu_seconds':process_time()-demo_cpu,
            'whole_demo_wall_seconds':perf_counter()-demo_wall,
            'runs':runs,'summary':summary,'paired_with_random_random':paired}
