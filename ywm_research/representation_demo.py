"""Public, synthetic temporal inventory and knowledge demonstrations.

These fixtures are intentionally inspectable development data, independent of
older scalar benchmarks and external sealed evaluation datasets. They measure
next observed attributes of evolving, typed states, not online actions or
physical control. New episodes/entities and missing observations are explicit.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import random
from statistics import mean, pstdev
from time import perf_counter, process_time
from types import MappingProxyType

from .representation import PredictiveRepresentation, RepresentationSpec, fit_representation
from .temporal import TemporalSpec, build_temporal_samples, validate_split_isolation
from .world import Observation, Relation, Value, World


_ROLES = (('train', 6), ('validation', 3), ('blind', 3))
_EVENTS = 12
_SCOPE = 'public_development_demonstration_not_independent_blind_evaluation'


def _rng(*parts):
    text = json.dumps(parts, separators=(',', ':'), ensure_ascii=False)
    return random.Random(int(sha256(text.encode()).hexdigest(), 16))


def _measure(operation):
    wall, cpu = perf_counter(), process_time()
    value = operation()
    return value, {'wall_seconds': perf_counter()-wall, 'cpu_seconds': process_time()-cpu}


@dataclass(frozen=True, slots=True)
class DemoDataset:
    world: World
    spec: TemporalSpec
    episode_roles: Mapping[str, str]
    source: str
    seed: int
    mechanism: str

    def __post_init__(self):
        object.__setattr__(self, 'episode_roles', MappingProxyType(dict(self.episode_roles)))

    def to_jsonl(self):
        return self.world.to_jsonl()

    def samples(self, role, *, include_unlabelled=False):
        if role not in ('train','validation','blind'):
            raise ValueError('require an explicit temporal role')
        return build_temporal_samples(self.world, self.spec, source=self.source,
                                      episode_roles=self.episode_roles, role=role,
                                      include_unlabelled=include_unlabelled)


def _inventory_events(source, episode, role, ordinal, seed):
    for entity_index in range(2):
        entity = f'{episode}-shelf-{entity_index}'
        rng = _rng(source, role, ordinal, entity_index, seed)
        stock = 0 if role=='train' and ordinal==0 and entity_index==0 else rng.randint(32, 95)
        demand_state = rng.uniform(3, 11)
        inbound_state = rng.uniform(3, 11)
        phase = rng.uniform(-math.pi, math.pi)
        time = 0
        for step in range(_EVENTS):
            # The next event depends on accumulated earlier inventory and on
            # correlated changes in demand/deliveries, not independent rows.
            demand = max(0, round(demand_state + rng.uniform(-1.0, 1.0)))
            inbound = max(0, round(inbound_state + rng.uniform(-1.0, 1.0)))
            attributes = {'stock': Value('number', stock, 'items'),
                          'demand': Value('number', demand, 'items'),
                          'inbound': Value('number', inbound, 'items')}
            offset = ordinal + entity_index
            if step and (step+offset)%9 == 3:
                attributes['stock'] = Value('unknown', unit='items')
            elif step and (step+offset)%7 == 4:
                del attributes['demand']  # Absent differs from an explicit zero.
            if step and (step+offset)%8 == 5:
                attributes['inbound'] = Value('unknown', unit='items')
            yield Observation(f'{entity}-event-{step}', episode, 'inventory', entity, time, attributes)
            stock = max(0, min(160, stock + inbound - demand))
            demand_state = .78*demand_state + .22*(6.5 + 3*math.sin(phase + .33*step)) + rng.uniform(-.35,.35)
            inbound_state = .82*inbound_state + .18*(6.0 + 2.4*math.cos(phase + .27*step)) + rng.uniform(-.35,.35)
            time += rng.randint(1, 3)


def _knowledge_events(source, episode, role, ordinal, seed):
    topics = tuple(f'{episode}-topic-{i}' for i in range(12))
    # A few related entity observations have metadata, a few are unknown,
    # and others are unobserved targets. These short histories never become
    # numeric forecast samples, but remain actual typed World records.
    for i, topic in enumerate(topics[:8]):
        title = Value('unknown') if i == 7 else Value('string', f'主题 {i}')
        yield Observation(f'{topic}-title-0',episode,'knowledge',topic,0,{'title': title})
        if i < 4:
            yield Observation(f'{topic}-title-9',episode,'knowledge',topic,9,
                              {'title': Value('string', f'主题 {i}（更新）')})
    for entity_index in range(2):
        entity = f'{episode}-note-{entity_index}'
        rng = _rng(source, role, ordinal, entity_index, seed)
        links = {0,11,*rng.sample(range(1,11),rng.randint(1,4))}
        activity = rng.uniform(.2,.8)
        relevance = rng.uniform(.15,.7)
        phase = rng.uniform(-math.pi,math.pi)
        time = 0
        for step in range(_EVENTS):
            if step:
                activity = max(0.,min(1.,.82*activity+.18*(.5+.35*math.sin(phase+.23*step))+rng.uniform(-.04,.04)))
                # Edges persist until a discrete observation changes them.
                if rng.random() < activity and len(links) < len(topics):
                    links.add(rng.choice(sorted(set(range(len(topics)))-links)))
                if links and rng.random() < .5*(1-activity):
                    links.remove(rng.choice(sorted(links)))
                relevance = max(0.,min(1.,.77*relevance+.23*(.55*len(links)/len(topics)+.45*activity)+rng.uniform(-.012,.012)))
            relations = tuple(Relation('cites', topics[i]) for i in sorted(links))
            mentions = max(0,round(2+8*activity+rng.uniform(-.5,.5)))
            attributes = {'declared_links': Value('number',len(relations),'links'),
                          'mentions':Value('number',mentions,'mentions'),
                          'relevance':Value('number',relevance,None)}
            if step and (step+ordinal+entity_index)%8==4:
                attributes['relevance']=Value('unknown')
            if step and (step+ordinal+entity_index)%7==3:
                del attributes['mentions']
            yield Observation(f'{entity}-event-{step}',episode,'knowledge',entity,time,attributes,relations)
            time += rng.randint(1,3)


def make_demo_dataset(domain='inventory', seed=17) -> DemoDataset:
    """Generate reproducible public episodes; no external data or hidden fixtures."""
    if domain not in ('inventory','knowledge') or type(seed) is not int or seed < 0:
        raise ValueError('demo supports inventory/knowledge and a nonnegative integer seed')
    source = f'ywm-public-temporal-demo-v1:{domain}:{seed}'
    if domain=='inventory':
        spec=TemporalSpec(domain,(('stock','items'),('demand','items'),('inbound','items')),
                          (('stock','items'),('demand','items')),window=3,ahead=1,time_unit='day')
        generator=_inventory_events
        mechanism='Accumulated inventory with evolving demand and inbound observations.'
    else:
        spec=TemporalSpec(domain,(('declared_links','links'),('mentions','mentions'),('relevance',None)),
                          (('declared_links','links'),('relevance',None)),window=3,ahead=1,time_unit='day')
        generator=_knowledge_events
        mechanism='Persistent citation edges and an evolving relevance observation; explicit observed link counts.'
    roles={}
    rows=[]
    for role,count in _ROLES:
        for ordinal in range(count):
            episode=f'{domain}-{seed}-{role}-{ordinal}'
            roles[episode]=role
            rows.extend(generator(source,episode,role,ordinal,seed))
    return DemoDataset(World(domain,tuple(rows)),spec,roles,source,seed,mechanism)


def persistence_predictions(spec: TemporalSpec, samples):
    """For each target, predict its most recent visible historical observation."""
    column_ids={name:i for i,(name,_) in enumerate(spec.context_schema)}
    indices=[tuple(column_ids[f'past[{slot}].attr:{name}'] for slot in range(spec.window-1,-1,-1)
                   if f'past[{slot}].attr:{name}' in column_ids) for name,_ in spec.targets]
    return tuple(tuple(next((s.context[i] for i in slots if s.context_mask[i]),None)
                       for slots in indices) for s in samples)


def _finite(value):
    if type(value) not in (int,float) or not math.isfinite(value):
        raise ValueError('expected a finite numeric prediction or an explicit missing value')
    return float(value)


def score_masked_comparison(samples, model_predictions, baseline_predictions, targets, scales):
    """Compare the same observed target cells; retain independent coverage.

    Pool normalized squared errors, never raw errors in unlike units. Both
    sides' comparable score uses the intersection of their observed outputs.
    Missing targets and abstentions are separate from errors and from zero.
    """
    if len(targets)!=len(scales) or not targets or len({name for name,_ in targets})!=len(targets):
        raise ValueError('unique target schema and matching scales required')
    scales=tuple(_finite(s) for s in scales)
    if any(s<=0 for s in scales):
        raise ValueError('normalization scales must be positive')
    if not (len(samples)==len(model_predictions)==len(baseline_predictions)):
        raise ValueError('prediction rows must match evaluation samples')
    per=[{'observed_targets':0,'model_scored':0,'baseline_scored':0,'common_scored':0,
          'model_all_sq':[],'baseline_all_sq':[],'model_common_sq':[],'baseline_common_sq':[]} for _ in targets]
    for sample,pred,base in zip(samples,model_predictions,baseline_predictions,strict=True):
        if not (len(sample.future)==len(sample.future_mask)==len(pred)==len(base)==len(targets)):
            raise ValueError('prediction width differs from target schema')
        for i,row in enumerate(per):
            visible=sample.future_mask[i]
            if type(visible) is not bool or (sample.future[i] is None)==visible:
                raise ValueError('invalid observed-target mask')
            if not visible:
                continue
            y=_finite(sample.future[i]); p=pred[i]; b=base[i]
            row['observed_targets']+=1
            if p is not None:
                p=_finite(p); row['model_scored']+=1; row['model_all_sq'].append((p-y)**2)
            if b is not None:
                b=_finite(b); row['baseline_scored']+=1; row['baseline_all_sq'].append((b-y)**2)
            if p is not None and b is not None:
                row['common_scored']+=1
                row['model_common_sq'].append((p-y)**2); row['baseline_common_sq'].append((b-y)**2)
    def avg(values): return mean(values) if values else None
    def pooled(key): return avg([v/s**2 for row,s in zip(per,scales,strict=True) for v in row[key]])
    counts=('observed_targets','model_scored','baseline_scored','common_scored')
    total={key:sum(r[key] for r in per) for key in counts}
    return {**total,'common_coverage':total['common_scored']/total['observed_targets'] if total['observed_targets'] else 0.,
            'model_normalized_mse':pooled('model_common_sq'),'baseline_normalized_mse':pooled('baseline_common_sq'),
            'model_all_normalized_mse':pooled('model_all_sq'),'baseline_all_normalized_mse':pooled('baseline_all_sq'),
            'normalization':'training-only per-target population standard deviation; unit scale 1 for constant columns',
            'per_target':{name:{**{key:r[key] for key in counts},'unit':unit,
                               'model_common_mse':avg(r['model_common_sq']), 'baseline_common_mse':avg(r['baseline_common_sq']),
                               'model_all_mse':avg(r['model_all_sq']), 'baseline_all_mse':avg(r['baseline_all_sq'])}
                          for (name,unit),r in zip(targets,per,strict=True)}}


def _train_scales(samples, spec):
    values=[[s.future[i] for s in samples if s.future_mask[i]] for i in range(len(spec.targets))]
    if any(not col for col in values):
        raise ValueError('training target scale requires visible examples in each declared column')
    return tuple(s if (s:=pstdev(col))>1e-12 else 1.0 for col in values)


def _relation_example(world, roles, targets):
    from .relational import RelationEncoder, RelationFeatureSpec
    doc=next(o for o in world.observations if roles[o.episode]=='train' and len(o.relations)>=2)
    encoder=RelationEncoder('knowledge',(
        RelationFeatureSpec('declared_cites','cites','declared_count'),
        RelationFeatureSpec('known_titles','cites','known_count','title',kind='string',max_age=2),
        RelationFeatureSpec('unknown_titles','cites','unknown_count','title',kind='string',max_age=2)),
        forbidden_attributes=tuple(name for name,_ in targets))
    frame=encoder.encode(world,doc.id)
    return {'scope':'as-of relation evidence demonstration on a training observation; not a learned topology',
            'record':frame.to_record(),'numeric_features':dict(frame.numeric_features())}


def _run_domain(domain,seed,epochs,latent_dim,include_world):
    data,generation_cost=_measure(lambda:make_demo_dataset(domain,seed))
    jsonl=data.to_jsonl()
    restored,decode_cost=_measure(lambda:World.from_jsonl(jsonl))
    if restored.digest()!=data.world.digest():
        raise ValueError('typed world JSONL roundtrip changed observations')
    data=DemoDataset(restored,data.spec,data.episode_roles,data.source,data.seed,data.mechanism)
    # The learner receives only role-filtered train and validation pairs.
    def build(role):
        rows=data.samples(role,include_unlabelled=True)
        accepted=tuple(s for s in rows if any(s.future_mask))
        return accepted,len(rows)-len(accepted)
    (train,train_omitted),train_build_cost=_measure(lambda:build('train'))
    (selection,selection_omitted),selection_build_cost=_measure(lambda:build('validation'))
    validate_split_isolation(train,selection)
    scales=_train_scales(train,data.spec)
    fit=fit_representation(train,selection,spec=RepresentationSpec.from_temporal(data.spec),
                           latent_dim=latent_dim,seed=seed,epochs=epochs,learning_rate=.04)
    # Construct public unseen forecast pairs only after completing admission.
    (unseen,unseen_omitted),unseen_build_cost=_measure(lambda:build('blind'))
    split_report=validate_split_isolation(train,selection,unseen)
    baseline,baseline_cost=_measure(lambda:persistence_predictions(data.spec,unseen))
    model_digest=None; unseen_metrics=None; frozen=None; inference={'rows':0,'wall_seconds':0.,'cpu_seconds':0.}
    evaluation_cost={'wall_seconds':0.,'cpu_seconds':0.}
    reload_cost={'wall_seconds':0.,'cpu_seconds':0.}
    if fit.model is None:
        predictions=tuple((None,)*len(data.spec.targets) for _ in unseen)
        outcome='representation_rejected'
    else:
        model, reload_cost = _measure(lambda:PredictiveRepresentation.from_record(json.loads(json.dumps(fit.model.to_record(),allow_nan=False))))
        model_digest=model.semantic_digest()
        if model_digest!=fit.model.semantic_digest():
            raise ValueError('frozen representation changed on serialization')
        predictions,inference=_measure(lambda:tuple(model.predict_future(s.context,s.context_mask) for s in unseen))
        inference['rows']=len(predictions)
        metrics,evaluation_cost=_measure(lambda:model.evaluate(unseen))
        unseen_metrics=metrics.to_record()
        frozen=model.semantic_digest()==model_digest
        if not frozen:
            raise ValueError('future evaluation mutated the frozen encoder')
        outcome='unseen_representation_collapsed' if metrics.collapsed else 'persistence_not_outperformed'
    comparison=score_masked_comparison(unseen,predictions,baseline,data.spec.targets,scales)
    if fit.model is not None and not unseen_metrics['collapsed']:
        if not comparison['common_scored']:
            outcome='insufficient_comparable_targets'
        elif comparison['model_normalized_mse']<comparison['baseline_normalized_mse']:
            outcome='public_unseen_prediction_improved_over_persistence'
    train_entities={s.entity for s in train}; unseen_entities={s.entity for s in unseen}
    observation_count=Counter(data.episode_roles[o.episode] for o in restored.observations)
    forecast_roles={role:len(rows) for role,rows in (('train',train),('validation',selection),('blind',unseen))}
    dataset={'source':data.source,'mechanism':data.mechanism,'world_digest':restored.digest(),
             'jsonl_sha256':sha256(jsonl.encode()).hexdigest(),'observations':len(restored.observations),
             'observation_counts_by_role':dict(observation_count),
             'episode_counts_by_role':dict(Counter(data.episode_roles.values())),
             'episode_roles':dict(data.episode_roles),'forecast_samples_by_role':forecast_roles,
             'unlabelled_windows_omitted':{'train':train_omitted,'validation':selection_omitted,'blind':unseen_omitted},
             'new_forecast_entities':len(unseen_entities-train_entities),
             'missing_context_cells':{role:sum(sum(not known for known in s.context_mask) for s in rows)
                                      for role,rows in (('train',train),('validation',selection),('blind',unseen))},
             'missing_future_cells':{role:sum(sum(not known for known in s.future_mask) for s in rows)
                                     for role,rows in (('train',train),('validation',selection),('blind',unseen))},
             'temporal_spec':data.spec.to_record(),'temporal_signature':data.spec.signature(),
             'world_jsonl_preview':jsonl.splitlines()[:3]}
    if include_world: dataset['world_jsonl']=jsonl
    return {'dataset':dataset,'split_isolation':split_report,
            'representation':{'status':fit.status,'reason':fit.reason,'train':fit.train.to_record(),
                              'selection':fit.selection.to_record(),'unseen':unseen_metrics,
                              'model_digest':model_digest,'frozen_digest_unchanged':frozen},
            'comparison':comparison,'outcome':outcome,
            'cost':{'generate':generation_cost,'decode':decode_cost,'build_train':train_build_cost,
                    'build_selection':selection_build_cost,'build_unseen':unseen_build_cost,
                    'fit':{'wall_seconds':fit.wall_seconds,'cpu_seconds':fit.cpu_seconds,
                           'epochs':fit.epochs,'training_samples':fit.sample_count},
                    'reload':reload_cost,'inference':inference,'independent_metrics':evaluation_cost,
                    'persistence':baseline_cost},
            'relation_example':_relation_example(restored,data.episode_roles,data.spec.targets) if domain=='knowledge' else None}


def run_demo(domain='both', *, seed=17, epochs=200, latent_dim=2, include_world=False):
    """Run the small public development demonstration, reporting failure honestly."""
    if domain not in ('both','inventory','knowledge') or type(include_world) is not bool:
        raise ValueError('choose inventory, knowledge, or both')
    domains=('inventory','knowledge') if domain=='both' else (domain,)
    return {'protocol':'ywm-public-temporal-demo-v1','scope':_SCOPE,'seed':seed,
            'configuration':{'epochs':epochs,'latent_dim':latent_dim,'window':3,'ahead_observation_events':1},
            'domains':{d:_run_domain(d,seed,epochs,latent_dim,include_world) for d in domains},
            'limitations':['Public synthetic development data, not statistical evidence of general world-model emergence.',
                           'Ahead=1 next observed event, not a fixed calendar-day forecast; episode gaps are explicit.',
                           'Knowledge links retain typed relation provenance; learned representation consumes numeric observed summaries, not a learned graph topology.',
                           'Training selection compares the representation against its learned training-mean baseline; the public unseen comparison uses last observed values on common target cells.',
                           'Overlapping windows within an episode are dependent; episode roles are isolated. Timing is measured CPU/wall, not a claim of identical FLOPs.',
                           'No parameter/search adjustment is performed using the unseen public outcomes; no external sealed evaluator has supplied these data.']}


run_representation_demo = run_demo
