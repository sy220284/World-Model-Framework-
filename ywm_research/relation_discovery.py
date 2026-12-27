"""Discover bounded-delay numeric observables in complete offline episodes.

Targets are enumerated from typed observations without a user-selected label.
The scope is intentionally finite: individual fields and equal-unit contrasts.
"""
from itertools import combinations
import math

from .birth import _mse, _mean
from .bounded_structure import fit_structure


def _pairs(world, fields, minimum, horizon=1):
    rows = world.observations
    by_time = {(o.episode,o.entity,o.time):o for o in rows}
    pairs = []
    for row in rows:
        after = by_time.get((row.episode,row.entity,row.time+horizon))
        if after is not None:
            pairs.append((dict(row.numeric_features(fields)),dict(after.numeric_features(fields))))
    if not minimum <= len(pairs) <= 2048:
        raise ValueError("insufficient or excessive adjacent observations")
    if len({o.episode for o in rows if (o.episode,o.entity,o.time+horizon) in by_time}) < 2:
        raise ValueError("need independent episodes")
    return tuple(pairs)


def _value(record, names):
    value = record[names[0]]
    if len(names)>1:
        value -= record[names[1]]
    if not math.isfinite(value):
        raise ValueError("nonfinite contrast")
    return value


def _score(model, pairs, names, mu):
    labels = [_value(after,names) for _,after in pairs]
    baseline = min(_mse([mu]*len(labels),labels),
                   _mse([_value(row,names) for row,_ in pairs],labels))
    try:
        loss = _mse([model.expr.evaluate(row) for row,_ in pairs],labels)
    except (ValueError,ArithmeticError):
        loss = math.inf
    ok = math.isfinite(baseline) and loss <= 1e-8 and baseline > 1e-8 and loss <= .8*baseline
    return dict(mse=loss if math.isfinite(loss) else None,
                baseline=baseline if math.isfinite(baseline) else None, passed=ok)


def discover_relations(train, validation, final, *, budget=96, max_horizon=1):
    """Validation can only veto. Final data never changes nominations or fits."""
    fields = tuple(k for k,(kind,_) in train.schema.items() if kind=="number")
    if not 2 <= len(fields) <= 6 or type(budget) is not int or not 8 <= budget <= 512:
        raise ValueError("require 2..6 numeric fields and 8..512 trials per relation")
    units = {k:train.schema[k][1] for k in fields}
    goals = [(k,) for k in fields]
    goals.extend((a,b) for a,b in combinations(fields,2)
                 if units[a] is not None and units[a]==units[b])
    seen_ids, seen_episodes, seen_inputs = set(),set(),set()

    if type(max_horizon) is not int or not 1<=max_horizon<=8:
        raise ValueError("maximum horizon must be 1..8")
    horizons=range(1,max_horizon+1)

    def extract(world,minimum):
        if world.domain!=train.domain or world.schema!=train.schema:
            raise ValueError("inconsistent world schema")
        batches = {h:_pairs(world,fields,minimum,h) for h in horizons}
        pairs = batches[1]
        ids = {o.id for o in world.observations}
        episodes = {o.episode for o in world.observations}
        inputs = {tuple(row[k] for k in fields) for row,_ in pairs}
        if (seen_ids & ids or seen_episodes & episodes or seen_inputs & inputs
                or len(inputs)!=len(pairs)):
            raise ValueError("reused identity, episode or input")
        seen_ids.update(ids)
        seen_episodes.update(episodes)
        seen_inputs.update(inputs)
        for batch in batches.values():
            if not {tuple(r[k] for k in fields) for r,_ in batch} <= inputs:
                raise ValueError("delay discovery requires consecutive observations")
        return batches

    batches = extract(train,16)
    entries = []
    nominations = []
    for horizon,training in batches.items():
        for names in goals:
            labels = [_value(after,names) for _,after in training]
            mean = _mean(labels)
            result = fit_structure([row for row,_ in training],labels,budget=budget,joint=True)
            model = result.capability
            row = dict(fields=list(names),kind="next" if len(names)==1 else "next_difference",
                       unit=units[names[0]],trials=result.trials,confirmed=False,
                       candidate_id=model.id if model else None)
            if max_horizon>1:
                row["horizon"]=horizon
            entries.append(row)
            if model is not None:
                row['train'] = _score(model,training,names,mean)
                if row['train']['passed']:
                    row['model'] = model.to_json()
                    nominations.append((row,names,model,mean,horizon))
    check = extract(validation,8)
    for row,names,model,mean,horizon in nominations:
        row['validation'] = _score(model,check[horizon],names,mean)
    holdout = extract(final,8)
    for row,names,model,mean,horizon in nominations:
        row['final'] = _score(model,holdout[horizon],names,mean)
        row['confirmed'] = row['validation']['passed'] and row['final']['passed']
    return dict(domain=train.domain,scope=("offline_numeric_next_step_no_causal_claim" if max_horizon==1 else "offline_delays_no_causal_claim"),
                **({"horizon":1} if max_horizon==1 else {"horizons":list(horizons)}),inputs=fields,worlds=[w.digest() for w in (train,validation,final)],
                evaluated=len(entries),confirmed=sum(r['confirmed'] for r in entries),
                trials=sum(r['trials'] for r in entries),relations=entries)
