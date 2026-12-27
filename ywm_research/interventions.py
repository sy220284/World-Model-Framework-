"""Offline response discovery for paired, controlled simulator episodes.

Each episode has a control and a treatment trajectory with the same observed
baseline apart from one changed field. Variation in a future outcome is a
target only. Assignment validity and absence of hidden differences are design
assumptions, not conclusions that can be proved by checking a table.
"""
from dataclasses import dataclass
from itertools import combinations
import math

from .joint import _Basis, _scaled, _sum, C
from .structure import Expr


@dataclass(frozen=True)
class _Pair:
    changed: str
    baseline: dict
    treatment: dict
    response: dict


def _pairs(world, fields, seen, horizon=1, maximum=1):
    groups = {}
    for o in world.observations:
        if o.entity not in ('control','treatment') or not 0<=o.time<=maximum or o.relations:
            raise ValueError("require paired numeric trajectories from zero to the maximum delay")
        groups.setdefault(o.episode,{})[o.entity,o.time] = dict(o.numeric_features(fields))
    if not 1<=len(groups)<=4096:
        raise ValueError("invalid number of intervention episodes")
    ids = {o.id for o in world.observations}
    if ids & seen[0] or seen[1].intersection(groups):
        raise ValueError("reused episode or observation identity")
    seen[0].update(ids)
    seen[1].update(groups)
    result = {}
    for group in groups.values():
        if len(group)!=2*(maximum+1):
            raise ValueError("missing intervention observation")
        x,z = group['control',0],group['treatment',0]
        changed = [k for k in fields if x[k]!=z[k]]
        if len(changed)!=1:
            raise ValueError("one baseline field must change")
        # Changing an episode name or reversing treatment is not new evidence.
        signature = tuple(sorted((tuple(x.values()),tuple(z.values()))))
        if signature in seen[2]:
            raise ValueError("reused intervention inputs")
        seen[2].add(signature)
        delta = {k:group['treatment',horizon][k]-group['control',horizon][k] for k in fields}
        if not all(abs(v)<=1e9 for r in (delta,x,z) for v in r.values()):
            raise ValueError("outside bounded intervention range")
        result.setdefault(changed[0],[]).append(_Pair(changed[0],x,z,delta))
    return result


def _terms(changed, fields):
    x = Expr.var(changed)
    return (x,*(C("mul",x,Expr.var(k)) for k in fields),
            *(C(op,x) for op in ('sin','tanh','abs')))


def _difference(expr,pair):
    return expr.evaluate(pair.treatment)-expr.evaluate(pair.baseline)


def _columns(pairs, terms):
    return [(term, tuple(_difference(term,p) for p in pairs)) for term in terms]


def _feature_bank(pairs,changed,fields):
    from .residual_graph import _VectorColumns
    cache = _VectorColumns([row for p in pairs for row in (p.baseline,p.treatment)],{})
    bank = []
    for term in _features(changed,fields):
        values = cache.predict(term)
        bank.append((term,tuple(b-a for a,b in zip(values[::2],values[1::2]))))
    return bank


def _features(changed,fields):
    # A bounded expansion over all admissible fields, without output roles.
    x = Expr.var(changed)
    for name in fields:
        for binary in ('mul','add','sub'):
            if name==changed and binary=='sub':
                continue
            node = C(binary,x,Expr.var(name))
            for unary in ('sin','cos','tanh','abs'):
                yield C(unary,node)


def _estimate(pairs, columns, left, right, bank=None):

    # Project the response onto treatment differences of a scalar dictionary.
    # For a pair, the remaining orthogonal innovation identifies the contrast
    # coefficient. Reject degenerate columns instead of picking arbitrary ratios.
    y = [p.response[left] for p in pairs]
    stats = dict(projections=0,orthogonalization_rows=0,dependent=0)
    basis = _Basis(y,stats)
    for term,col in columns:
        projected = basis.project(col)
        if projected:
            basis.append((term,False),projected)
    if not basis.q:
        return None
    if bank is not None:
        from .residual_graph import _projected_energy
        # Partial out the nuisance response during selection. Refit the
        # contrast after each edit, never supplying outcomes as inputs.
        for _ in range(2):
            axes = list(basis.q)
            dots = list(basis.qty)
            if right:
                nuisance = basis.project([p.response[right] for p in pairs])
                if not nuisance:
                    return None
                axes.append(nuisance[0])
                dots.append(nuisance[2])
            residual = y
            for axis,dot in zip(axes,dots):
                residual = [a-dot*b for a,b in zip(residual,axis)]
            energy = math.sumprod(residual,residual)
            if energy<=1e-20:
                break
            score,term,col = max(((_projected_energy(col,axes,residual),term,col)
                                  for term,col in bank),key=lambda item:item[0])
            if score<.05*energy:
                return None
            proposal = basis.project(col)
            if not proposal:
                return None
            basis.append((term,False),proposal)
            if score>=(1.-1e-10)*energy:
                break
    ratio = 0.
    weights = basis.qty.copy()
    if right:
        other = [p.response[right] for p in pairs]
        extra = basis.project(other)
        if not extra or extra[1][-1] < 1e-6*math.hypot(*other):
            return None
        ratio = extra[2]/extra[1][-1]
        if not 1e-4<=abs(ratio)<=1e4:
            return None
        weights = [v-ratio*r for v,r in zip(weights,extra[1][:-1],strict=True)]
    for i in reversed(range(len(weights))):
        weights[i] /= basis.r[i][i]
        for j in range(i):
            weights[j] -= basis.r[i][j]*weights[i]
    expr = _sum(_scaled(term,w) for (term,_),w in zip(basis.terms,weights,strict=True)
                if abs(w)>1e-9)
    expr.validate(allowed_vars=pairs[0].baseline)
    return expr,ratio


def _check(pairs,left,right,estimate):
    expr,ratio = estimate
    observed = [p.response[left]-(ratio*p.response[right] if right else 0.) for p in pairs]
    errors = [abs(v-_difference(expr,p)) for v,p in zip(observed,pairs)]
    energy = math.hypot(*observed)/math.sqrt(len(pairs))
    peak = max(errors)
    return dict(rows=len(pairs),max_error=peak,response_rms=energy,
                passed=energy>1e-5 and peak<=1e-7*max(1.,energy))


def discover_interventions(train, validation, final, *, contrasts=True, grow=False, max_horizon=1):
    """Search future fields and learned same-unit contrasts without a target."""
    fields = tuple(train.schema)
    if (type(grow) is not bool or type(contrasts) is not bool or not 2<=len(fields)<=8 or
            any(kind!='number' for kind,_ in train.schema.values())):
        raise ValueError("require two to eight numeric fields")
    if type(max_horizon) is not int or not 1<=max_horizon<=8:
        raise ValueError("maximum horizon must be 1..8")
    outcomes = [(k,None) for k in fields]
    if contrasts:
        outcomes.extend((x,y) for x,y in combinations(fields,2)
                        if train.schema[x][1] and train.schema[x]==train.schema[y])
    reports, nominations = [], []
    horizons=range(1,max_horizon+1)
    seen={h:(set(),set(),set()) for h in horizons}
    training_fields={}
    for horizon in horizons:
        training = _pairs(train,fields,seen[horizon],horizon,max_horizon)
        if any(len(group)<24 for group in training.values()):
            raise ValueError("need at least 24 training pairs per intervention")
        training_fields[horizon]=set(training)
        for changed,pairs in sorted(training.items()):
            columns = _columns(pairs,_terms(changed,fields))
            bank = None
            for left,right in outcomes:
                report = dict(changed=changed,left=left,right=right,unit=train.schema[left][1],
                              confirmed=False)
                if max_horizon>1:
                    report["horizon"]=horizon
                reports.append(report)
                estimate = _estimate(pairs,columns,left,right)
                check = _check(pairs,left,right,estimate) if estimate else None
                if grow and len(pairs)<=512 and not (check and check['passed']):
                    if bank is None:
                        bank = _feature_bank(pairs,changed,fields)
                    proposal = _estimate(pairs,columns,left,right,bank)
                    if proposal:
                        candidate = _check(pairs,left,right,proposal)
                        if candidate['passed']:
                            report['growth_columns'] = len(bank)
                            estimate,check = proposal,candidate
                if estimate is None:
                    report['status'] = 'unidentified'
                    continue
                report['train'] = check
                report['status'] = 'train'
                if report['train']['passed']:
                    expr,ratio = estimate
                    report.update(expression=expr.to_json(),ratio=ratio)
                    nominations.append((report,estimate,horizon))

    # A single freeze point for all proposals. No refit or new candidates.
    for role,world in [('validation',validation),('final',final)]:
        if world.domain!=train.domain or world.schema!=train.schema:
            raise ValueError("intervention schema mismatch")
        for horizon in horizons:
            groups = _pairs(world,fields,seen[horizon],horizon,max_horizon)
            if groups.keys()!=training_fields[horizon] or any(len(g)<12 for g in groups.values()):
                raise ValueError("incomplete intervention coverage")
            for entry,estimate,delay in nominations:
                if horizon==delay:
                    entry[role] = _check(groups[entry['changed']],entry['left'],entry['right'],estimate)
    for entry,_,_ in nominations:
        entry['confirmed'] = entry['validation']['passed'] and entry['final']['passed']
        entry['status'] = ('confirmed' if entry['confirmed'] else
                           'final' if entry['validation']['passed'] else 'validation')
    return dict(scope='paired_simulator_response_conditional_on_assignment',
                domain=train.domain,worlds=[w.digest() for w in (train,validation,final)],
                tested=len(reports),confirmed=sum(r['confirmed'] for r in reports),
                responses=reports)
