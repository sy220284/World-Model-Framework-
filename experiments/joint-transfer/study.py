"""Public controlled transfer and acquisition ablations. No blind claims."""
import json
import math
from pathlib import Path
import random
import sys
from time import process_time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ywm_research.joint_transfer import TransferStudy
from ywm_research.active_discovery import run_discovery, evaluate_discovery, EXPERIMENTAL_ARM
from ywm_research.active_demo import DOMAINS, make_public_pool, _evaluation_provider


def samples(seed,g,k,role,n):
    rng = random.Random(f'chain/{seed}/{g}/{k}/{role}')
    def point():
        x,y = [rng.uniform(-3 if role=='final' else -2, 3 if role=='final' else 2) for _ in range(2)]
        base = (abs(x-y), math.sin(x*y), math.cos(x+y))[seed%3]
        if g >= 1:
            base *= x
        if g >= 2:
            base *= y
        return {'u':x,'v':y}, base + (x*y, x, y*y)[k]*(k+1)
    return [point() for _ in range(n)]


def transfer(seed,mode):
    start = process_time()
    study = TransferStudy(('u','v'),mode=mode)
    held = []
    for g in range(3):
        tasks = [(f'{seed}/{g}/{k}', f'family/{k}', samples(seed,g,k,'train',36),
                  samples(seed,g,k,'validation',12)) for k in range(3)]
        records = study.generation(tasks,budget=64)
        held.append((records,[a.capability.id for a in study.modules],study.scores.copy()))
    # The first final label is produced after all three generations freeze.
    output = []
    for g,(records,modules,policy) in enumerate(held):
        for k,row in enumerate(records):
            model = row.pop('capability')
            test = samples(seed,g,k,'final',24)
            try:
                ok = model and all(abs(model.expr.evaluate(x)-y)<=1e-6 for x,y in test)
            except (ArithmeticError,ValueError):
                ok = False
            output.append(dict(**row,generation=g,model=model.id if model else None,
                               passed=bool(ok and row['verified']),library=modules,policy=policy))
    return dict(seed=seed,mode=mode,rows=output,cpu=process_time()-start)


def active(seed,domain,arm):
    pool = make_public_pool(domain,seed=seed,pool_size=48)
    start = process_time()
    run = run_discovery(domain,pool.fields,pool.offers,pool.measure,arm=arm,
                        seed=seed,budget=48,fit_budget=48)
    result = evaluate_discovery(run,_evaluation_provider(domain,seed,'validation',8),
        _evaluation_provider(domain,seed,'final',24),expected_digest=run.digest,
        expected_offers=pool.offers,expected_fields=pool.fields)
    return dict(seed=seed,domain=domain,arm=arm,spent=run.spent,
                violations=run.resources['budget_violations'],eligible=len(run.tasks),
                confirmed=result['effective_discoveries'],cpu=process_time()-start)


if __name__ == '__main__':
    modes = ('cold','frozen','static','learned')
    arms = ('random-random',EXPERIMENTAL_ARM)
    results = [transfer(i,m) for i in range(41,53) for m in modes]
    gains = [active(i,d,a) for i in range(41,53) for d in DOMAINS for a in arms]
    with open(sys.argv[1],'x') as out:
        json.dump(dict(transfer=results,active=gains),out,allow_nan=False)
    for mode in modes:
        selected = [r for r in results if r['mode']==mode]
        print(mode,sum(r['cpu'] for r in selected))
        for g in range(3):
            rows = [x for r in selected for x in r['rows'] if x['generation']==g]
            print(g,len(rows),sum(x['passed'] for x in rows),
                  sum(x['passed'] and bool(x['matched_parents']) for x in rows))
    for arm in arms:
        rs = [r for r in gains if r['arm']==arm]
        print(arm, {k:sum(r[k] for r in rs) for k in ('eligible','spent','confirmed','cpu')})
