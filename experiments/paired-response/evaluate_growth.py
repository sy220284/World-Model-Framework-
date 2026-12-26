"""Paired simulator with unknown outputs and deliberately shifted or null controls."""
import json
import math
from multiprocessing import Pool
import random
import subprocess
import sys
import time

from evaluate_paired import DOMAINS, ROOT, World, Observation, Value, discover_interventions, make

TYPES = ('single','mixture','outside','composed','double','null','shift','unseen')
N = 12


def generate(key,domain,kind):
    if kind in ('single','mixture','outside','null'):
        return make(key,domain,kind)
    plan = random.Random(key)
    fields = list('pqrst')
    plan.shuffle(fields)
    x,k,left,right,w = fields
    r,s = plan.uniform(.2,2.),plan.uniform(.3,1.8)
    op = plan.choice([math.cos,math.sin,math.tanh,abs])
    sign = plan.choice([1,-1])
    def split(role,count):
        rng = random.Random(f'{key}/{role}')
        rows = []
        for i in range(count):
            tag = f'{role}-{i}'
            span = 2.65 if role=='final' else 1.65
            point = {f:rng.uniform(-span,span) for f in fields}
            for arm in ('control','treatment'):
                baseline = point.copy()
                if arm=='treatment':
                    baseline[x] += rng.choice([1,-1])*rng.uniform(.15,1.25)
                a,b,c = baseline[x],baseline[k],baseline[w]
                signal = s*op(a+sign*b)+.3*a*c
                if kind=='double':
                    signal += .75*math.sin(a*c)
                if kind=='unseen':
                    signal = math.tanh(a*b+c)
                ratio = r+(.25 if role=='final' and kind=='shift' else 0.)
                after = {f:rng.gauss(0.,1.) for f in fields}
                after[left] = signal+ratio*after[right]
                for t,row in enumerate((baseline,after)):
                    features = {f:Value('number',row[f],'scale') for f in fields}
                    rows.append(Observation(f'{tag}-{arm}-{t}',tag,domain,arm,t,features))
        return World(domain,rows)
    return [split('train',32),split('validation',16),split('final',20)],x,left,right,r


def run(job):
    key,domain,kind = job
    worlds,x,a,b,r = generate(key,domain,kind)
    rows = []
    previous = []
    for growth in (False,True):
        start = time.process_time()
        out = discover_interventions(*worlds,grow=growth)
        cpu = time.process_time()-start
        confirmed = [z for z in out['responses'] if z['confirmed']]
        hits = 0
        for z in confirmed:
            if z['changed']!=x:
                continue
            if kind=='single':
                hits += int(z['left']==a and z['right'] is None)
            elif kind not in ('shift','null') and {z['left'],z['right']}=={a,b}:
                hits += int(abs(z['ratio']-(r if z['left']==a else 1/r))<1e-7)
        rows.append(dict(key=key,domain=domain,kind=kind,arm='grow' if growth else 'base',
                         hits=hits,false=len(confirmed)-hits,tested=out['tested'],cpu=cpu,
                         changed=sum(z not in confirmed for z in previous),worlds=out['worlds'],
                         final_veto=sum(z['status']=='final' for z in out['responses'])))
        previous = confirmed
    return rows


def summarize(rows):
    assert len(rows)==len({(r['key'],r['arm']) for r in rows})==N*len(DOMAINS)*len(TYPES)*2
    table = {}
    for arm in ('base','grow'):
        rs = [r for r in rows if r['arm']==arm]
        table[arm] = dict(tested=sum(r['tested'] for r in rs),false=sum(r['false'] for r in rs),
                          changed=sum(r['changed'] for r in rs),cpu=sum(r['cpu'] for r in rs),
                          veto=sum(r['final_veto'] for r in rs if r['kind']=='shift'),
                          **{k:sum(r['hits'] for r in rs if r['kind']==k) for k in TYPES})
    a,b = table['base'],table['grow']
    ok = (not b['changed'] and not b['false'] and a['single']==a['mixture']==36
          and b['veto']>=30 and all(b[k]-a[k]>=28 for k in ('outside','composed'))
          and b['double']-a['double']>=18)
    return dict(arms=table,recovery=ok)


if __name__=='__main__':
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    jobs = [(f'{commit}/K/{i}/{d}/{k}',d,k) for i in range(N) for d in DOMAINS for k in TYPES]
    with Pool(4) as pool:
        rows = [r for pair in pool.map(run,jobs,chunksize=1) for r in pair]
    results = summarize(rows)
    with open(sys.argv[1],'x') as out:
        json.dump(dict(commit=commit,results=results,records=rows),out,allow_nan=False)
    print(results)
