"""Simulation parent creates paired episodes, evaluates frozen hypotheses."""
from pathlib import Path
import json
import math
import random
import subprocess
import sys
from time import process_time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from ywm_research.world import World, Observation, Value
from ywm_research.interventions import discover_interventions

TYPES = ('single','mixture','null','shift','outside')
DOMAINS = ('inventory','knowledge','puzzle')


def make(key,domain,kind):
    plan = random.Random(key)
    fields = list('abcde')
    plan.shuffle(fields)
    x,k,left,right,noise = fields
    ratio = plan.uniform(.25,1.85)
    slope = plan.uniform(.35,1.4)
    def split(role,count):
        rng = random.Random(f'{key}:{role}')
        rows = []
        for index in range(count):
            tag = f'{role}-{index}'
            bound = 2.8 if role=='final' else 1.7
            initial = {f:rng.uniform(-bound,bound) for f in fields}
            new = initial[x]+rng.choice([-1,1])*rng.uniform(.25,1.2)
            for arm in ('control','treatment'):
                point = initial.copy()
                if arm=='treatment':
                    point[x]=new
                u = point[x]
                signal = slope*(u*point[k]+math.sin(u))+.37*u*u
                if kind=='outside':
                    signal = math.cos(u*point[k])
                if kind=='null':
                    signal = 0.
                mixed = ratio + (.35 if kind=='shift' and role=='final' else 0.)
                after = {f:rng.gauss(0,1) for f in fields}
                after[left] = signal+(0. if kind=='single' else mixed*after[right])
                for t,row in enumerate((point,after)):
                    obs = {f:Value('number',row[f],'scale') for f in fields}
                    rows.append(Observation(f'{tag}-{arm}-{t}',tag,domain,arm,t,obs))
        return World(domain,rows)
    batches = [split('train',32),split('validation',16),split('final',20)]
    return batches,x,left,right,ratio


def evaluate(key,domain,kind):
    worlds,x,a,b,r = make(key,domain,kind)
    for arm in ('single','weighted'):
        start = process_time()
        out = discover_interventions(*worlds,contrasts=arm=='weighted')
        confirmed = [z for z in out['responses'] if z['confirmed']]
        hits = 0
        for z in confirmed:
            if z['changed']!=x:
                continue
            if kind=='single' and z['left']==a and not z['right']:
                hits += 1
            if kind in ('mixture','outside') and {z['left'],z['right']}=={a,b}:
                hits += int(abs(z['ratio']-(r if z['left']==a else 1/r))<1e-7)
        yield dict(key=key,domain=domain,kind=kind,arm=arm,hits=hits,
                   false=len(confirmed)-hits,tested=out['tested'],worlds=out['worlds'],
                   cpu=process_time()-start)


def summarize(rows):
    assert len(rows)==len({(r['key'],r['arm']) for r in rows})==600
    table = {}
    for arm in ('single','weighted'):
        rs = [r for r in rows if r['arm']==arm]
        table[arm] = dict(tested=sum(r['tested'] for r in rs),false=sum(r['false'] for r in rs),
                          cpu=sum(r['cpu'] for r in rs),
                          **{k:sum(r['hits'] for r in rs if r['kind']==k) for k in TYPES})
    a,b = table['single'],table['weighted']
    return dict(arms=table,accepted=b['mixture']>=48 and b['single']==a['single']==60 and not b['false'])


if __name__=='__main__':
    version = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    rows = [r for i in range(20) for d in DOMAINS for t in TYPES
            for r in evaluate(f'{version}/H/{i}/{d}/{t}',d,t)]
    result = summarize(rows)
    with open(sys.argv[1],'x') as out:
        json.dump(dict(commit=version,results=result,records=rows),out,allow_nan=False)
    print(result)
