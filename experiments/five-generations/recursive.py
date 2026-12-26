"""J3. A stationary, high-recurrence stress test with a shared latent composition."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

from evaluate_five import ROOT,HERE,N,run,token

MODES = ('reserve','recursive')


def task(seed,turn,index,role):
    plan = random.Random(seed)
    root = plan.randrange(4)
    wraps = plan.choices([math.sin,math.cos,math.tanh],k=4)
    name = token((seed,turn,index))
    rng = random.Random(name)
    depth = rng.choices([0,2,3,4],weights=[4,3,2,1])[0]
    offset = rng.randrange(4)
    gain = rng.uniform(.15,1.15)
    flip = rng.choice((True,False))
    family = token((root,depth,offset))
    rng = random.Random(token((name,role)))
    def sample():
        span = 2.75 if role=='final' else 1.8
        a,b = [rng.uniform(-span,span) for _ in range(2)]
        row = dict(u=b,v=a) if flip else dict(u=a,v=b)
        x = (abs(a-b),math.sin(a*b),math.cos(a+b),max(a*a,b*b))[root]
        for transform in wraps[:depth]:
            x = transform(x)
        return row,x+gain*(a,b,a*b,b*b)[offset]
    return name,family,[sample() for _ in range(dict(train=32,validation=12,final=24)[role])]


def summarize(records):
    assert len(records)==len({(r['seed'],r['mode']) for r in records})==N*len(MODES)
    arms,passed,linked = {},{},set()
    for mode in MODES:
        runs = [r for r in records if r['mode']==mode]
        good = [set() for _ in range(5)]
        for session in runs:
            previous,history = {},{}
            if 'error' in session:
                continue
            for turn,batch in enumerate(session['records']):
                for index,r in enumerate(batch['group']):
                    source,family,_ = task(session['seed'],turn,index,'train')
                    assert r['source']==source
                    if r['passed']:
                        good[turn].add(source)
                    for parent in r['parents']:
                        assert mode=='recursive' and r['recovered'] and parent in previous
                        evidence = previous[parent]
                        assert all(history[s][0]<turn and history[s][1]['verified'] for s in evidence)
                        assert len({history[s][2] for s in evidence})>=2
                        assert any(history[s][1]['recovered'] for s in evidence)
                        if r['passed'] and all(history[s][1]['passed'] for s in evidence):
                            linked.add(source)
                    history[source] = turn,r,family
                previous = batch['evidence']
        passed[mode] = set.union(*good[1:])
        arms[mode] = dict(each=list(map(len,good)),transfer=len(passed[mode]),
            cpu=sum(r['cpu'] for r in runs),wall=sum(r['wall'] for r in runs),
            errors=sum('error' in r for r in runs))
    a,b = MODES
    wins = passed[b]-passed[a]
    losses = passed[a]-passed[b]
    ok = (len(wins & linked)>=12 and not losses and not any(r['errors'] for r in arms.values())
          and all(arms[b][s]<=1.15*arms[a][s] for s in ('cpu','wall')))
    return dict(arms=arms,wins=len(wins),losses=len(losses),linked_wins=len(wins & linked),accepted=ok)


if __name__=='__main__':
    version = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    with tempfile.TemporaryDirectory() as work:
        shutil.copytree(ROOT/'ywm_research',Path(work)/'ywm_research',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy(HERE/'worker.py',work)
        jobs = [(work,token((version,'J3',i)),m) for i in range(N) for m in MODES]
        random.Random(version).shuffle(jobs)
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(partial(run,generator=task),jobs))
    result = summarize(records)
    with open(sys.argv[1],'x') as out:
        json.dump(dict(commit=version,results=result,records=records),out,allow_nan=False)
    print(result)
