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


def shifted(seed,turn,i,role):
    """Selector-free diagnostic with new roots, edits and extrapolation range."""
    name=token((seed,turn,i))
    rng=random.Random(name)
    root=rng.randrange(4)
    edit=rng.choices(range(6),weights=(5,3,2,2,2,2))[0]
    offset=rng.randrange(4)
    weight=rng.uniform(-1,1)
    flip=rng.choice((False,True))
    rng=random.Random(token((name,role)))
    def sample():
        scale=3.1 if role=='final' else 1.6
        a,b=[rng.uniform(-scale,scale) for _ in range(2)]
        x=(math.sin(a-b),math.tanh(a*b),math.cos(a*b),abs(a+b))[root]
        y=(x,x*b,math.cos(x),math.tanh(x),math.sin(math.tanh(x)),math.cos(x*b))[edit]
        return (dict(u=b,v=a) if flip else dict(u=a,v=b)),y+weight*(a,b,a*b,a*a)[offset]
    return name,token((root,edit,offset)),[sample() for _ in range(dict(train=32,validation=12,final=24)[role])]


def singleton(seed, turn, role):
    """Five separate tasks with shared hidden structure and increasing depth."""
    plan = random.Random(seed)
    root = plan.randrange(4)
    wraps = plan.choices([math.sin,math.cos,math.tanh],k=3)
    depth = (0,0,2,2,3)[turn]
    offset = turn%2
    name = token((seed,turn,0))
    rng = random.Random(name)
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
        return row,x+gain*(a,a*b)[offset]
    return name,family,[sample() for _ in range(dict(train=32,validation=12,final=24)[role])]


def _single_session(root, seed, writeback):
    from evaluate_five import Capability
    import time
    batches = [[(*singleton(seed,t,'train'),singleton(seed,t,'validation')[2])] for t in range(5)]
    start = time.perf_counter()
    worker = subprocess.run([sys.executable,'-E','-S','-B','worker.py','combined'],cwd=root,
        input=json.dumps(['recursive',batches]),capture_output=True,text=True,timeout=90,check=True)
    wall = time.perf_counter()-start
    data = json.loads(worker.stdout)
    for i,batch in enumerate(data['records']):
        row, = batch['group']
        name,family,test = singleton(seed,i,'final')
        assert name==row['source']
        _,_,train,val = batches[i][0]
        assert len({tuple(x.values()) for x,y in train+val+test})==68
        model = row.pop('model')
        row['passed'] = False
        if model:
            cap = Capability.from_json(model)
            cap.expr.validate(allowed_vars={'u','v'})
            assert cap.expr.size()<=64
            row['content'] = cap.id
            if row['verified']:
                row['error'] = max(abs(cap.expr.evaluate(x)-y) for x,y in test)
                row['passed'] = row['error']<=1e-6
    return dict(**data,seed=seed,writeback=writeback,wall=wall)


def single_summary(rows, series='singleton'):
    from replay_recursive import BASE
    seeds = [token((BASE,series,i)) for i in range(64)]
    sessions = {(r['seed'],r['writeback']):r for r in rows}
    assert len(sessions)==len(rows)==2*len(seeds)
    passed = [[set() for _ in range(5)] for _ in range(2)]
    linked = set()
    for seed in seeds:
        for active in (False,True):
            session = sessions[seed,active]
            assert 0<session['cpu']<=30 and 0<session['wall']<=90
            assert len(session['records'])==5
            for t,batch in enumerate(session['records']):
                row, = batch['group']
                assert row['source']==token((seed,t,0))
                assert row['nodes']<=64*row['trials'] and row['columns']<=192
                assert 0<=row['extra']<=1 and row['trials']-row['extra']<=64
                if row['passed']:
                    assert row['verified'] and row['error']<=1e-6
                    passed[active][t].add(seed)
            parents = session['records'][3]['sources']
            required = {token((seed,t,0)) for t in (2,3)}
            if (active and all(seed in group for group in passed[active])
                    and any(required<=set(parents[p]) for p in row['shared'])):
                linked.add(seed)
    a,b = passed
    assert a[:4]==b[:4]
    for seed in seeds:
        for left,right in zip(sessions[seed,False]['records'][:4],sessions[seed,True]['records'][:4]):
            u,v = left['group'][0],right['group'][0]
            assert (u.get('content'),u['trials'])==(v.get('content'),v['trials'])
    return dict(without=list(map(len,a)),with_writeback=list(map(len,b)),
                wins=len(b[4]-a[4]),lost=len(a[4]-b[4]),linked=len((b[4]-a[4]) & linked),
                cpu=[sum(r['cpu'] for r in rows if r['writeback']==x) for x in (False,True)],
                wall=[sum(r['wall'] for r in rows if r['writeback']==x) for x in (False,True)])


def writeback_probe(path, series='singleton'):
    """Ablate only the admission of extension witnesses, in a temporary worker."""
    import gzip
    from replay_recursive import BASE
    with tempfile.TemporaryDirectory() as work:
        roots = [Path(work)/'off',Path(work)/'on']
        for root in roots:
            shutil.copytree(ROOT/'ywm_research',root/'ywm_research',ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copy(HERE/'worker.py',root)
        source = roots[0]/'ywm_research'/'joint_transfer.py'
        code = source.read_text()
        term = '(*admitted,*recovered,*extended)'
        if code.count(term)!=1:
            raise ValueError('ambiguous intervention site')
        source.write_text(code.replace(term,'(*admitted,*recovered)'))
        jobs = [(token((BASE,series,i)),flag) for i in range(64) for flag in (False,True)]
        random.Random(BASE).shuffle(jobs)
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda j:_single_session(roots[j[1]],*j),jobs))
        summary = single_summary(results,series)
        print(summary,flush=True)
    with gzip.open(path,'xt') as out:
        json.dump(results,out,allow_nan=False)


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
    if sys.argv[1]=='--writeback':
        if not __debug__:
            raise RuntimeError('enable assertions')
        writeback_probe(sys.argv[2],*sys.argv[3:])
        sys.exit(0)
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
