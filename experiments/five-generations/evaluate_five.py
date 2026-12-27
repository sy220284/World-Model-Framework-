"""J. Independent draws from a common numeric grammar, five chronological epochs."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from ywm_research.structure import Capability

MODES = ('cold','protected','sketch','context','graph')
N = 12


def token(fields):
    return sha256(str(fields).encode()).hexdigest()[:20]


def task(seed,turn,index,role):
    name = token((seed,turn,index))
    rng = random.Random(name)
    root = rng.randrange(4)
    edit = rng.choices(range(8),weights=(7,4,3,2,1,1,2,2))[0]
    offset = rng.randrange(4)
    gain = rng.uniform(.1,.95)
    flip = rng.choice((True,False))
    family = token((root,edit,offset))
    rng = random.Random(token((name,role)))
    def sample():
        limit = 2.7 if role=='final' else 1.8
        a,b = [rng.uniform(-limit,limit) for _ in range(2)]
        row = dict(u=b,v=a) if flip else dict(u=a,v=b)
        x = (abs(a-b),math.sin(a*b),math.cos(a+b),max(a*a,b*b))[root]
        y = (x,x*a,math.sin(x),math.cos(x),math.tanh(x),abs(x),
             math.tanh(x*a),math.sin(math.cos(x)))[edit]
        return row,y+gain*(a,b,a*b,b*b)[offset]
    return name,family,[sample() for _ in range(dict(train=32,validation=12,final=24)[role])]


def run(job, generator=task, *, audit=None):
    root,seed,mode = job
    batches = []
    for turn in range(5):
        batch = []
        for j in range(10):
            name,family,x = generator(seed,turn,j,'train')
            v = generator(seed,turn,j,'validation')[2]
            batch.append((name,family,x,v))
        batches.append(batch)
    start = time.perf_counter()
    try:
        args = [sys.executable,'-E','-S','-B','worker.py']
        if audit is not None:
            args.append(audit)
        p = subprocess.run(args,cwd=root,
            input=json.dumps([mode,batches]),capture_output=True,text=True,timeout=90,check=True)
        wall = time.perf_counter()-start
        data = json.loads(p.stdout)
        assert len(data['records'])==5 and data['cpu']<=30
        for i,batch in enumerate(data['records']):
            assert len(batch['group'])==10
            for j,r in enumerate(batch['group']):
                name,family,final = generator(seed,i,j,'final')
                limit = 65 if mode in ('wide','reserve','recursive') else 64
                assert name==r['source'] and r['trials']<=limit and r['nodes']<=64*limit
                if mode in ('reserve','recursive'):
                    assert r['trials']-r['extra']<=64 and r['extra']<=1 and r['columns']<=192
                _,_,train,val = batches[i][j]
                assert len({tuple(x.values()) for x,y in train+val+final})==68
                model = r.pop('model')
                r['passed'] = False
                if model:
                    cap = Capability.from_json(model)
                    cap.expr.validate(allowed_vars={'u','v'})
                    assert cap.expr.size()<=64
                    r['content'] = cap.id
                    if r['verified']:
                        try:
                            r['error'] = max(abs(cap.expr.evaluate(x)-y) for x,y in final)
                            r['passed'] = r['error']<=1e-6
                        except (ValueError,ArithmeticError):
                            r['invalid'] = True
        return dict(**data,mode=mode,seed=seed,wall=wall)
    except (subprocess.SubprocessError,ValueError,AssertionError) as exc:
        return dict(mode=mode,seed=seed,error=str(exc)[:180],cpu=30,wall=time.perf_counter()-start,
                    records=[dict(delayed=0,group=[dict(source=x[0],passed=False,linked=False)
                             for x in batch]) for batch in batches])


def summarize(records):
    assert len(records)==len({(r['seed'],r['mode']) for r in records})==N*len(MODES)
    arms,passes = {},{}
    for mode in MODES:
        runs = [r for r in records if r['mode']==mode]
        good = [{r['source'] for run in runs for r in run['records'][g]['group'] if r['passed']}
                for g in range(5)]
        passes[mode] = set.union(*good[1:])
        arms[mode] = dict(each=list(map(len,good)),transfer=len(passes[mode]),
            cpu=sum(r['cpu'] for r in runs),wall=sum(r['wall'] for r in runs),
            delayed_runs=sum(r['records'][-1]['delayed']>0 for r in runs),
            errors=sum('error' in r for r in runs))
    def compare(a,b):
        wins,losses = (len(passes[b]-passes[a]),len(passes[a]-passes[b]))
        accepted = (wins>=12 and not losses and not (arms[a]['errors'] or arms[b]['errors'])
                    and all(arms[b][k]<=1.15*arms[a][k] for k in ('wall','cpu')))
        return dict(wins=wins,losses=losses,accepted=accepted)
    return dict(arms=arms,transfer=compare('cold','protected'),screen=compare('protected','sketch'),
                learning=compare('sketch','context'),growth=compare('context','graph'),
                overall=compare('protected','graph'))


if __name__=='__main__':
    version = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    with tempfile.TemporaryDirectory() as work:
        shutil.copytree(ROOT/'ywm_research',Path(work)/'ywm_research',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy(HERE/'worker.py',work)
        jobs = [(work,token((version,'J',i)),m) for i in range(N) for m in MODES]
        random.Random(version).shuffle(jobs)
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(run,jobs))
    result = summarize(records)
    with open(sys.argv[1],'x') as out:
        json.dump(dict(commit=version,results=result,records=records),out,allow_nan=False)
    print(result)
