"""Independent task draws. No target generator consumes a source tree."""
import json
import math
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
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

MODES = ('cold','static','screened','adaptive')
SCHEMAS = {'inventory':'ab','knowledge':'ijk','puzzle':'uv'}


def digest(value):
    return sha256(str(value).encode()).hexdigest()[:20]


def task(key,domain,index,role):
    identity = digest((key,domain,index))
    rng = random.Random(identity)
    names = list(SCHEMAS[domain])
    rng.shuffle(names)
    base = rng.randrange(4)
    # Independently draw shallow and composite mechanisms within every domain.
    extension = rng.choices(range(6),weights={
        'inventory':[6,3,2,1,1,1], 'knowledge':[5,4,1,2,1,1],
        'puzzle':[4,4,2,1,2,1]}[domain])[0]
    readout = rng.randrange(4)
    family = digest((base,extension,readout))
    gain = rng.uniform(.15,.88)
    scale = {'inventory':1.3,'knowledge':1.7,'puzzle':2.1}[domain]
    rng = random.Random(digest((identity,role)))
    def sample():
        bound = scale*(1.35 if role=='final' else 1.)
        x = [rng.uniform(-bound,bound) for _ in names]
        a,b = x[:2]
        f = (math.cos(a+b),math.sin(a*b),abs(a-b),max(a*a,b*b))[base]
        y = (f,f*a,math.sin(f),math.cos(f),math.tanh(f),abs(f))[extension]
        return dict(zip(names,x)), y+gain*(a,b*b,a*b,x[-1])[readout]
    return identity,family,[sample() for _ in range({'train':32,'validation':12,'final':24}[role])]


def batch(key):
    domains = list(SCHEMAS)
    random.Random(key).shuffle(domains)
    for domain in domains:
        tasks = []
        for i in range(10):
            name,family,train = task(key,domain,i,'train')
            valid = task(key,domain,i,'validation')[2]
            tasks.append((name,family,train,valid))
        yield domain,dict.fromkeys(SCHEMAS[domain],'1'),tasks


def run(job):
    root,key,mode = job
    data = list(batch(key))
    payload = json.dumps([mode,data])
    start = time.perf_counter()
    try:
        result = subprocess.run([sys.executable,'-E','-S','-B','worker.py'],cwd=root,
                                input=payload,text=True,capture_output=True,timeout=90)
        wall = time.perf_counter()-start
        if result.returncode:
            raise ValueError(result.stderr[-400:] or str(result.returncode))
        record = json.loads(result.stdout)
        assert len(record['records'])==30 and record['cpu']<=30
        available = set()
        for i,(domain,schema,tasks) in enumerate(data):
            for j,(name,_,train,valid) in enumerate(tasks):
                row = record['records'][10*i+j]
                assert (row['domain'],row['generation'],row['source'])==(domain,i,name)
                assert row['trials']<=64 and row['nodes']<=4096
                assert set(row['parent_domains']) <= available
                final = task(key,domain,j,'final')[2]
                assert len({tuple(sorted(x.items())) for x,y in train+valid+final})==68
                model = row.pop('model')
                row['passed'] = False
                if not model:
                    continue
                cap = Capability.from_json(model)
                cap.expr.validate(allowed_vars=set(schema))
                assert cap.expr.size()<=64
                row['content'] = cap.id
                if row['verified']:
                    try:
                        err = max(abs(cap.expr.evaluate(x)-y) for x,y in final)
                        row['max_error'] = err
                        row['passed'] = err<=1e-6
                    except (ArithmeticError,ValueError):
                        row['invalid'] = True
            available.add(domain)
        return dict(**record,key=key,mode=mode,wall=wall)
    except (ValueError,AssertionError,subprocess.TimeoutExpired) as exc:
        return dict(key=key,mode=mode,error=str(exc),cpu=30,wall=time.perf_counter()-start,
                    records=[dict(source=t[0],generation=i,passed=False,parent_domains=[])
                             for i,(_,_,ts) in enumerate(data) for t in ts])


def summarize(records):
    assert len(records)==len({(r['mode'],r['key']) for r in records})==64
    table = {}
    passed = {}
    for m in MODES:
        runs = [r for r in records if r['mode']==m]
        rows = [x for r in runs for x in r['records'] if x['generation']]
        assert len(rows)==len({r['source'] for r in rows})==320
        passed[m] = {r['source'] for r in rows if r['passed']}
        table[m] = dict(passed=len(passed[m]),cpu=sum(r['cpu'] for r in runs),
                        wall=sum(r['wall'] for r in runs),errors=sum('error' in r for r in runs),
                        linked=sum(r['passed'] and bool(r['parent_domains']) for r in rows),
                        each=[sum(r['passed'] and r['generation']==i for r in rows) for i in (1,2)])
    def comparison(mode,threshold):
        a,b = table[mode],table['adaptive']
        wins = len(passed['adaptive']-passed[mode])
        losses = len(passed[mode]-passed['adaptive'])
        return dict(wins=wins,losses=losses,accepted=(
            wins-losses>=threshold and not (a['errors'] or b['errors']) and
            (mode!='cold' or all(y>=x for x,y in zip(a['each'],b['each']))) and
            all(b[k]<=a[k]*1.15 for k in ('cpu','wall'))))
    return dict(arms=table,transfer=comparison('cold',16),policy=comparison('screened',8))


if __name__=='__main__':
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    with tempfile.TemporaryDirectory() as work:
        shutil.copytree(ROOT/'ywm_research',Path(work)/'ywm_research',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy(HERE/'worker.py',work)
        jobs = [(work,digest((commit,'G',i)),m) for i in range(16) for m in MODES]
        random.Random(commit).shuffle(jobs)
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(run,jobs))
    result = summarize(records)
    with open(sys.argv[1],'x') as out:
        json.dump(dict(commit=commit,results=result,records=records),out,allow_nan=False)
    print(result)
