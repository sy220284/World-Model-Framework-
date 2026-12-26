"""Paired task generator and scoring using the frozen D process harness."""
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'joint-independent'))
import evaluate as harness

ARMS = ('joint','nested')
LEVELS = ('control','hidden','challenge')


def generate(key,index):
    rng = random.Random(key)
    p,q,h = rng.uniform(.2,.9),rng.uniform(-1.5,-.25),rng.uniform(.12,.8)
    names = list('uvwx')
    rng.shuffle(names)

    def sample(span,shift):
        a,b,c,d = z = [rng.uniform(-span,span)+shift for _ in names]
        y = (
            (a+b)*c+q*d, (a*c-p)/(3+h*b), q*abs(b-c)+d*a,
            p*math.cos(c*d+h*b)+q*a, math.tanh(a/(1+c*c)-h*b)+p*d,
            math.sin(b*d-h*a)-p*c+q,
            p*math.sin(a*b+h*c)/(1+d*d), math.cos(q*a*c+b*d)+h*c,
            math.tanh((c*d+h*b)/(1+a*a))+q*d
        )[index]
        return dict(zip(names,z)),y

    rows = [sample(r,s) for count,r,s in [(48,1.6,0),(24,1.9,-.1),(32,2.7,.35)]
            for _ in range(count)]
    assert len({tuple(sorted(row.items())) for row,_ in rows}) == 104
    return rows


def summarize(records):
    assert len(records)==len({(r['arm'],r['domain'],r['level'],r['seed']) for r in records})==360
    table = {}
    for arm in ARMS:
        pool = [r for r in records if r['arm']==arm]
        good = [r for r in pool if r['status']=='pass']
        table[arm] = dict(cpu=sum(r.get('cpu',0) for r in pool),wall=sum(r['wall'] for r in pool),
            errors=sum(r['status'] not in ('train','validation','final','pass') for r in pool),
            passed=len(good),**{k:sum(r['level']==k for r in good) for k in LEVELS},
            **{d:sum(r['level']=='hidden' and r['domain']==d for r in good) for d in harness.DOMAINS})
    a,b = table['joint'],table['nested']
    passed = (not (a['errors'] or b['errors']) and b['passed']-a['passed'] >= 18
              and all(b[k]>=a[k]+5 for k in harness.DOMAINS)
              and all(b[k]>=a[k]-1 for k in LEVELS)
              and all(b[k]<=1.15*a[k] for k in ('cpu','wall')))
    return dict(arms=table,net_gain=passed)


if __name__ == '__main__':
    harness.generate = generate
    harness.LEVELS = LEVELS
    version = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    seeds = [hashlib.sha256(f'{version}/E/{i}'.encode()).hexdigest()[:16] for i in range(20)]
    with tempfile.TemporaryDirectory() as work:
        shutil.copytree(ROOT/'ywm_research',Path(work)/'ywm_research',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy(HERE/'worker.py',work)
        jobs = [(work,s,i,a) for s in seeds for i in range(9) for a in ARMS]
        random.Random(version).shuffle(jobs)
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(harness.run,jobs))
    summary = summarize(records)
    with open(sys.argv[1],'x') as out:
        json.dump(dict(commit=version,results=summary,records=records),out,allow_nan=False)
    print(summary)
