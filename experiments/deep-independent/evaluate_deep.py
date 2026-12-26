"""F. Keep the D worker boundary. Only the parent has mechanisms and held labels."""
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
sys.path.insert(0, str(HERE.parent/'joint-independent'))
import evaluate as harness

ARMS = ('nested','deep')
LEVELS = ('control','hidden','deep','frontier')


def generate(key,index):
    rng = random.Random(key)
    p,q,h = rng.uniform(.68,1.15), rng.uniform(.18,.77), rng.uniform(.4,1.4)
    names = list('jktu')
    rng.shuffle(names)

    def sample(span,shift):
        a,b,c,d = z = [rng.uniform(-span,span)+shift for _ in names]
        y = (
            (a+b*p)*(d-q*c), (a*h-c*b)/(3+p*d), math.cos(a-c)+q*d,
            math.tanh(a*d+q*c)-h*b, p*math.cos(a*b-q*d)+h*c,
            h*math.sin(b/(1+c*c)-q*d)+p*a,
            h*math.sin(p*b*c+q*a)/(1+abs(d))+q*b,
            math.cos(p*b*d-q*a*c)+h*d,
            p*math.tanh((a*d-q*b)/(1+c*c))+h*c,
            math.sin(q*c+a*d)/(1+p*b*b)+h*a,
            math.sin(a+b*c)+math.cos(d-q*b),
            math.tanh(p*c+math.sin(b*d))/(2+abs(a))+q*d
        )[index]
        return dict(zip(names,z)),y

    rows = [sample(r,s) for count,r,s in [(48,1.65,0),(24,1.9,.05),(32,2.65,-.27)]
            for _ in range(count)]
    assert len({tuple(sorted(row.items())) for row,_ in rows}) == 104
    return rows


def summarize(records):
    expected = len(ARMS)*len(LEVELS)*len(harness.DOMAINS)*20
    assert len(records)==len({(r['arm'],r['domain'],r['level'],r['seed']) for r in records})==expected
    table = {}
    for arm in ARMS:
        pool = [r for r in records if r['arm']==arm]
        good = [r for r in pool if r['status']=='pass']
        table[arm] = dict(cpu=sum(r.get('cpu',0) for r in pool),wall=sum(r['wall'] for r in pool),
            fit_cpu=sum(r.get('fit_cpu',0) for r in pool),
            errors=sum(r['status'] not in ('train','validation','final','pass') for r in pool),
            passed=len(good),**{k:sum(r['level']==k for r in good) for k in LEVELS},
            **{d:sum(r['domain']==d for r in good) for d in harness.DOMAINS},
            **{'deep_'+d:sum(r['level']=='deep' and r['domain']==d for r in good)
               for d in harness.DOMAINS})
    a,b = table['nested'],table['deep']
    passed = (not (a['errors'] or b['errors']) and b['passed']-a['passed'] >= 24
              and b['deep']-a['deep'] >= 24
              and all(b['deep_'+k]>=a['deep_'+k]+4 for k in harness.DOMAINS)
              and all(b[k]>=a[k]-1 for k in LEVELS+harness.DOMAINS)
              and all(b[k]<=1.15*a[k] for k in ('cpu','wall','fit_cpu')))
    return dict(arms=table,net_gain=passed)


if __name__ == '__main__':
    harness.generate = generate
    harness.LEVELS = LEVELS
    version = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    seeds = [hashlib.sha256(f'{version}/F/{i}'.encode()).hexdigest()[:16] for i in range(20)]
    with tempfile.TemporaryDirectory() as work:
        shutil.copytree(ROOT/'ywm_research',Path(work)/'ywm_research',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy(HERE/'worker.py',work)
        jobs = [(work,s,i,a) for s in seeds for i in range(12) for a in ARMS]
        random.Random(version).shuffle(jobs)
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(harness.run,jobs))
    summary = summarize(records)
    with open(sys.argv[1],'x') as out:
        json.dump(dict(commit=version,results=summary,records=records),out,allow_nan=False)
    print(summary)
