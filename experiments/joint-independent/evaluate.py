"""Run from the frozen repository root on Linux using python -E -S -B."""
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from ywm_research.structure import Capability

ARMS = ('fixed', 'bounded', 'joint')
LEVELS = ('simple', 'composite', 'mixed', 'nested')
DOMAINS = ('inventory', 'knowledge', 'puzzle')


def generate(key, index):
    rng = random.Random(key)
    p, q = rng.uniform(.4, 1.7), rng.uniform(.1, .6)
    names = list('klmn')
    rng.shuffle(names)

    def sample(span, shift):
        a,b,c,d = z = [rng.uniform(-span, span)+shift for _ in names]
        y = (
            p*a + q*b - d, max(c, a), math.cos(d),
            (a-p*c)*(b+q*d), (b*c+q*d)/(3+p*.2*a), math.sin(a+d)-p*b,
            (p*a*b-c+q)/(1+abs(a-d)), max(a*a, c*c)+p*d-q*b*c,
            math.cos(b*d)+p*a*c-q*abs(d),
            math.tanh(a/(2+b*b)+q*c)+p*d,
            (a+q)/(4+b)+(c*d)/(5+p*.5*a),
            math.sin(a*b-q*d)/(1+abs(b+c))+p*c
        )[index]
        return dict(zip(names,z)), y

    rows = [sample(r,s) for count,r,s in [(48,1.8,0),(24,2,.1),(32,2.8,.4)]
            for _ in range(count)]
    assert len({tuple(sorted(row.items())) for row,_ in rows}) == 104
    return rows


def assess(record, rows):
    if record['model'] is None:
        return 'missing', {}
    cap = Capability.from_json(record.pop('model'))
    cap.expr.validate(allowed_vars=set(rows[0][0]))
    if (record['trials'] > 256 or cap.expr.cost() > 64 or
            (record['nodes'] or 0) > 16384 or record['cpu'] > 5.):
        return 'limit', {}
    scale = max(1., statistics.pstdev(y for _,y in rows[:48]))
    detail = dict(content=cap.id, size=cap.expr.cost())
    for role, split in [('train',rows[:48]),('validation',rows[48:72]),('final',rows[72:])]:
        try:
            errors = [abs(cap.expr.evaluate(x)-y) for x,y in split]
            mse = statistics.fmean(e*e for e in errors)
        except (ArithmeticError, ValueError):
            return 'invalid', detail
        if not math.isfinite(mse):
            return 'invalid', detail
        detail[role] = mse
        if role == 'final':
            if max(errors) > 1e-6*scale or math.sqrt(mse) > 1e-6*scale:
                return role, detail
        elif mse > 1e-8:
            return role, detail
    return 'pass', detail


def run(job):
    work, seed, i, arm = job
    rows = generate(f'{seed}/{i}', i)
    payload = json.dumps([arm, rows[:48]])
    start = time.perf_counter()
    result = dict(seed=seed, domain=DOMAINS[i%3], level=LEVELS[i//3], arm=arm)
    try:
        proc = subprocess.run([sys.executable,'-E','-S','-B','worker.py'], cwd=work,
                              text=True, input=payload, capture_output=True, timeout=25)
        result['wall'] = time.perf_counter()-start
        if proc.returncode:
            return dict(result,status='error',code=proc.returncode,error=proc.stderr[-500:])
        record = json.loads(proc.stdout)
        status, detail = assess(record, rows)
        return dict(result, **record, **detail, status=status)
    except subprocess.TimeoutExpired:
        return dict(result,status='timeout',wall=time.perf_counter()-start)


def summarize(records):
    assert len(records) == len({(r['arm'],r['domain'],r['level'],r['seed']) for r in records}) == 720
    summary = {}
    for arm in ARMS:
        rs = [r for r in records if r['arm']==arm]
        passed = [r for r in rs if r['status']=='pass']
        summary[arm] = dict(passed=len(passed), cpu=sum(r.get('cpu',0) for r in rs),
                            wall=sum(r['wall'] for r in rs),
                            errors=sum(r['status'] in ('limit','error','timeout','missing','invalid') for r in rs),
                            **{k:sum(k in (r['domain'],r['level']) for r in passed) for k in DOMAINS+LEVELS})
    j = summary['joint']
    gain = not any(a['errors'] for a in summary.values())
    for name in ARMS[:2]:
        b = summary[name]
        gain &= (j['passed']-b['passed'] >= 24 and
                 sum(j[k]-b[k] for k in LEVELS[2:]) >= 12 and
                 all(j[k]>=b[k]-1 for k in DOMAINS+LEVELS) and
                 all(j[k]<=1.15*b[k] for k in ('cpu','wall')))
    return dict(arms=summary,net_gain=gain)


if __name__ == '__main__':
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    seeds = [hashlib.sha256(f'{commit}/D/{i}'.encode()).hexdigest()[:16] for i in range(20)]
    with tempfile.TemporaryDirectory() as work:
        shutil.copytree(ROOT/'ywm_research',Path(work)/'ywm_research',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy(HERE/'worker.py',work)
        jobs = [(work,s,i,a) for s in seeds for i in range(12) for a in ARMS]
        random.Random(commit).shuffle(jobs)
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(run,jobs))
    summary = summarize(records)
    with open(sys.argv[1],'x') as out:
        json.dump(dict(commit=commit,results=summary,records=records),out,allow_nan=False)
    print(summary)
