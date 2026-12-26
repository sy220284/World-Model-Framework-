"""Round I. Run at the frozen commit, with a new output path."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from ywm_research.structure import Capability

ARMS = ('base','wide','grow')
LEVELS = ('control','gain','split','stack','outside')
SEEDS = 16


def generate(key,family):
    rng = random.Random(f'{key}/{family}')
    names = list('hijk')
    rng.shuffle(names)
    p,q,t = rng.uniform(.32,1.4),rng.uniform(.2,.8),rng.uniform(.45,1.5)
    def point(span):
        a,b,c,d = xs = [rng.uniform(-span,span) for _ in range(4)]
        y = (
            p*a*b-q*c+d, math.sin(a*d+q*b)+t*c, math.cos(p*a*b-q*c*d)+t*b,
            t*math.sin(a*c+q*b)/(1+p*d*d)+c,
            math.cos(c*d-q*b)/(1+t*abs(a))-p*d,
            math.tanh(c*b+q*d)/(1+t*a*a)+p*b,
            math.cos(a-q*c)+p*math.sin(d+a*b),
            math.sin(a*b-d)+t*math.tanh(c+q*b),
            p*math.cos(d*b+q*c)+t*math.sin(a-c),
            math.tanh(math.sin(a*c)-q*d)/(1+p*abs(b))+a,
            p*math.sin(math.cos(b*d)+q*a)+c,
            t*math.cos(math.tanh(b*c)+q*d)/(1+p*a*a)+b,
            math.sin(a*b+q*c)/(1+t*abs(d+b))+math.cos(d*c),
            math.tanh(a/(2+math.cos(b))+p*c*d),
            math.sin(a*b+q*c)+math.tanh(c*d-q*a)+math.cos(b+d)
        )[family]
        return dict(zip(names,xs)),y
    rows = [point(span) for n,span in ((48,1.7),(24,2.1),(32,2.65)) for _ in range(n)]
    assert len({tuple(x.values()) for x,y in rows})==104
    return rows


def run(job):
    work,key,family,arm = job
    rows = generate(key,family)
    rec = dict(key=key,family=family,level=LEVELS[family//3],arm=arm,status='error')
    start = time.perf_counter()
    try:
        proc = subprocess.run([sys.executable,'-E','-S','-B','worker.py'],cwd=work,text=True,
            input=json.dumps([arm,rows[:48]]),capture_output=True,timeout=30,check=True)
        rec['wall'] = time.perf_counter()-start
        report = json.loads(proc.stdout)
        model = Capability.from_json(report.pop('model'))
        rec.update(report,content=model.id,size=model.expr.cost())
        model.expr.validate(allowed_vars=set(rows[0][0]))
        extra = rec['tail'].get('trials',0)
        if (rec['trials']-extra>(512 if arm=='wide' else 256) or extra>(256 if arm=='grow' else 0)
                or rec['nodes']>64*rec['trials'] or rec['size']>64 or rec['cpu']>6 or rec['wall']>30):
            return dict(rec,status='limit')
        scale = max(1.,statistics.pstdev(y for x,y in rows[:48]))
        for role,split in [('train',rows[:48]),('validation',rows[48:72]),('final',rows[72:])]:
            errors = [abs(model.expr.evaluate(x)-y) for x,y in split]
            mse = statistics.fmean(e*e for e in errors)
            if not math.isfinite(mse):
                return dict(rec,status='invalid')
            rec[role] = mse
            if role=='final':
                rec['relative_max'] = max(errors)/scale
                if rec['relative_max']>1e-6 or math.sqrt(mse)/scale>1e-6:
                    return dict(rec,status=role)
            elif mse>1e-8:
                return dict(rec,status=role)
        return dict(rec,status='pass')
    except (subprocess.SubprocessError,ValueError,ArithmeticError) as exc:
        return dict(rec,error=str(exc)[:240],wall=time.perf_counter()-start)


def summarize(rows):
    arms = {}
    by_arm = {}
    for arm in ARMS:
        group = [r for r in rows if r['arm']==arm]
        by_arm[arm] = {(r['key'],r['family']):r for r in group}
        assert len(group)==len(by_arm[arm])==SEEDS*15
        good = [r for r in group if r['status']=='pass']
        arms[arm] = dict(passed=len(good),errors=sum(r['status'] not in
                          ('train','validation','final','pass') for r in group),
                          **{s:sum(r.get(s,0) for r in group) for s in ('cpu','wall','fit_cpu')},
                          **{s:sum(r['level']==s for r in good) for s in LEVELS})
    growth = by_arm['grow']
    def lost(arm):
        return sum(r['status']=='pass' and growth[k]['status']!='pass'
                   for k,r in by_arm[arm].items())
    changes = sum(r['status']=='pass' and any(r[s]!=growth[k].get(s) for s in ('content','trials'))
                  for k,r in by_arm['base'].items())
    new,wide = arms['grow'],arms['wide']
    passed = (not any(r['errors'] for r in arms.values()) and not changes
              and not lost('base') and not lost('wide') and new['passed']>=wide['passed']+24
              and all(new[s]>=wide[s]+6 for s in ('gain','split','stack'))
              and all(new[s]<=1.15*wide[s] for s in ('cpu','wall','fit_cpu')))
    return dict(arms=arms,changed=changes,lost_base=lost('base'),lost_wide=lost('wide'),net_gain=passed)


if __name__=='__main__':
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    seeds = [sha256(f'{commit}/I2/{i}'.encode()).hexdigest()[:16] for i in range(SEEDS)]
    with tempfile.TemporaryDirectory() as work:
        shutil.copytree(ROOT/'ywm_research',Path(work)/'ywm_research',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy(HERE/'worker.py',work)
        jobs = [(work,s,i,a) for s in seeds for i in range(15) for a in ARMS]
        random.Random(commit).shuffle(jobs)
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(run,jobs))
    result = summarize(rows)
    with open(sys.argv[1],'x') as out:
        json.dump(dict(commit=commit,results=result,records=rows),out,allow_nan=False)
    print(result)
