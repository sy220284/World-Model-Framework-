"""Post-hoc retention probe. Replay J2 inputs under J3, no threshold tuning."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

from evaluate_five import ROOT,HERE,N,run,token

ORIGIN = '2925b3b9a910ddde63e90885bd3f61fbe3ccc75d'


def summarize(records):
    assert len(records)==N
    with gzip.open(HERE/'records-j2.json.gz') as f:
        history = json.load(f)
    assert history['commit']==ORIGIN
    prior = {s['seed']:s for s in history['records'] if s['mode']=='reserve'}
    assert len(prior)==N and set(prior)=={s['seed'] for s in records}
    wins = losses = changed = 0
    for run_now in records:
        run_then = prior[run_now['seed']]
        assert 'error' not in run_now and len(run_now['records'])==5
        for i,(old,new) in enumerate(zip(run_then['records'],run_now['records'],strict=True)):
            for a,b in zip(old['group'],new['group'],strict=True):
                assert a['source']==b['source']
                if i:
                    wins += b['passed'] and not a['passed']
                    losses += a['passed'] and not b['passed']
                    changed += a['passed'] and a['content']!=b.get('content')
    return dict(wins=wins,losses=losses,changed=changed)


# A paired rerun uses the historical commit only in an isolated evaluation
# directory. There is a single active implementation in ywm_research.
BASE = 'fa603906c2f838aa36616915f4348c55e050a757'
ARMS = ('baseline','history_only','selector_only','combined')


def _seeds(series='cross-epoch-confirmation'):
    return [token((BASE,series,i)) for i in range(N)]


def paired_summary(records, series="cross-epoch-confirmation"):
    from evaluate_five import task
    runs = {(r['mode'],r['seed']):r for r in records}
    assert len(records)==len(runs)==len(ARMS)*N
    passed, verified_wins, results = {}, set(), {}
    for arm in ARMS:
        passed[arm] = {}
        times = [0.,0.]
        each = [0]*5
        for seed in _seeds(series):
            report = runs[arm,seed]
            assert 'error' not in report and len(report['records'])==5
            assert 0<report['cpu']<=30 and 0<report['wall']<=90
            times[0] += report['cpu']
            times[1] += report['wall']
            previous, past = {}, {}
            for turn, batch in enumerate(report['records']):
                assert len(batch['group'])==10
                for j,r in enumerate(batch['group']):
                    name,family,_ = task(seed,turn,j,'train')
                    assert name==r['source'] and name not in past
                    assert 0<=r['extra']<=1 and 0<=r['trials']-r['extra']<=64
                    assert r['nodes']<=64*r['trials'] and r['columns']<=192
                    assert not r['passed'] or (r['verified'] and r['error']<=1e-6)
                    for parent in r['donors']:
                        sources = previous[parent]
                        assert all(past[k][0]<turn and past[k][2]['verified'] for k in sources)
                        assert len({past[k][1] for k in sources})>=2
                        if parent in r['shared']:
                            assert len({past[k][0] for k in sources})>=2
                    if r['passed']:
                        each[turn] += 1
                        if turn:
                            passed[arm][name] = (r['content'],r['trials'])
                        if (arm=='combined' and r['recovered'] and r['donors'] and
                            all(past[k][2]['passed'] for p in r['donors'] for k in previous[p])):
                            verified_wins.add(name)
                    past[name] = turn,family,r
                previous = batch['sources']
        results[arm] = dict(each=each,transfer=len(passed[arm]),cpu=times[0],wall=times[1])
    old,new = passed['baseline'],passed['combined']
    wins = new.keys()-old.keys()
    changed = sum(old[k]!=new[k] for k in new.keys()&old.keys())
    lost = old.keys()-new.keys()
    linked = len(wins & verified_wins)
    accepted = (linked>=12 and not lost and not changed and
                all(results['combined'][k]<=1.15*results['baseline'][k] for k in ('cpu','wall')))
    return dict(arms=results,wins=len(wins),linked=linked,lost=len(lost),changed=changed,
                accepted=accepted)


def paired(path, series="cross-epoch-confirmation"):
    from hashlib import sha256
    from io import BytesIO
    import tarfile
    if not __debug__:
        raise RuntimeError('enable assertions')
    with tempfile.TemporaryDirectory() as work:
        base = Path(work)/'base'
        candidate = Path(work)/'candidate'
        data = subprocess.check_output(['git','archive',BASE,'ywm_research'],cwd=ROOT)
        with tarfile.open(fileobj=BytesIO(data)) as archive:
            archive.extractall(base,filter='data')
        shutil.copytree(ROOT/'ywm_research',candidate/'ywm_research',
                        ignore=shutil.ignore_patterns('__pycache__'))
        for root in (base,candidate):
            shutil.copy(HERE/'worker.py',root)
        files = sorted((candidate/'ywm_research').glob('*.py'))
        files += [HERE/name for name in ('replay_recursive.py','worker.py','evaluate_five.py')]
        frozen = {p.name:sha256(p.read_bytes()).hexdigest() for p in files}
        def evaluate(job):
            arm,seed = job
            root = base if arm=='baseline' else candidate
            record = run((root,seed,'recursive'),audit=arm)
            record['mode'] = arm
            return record
        jobs = [(arm,seed) for seed in _seeds(series) for arm in ARMS]
        random.Random(BASE).shuffle(jobs)
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(evaluate,jobs))
        assert frozen=={p.name:sha256(p.read_bytes()).hexdigest() for p in files}
    results = paired_summary(records,series)
    with gzip.open(path,'xt') as out:
        json.dump(dict(base=BASE,series=series,files=frozen,results=results,records=records),out,allow_nan=False)
    print(results)


if __name__=='__main__':
    if sys.argv[1]=='--paired':
        paired(sys.argv[2],*sys.argv[3:])
        sys.exit(0)
    if sys.argv[1]=='--verify':
        with gzip.open(sys.argv[2]) as data:
            report = json.load(data)
        if not __debug__ or report['base']!=BASE or paired_summary(report['records'],report.get('series','cross-epoch-confirmation'))!=report['results']:
            raise ValueError("invalid paired report")
        print(report['results'])
        sys.exit(0)
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    with tempfile.TemporaryDirectory() as work:
        shutil.copytree(ROOT/'ywm_research',Path(work)/'ywm_research',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy(HERE/'worker.py',work)
        jobs = [(work,token((ORIGIN,'J2',i)),'recursive') for i in range(N)]
        random.Random(ORIGIN).shuffle(jobs)
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(run,jobs))
    results = summarize(records)
    with open(sys.argv[1],'x') as out:
        json.dump(dict(commit=commit,results=results,records=records),out,allow_nan=False)
    print(results)
