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


if __name__=='__main__':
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
