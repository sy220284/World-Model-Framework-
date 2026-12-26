"""J2. Confirm an isolated proposal slot without letting it rewrite the primary lineage."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

from evaluate_five import ROOT,HERE,N,run,token

MODES = ('protected','wide','reserve')


def summarize(records):
    assert len(records)==len({(r['seed'],r['mode']) for r in records})==N*len(MODES)
    arms,passed = {},{}
    for mode in MODES:
        runs = [r for r in records if r['mode']==mode]
        good = [{r['source']:r for run in runs for r in run['records'][g]['group'] if r['passed']}
                for g in range(5)]
        passed[mode] = {k:v for group in good[1:] for k,v in group.items()}
        arms[mode] = dict(each=list(map(len,good)),transfer=len(passed[mode]),
            cpu=sum(r['cpu'] for r in runs),wall=sum(r['wall'] for r in runs),
            rescued=sum(r.get('recovered',False) for r in passed[mode].values()),
            errors=sum('error' in r for r in runs))
    new = passed['reserve']
    changed = sum(any(r[k]!=new.get(src,{}).get(k) for k in ('content','trials'))
                  for src,r in passed['protected'].items())
    lost = {mode:len(passed[mode].keys()-new.keys()) for mode in MODES[:2]}
    ok = (not changed and not any(lost.values()) and not any(r['errors'] for r in arms.values())
          and len(new)>=12+max(len(passed[m]) for m in MODES[:2])
          and all(arms['reserve'][s]<=1.15*arms['wide'][s] for s in ('cpu','wall')))
    return dict(arms=arms,changed=changed,lost=lost,accepted=ok)


if __name__=='__main__':
    version = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    with tempfile.TemporaryDirectory() as work:
        shutil.copytree(ROOT/'ywm_research',Path(work)/'ywm_research',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy(HERE/'worker.py',work)
        jobs = [(work,token((version,'J2',i)),m) for i in range(N) for m in MODES]
        random.Random(version).shuffle(jobs)
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(run,jobs))
    result = summarize(records)
    with open(sys.argv[1],'x') as out:
        json.dump(dict(commit=version,results=result,records=records),out,allow_nan=False)
    print(result)
