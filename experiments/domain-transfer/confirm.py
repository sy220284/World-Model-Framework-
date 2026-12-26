"""G2 uses new seeds. No G records are used in this run."""
from concurrent.futures import ThreadPoolExecutor
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evaluate_transfer as g

MODES = ('cold','screened','protected','guided')


def summarize(records):
    assert len(records)==len({(r['mode'],r['key']) for r in records})==80
    table, passed = {},{}
    for mode in MODES:
        runs = [r for r in records if r['mode']==mode]
        rows = [x for r in runs for x in r['records'] if x['generation']]
        assert len(rows)==len({r['source'] for r in rows})==400
        passed[mode] = {r['source'] for r in rows if r['passed']}
        table[mode] = dict(passed=len(passed[mode]),cpu=sum(r['cpu'] for r in runs),
            wall=sum(r['wall'] for r in runs),errors=sum('error' in r for r in runs),
            linked=sum(r['passed'] and bool(r['parent_domains']) for r in rows),
            each={d:sum(r['passed'] and r.get('domain')==d for r in rows) for d in g.SCHEMAS})
    def compare(first,second,delta):
        a,b = table[first],table[second]
        wins = len(passed[second]-passed[first])
        losses = len(passed[first]-passed[second])
        return dict(wins=wins,losses=losses,accepted=(
            wins-losses>=delta and not (a['errors'] or b['errors'])
            and all(b['each'][d]>=a['each'][d] for d in g.SCHEMAS)
            and all(b[k]<=a[k]*1.15 for k in ('cpu','wall'))))
    return dict(arms=table,transfer=compare('cold','protected',20),
                policy=compare('protected','guided',10))


if __name__=='__main__':
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=g.ROOT,text=True).strip()
    with tempfile.TemporaryDirectory() as work:
        shutil.copytree(g.ROOT/'ywm_research',Path(work)/'ywm_research',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy(HERE/'worker.py',work)
        jobs = [(work,g.digest((commit,'G2',i)),m) for i in range(20) for m in MODES]
        random.Random(commit).shuffle(jobs)
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(g.run,jobs))
    result = summarize(records)
    with open(sys.argv[1],'x') as out:
        json.dump(dict(commit=commit,results=result,records=records),out,allow_nan=False)
    print(result)
