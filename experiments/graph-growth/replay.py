"""Reconstruct old F and I tasks, fit on training only and compare immutable records."""
from collections import Counter
from multiprocessing import Pool
import gzip
import json
import statistics
import sys

import evaluate_graph as graph
sys.path.insert(0,str(graph.HERE.parent/'deep-independent'))
import evaluate_deep as deep
from ywm_research.bounded_structure import fit_structure


def run(record):
    old = record['arm']=='deep'
    if old:
        i = deep.LEVELS.index(record['level'])*3+deep.harness.DOMAINS.index(record['domain'])
        rows = deep.generate(record['seed']+'/'+str(i),i)
    else:
        rows = graph.generate(record['key'],record['family'])
    x,y = zip(*rows[:48])
    fit = fit_structure(x,y,budget=256,joint=True,nested=True,deep=True,growth_budget=256)
    cap = fit.capability
    prior = record['status']=='pass'
    if prior or not old:
        assert cap.id==record['content'] and fit.trials==record['trials']
    if not old:
        assert fit.node_row_cost==record['node_rows']
    errors = [abs(cap.expr.evaluate(x)-y) for x,y in rows[48:]]
    passed = (fit.train_loss<=1e-8 and statistics.fmean(e*e for e in errors[:24])<=1e-8
              and max(errors[24:])<=max(1.,statistics.pstdev(y))*1e-6)
    assert passed or not prior
    if not old:
        assert prior==passed
    return 'F' if old else 'I',prior,passed


if __name__=='__main__':
    records = []
    for path,arm in [(graph.HERE.parent/'deep-independent'/'records-f.json.gz','deep'),
                     (graph.HERE/'records-i.json.gz','grow')]:
        with gzip.open(path) as f:
            records.extend(r for r in json.load(f)['records'] if r['arm']==arm)
    assert len(records)==480
    with Pool(4) as pool:
        print(Counter(pool.map(run,records,chunksize=1)))
