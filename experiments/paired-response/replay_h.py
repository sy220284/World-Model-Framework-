"""Retrospective comparison only. Use the prior H simulator and immutable keys."""
import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import evaluate_paired as h


def run(row):
    worlds,x,a,b,ratio = h.make(row['key'],row['domain'],row['kind'])
    primary = h.discover_interventions(*worlds)
    grown = h.discover_interventions(*worlds,grow=True)
    assert row['worlds']==primary['worlds']==grown['worlds']
    assert row['hits']==primary['confirmed'] and not row['false']
    assert all(r in grown['responses'] for r in primary['responses'] if r['confirmed'])
    if row['kind']=='outside':
        hit, = [r for r in grown['responses'] if r['confirmed']]
        assert hit['changed']==x and {hit['left'],hit['right']}=={a,b}
        assert abs(hit['ratio']-(ratio if hit['left']==a else 1/ratio))<1e-7
    else:
        assert grown['confirmed']==primary['confirmed']
    return primary['confirmed'],grown['confirmed']


if __name__=='__main__':
    with gzip.open(Path(__file__).with_name('records-h.json.gz')) as f:
        rows = [r for r in json.load(f)['records'] if r['arm']=='weighted']
    assert len(rows)==300
    with Pool(4) as pool:
        print('H replay',tuple(map(sum,zip(*pool.map(run,rows,chunksize=1)))))
