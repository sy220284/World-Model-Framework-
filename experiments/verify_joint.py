"""Check archived pairings and counts offline. Does not rerun training."""
from pathlib import Path
from hashlib import sha256
import gzip
import sys
import json
from collections import Counter

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'joint-independent'), str(ROOT/'nested-independent')]
import evaluate
import evaluate_nested

FILES = {
    'joint-independent':'004fbb5ee9c1abc04f27015546f08bdc597fe5de0c3b479cf192e18e45ac36c1',
    'nested-independent':'b84f009888242df300f1af623d1e1da8aa4497d5751d4736bd89f44ae89bf948',
    'joint-transfer':'0026418e33b2dc084990b02ba71a4997f19f499578b78fcb25c050a13a39ce61',
}


def read(key):
    raw = (ROOT/key/'records.json.gz').read_bytes()
    if sha256(raw).hexdigest()!=FILES[key]:
        raise ValueError(f'archive changed: {key}')
    return json.loads(gzip.decompress(raw))


def verify(key,letter,commit,runner):
    payload = read(key)
    assert payload['commit']==commit
    records = payload['records']
    seeds = {sha256(f'{commit}/{letter}/{i}'.encode()).hexdigest()[:16] for i in range(20)}
    expected = {(s,a,l,d) for s in seeds for a in runner.ARMS
                for l in runner.LEVELS for d in evaluate.DOMAINS}
    assert {(r['seed'],r['arm'],r['level'],r['domain']) for r in records} == expected
    for r in records:
        assert r['trials']<=256 and r['size']<=64 and (r['nodes'] or 0)<=16384
        assert 0<r['cpu']<=5 and 0<r['wall']<=25
        if r['status']=='pass':
            assert max(r['train'],r['validation'])<=1e-8
        else:
            assert r['status']=='train' and r['train']>1e-8
    result = runner.summarize(records)
    assert result == payload['results']
    print(letter,result)


def verify_transfer():
    data = read('joint-transfer')
    assert len(data['transfer'])==48 and len(data['active'])==72
    totals = Counter()
    for run in data['transfer']:
        rows = run['rows']
        assert len(rows)==len({r['source'] for r in rows})==9
        old = set(rows[0]['library'])
        for r in rows:
            assert r['trials']<=64 and r['nodes']<=4096
            if r['passed']:
                assert r['verified']
                totals[run['mode'],r['generation']] += 1
                if r['generation']==2:
                    assert set(r['matched_parents'])-old
    assert all(r['spent']==48 and not r['violations'] for r in data['active'])
    print('transfer',dict(totals))
    for arm in ('random-random','value-random'):
        rows = [r for r in data['active'] if r['arm']==arm]
        print(arm,sum(r['confirmed'] for r in rows),sum(r['eligible'] for r in rows))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    verify('joint-independent','D','35a6428651f73fbbf19b4019356d0d451179b7a7',evaluate)
    verify('nested-independent','E','d9a30dc6fb2bf8729bc34d3e8175a668af9e52b3',evaluate_nested)
    verify_transfer()
