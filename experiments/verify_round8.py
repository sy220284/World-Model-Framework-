"""Verify round 8 archives, seeded pairings, cost bounds, traceability and summaries."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/d) for d in ('graph-growth','five-generations','paired-response')]
import evaluate_graph as graph
import evaluate_five as five
import confirm_reserve as reserve
import recursive
import replay_recursive as replay
import evaluate_growth as paired


def verify_graph(rows,name,commit):
    seeds = {sha256(f'{commit}/{name.upper()}/{i}'.encode()).hexdigest()[:16]
             for i in range(graph.SEEDS)}
    assert {(r['key'],r['family'],r['arm']) for r in rows}=={
        (s,f,a) for s in seeds for f in range(15) for a in graph.ARMS}
    for r in rows:
        extra = r['tail'].get('trials',0)
        assert r['level']==graph.LEVELS[r['family']//3]
        assert 0<=extra<=(256 if r['arm']=='grow' else 0)
        assert 0<=r['trials']-extra<=(512 if r['arm']=='wide' else 256)
        assert 0<r['fit_cpu']<=r['cpu']<=6 and 0<r['wall']<=30
        assert r['nodes']<=64*r['trials'] and r['size']<=64
        if r['status']=='pass':
            assert max(r['train'],r['validation'])<=1e-8 and r['relative_max']<=1e-6
    return graph.summarize(rows)


def verify_transfer(rows,name,commit):
    module = dict(j=five,j2=reserve,j3=recursive,j3b=recursive,jr=replay)[name]
    label = dict(j3b='J3',jr='J2').get(name,name.upper())
    origin = replay.ORIGIN if module==replay else commit
    modes = ('recursive',) if module==replay else module.MODES
    seeds = {five.token((origin,label,i)) for i in range(five.N)}
    assert {(s['seed'],s['mode']) for s in rows}=={(k,m) for k in seeds for m in modes}
    for s in rows:
        assert 0<s['cpu']<=30 and 0<s['wall']<=90 and len(s['records'])==5
        for g,batch in enumerate(s['records']):
            assert len(batch['group'])==10
            for i,r in enumerate(batch['group']):
                assert r['source']==five.token((s['seed'],g,i))
                assert r['nodes']<=64*r['trials']
                assert r['trials']<=(65 if s['mode'] in ('wide','reserve','recursive') else 64)
                if s['mode'] in ('reserve','recursive'):
                    assert r['extra']<=1 and r['trials']-r['extra']<=64 and r['columns']<=192
                    if r['recovered']:
                        assert r['extra']==1
                if r['passed']:
                    assert r['verified'] and r['error']<=1e-6
    return module.summarize(rows)


def verify_paired(rows,commit):
    assert {(r['key'],r['domain'],r['kind'],r['arm']) for r in rows}=={
        (f'{commit}/K/{i}/{d}/{k}',d,k,a) for i in range(paired.N) for d in paired.DOMAINS
        for k in paired.TYPES for a in ('base','grow')}
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert a['key']==b['key'] and a['worlds']==b['worlds'] and len(set(a['worlds']))==3
        assert a['tested']==b['tested']==15 and a['cpu']>0 and b['cpu']>0
    return paired.summarize(rows)


def main():
    manifest = json.loads((ROOT/'round8-checksums.json').read_bytes())
    assert set(manifest)=={'i','i2','j','j2','j3','j3b','jr','k'}
    repeated = {}
    for name,(commit,checksum) in manifest.items():
        folder = dict(i='graph-growth',j='five-generations',k='paired-response')[name[0]]
        raw = (ROOT/folder/f'records-{name}.json.gz').read_bytes()
        if sha256(raw).hexdigest()!=checksum:
            raise ValueError('changed archive '+name)
        report = json.loads(gzip.decompress(raw))
        assert report['commit']==commit
        rows = report['records']
        if name=='k':
            result = verify_paired(rows,commit)
        elif name.startswith('i'):
            result = verify_graph(rows,name,commit)
        else:
            result = verify_transfer(rows,name,commit)
            if name in ('j3','j3b'):
                repeated[name] = {(s['seed'],s['mode']):s['records'] for s in rows}
        assert result==report['results']
        print(name,result)
    assert repeated['j3']==repeated['j3b']


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    main()
