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


def verify_cross_epoch():
    """Check both frozen timings, the earlier successful programs and the shifted sample."""
    folder = ROOT/'five-generations'
    raw = (folder/'records-cross-epoch.json.gz').read_bytes()
    assert sha256(raw).hexdigest()=='e01614018ad43d0893f60b36ef2c7a535fcf6d443feb189fa85178f6caa56f3d'
    data = json.loads(gzip.decompress(raw))
    assert data['base']==replay.BASE
    assert replay.paired_summary(data['records'])==data['results']
    assert data['results']['accepted']
    repeated = []
    for r,(mode,seed,cpu,wall) in zip(data['records'],data['repeat']['times'],strict=True):
        assert (r['mode'],r['seed'])==(mode,seed)
        repeated.append(dict(r,cpu=cpu,wall=wall))
    assert replay.paired_summary(repeated)==data['repeat']['results']
    assert data['repeat']['results']['accepted']

    def successes(rows, seeds):
        assert len(rows)==len(seeds)==five.N and {r['seed'] for r in rows}==seeds
        result = {}
        for session in rows:
            assert 0<session['cpu']<=30 and 0<session['wall']<=90
            assert len(session['records'])==5
            for g,batch in enumerate(session['records']):
                assert len(batch['group'])==10
                for j,r in enumerate(batch['group']):
                    k = five.token((session['seed'],g,j))
                    assert r['source']==k and r['columns']<=192
                    assert 0<=r['extra']<=1 and r['trials']-r['extra']<=64
                    assert r['nodes']<=64*r['trials']
                    if g and r['passed']:
                        assert r['verified'] and r['error']<=1e-6
                        result[k] = (r['content'],r['trials'])
        return result

    for name,rows in data['retention'].items():
        with gzip.open(folder/f'records-{name}.json.gz') as f:
            previous = [r for r in json.load(f)['records'] if r['mode']=='recursive']
        seeds = {r['seed'] for r in previous}
        old,new = successes(previous,seeds),successes(rows,seeds)
        assert old.items()<=new.items()
        print('retention',name,len(old),len(new))
    seeds = {five.token((replay.BASE,'selector-free',i)) for i in range(five.N)}
    old,new = [successes([r for r in data['shifted'] if r['arm']==arm],seeds) for arm in (0,1)]
    assert old.items()<=new.items()
    print('selector-free',len(old),len(new))
    def restore(report, original):
        for item,parent in zip(report['records'],original,strict=True):
            assert (item['mode'],item['seed'])==(parent['mode'],parent['seed'])
            item.setdefault('records',parent['records'])
        assert replay.paired_summary(report['records'])==report['results']
        return report['records']

    optimized = restore(data['optimized'],data['records'])
    prior = restore(data['pre_optimization'],optimized)
    assert not data['pre_optimization']['results']['accepted']
    assert [s['records'] for s in prior]==[s['records'] for s in optimized]
    assert data['optimized']['results']['accepted']
    fresh = data['independent']
    assert fresh['series']=='cross-epoch-vector-confirm'
    assert fresh['files']==data['optimized']['files']
    assert replay.paired_summary(fresh['records'],fresh['series'])==fresh['results']
    assert fresh['results']['accepted']
    seeds = set(replay._seeds())
    combined = [r for r in optimized if r['mode']=='combined']
    assert successes(data['no_writeback'],seeds)==successes(combined,seeds)
    for key,series in [('single','singleton'),('repaired','singleton'),
                       ('sparse_confirm','singleton-confirm')]:
        summary = recursive.single_summary(data[key],series)
        assert summary['wins']==summary['linked'] and summary['lost']==0
        print(key,summary)
    print('cross-epoch',data['optimized']['results'])
    print('independent',fresh['results'])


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
    verify_cross_epoch()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    main()
