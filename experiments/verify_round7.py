"""Verify sealed summaries, pairings and cost limits without retraining."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/d) for d in ('deep-independent','domain-transfer','paired-response')]
import evaluate_deep as f
import evaluate_transfer as g
import confirm as g2
import evaluate_paired as h


def check(module, name, commit, checksum):
    raw = (module.HERE / f'records-{name}.json.gz').read_bytes() if module != h else (
        ROOT / 'paired-response' / 'records-h.json.gz').read_bytes()
    if sha256(raw).hexdigest()!=checksum:
        raise ValueError('changed archive: '+name)
    report = json.loads(gzip.decompress(raw))
    assert report['commit']==commit
    rows = report['records']
    if module==f:
        seeds = {sha256(f'{commit}/F/{i}'.encode()).hexdigest()[:16] for i in range(20)}
        assert {(r['seed'],r['arm'],r['level'],r['domain']) for r in rows}=={
            (s,a,l,d) for s in seeds for a in f.ARMS for l in f.LEVELS for d in f.harness.DOMAINS}
        for row in rows:
            assert row['trials']<=256 and row['nodes']<=16384 and row['size']<=64
            assert 0<row['fit_cpu']<=row['cpu']<=5 and 0<row['wall']<=25
            if row['status']=='pass':
                assert max(row['train'],row['validation'])<=1e-8
    elif module in (g,g2):
        keys = {g.digest((commit,name.upper(),i)) for i in range(16 if module==g else 20)}
        assert {(r['mode'],r['key']) for r in rows}=={(m,k) for m in module.MODES for k in keys}
        for run in rows:
            domains = set()
            assert run['cpu']<=30 and run['wall']<=90 and len(run['records'])==30
            for i,(domain,_,tasks) in enumerate(g.batch(run['key'])):
                for j,(source,_,_,_) in enumerate(tasks):
                    record = run['records'][10*i+j]
                    assert (source,domain,i)==(record['source'],record['domain'],record['generation'])
                    assert record['trials']<=64 and record['nodes']<=4096
                    assert set(record['parent_domains'])<=domains
                    if record['passed']:
                        assert record['verified'] and record['max_error']<=1e-6
                domains.add(domain)
    else:
        expected = {f'{commit}/H/{i}/{d}/{k}' for i in range(20) for d in h.DOMAINS for k in h.TYPES}
        assert {(r['key'],r['arm']) for r in rows}=={
            (key,a) for key in expected for a in ('single','weighted')}
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            assert a['key']==b['key'] and a['worlds']==b['worlds'] and len(set(a['worlds']))==3
            assert (a['tested'],b['tested'])==(5,15)
    result = module.summarize(rows)
    assert report['results']==result
    print(name,result)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("run with assertions")
    check(f,'f','26617f8a57c8fa07f970501886de82a14739921e',
          '1fe33ea060c07cbdb4e7722787017c8cc9fe768c3ee349a894afb699c15e4697')
    check(g,'g','890554b267c8ca753c687a844f3ffb6f8d8704b3',
          '53cc0faa9b18fbee1c520fd5816adaf126e2fd10fd2e790a520d3f47897d8d80')
    check(g2,'g2','71ad555d6e0a25934023efb4746ffe0fdcd570d2',
          '9322555ba105ae300a672201a3bfd905ebc6ea591ef229a4861e6ccb9974cb1e')
    check(h,'h','8325d1f47d2a38aaf42b10eaa286a70734da8a5e',
          '284d79677f644b6bf9df92b37d4fadb4e7b3872fabb8a4ea854a454aee984856')
