"""Paired single-query ablation. Only the acquisition method varies before refit."""
from collections import Counter
import json
import math
from pathlib import Path
from random import Random
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ywm_research import active_discovery as a


def test(i,k,open_pool,arm):
    seed=1131000+1000*i+k
    rng=Random(seed)
    def label(row):
        u,v=row["u"],row["v"]
        x=(u+v,u-v,u*v,u)[(k//2+i)%4]
        return math.sin(abs(x)) if k%2 else abs(math.sin(x))
    def offer(j,span):
        return a.ObservationOffer(str(j),str(j),0,1,"z",
                                  tuple((key,0,rng.uniform(-span,span)) for key in "uv"))
    warm=[offer(j,1.4) for j in range(8)]
    pool=[offer(8+j,3.8 if open_pool else 1.4) for j in range(24)]
    by_id={o.id:o.row for o in warm+pool}
    ledger=a.QueryLedger(warm+pool,budget=9,measure=lambda key:label(by_id[key]))
    task=a._Task(a.PredictionContract("puzzle","z",None,1,("u","v"),
                                     (("u",None),("v",None)),.001),pool)
    resources=Counter()
    cpu,wall=time.process_time(),time.monotonic()
    task.known=[(o,ledger.query(o.id)) for o in warm]
    a._retrain(task,seed=seed,round_index=0,fit_budget=64,
               use_committee=arm=="bootstrap",contrast=arm!="bootstrap",resources=resources)
    if arm=="coverage":
        choice=max(pool,key=lambda o:a._coverage(task,o.row))
    else:
        choice=a._choose([task],1,rng=Random(seed),task_active=False,
                         sample_active=arm!="random",force_random=False,resources=resources)[1]
    task.known.append((choice,ledger.query(choice.id)))
    assert len(ledger.freeze())==9
    a._retrain(task,seed=seed,round_index=1,fit_budget=64,
               use_committee=False,contrast=True,resources=resources)
    cpu,wall=time.process_time()-cpu,time.monotonic()-wall
    ambiguous=len(task.committee)>1
    cap=task.primary
    def passes(start,n,span):
        rows=[offer(start+j,span).row for j in range(n)]
        return cap is not None and max(abs(label(x)-cap.expr.evaluate(x)) for x in rows)<=1e-6
    valid=passes(32,8,1.4)
    final=passes(40,24,5.)
    accepted=valid and not (ambiguous and arm=="contrast")
    return dict(history=i,task=k,arm=arm,available=open_pool,query=choice.id,
                ambiguous=ambiguous,accepted=accepted,passed=accepted and final,
                raw_correct=valid and final,errors=accepted and not final,
                cpu=cpu,wall=wall,work=dict(resources),model=cap.to_json() if cap else None)


if __name__=="__main__":
    jobs=[(i,k,b,a) for i in range(30) for k in range(8) for b in (True,False)
          for a in ("random","coverage","bootstrap","contrast")]
    Random(731000).shuffle(jobs)
    with open(sys.argv[1],"x") as out:
        for job in jobs:
            print(json.dumps(test(*job),separators=(",",":")),file=out)
