"""Matched training observations, one frozen predictor per history, no test updates."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from random import Random
from statistics import median
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ywm_childhood import birth, Life, interact
from ywm_habitat import habitat, Habitat
from ywm_infant import fresh
from ywm_world_research import observe_costs, restore_costs, refresh_pins


def session(job):
    i,rules=job
    seed=(1031000 if rules=="scarce" else 931000)+1000*i
    state=birth(seed,1,"islands","planner",rules=rules)
    learner=Life(state)
    table=[{},{}]
    with TemporaryDirectory() as td:
        path=Path(td)/"world.sqlite"
        start=time.process_time()
        for t in range(14):
            s=habitat(seed+t,"islands",1,rules=rules,origin=seed)
            local=[fresh()]
            for tick in range(240):
                pos,body=tuple(s["positions"][0]),tuple(s["bodies"][0])
                interact(Habitat(s),learner.minds,local,s["seed"],Random(f"{s['seed']}/{tick}"))
                observe_costs(path,state,learner.minds,s,[(pos,body)])
                learner.minds[0].metabolism.update(learner.minds[0].shadow_costs)
                learner.minds[0].shadow_costs.clear()
                if tuple(s["positions"][0])!=pos:
                    for j,v in enumerate(body):
                        if s["bodies"][0][j]>0:
                            table[j][v]=v-s["bodies"][0][j]
                if min(s["bodies"][0])<=0:
                    break
        train=time.process_time()-start
        refresh_pins(path,state,learner.minds)
        learner.minds[0].metabolism.clear()
        learner.minds[0].shadow_costs.clear()
        restore_costs(path,learner.minds)
        frozen={**learner.minds[0].metabolism, **learner.minds[0].shadow_costs}
        published=learner.minds[0].model["published"]
        evidence={k:{n:r.get(n) for n in ("release","reason","recoveries","counterexample")}
                  for k,r in published.items()}
        for key, model in frozen.items():
            evidence[str(key)]["variable"]=hasattr(model,"deadline")
        results=[]
        for j in range(4):
            test=seed+100+j
            arms=["planner","memory","learned"]
            Random(test).shuffle(arms)
            for arm in arms:
                s=habitat(test,"islands",1,rules=rules,origin=seed)
                life=Life(deepcopy(state),learning=False)
                mind=life.minds[0]
                if arm=="memory":
                    for a,d in enumerate(table):
                        hist=mind.model["costs"][a]
                        prior=median(hist) if hist else 1
                        mind.metabolism[a]=lambda v,d=d,p=prior:d.get(v,p)
                if arm=="learned":
                    mind.metabolism=frozen
                local=[fresh()]
                actions=[]
                before=[mind.model[k] for k in ("mae_sum","scored","nodes")]
                cpu,wall=time.process_time(),time.monotonic()
                for tick in range(240):
                    [(action,_)]=interact(Habitat(s),life.minds,local,test,
                                        Random(f"{test}/{tick}"),learning=False)
                    actions.append(str(action))
                    if min(s["bodies"][0])<=0:
                        break
                diff=[mind.model[k]-v for k,v in zip(("mae_sum","scored","nodes"),before)]
                assert diff[2]<=32*s["tick"]
                results.append(dict(test=test,arm=arm,actions="".join(actions),
                                    win=min(s["bodies"][0])>0,steps=s["tick"],
                                    cpu=time.process_time()-cpu,wall=time.monotonic()-wall,
                                    absolute_error=diff[0],scored=diff[1],nodes=diff[2]))
    return dict(history=i,rules=rules,train_cpu=train,models=evidence,rows=results)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool,open(sys.argv[1],"x") as out:
        for result in pool.map(session,[(i,r) for i in range(30)
                                        for r in (sys.argv[2:] or ("fixed","variable","drift","mixed","scarce"))]):
            print(json.dumps(result,separators=(",",":")),file=out,flush=True)
