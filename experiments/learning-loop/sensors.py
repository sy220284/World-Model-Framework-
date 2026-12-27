"""Ablate local visible cells and internal sensors in the existing temporal learner."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ywm_habitat import Habitat, habitat
from ywm_research.representation import RepresentationSpec, fit_representation
from ywm_research.temporal import TemporalSpec, build_temporal_samples, validate_split_isolation
from ywm_research.world import Observation, Value, World


def session(i):
    seed=1231000+1000*i
    rows,roles=[],{}
    for j,role in enumerate(["train"]*5+["validation"]*2+["blind"]*2):
        env=Habitat(habitat(seed+j,"islands",rules="mixed",origin=seed))
        name=f"map-{seed+j}"
        roles[name]=role
        rng=Random(name)
        for t in range(25):
            sight=env.sense(0)
            action=rng.choice(sight.actions)
            x,y=sight.position
            cells={(a-x,b-y):v for a,b,v in sight.cells}
            channels=[cells[a,b] for a in range(-1,2) for b in range(-1,2)]
            values=(*sight.body,*channels,action)
            attrs={f"f{k}":Value("number",v) for k,v in enumerate(values)}
            rows.append(Observation(f"{name}/{t}",name,"numeric","agent",t,attrs))
            if t<24:
                env.advance([action])
    world=World("numeric",rows)
    columns=tuple((f"f{k}",None) for k in range(12))
    results={}
    for arm,features in (("body",columns[:2]+columns[-1:]),("cells",columns[2:]),
                         ("both",columns)):
        spec=TemporalSpec("numeric",features,columns[:2],window=1)
        def samples(role):
            return build_temporal_samples(world,spec,source="sensors",
                                          episode_roles=roles,role=role)
        train,valid=samples("train"),samples("validation")
        fit=fit_representation(train,valid,spec=RepresentationSpec.from_temporal(spec),
                               epochs=60,seed=seed)
        blind=samples("blind")
        validate_split_isolation(train,valid,blind)
        results[arm]=dict(status=fit.status,reason=fit.reason,selection=fit.selection.to_record(),
                          comparison=fit.comparison,
                          final=fit.model.evaluate(blind).to_record() if fit.model else None)
    return dict(history=i,results=results)


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool,open(sys.argv[1],"x") as out:
        for row in pool.map(session,range(30)):
            print(json.dumps(row,allow_nan=False),file=out,flush=True)
