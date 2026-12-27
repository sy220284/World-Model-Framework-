"""Discover unknown lag and anonymous roles, with null and post-fit drift controls."""
import json
from pathlib import Path
from random import Random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ywm_research.world import World, Observation, Value
from ywm_research.interventions import discover_interventions
from ywm_research.relation_discovery import discover_relations


def events(seed,role,kind,paired):
    rng=Random(f"{seed}/{role}/{paired}")
    names=list("abcd")
    Random(seed).shuffle(names)
    lag=2+seed//1000%2
    rows=[]
    for i in range(28 if role=="train" else 14):
        episode=f"{seed}/{role}/{i}"
        x,k=rng.uniform(-2,2),rng.uniform(-2,2)
        start=[x,k,rng.random(),rng.random()]
        for arm in (("control","treatment") if paired else ("single",)):
            first=start.copy()
            if arm=="treatment":
                first[0]+=rng.uniform(.2,1.8)
            for t in range(4):
                vals=first if not t else [rng.uniform(-2,2) for _ in names]
                if t>=lag and kind!="null":
                    before=history[t-lag]
                    vals[2]=before[0]*before[1]*(-1 if kind=="drift" and role=="final" else 1)
                if not t:
                    history=[]
                history.append(vals)
                attrs={f:Value("number",v) for f,v in zip(names,vals)}
                rows.append(Observation(f"{episode}/{arm}/{t}",episode,"numeric",arm,t,attrs))
    return World("numeric",rows),names,lag


def run(i,kind,paired):
    seed=731000+1000*i
    worlds=[events(seed,role,kind,paired) for role in ("train","validation","final")]
    _,names,lag=worlds[0]
    discover=discover_interventions if paired else discover_relations
    result=discover(*(x[0] for x in worlds),max_horizon=3)
    entries=result["responses" if paired else "relations"]
    hits=[r for r in entries if r["confirmed"]]
    expected=[r for r in hits if r["horizon"]==lag and (
        (r["changed"]==names[0] and r["left"]==names[2]) if paired
        else r["fields"]==[names[2]])]
    return dict(history=i,kind=kind,paired=paired,lag=lag,names=names,
                tested=len(entries),found=int(kind=="signal" and bool(expected)),
                false=len(hits)-(len(expected) if kind=="signal" else 0),
                nominations=[r for r in entries if "validation" in r])


if __name__=="__main__":
    with open(sys.argv[1],"x") as out:
        for i in range(30):
            for kind in ("signal","null","drift"):
                for paired in (False,True):
                    print(json.dumps(run(i,kind,paired)),file=out)
