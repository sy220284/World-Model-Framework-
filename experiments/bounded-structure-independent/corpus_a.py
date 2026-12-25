"""Independent fifth-round static numeric observations (A)."""
import hashlib
import json
import math
import random
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/"protocol-a.json").read_text())

def canonical(v):return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)
def digest(v):return hashlib.sha256(canonical(v).encode()).hexdigest()
def rng_for(*keys):return random.Random(int(digest(keys)[:16],16))
def identifier(prefix,*keys):return prefix+"-"+digest(keys)[:24]

def mechanism(domain,stratum,variant,q):
    # Newly designed independent scalar mechanisms; not passed to either arm.
    if stratum=="simple":
        if domain=="inventory":
            return (2,lambda a,b:(1.3+q)*a-(.8+.2*q)*b+2.25) if variant else (2,lambda a,b:.42*a+(2.1+q)*b-.37)
        if domain=="knowledge":
            return (2,lambda a,b:min(a,b)-q) if variant else (2,lambda a,b:max(a,b)+q)
        return (2,lambda a,b:math.cos(a)) if variant else (2,lambda a,b:math.sin(b))
    if stratum=="composite":
        if domain=="inventory":
            return (3,lambda a,b,c:a*a-.7*b+(1.1+q)*c) if variant else (3,lambda a,b,c:a*b+(1+q)*c*c)
        if domain=="knowledge":
            return (3,lambda a,b,c:a/(2+b*b)+q*c) if variant else (3,lambda a,b,c:math.sin(a-b)+q*c)
        return (3,lambda a,b,c:math.sin(a)+math.cos(b)+.35*c) if variant else (3,lambda a,b,c:min(a,b)-c*c)
    if stratum=="multi-operator":
        if domain=="inventory":
            return (4,lambda a,b,c,d:((a+b)*c+.7*d)/(1+abs(b-c))) if variant else (4,lambda a,b,c,d:max(a*b,c*c)/(2+abs(d)))
        if domain=="knowledge":
            return (4,lambda a,b,c,d:min(a*a,b*b)+c*(a-b)+q*d)
        return (4,lambda a,b,c,d:math.tanh((a*b+c)/(1+d*d))+.3*a) if variant else (4,lambda a,b,c,d:math.cos(a+b*c)/(2+abs(d))+q*b)
    raise ValueError("unknown complexity")

def task(seed,index,domain,stratum):
    k=PLAN["strata"].index(stratum)
    q=rng_for(seed,domain,stratum,"coefficient").uniform(.13,.63)
    n,formula=mechanism(domain,stratum,index%2,q)
    names=tuple(f"{domain}_normalized_observation_{i+1}" for i in range(n))
    task_id=identifier("a-task",seed,domain,stratum)
    output={"id":task_id,"seed":seed,"domain":domain,"stratum":stratum,
            "features":[{"name":x,"unit":"normalized-index","kind":"number"} for x in names],
            "target":{"name":"observed_result_index","unit":"normalized-index"},"splits":{}}
    for split,count in PLAN["rows"].items():
        rng=rng_for(seed,domain,stratum,split,"new-independent-record")
        rows=[]
        base={"inventory":2.8,"knowledge":2.3,"puzzle":3.2}[domain]
        span=base*(1.0 if split=="train" else 1.08 if split=="validation" else 1.22)
        for i in range(count):
            # Mild held-out distribution shift, independent of hidden response.
            shift=.25 if split=="blind" else -.08 if split=="validation" else 0.
            x=[rng.uniform(-span,span)+shift*(1 if j%2==0 else -1) for j in range(n)]
            y=formula(*x)
            assert math.isfinite(y)
            rows.append({"id":identifier("a-obs",task_id,split,i),"episode":identifier("a-ep",task_id,split,i),
                         "features":dict(zip(names,x,strict=True)),"target":y})
        output["splits"][split]=rows
    return output

def make_corpus():
    return {"version":1,"study":"A","batches":[{"seed":seed,"id":identifier("a-batch",seed),
           "tasks":[task(seed,i,d,s) for d in PLAN["domains"] for s in PLAN["strata"]]}
          for i,seed in enumerate(PLAN["seeds"])]}

def assert_isolated(data):
    ids=set();episodes=set();raw=set();scalar=set()
    counts={"tasks":0,"train":0,"validation":0,"blind":0}
    for b in data["batches"]:
        for t in b["tasks"]:
            counts["tasks"]+=1
            for split,rows in t["splits"].items():
                counts[split]+=len(rows)
                for r in rows:
                    assert r["id"] not in ids and r["episode"] not in episodes
                    ids.add(r["id"]);episodes.add(r["episode"])
                    values=tuple(sorted(r["features"].values()))
                    assert len(set(values))==len(values) and not scalar.intersection(values)
                    scalar.update(values)
                    assert values not in raw;raw.add(values)
                    assert math.isfinite(r["target"])
    return counts

if __name__=="__main__":
    output=make_corpus();counts=assert_isolated(output)
    dest=ROOT/"corpus-a.json"
    if dest.exists() and json.loads(dest.read_text())!=output:raise ValueError("A frozen corpus changed")
    dest.write_text(canonical(output)+"\n")
    print(canonical({"digest":digest(output),"counts":counts}))
