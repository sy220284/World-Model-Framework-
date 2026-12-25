"""Independent fifth-round observable metadata and paid synthetic measurements (B)."""
import hashlib
import json
import math
import random
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/"protocol-b.json").read_text())

def canonical(v):return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)
def digest(v):return hashlib.sha256(canonical(v).encode()).hexdigest()
def rng_for(*keys):return random.Random(int(digest(keys)[:16],16))
def identifier(prefix,*keys):return prefix+"-"+digest(keys)[:24]

NAMES={
 "inventory":("available_count","queued_count","listed_count","revision_count",
              "audit_balance","next_checked_count","coverage_score","unreported_count","independent_context_count"),
 "knowledge":("document_count","citation_count","topic_count","revision_count",
              "association_balance","next_link_count","consistency_score","unreported_count","independent_context_count"),
 "puzzle":("coordinate_x","coordinate_y","tile_index","step_index",
           "residual_index","next_score","alignment_index","unreported_score","independent_context_index"),
}

def fields(domain):
    a,b,c,d,e,f,g,h,extra=NAMES[domain]
    unit="count" if domain!="puzzle" else "normalized-index"
    resolution=1. if domain!="puzzle" else .1
    def field(name,visible,horizons=(),alias=None):
        return {"kind":"number","name":name,"unit":unit,"visible":visible,
                "horizons":list(horizons),"alias_group":alias,"resolution":resolution}
    return [field(a,True,(1,)),field(b,True,(1,)),field(c,True),field(d,True),
            field(e,False,(0,)),field(f,False,(1,)),field(g,False,(0,)),
            field(h,False,(1,)),field(extra,True)]

def advertised_measurements(metadata):
    # Independently derive all measurable target/horizon combinations from
    # observability metadata, not from a list of interesting label formulas.
    output=[]
    for target in metadata:
        for h in target["horizons"]:
            features=tuple(sorted(f["name"] for f in metadata if f["visible"] and
                (h==1 or not (f["name"]==target["name"] or
                             f["alias_group"] is not None and f["alias_group"]==target["alias_group"]))))
            if features:
                output.append({"target":target["name"],"horizon":h,"features":features})
    assert len(output)==6
    return output

def raw_inputs(rng,domain,split):
    if domain=="puzzle":
        scale=3.5 if split!="final" else 4.2
        return tuple(rng.uniform(-scale,scale) for _ in range(5))
    if split=="final":
        return (rng.randint(20,72),rng.randint(7,59),rng.randint(4,65),rng.randint(0,23),rng.randint(3,35))
    return (rng.randint(12,60),rng.randint(5,46),rng.randint(3,54),rng.randint(0,18),rng.randint(2,30))

def hidden_index(domain,a,b,c,d):
    return max(a*b,c)-d if domain=="puzzle" else max(a,b)-c+d

def measured(domain,target,values,rng,split):
    a,b,c,d,_=values
    n0,n1,_,_,n4,n5,n6,n7,_=NAMES[domain]
    # Labels are private measurements, never part of observable metadata or
    # unqueried offers. Noise/sparsity are deliberately present.
    if target==n0:
        y=a+.6*d if domain=="puzzle" else a+d
    elif target==n1:
        y=b+rng.uniform(-1.2,1.2) if domain=="puzzle" else max(0,b+rng.randint(-4,4))
    elif target==n4:
        y=a-1.4*b+.7*c if domain=="puzzle" else a+2*c-b
    elif target==n5:
        y=(a+c)*.5+d*d if domain=="puzzle" else min(a,c)+d
    elif target==n6:
        y=hidden_index(domain,a,b,c,d)
    elif target==n7:
        y=rng.uniform(-8,8) if domain=="puzzle" else rng.randint(0,100)
    else:raise ValueError("unadvertised measurement")
    missing=.34 if target==n7 else .08 if split=="pool" else .04
    if rng.random()<missing:return None
    return float(y)

def make_block(seed,domain):
    block_id=identifier("b-block",seed,domain)
    metadata=fields(domain)
    contracts=advertised_measurements(metadata)
    seen=set()
    block={"id":block_id,"seed":seed,"domain":domain,"fields":metadata,"offers":[],
           "oracle":{},"validation":{},"final":{}}
    for candidate in contracts:
        target,horizon,names=candidate["target"],candidate["horizon"],candidate["features"]
        key=f"{target}@{horizon}"
        for split,count in (("pool",PLAN["query_budget"]["acquisition_pool_offers_per_contract"]),
                            ("validation",PLAN["query_budget"]["validation_per_nomination"]),
                            ("final",PLAN["query_budget"]["final_cases_per_contract"])):
            rng=rng_for(seed,domain,target,horizon,split,"new-observation")
            rows=[]
            for i in range(count):
                values=raw_inputs(rng,domain,split)
                while values in seen:values=raw_inputs(rng,domain,split)
                seen.add(values)
                a,b,c,d,extra=values
                visible=dict(zip(NAMES[domain][:4],map(float,values[:4]),strict=True))
                # Pre-blind semantic correction: this is a distinct observed
                # contextual quantity, NOT a same-time alias of a hidden target.
                visible[NAMES[domain][-1]]=float(extra)
                inputs={name:visible[name] for name in names}
                label=measured(domain,target,values,rng,split)
                oid=identifier("b-obs",block_id,key,split,i)
                episode=identifier("b-ep",block_id,key,split,i)
                entity=identifier("b-entity",block_id,key,split,i)
                anchor=100+i
                units={f["name"]:f["unit"] for f in metadata}
                if split=="pool":
                    # Known offer cost is independent of unobserved label and
                    # is shared by every arm. Unknown labels incur full charge.
                    cost=2 if i%7==0 else 1
                    block["offers"].append({"id":oid,"episode":episode,"entity":entity,"anchor_time":anchor,
                        "target_time":anchor+horizon,"target":target,
                        "features":[[name,anchor,v] for name,v in sorted(inputs.items())],"cost":cost})
                    block["oracle"][oid]=label
                else:
                    rows.append({"id":oid,"episode":episode,"entity":entity,"anchor_time":anchor,
                                 "target_time":anchor+horizon,
                                 "features":[[name,v] for name,v in sorted(inputs.items())],
                                 "feature_times":[[name,anchor] for name in sorted(inputs)],
                                 "feature_units":[[name,units[name]] for name in sorted(inputs)],
                                 "target_value":label})
            if split!="pool":block[split][key]=rows
    return block

def make_corpus():
    return {"version":1,"study":"B","blocks":[make_block(s,d) for s in PLAN["seeds"] for d in PLAN["domains"]]}

def assert_isolated(data):
    ids=set();episodes=set();entities=set()
    counts={"blocks":0,"offers":0,"offer_unknown":0,"validation_capacity_rows":0,"final_rows":0,
            "offer_cost_total":0,"eligible_contracts":0}
    for block in data["blocks"]:
        counts["blocks"]+=1
        contracts=advertised_measurements(block["fields"])
        counts["eligible_contracts"]+=len(contracts)
        assert set(block["oracle"])=={o["id"] for o in block["offers"]}
        pool_rows={};all_schema_rows=set()
        for target in block["fields"]:
            if 0 in target["horizons"]:
                assert not target["visible"]
                assert not any(f["visible"] and f["alias_group"] is not None and f["alias_group"]==target["alias_group"]
                               for f in block["fields"])
        for o in block["offers"]:
            assert o["id"] not in ids and o["episode"] not in episodes and o["entity"] not in entities
            ids.add(o["id"]);episodes.add(o["episode"]);entities.add(o["entity"])
            key=f"{o['target']}@{o['target_time']-o['anchor_time']}"
            row=tuple((n,v) for n,t,v in o["features"])
            assert all(t<=o["anchor_time"] for n,t,v in o["features"])
            assert row not in pool_rows.setdefault(key,set())
            pool_rows[key].add(row)
            assert row not in all_schema_rows;all_schema_rows.add(row)
            counts["offers"]+=1;counts["offer_cost_total"]+=o["cost"]
            counts["offer_unknown"]+=block["oracle"][o["id"]] is None
        for split in ("validation","final"):
            for key,rows in block[split].items():
                for r in rows:
                    assert r["id"] not in ids and r["episode"] not in episodes and r["entity"] not in entities
                    ids.add(r["id"]);episodes.add(r["episode"]);entities.add(r["entity"])
                    assert r["target_time"]-r["anchor_time"]==int(key.rsplit("@",1)[1])
                    assert all(t<=r["anchor_time"] for n,t in r["feature_times"])
                    assert {n for n,_ in r["features"]}=={n for n,_ in r["feature_units"]}=={n for n,_ in r["feature_times"]}
                    row=tuple(tuple(x) for x in r["features"])
                    assert row not in pool_rows[key];pool_rows[key].add(row)
                    assert row not in all_schema_rows;all_schema_rows.add(row)
                    counts["validation_capacity_rows" if split=="validation" else "final_rows"]+=1
        assert len(block["validation"])==len(block["final"])==6
    return counts

if __name__=="__main__":
    output=make_corpus();counts=assert_isolated(output)
    dest=ROOT/"corpus-b.json"
    if dest.exists() and json.loads(dest.read_text())!=output:raise ValueError("B frozen corpus changed")
    dest.write_text(canonical(output)+"\n")
    print(canonical({"digest":digest(output),"counts":counts}))
