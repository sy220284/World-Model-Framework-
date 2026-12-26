"""Fourth-round independent synthetic observations; reveal only after scoring.

All labels represent benign scalar indices for inventory discrepancies,
document-relationship summaries, and abstract numerical puzzles. These are
not physical systems or actions. The learner never receives this generator,
formulas, family labels as features, or final blind targets.
"""
import hashlib
import json
import math
import random
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/"protocol.json").read_text())
DOMAINS=("inventory","knowledge","puzzle")

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)

def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def rng_for(*keys):
    return random.Random(int(digest(keys)[:16],16))

def identifier(prefix,*keys):
    return prefix+"-"+digest(keys)[:24]

def F(a,b):
    # Synthetic magnitude of two signed normalized factors; not real unit multiplication.
    return abs(a*b)

def C(a,b,c):
    return F(a,b)+F(b,c)

# These mechanisms are newly designed for this test. No prior benchmark file
# or development example was used. Task labels, not expressions, are handed to
# the learner. The decomposition is intentionally withheld even when observed
# formulas turn out to admit an equivalent simpler expression.
G0=(
    ("inventory","compatible",2,lambda a,b:F(a,b)),
    ("inventory","compatible",3,lambda a,b,c:F(a,b)+c),
    ("inventory","compatible",2,lambda a,b:2.5*F(a,b)),
    ("inventory","compatible",3,lambda a,b,c:F(a,b)-c),
    ("knowledge","compatible",2,lambda a,b:F(a,b)),
    ("knowledge","compatible",2,lambda a,b:-F(a,b)),
    ("knowledge","compatible",3,lambda a,b,c:F(a,b)+c),
    ("knowledge","compatible",3,lambda a,b,c:F(a,b)*c),
    ("puzzle","compatible",2,lambda a,b:F(a,b)),
    ("puzzle","compatible",3,lambda a,b,c:C(a,b,c)),
    ("puzzle","compatible",3,lambda a,b,c:F(a,b)-F(b,c)),
    ("puzzle","nonreuse",2,lambda a,b:math.tanh(a+b)),
)
G1=(
    ("inventory","renamed",2,lambda a,b:F(a,b)),
    ("inventory","new-mechanism",3,lambda a,b,c:C(a,b,c)),
    ("knowledge","new-mechanism",3,lambda a,b,c:C(a,b,c)),
    ("knowledge","new-mechanism",4,lambda a,b,c,d:C(a,b,c)+d),
    ("puzzle","new-mechanism",3,lambda a,b,c:C(a,b,c)),
    ("puzzle","new-mechanism",4,lambda a,b,c,d:C(a,b,c)-d),
    ("puzzle","nonreuse",3,lambda a,b,c:max(a,b)*c),
    ("inventory","incompatible-unit",2,lambda a,b:a/(1+abs(b))),
)
G2=(
    ("inventory","renamed",3,lambda a,b,c:C(a,b,c)),
    ("inventory","new-mechanism",4,lambda a,b,c,d:C(a,b,c)*d),
    ("knowledge","renamed",3,lambda a,b,c:C(a,b,c)),
    ("knowledge","new-mechanism",5,lambda a,b,c,d,e:C(a,b,c)+C(c,d,e)),
    ("puzzle","new-mechanism",4,lambda a,b,c,d:abs(C(a,b,c)-d)),
    ("puzzle","new-mechanism",4,lambda a,b,c,d:C(a,b,c)+d),
    ("knowledge","nonreuse",3,lambda a,b,c:math.cos(a-b)+c),
    ("inventory","incompatible-unit",3,lambda a,b,c:a-b+c),
)
MECHANISMS=(G0,G1,G2)
BASE_NAMES={"inventory":("count_factor_a","count_factor_b","count_factor_c","adjustment","index_e"),
            "knowledge":("link_factor_a","link_factor_b","link_factor_c","review_adjustment","index_e"),
            "puzzle":("tile_factor_a","tile_factor_b","tile_factor_c","offset","index_e")}
ALIASES=("left_observation","middle_observation","right_observation","extra_observation","last_observation")
SEMANTIC=("normalized_factor_left","normalized_factor_middle","normalized_factor_right",
          "normalized_adjustment","normalized_auxiliary")

def task_schema(domain,g,i,width,stratum):
    names=list(BASE_NAMES[domain][:width])
    if stratum=="renamed" or (g>0 and i in (1,2,3,4,5)):
        names=[f"{ALIASES[j]}_{'u' if (g+i)%2==0 else 'v'}" for j in range(width)]
    field_unit="variant-index" if stratum=="incompatible-unit" else "normalized-index"
    slots=[{"name":name,"unit":field_unit,"semantic":SEMANTIC[j]} for j,name in enumerate(names)]
    target={"name":f"derived_index_{g}_{i}","unit":"normalized-index"}
    return slots,target

def generate_values(rng,domain,g,i,split,width):
    # Distinct, mildly shifted support distributions. Both signs appear;
    # zeros are legitimate values but use continuously drawn distinct entries
    # to prevent accidental repeated effective validation rows.
    scale={"inventory":3.2,"knowledge":2.7,"puzzle":4.1}[domain]
    scale*=1+0.08*(i%3)+0.06*g
    span={"train":1.0,"validation":1.05,"blind":1.2}[split]
    center=((i%4)-1.5)*0.23
    vals=[]
    for j in range(width):
        x=rng.uniform(-scale*span,scale*span)+center*(1 if j%2==0 else -1)
        vals.append(x)
    return vals

def make_task(seed,g,i,mechanism):
    domain,stratum,width,func=mechanism
    columns,target=task_schema(domain,g,i,width,stratum)
    task_id=identifier("task",seed,g,i,"task")
    # The independent evidence family describes a distinct task mechanism; IDs
    # are opaque and never become model input columns.
    family=identifier("family",domain,g,i,"independent-mechanism")
    result={"task_id":task_id,"seed":seed,"generation":g,"family":family,
            "domain":domain,"stratum":stratum,"context":f"{domain}.normalized-analysis-v1",
            "stage":"理","features":columns,"target":target,"splits":{}}
    for split,n in PLAN["rows"].items():
        rng=rng_for(seed,g,i,split,"fresh-observation")
        records=[]
        for j in range(n):
            vals=generate_values(rng,domain,g,i,split,width)
            y=func(*vals)
            assert math.isfinite(y)
            records.append({"sample_id":identifier("obs",task_id,split,j),
                            "episode":identifier("ep",task_id,split,j),
                            "features":dict(zip((col["name"] for col in columns),vals,strict=True)),
                            "target":y})
        result["splits"][split]=records
    return result

# Separate six-stage chain fixture, not counted as growth success. Every
# stage is trained and validated against independently sampled labelled rows;
# the whole-chain final input is different and never passed to training.
STAGE_NAMES=("象","数","理","变","势","用")
STAGE_DATA=(
    (("raw_a","raw_b"),"derived_1",lambda a,b:a+b),
    (("derived_1","raw_c"),"derived_2",lambda total,c:total-c),
    (("derived_2",),"derived_3",lambda difference:abs(difference)),
    (("derived_3","raw_d"),"derived_4",lambda magnitude,d:max(magnitude,d)),
    (("derived_4","raw_e"),"derived_5",lambda magnitude,e:magnitude*e),
    (("derived_5","raw_f"),"derived_6",lambda weighted,f:weighted+f),
)

def stage_chain(seed,domain):
    chain_id=identifier("stage-chain",seed,domain)
    stage_rows=[]
    for i,(names,target,func) in enumerate(STAGE_DATA):
        stage_id=identifier("phase",chain_id,i)
        step={"id":stage_id,"stage":STAGE_NAMES[i],
              "context":f"{domain}.independent-numeric-phase-{i+1}",
              "features":[{"name":name,"unit":"normalized-index"} for name in names],
              "target":{"name":target,"unit":"normalized-index"},"splits":{}}
        for split,n in (("train",PLAN["stage_chain"]["train_per_step"]),
                        ("validation",PLAN["stage_chain"]["validation_per_step"]),
                        ("blind",PLAN["stage_chain"]["blind_per_step"])):
            rng=rng_for(seed,domain,i,split,"stage-observations")
            examples=[]
            for j in range(n):
                x=[rng.uniform(-6.0,6.0) for _ in names]
                examples.append({"sample_id":identifier("obs",stage_id,split,j),
                                 "episode":identifier("ep",stage_id,split,j),
                                 "features":dict(zip(names,x,strict=True)),"target":func(*x)})
            step["splits"][split]=examples
        stage_rows.append(step)
    raw_names=tuple("raw_"+c for c in "abcdef")
    datasets={}
    for split,n in (("blind",PLAN["stage_chain"]["whole_chain_blind"]),
                    ("feedback",PLAN["stage_chain"]["independent_feedback_rows"]),
                    ("negative",3)):
        rng=rng_for(seed,domain,split,"complete-chain")
        records=[]
        for i in range(n):
            features={name:rng.uniform(-5,5) for name in raw_names}
            values=dict(features);expected={}
            for names,target,func in STAGE_DATA:
                value=func(*(values[name] for name in names))
                values[target]=value;expected[target]=value
            # A later independent observation may have a changed numeric
            # convention; preserve this separate label for feedback only.
            observed_target=(expected["derived_6"]+1.25+0.27*abs(features["raw_c"])) if split=="feedback" else expected["derived_6"]
            entry={"sample_id":identifier("obs",chain_id,split,i),
                   "episode":identifier("ep",chain_id,split,i),
                   "features":features}
            if split!="negative":
                entry["expected"]=expected
                entry["observed_final"]=observed_target
            records.append(entry)
        datasets[split]=records
    return {"id":chain_id,"domain":domain,"seed":seed,"raw_units":{k:"normalized-index" for k in raw_names},
            "steps":stage_rows,"chains":datasets,
            "negative_cases":[{"case":"missing_required_input","record_index":0,"field":"raw_a"},
                              {"case":"unknown_required_input","record_index":1,"field":"raw_b"},
                              {"case":"wrong_required_unit","record_index":2,"field":"raw_c","unit":"other-index"}]}

def make_corpus():
    return {"version":1,"batches":[{"id":identifier("batch",seed,"growth"),"seed":seed,
         "generations":[[make_task(seed,g,i,mechanism) for i,mechanism in enumerate(group)]
                        for g,group in enumerate(MECHANISMS)],
         "stage_chain":stage_chain(seed,DOMAINS[i])}
        for i,seed in enumerate(PLAN["seeds"])]}

def assert_isolated(data):
    ids=set();episodes=set();feature_values=set();scalar_values=set()
    counts={"growth_tasks":0,"growth_train":0,"growth_validation":0,"growth_blind":0,
            "stage_tasks":0,"stage_train":0,"stage_validation":0,"stage_blind":0,
            "chain_blind":0,"chain_feedback":0,"chain_negative":0}
    def observe(row):
        assert row["sample_id"] not in ids and row["episode"] not in episodes
        ids.add(row["sample_id"]);episodes.add(row["episode"])
        # Entire input value multiset is independent; check repeated effective
        # single-feature values too, so useless columns cannot provide fake
        # sample independence. Random continuous inputs keep true zero allowed.
        fv=tuple(sorted(row["features"].values()))
        assert all(math.isfinite(v) for v in fv)
        assert fv not in feature_values
        assert len(fv)==len(set(fv)) and not scalar_values.intersection(fv)
        scalar_values.update(fv)
        feature_values.add(fv)
    for b in data["batches"]:
        for generation in b["generations"]:
            for task in generation:
                counts["growth_tasks"]+=1
                for split,rows in task["splits"].items():
                    counts["growth_"+split]+=len(rows)
                    for row in rows:
                        observe(row)
                        assert math.isfinite(row["target"])
        for step in b["stage_chain"]["steps"]:
            counts["stage_tasks"]+=1
            for split,rows in step["splits"].items():
                counts["stage_"+split]+=len(rows)
                for row in rows:
                    observe(row)
                    assert math.isfinite(row["target"])
        for split,rows in b["stage_chain"]["chains"].items():
            counts["chain_"+split]+=len(rows)
            for row in rows:
                observe(row)
    return counts

if __name__=="__main__":
    result=make_corpus()
    counts=assert_isolated(result)
    dest=ROOT/"corpus.json"
    if dest.exists() and json.loads(dest.read_text())!=result:
        raise ValueError("frozen corpus mismatch; refuse overwrite")
    dest.write_text(canonical(result)+"\n")
    print(canonical({"corpus_digest":digest(result),"counts":counts}))
