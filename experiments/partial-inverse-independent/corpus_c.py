"""Independent C synthetic numeric tasks; never copied into the learner worker bundle."""
import hashlib,json,math,random
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/"protocol-c.json").read_text())
def canonical(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
def digest(v):return hashlib.sha256(canonical(v).encode()).hexdigest()
def rng_for(*keys):return random.Random(int(digest(keys)[:16],16))
def identifier(prefix,*keys):return f"{prefix}-{digest(keys)[:24]}"

# Domain-specific benign numbers are abstracted into neutral numeric inputs
# for training. Mechanism descriptors and generation formulas remain parent-only.
def mechanisms(domain,level,a,b,c,d,e,p,q):
    if domain=="inventory":
        if level=="simple":return a + p*b - q
        if level=="composite":return (a+p*b)*(c+q)
        if level=="multioperator":return (a+p*b)*(c+d)+(e-q)*(e-q)
    if domain=="knowledge":
        if level=="simple":return (a+p)/(b+q)
        if level=="composite":return (a*b+c)/(d+p)
        if level=="multioperator":return (a+b)/(c+1)+(d*e)/(a+q)
    if domain=="puzzle":
        if level=="simple":return p+a*b
        if level=="composite":return a*(a+b)-q*c
        if level=="multioperator":return ((a+p)*(b+c)-d*e)/(a+d+q)
    raise ValueError("unknown domain/complexity")
def generate_task(seed,domain,level):
    family=identifier("family-c",domain,level)
    task_id=identifier("task-c",seed,domain,level)
    setup=rng_for("c-design-v1",seed,domain,level)
    p,q=setup.sample([2,3,4,5,6,7],2)
    # Neutral permuted variable names prevent domain names or mechanism labels
    # supplying operator guidance to any learner.
    names=list("uvwxy");setup.shuffle(names)
    used=set();splits={}
    for role,count in PLAN["splits"].items():
        if role not in ("train","validation","blind"):continue
        rng=rng_for("c-row-v1",seed,domain,level,role)
        rows=[]
        while len(rows)<count:
            index=len(rows)
            if role=="train":
                vals=tuple(rng.randint(1,16) for _ in names)
            elif role=="validation":
                vals=tuple(rng.randint(2,18) for _ in names)
            elif index%2==0:
                shifted=names.index(names[(index//2)%len(names)])
                vals=tuple(rng.randint(19,28) if j==shifted else rng.randint(3,18) for j in range(len(names)))
            else:
                vals=tuple(rng.randint(19,28) for _ in names)
            row={name:v for name,v in zip(names,vals,strict=True)}
            sig=tuple(sorted(row.items()))
            if sig in used:continue
            used.add(sig)
            label=mechanisms(domain,level,*vals,p,q)
            assert math.isfinite(label)
            rows.append({"id":identifier("c-row",task_id,role,index),"episode":identifier("c-episode",task_id,role,index),
                         "features":row,"target":float(label)})
        splits[role]=rows
    return {"id":task_id,"seed":seed,"domain":domain,"complexity":level,"mechanism_family":family,
            "mechanism_instance":identifier("c-mechanism-instance",domain,level,p,q,tuple(names)),
            "splits":splits}
def make_corpus():
    return {"version":1,"study":"C","tasks":[generate_task(s,d,l) for s in PLAN["seeds"] for d in PLAN["domains"] for l in PLAN["complexities"]]}
def assert_isolated(corpus):
    count=Counter();seen_ids=set();seen_episodes=set();seen_tasks=set();family_counts=Counter();instance_per_family={}
    expected={(s,d,l) for s in PLAN["seeds"] for d in PLAN["domains"] for l in PLAN["complexities"]}
    actual=set()
    for task in corpus["tasks"]:
        tid=task["id"];assert tid not in seen_tasks;seen_tasks.add(tid)
        k=(task["seed"],task["domain"],task["complexity"]);assert k in expected and k not in actual;actual.add(k)
        f=task["mechanism_family"];family_counts[f]+=1
        instances=instance_per_family.setdefault(f,set());assert task["mechanism_instance"] not in instances;instances.add(task["mechanism_instance"])
        all_inputs=set()
        for role,rows in task["splits"].items():
            assert role in ("train","validation","blind") and len(rows)==PLAN["splits"][role]
            for i,row in enumerate(rows):
                assert row["id"] not in seen_ids and row["episode"] not in seen_episodes
                seen_ids.add(row["id"]);seen_episodes.add(row["episode"])
                assert set(row["features"])==set("uvwxy") and all(type(v)==int and 1<=v<=28 for v in row["features"].values())
                h=tuple(sorted(row["features"].items()))
                assert h not in all_inputs;all_inputs.add(h)
                assert math.isfinite(row["target"])
                if role=="train":assert max(row["features"].values())<=16
                elif role=="validation":assert min(row["features"].values())>=2 and max(row["features"].values())<=18
                elif i%2==0:assert sum(v>=19 for v in row["features"].values())==1
                else:assert min(row["features"].values())>=19
                count[role]+=1
            assert len({r["target"] for r in rows})>=3
    assert actual==expected and len(seen_tasks)==54 and len(family_counts)==9 and set(family_counts.values())=={6}
    return {"tasks":len(seen_tasks),"mechanism_families":len(family_counts),"train_rows":count["train"],
            "validation_rows":count["validation"],"blind_rows":count["blind"],"all_episodes":len(seen_episodes)}
if __name__=="__main__":
    result=make_corpus();counts=assert_isolated(result);dest=ROOT/"corpus-c.json";new=canonical(result)+"\n"
    if dest.exists():
        if dest.read_text()!=new:raise ValueError("sealed C corpus changed")
    else:
        with dest.open("x",encoding="utf8") as f:f.write(new)
    print(canonical({"corpus_digest":digest(result),"counts":counts}))
