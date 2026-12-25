"""Deterministic, synthetic inventory and document-relationship observations.

Private until the independent blind evaluation is complete. This script only
makes benign observational tables and synthetic knowledge-relation summaries.
It does not import the implementation under test or generate any control action.
"""
import collections
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / "protocol.json").read_text())
SCHEMAS = {
    "inventory": ("on_hand", "reserved", "receipts", "releases", "open_orders", "on_shelf"),
    "knowledge": ("edges", "cross_topic", "active_docs", "reciprocal_pairs", "incoming_hubs", "multi_ref_docs"),
}

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def rng_for(*keys):
    return random.Random(int(digest(list(keys))[:16], 16))

def bounded(value, lo, hi):
    return max(lo, min(hi, value))

def inventory_rows(rng, mechanism):
    stock = rng.randint(18, 47)
    reserve = rng.randint(2, 9)
    orders = rng.randint(4, 15)
    cycle = rng.uniform(-math.pi, math.pi)
    d = rng.uniform(3, 8)
    delay = rng.randint(1, 4)
    shock = rng.choice((-1, 1))
    arrival_queue = collections.deque(rng.randint(2, 7) for _ in range(delay))
    rows = []
    for t in range(PLAN["episode_length"]):
        if mechanism == 0:
            d = 0.64*d + 0.36*(5 + 3*math.sin(cycle + t*0.45)) + rng.uniform(-0.9, 0.9)
            batch = max(0, round(5.5+2.5*math.cos(cycle+t*0.33)+rng.uniform(-1.4,1.4)))
        elif mechanism == 1:
            pulse = 1 if (t + delay) % 5 in (0,1) else 0
            d = 4.1 + 4.7*pulse + 0.16*reserve + rng.uniform(-1.3,1.3)
            batch = max(0, round((8 if (t+delay)%4==0 else 2) + 0.13*orders + rng.uniform(-1,1)))
        elif mechanism == 2:
            d = 0.5*d + 0.5*(4.4 + (4 if t>=5 else 0) + shock*math.cos(cycle+t*0.77)) + rng.uniform(-1.0,1.0)
            batch = max(0, round(2.4+0.31*orders+2*(1 if t%3==0 else 0) + rng.uniform(-1.3,1.3)))
        elif mechanism == 3:
            d = 0.41*d + 0.30*reserve + 0.29*(4.5+((t+delay)%4)*1.4)+rng.uniform(-0.7,0.7)
            batch = max(0, round(4+2.4*math.sin(cycle+t*0.82) + shock*(1 if t>=7 else -1) + rng.uniform(-1.3,1.3)))
        else:
            raise ValueError("unregistered synthetic inventory episode")
        receipts = arrival_queue.popleft()
        arrival_queue.append(batch)
        releases = min(stock + receipts, max(0, round(d)))
        stock = stock + receipts - releases
        new_reservations = round(0.43*d + rng.uniform(-1.3,1.7))
        reserve = int(bounded(reserve + new_reservations - max(1, round(0.40*releases)), 0, stock))
        orders = max(0, orders + batch - receipts)
        shelf = max(0, stock-reserve-rng.randint(1, 3))
        rows.append((stock, reserve, receipts, releases, orders, shelf))
    return rows

def knowledge_rows(rng, mechanism):
    """Count observable facts of small evolving synthetic document graphs."""
    n = 14
    topics = [rng.randrange(3) for _ in range(n)]
    phase = rng.randrange(4)
    hub = rng.randrange(n)
    pairs = tuple((i,j) for i in range(n) for j in range(n) if i!=j)
    graph = set(rng.sample(pairs, rng.randint(12, 30)))
    rows = []
    for t in range(PLAN["episode_length"]):
        if mechanism == 0:
            additions = 2 + (t+phase)%3
            removals = 1 + ((t+phase)%4==0)
            add_weight = lambda p: 4 if topics[p[0]]==topics[p[1]] else 1
            remove_weight = lambda p: 3 if topics[p[0]]!=topics[p[1]] else 1
        elif mechanism == 1:
            active = (hub + t//5)%n
            additions = 3 + (2 if (t+phase)%5==0 else 0)
            removals = 3
            add_weight = lambda p: 6 if p[1]==active else (3 if (p[1],p[0]) in graph else 1)
            remove_weight = lambda p: 1 if p[1]==active else 3
        elif mechanism == 2:
            if t in (4,8):
                topics[(hub+t)%n] = (topics[(hub+t)%n]+1)%3
            additions = 3 + (t>=6)
            removals = 4 if t>=6 else 2
            add_weight = lambda p: 5 if topics[p[0]]!=topics[p[1]] else 1
            remove_weight = lambda p: 3 if topics[p[0]]==topics[p[1]] else 1
        elif mechanism == 3:
            active = (hub+2*(t//3))%n
            additions = 2 if (t+phase)%4 else 6
            removals = 1 if (t+phase)%4 else 7
            add_weight = lambda p: 7 if active in p else (4 if (p[1],p[0]) in graph else 1)
            remove_weight = lambda p: 5 if active not in p else 1
        else:
            raise ValueError("unregistered synthetic knowledge episode")
        for _ in range(min(removals, len(graph))):
            p = sorted(graph)
            graph.remove(rng.choices(p, weights=[remove_weight(x) for x in p])[0])
        for _ in range(additions):
            p = [x for x in pairs if x not in graph]
            if not p: break
            graph.add(rng.choices(p, weights=[add_weight(x) for x in p])[0])
        indegrees = collections.Counter(b for a,b in graph)
        outdegrees = collections.Counter(a for a,b in graph)
        real_counts = (
            len(graph),
            sum(topics[a]!=topics[b] for a,b in graph),
            len(set(indegrees)|set(outdegrees)),
            sum((b,a) in graph for a,b in graph)//2,
            sum(v>=4 for v in indegrees.values()),
            sum(v>=2 for v in outdegrees.values()),
        )
        rows.append(real_counts)
    return rows

def make_episode(domain, seed, split, mechanism, i):
    rng = rng_for(domain, seed, split, mechanism, i, "observed-mechanism")
    rows = inventory_rows(rng, mechanism) if domain=="inventory" else knowledge_rows(rng, mechanism)
    # Opaque identifiers carry no role, mechanism or label.
    epid = "ep-" + digest([domain,seed,split,mechanism,i,"episode"])[:20]
    entity = "entity-" + digest([domain,seed,split,mechanism,i,"entity"])[:20]
    mask_rng = rng_for(domain, seed, split, mechanism, i, "missing-observations")
    masking = 0.0 if split=="clean_test" else 0.10
    if split=="missing_test":
        masking = 0.30
    elif split.startswith("shift"):
        masking = 0.15
    block_column = mask_rng.randrange(len(SCHEMAS[domain]))
    block_start = mask_rng.randrange(1,PLAN["episode_length"]-3)
    obs = []
    for t,row in enumerate(rows):
        values = [float(v) if mask_rng.random()>=masking else None for v in row]
        if split=="missing_test" and block_start <= t < block_start+3:
            values[block_column] = None
        if all(v is None for v in values):
            j = mask_rng.randrange(len(values))
            values[j] = float(row[j])
        oid = "obs-" + digest([epid,t,"observation"])[:20]
        obs.append({"id":oid,"time":t,"values":values})
    return {"domain":domain,"episode":epid,"entity":entity,"observations":obs}

def make_corpus():
    batches=[]
    for domain in sorted(SCHEMAS):
        for seed in PLAN["seeds"]:
            splits={}
            for split,n in PLAN["source_splits"].items():
                splits[split]=[make_episode(domain,seed,split,i%2,i) for i in range(n)]
            shifts=[]
            for mechanism in range(2,4):
                shifts.append({split: [make_episode(domain,seed,
                    f"shift{mechanism}-{split}",mechanism,i) for i in range(n)]
                    for split,n in PLAN["per_shift_splits"].items()})
            batches.append({"batch_id": "batch-"+digest([domain,seed])[:12],
                "domain":domain,"seed":seed,"source":splits,
                "shift":shifts,"fields":list(SCHEMAS[domain])})
    return {"corpus_version":1,"batches":batches}

def window_samples(episodes, role):
    samples = []
    w=PLAN["window"]; ahead=PLAN["ahead"]
    for ep in episodes:
        timeline=ep["observations"]
        for end in range(w-1,len(timeline)-ahead):
            past=timeline[end-w+1:end+1]
            future=timeline[end+ahead]
            x=[v for o in past for v in o["values"]]
            y=future["values"]
            samples.append({"sample_id": "sample-"+digest([ep["episode"],end,ahead])[:20],
                "episode":ep["episode"],"entity":ep["entity"],"role":role,
                "context":x,"context_mask":[v is not None for v in x],
                "future":y,"future_mask":[v is not None for v in y],
                "context_observation_ids":[o["id"] for o in past],
                "future_observation_id":future["id"]})
    return samples

def assert_isolated(corpus):
    eids=set(); entities=set(); obs_ids=set()
    counts=collections.Counter()
    for batch in corpus["batches"]:
        groups=[*batch["source"].values()]
        for shift in batch["shift"]:
            groups.extend(shift.values())
        for group in groups:
            for ep in group:
                assert ep["episode"] not in eids and ep["entity"] not in entities
                eids.add(ep["episode"]);entities.add(ep["entity"])
                counts["episodes"]+=1
                for o in ep["observations"]:
                    assert o["id"] not in obs_ids
                    obs_ids.add(o["id"])
                    counts["observations"]+=1
                    counts["observed_facts"]+=sum(v is not None for v in o["values"])
                    assert len(o["values"])==6
                for sample in window_samples([ep],"train"):
                    assert sample["future_observation_id"] not in sample["context_observation_ids"]
                    counts["windows"]+=1
                    counts["observed_targets"]+=sum(sample["future_mask"])
    return dict(counts)

if __name__=="__main__":
    output=make_corpus()
    counts=assert_isolated(output)
    dest=ROOT/"corpus.json"
    if dest.exists() and json.loads(dest.read_text())!=output:
        raise SystemExit("refusing to replace frozen corpus")
    dest.write_text(canonical(output)+"\n")
    print(canonical({"digest":digest(output),"counts":counts}))
