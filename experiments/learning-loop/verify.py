"""Read archives without re-training. Re-evaluate every admitted stream expression."""
import json
import lzma
from pathlib import Path
from statistics import mean, stdev
import stream

HERE=Path(__file__).resolve().parent


def read(name):
    with lzma.open(HERE/(name+".jsonl.xz"),"rt") as f:
        return [json.loads(s) for s in f]


def paired(a,b):
    assert len(a)==len(b)==30
    delta=[x-y for x,y in zip(a,b)]
    width=2.04523*stdev(delta)/30**.5
    return tuple(round(100*v,2) for v in (mean(delta),mean(delta)-width,mean(delta)+width))


def streams():
    records=read("stream")
    runs={(r["history"],r["arm"]):r for r in records}
    assert len(runs)==len(records)==270
    for (i,arm),r in runs.items():
        assert len(r["rows"])==80
        generator=(stream.evaluate_five.task,stream.recursive.shifted,stream.recursive.task)[i%3]
        for k,row in enumerate(r["rows"]):
            assert row["trials"]<=65 and row["screening"]["reserve_columns"]<=192
            name,_,test=generator(731000+1000*i,*divmod(k,4),"final")
            assert name==row["source"]
            if row["verified"]:
                cap=stream.Capability.from_json(row["capability"])
                assert cap.expr.size()<=64
                error=max(abs(cap.expr.evaluate(x)-y) for x,y in test)
                assert abs(error-row["error"])<=1e-10 and (error<=1e-6)==row["passed"]
            else:
                assert not row["passed"]
    def series(a,lo=4,hi=80):
        return [mean(int(v["passed"]) for v in runs[i,a]["rows"][lo:hi]) for i in range(30)]
    for a in stream.ARMS:
        rows=[v for i in range(30) for v in runs[i,a]["rows"][4:]]
        print(a, sum(v["passed"] for v in rows),sum(v["verified"] and not v["passed"] for v in rows),
              *(round(sum(runs[i,a][field] for i in range(30)),2) for field in ("cpu","wall")))
    for a,b in [("recursive","no-write"),("fixed","recursive"),("learn","fixed"),
                ("learn","frequency"),("learn","random")]:
        pairs=[(u,v) for i in range(30)
               for u,v in zip(runs[i,a]["rows"][4:],runs[i,b]["rows"][4:],strict=True)]
        wins=[u for u,v in pairs if u["passed"] and not v["passed"]]
        print(a,b,paired(series(a),series(b)),len(wins),
              sum(v["passed"] and not u["passed"] for u,v in pairs),
              "linked",sum(bool(u["matched_parents"]) for u in wins))
    def gains(low,high):
        return [x-y for x,y in zip(series("recursive",low,high),series("no-write",low,high))]
    print("change in advantage",paired(gains(40,80),gains(0,40)))
    for low,high in [(0,40),(40,80)]:
        print("writeback",low,paired(series("recursive",low,high),series("no-write",low,high)))


def worlds(name):
    records=read(name)
    assert len(records)==150
    for rules in ("fixed","variable","mixed","drift","scarce"):
        subset=sorted((r for r in records if r["rules"]==rules),key=lambda r:r["history"])
        assert [r["history"] for r in subset]==list(range(30))
        models=[m for r in subset for m in r["models"].values()]
        print(name,rules,"restored",sum(bool(m["recoveries"]) for m in models))
        counts={}
        for a in ("planner","memory","learned"):
            groups=[[v for v in r["rows"] if v["arm"]==a] for r in subset]
            assert all(len(g)==4 for g in groups)
            items=sum(groups,[])
            assert all(len(v["actions"])==v["steps"] and v["nodes"]<=32*v["steps"] for v in items)
            counts[a]=[mean(v["win"] for v in g) for g in groups]
            print(a,sum(v["win"] for v in items),round(sum(v["absolute_error"] for v in items)/
                  sum(v["scored"] for v in items),5),
                  *(round(sum(v[k] for v in items),3) for k in ("cpu","wall")))
        for b in ("planner","memory"):
            changed=wins=losses=0
            for rec in subset:
                for u in rec["rows"]:
                    if u["arm"]=="learned":
                        v,=[r for r in rec["rows"] if r["test"]==u["test"] and r["arm"]==b]
                        changed+=u["actions"]!=v["actions"]
                        wins+=u["win"] and not v["win"]
                        losses+=v["win"] and not u["win"]
            print("vs",b,paired(counts["learned"],counts[b]),changed,wins,losses)


def queries(name):
    data=read(name)
    assert len(data)==1920
    for flag in (True,False):
        series={}
        for a in ("contrast","random","coverage","bootstrap"):
            rows=[r for r in data if r["available"]==flag and r["arm"]==a]
            assert {(r["history"],r["task"]) for r in rows}=={(i,k) for i in range(30) for k in range(8)}
            for r in rows:
                w=r["work"]
                assert w["candidate_evaluations"]<=64*(w["training_fits"]+w.get("committee_fits",0))
                assert r["accepted"]==(r["errors"] or r["passed"])
            series[a]=[mean(r["passed"] for r in rows if r["history"]==i) for i in range(30)]
            print(flag,a,*(round(sum(r[k] for r in rows),3)
                           for k in ("passed","errors","ambiguous","cpu","wall")),
                  paired(series["contrast"],series[a]))


def events():
    data=read("events")
    assert len(data)==180
    for paired_arm in (False,True):
        for kind in ("signal","null","drift"):
            rows=[r for r in data if r["paired"]==paired_arm and r["kind"]==kind]
            assert {r["history"] for r in rows}==set(range(30))
            print(paired_arm,kind,sum(r["found"] for r in rows),sum(r["false"] for r in rows),
                  sum(len(r["nominations"]) for r in rows))


if __name__=="__main__":
    queries("query")
    queries("query-confirm")
    streams()
    worlds("world-initial")
    worlds("world")
    events()
    sensors=read("sensors")
    assert [s["history"] for s in sensors]==list(range(30))
    for arm in ("body","cells","both"):
        from collections import Counter
        print(arm, Counter(s["results"][arm]["reason"] for s in sensors))
