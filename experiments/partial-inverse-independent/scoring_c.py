"""Frozen C score and promotion gate. No learning imports."""
import math
from statistics import fmean
def training_scale(train_y):
    mu=fmean(train_y)
    return max(1.,math.sqrt(math.fsum((v-mu)**2 for v in train_y)/len(train_y)))
def score(y,p,scale,enabled):
    assert len(y)==32 and len(p)==32 and scale>=1.
    errors=[];absolute=[];failed=0
    for target,predicted in zip(y,p,strict=True):
        if not enabled or type(predicted) not in (int,float) or not math.isfinite(predicted):
            z=10.;failed+=1
        else:
            z=abs(predicted-target)/scale
            if not math.isfinite(z):z=10.;failed+=1
        errors.append(z*z);absolute.append(z*scale)
    nrmse=math.sqrt(fmean(errors));max_err=max(absolute)
    return {"nrmse":nrmse,"max_abs_error":max_err,"failed_targets":failed,"targets":len(y),
            "passes":bool(enabled and failed==0 and nrmse<=1e-6 and max_err<=1e-6*max(1.,scale))}
def _counts(records):
    return {"passes":sum(bool(r["blind_passed"]) for r in records),"tasks":len(records),
            "penalized_nrmse":fmean(r["admission_score"]["nrmse"] for r in records),
            "descriptive_nrmse":fmean(r["candidate_score"]["nrmse"] for r in records),
            "external_cpu":sum(r["external_cpu_seconds"] for r in records),
            "external_wall":sum(r["external_wall_seconds"] for r in records),
            "peak_rss_kib":max((r.get("peak_rss_kib") or 0) for r in records)}
def summarize(rows):
    arms=("fixed","bounded","decomposed")
    assert len(rows)==162 and len({(r["arm"],r["task_id"]) for r in rows})==162
    assert set(r["arm"] for r in rows)==set(arms)
    results={}
    for arm in arms:
        records=[r for r in rows if r["arm"]==arm]
        assert len(records)==54
        by={}
        for axis in ("domain","complexity","mechanism_family"):
            groups=sorted({r[axis] for r in records})
            by[axis]={group:_counts([r for r in records if r[axis]==group]) for group in groups}
        results[arm]={"overall":_counts(records),"by":by}
    fixed={r["task_id"]:r for r in rows if r["arm"]=="fixed"}
    bounded={r["task_id"]:r for r in rows if r["arm"]=="bounded"}
    decomposed={r["task_id"]:r for r in rows if r["arm"]=="decomposed"}
    assert fixed.keys()==bounded.keys()==decomposed.keys()
    comparisons={}
    for name,base in (("bounded",bounded),("fixed",fixed)):
        wins=[tid for tid in base if not base[tid]["blind_passed"] and decomposed[tid]["blind_passed"]]
        losses=[tid for tid in base if base[tid]["blind_passed"] and not decomposed[tid]["blind_passed"]]
        passes0=sum(r["blind_passed"] for r in base.values())
        family_delta={k:v["passes"]-results[name]["by"]["mechanism_family"][k]["passes"] for k,v in results["decomposed"]["by"]["mechanism_family"].items()}
        comparisons[name]={"wins":wins,"losses":losses,"ties":54-len(wins)-len(losses),
                           "retention_passed_baseline_tasks":passes0-len(losses),"baseline_passes":passes0,
                           "family_net_gain":family_delta,"improved_families":sorted(k for k,v in family_delta.items() if v>=1)}
    baseline=results["bounded"];new=results["decomposed"]
    floor=[{"axis":axis,"value":k} for axis in ("domain","complexity") for k,v in new["by"][axis].items()
           if v["passes"]<baseline["by"][axis][k]["passes"]]
    gain= len(comparisons["bounded"]["improved_families"])>=2
    quality= new["overall"]["passes"]>=baseline["overall"]["passes"] and new["overall"]["penalized_nrmse"]<=baseline["overall"]["penalized_nrmse"]
    retention=not comparisons["bounded"]["losses"]
    budget=all(not r["budget_violation"] for r in rows)
    cpu_ratio=new["overall"]["external_cpu"]/max(1e-12,baseline["overall"]["external_cpu"])
    resource=cpu_ratio<=1.25 and all(r.get("auxiliary_work_measurement_complete",False) for r in rows if r["arm"]=="decomposed")
    return {"arms":results,"comparisons":comparisons,"primary_family_gain_gate":gain,"primary_quality_gate":quality,
            "retention_gate":retention,"noninferiority_violations":floor,"budget_gate":budget,"cpu_ratio_to_bounded":cpu_ratio,
            "resource_gate":resource,"net_gain_gate":gain and quality and retention and not floor and budget and resource}
