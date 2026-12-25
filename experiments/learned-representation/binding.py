"""Bind the frozen independent corpus to the documented public temporal API.

No choice of data, thresholds, architecture, or fitting criterion is made here.
The independent expected vectors are rebuilt from the source observations and
cross-checked against actual YWM windows. Called first on a public toy sample.
"""
from ywm_research.world import Observation, Value, World
from ywm_research.temporal import TemporalSpec, build_temporal_samples, validate_split_isolation

def make_spec(domain,fields):
    columns=tuple((field,"count") for field in fields)
    spec=TemporalSpec(domain,columns,columns,window=3,ahead=1)
    assert spec.features==tuple(sorted(columns)) and spec.targets==tuple(sorted(columns))
    assert len(spec.context_schema)==21 and len(spec.future_schema)==6
    return spec

def bind(episodes, fields, spec, source, role):
    if len(set(fields))!=len(fields): raise ValueError("duplicate corpus fields")
    index={name:i for i,name in enumerate(fields)}
    assert tuple(n for n,_ in spec.features)==tuple(sorted(fields))
    observations=[]
    expected={}
    for ep in episodes:
        for item in ep["observations"]:
            attrs={name:Value("unknown",unit="count") if v is None else Value("number",v,"count")
                   for name,v in zip(fields,item["values"],strict=True)}
            observations.append(Observation(item["id"],ep["episode"],spec.domain,ep["entity"],
                                            item["time"],attrs))
        for i in range(2,len(ep["observations"])-1):
            history=ep["observations"][i-2:i+1]
            future=ep["observations"][i+1]
            context=tuple(v for row in history for v in (
                *(row["values"][index[name]] for name,_ in spec.features),
                float(history[-1]["time"]-row["time"])))
            target=tuple(future["values"][index[name]] for name,_ in spec.targets)
            expected[(ep["episode"],future["id"])]=(tuple(row["id"] for row in history),context,target)
    group=build_temporal_samples(World(spec.domain,tuple(observations)),spec,source=source,
        episode_roles={ep["episode"]:role for ep in episodes},role=role,include_unlabelled=False)
    if len(group)!=len(expected): raise ValueError("actual and frozen expected window counts differ")
    for sample in group:
        key=(sample.episode,sample.future_id)
        history,context,target=expected.pop(key)
        if (sample.history_ids!=history or sample.context!=context or sample.future!=target
            or sample.context_mask!=tuple(v is not None for v in context)
            or sample.future_mask!=tuple(v is not None for v in target)
            or sample.role!=role or sample.source!=source
            or sample.future_id in sample.history_ids):
            raise ValueError("actual temporal sample differs from independent causal input")
    assert not expected
    return group

def rows(group):
    return [s.to_record() for s in group]

def persistence_indices(spec):
    """Map each future field name to the same three historical field indices."""
    names=[name for name,unit in spec.context_schema]
    output=[]
    for target,_ in spec.targets:
        output.append(tuple(names.index(f"past[{t}].attr:{target}") for t in (2,1,0)))
    return tuple(output)

def verify_public():
    fields=("on_hand","reserved","receipts","releases","open_orders","on_shelf")
    raw=([26,4,2,5,9,18],[25,5,3,4,8,18],[23,5,None,5,8,16],
         [25,6,7,5,11,18],[25,None,4,4,7,19])
    ep={"episode":"public-episode","entity":"public-entity","observations":[
        {"id":f"public-{t}","time":t,"values":r} for t,r in enumerate(raw)]}
    spec=make_spec("inventory",fields)
    group=bind([ep],fields,spec,"public-data","train")
    assert len(group)==2
    assert len(group[0].context)==21
    assert group[0].future==tuple(raw[3][fields.index(name)] for name,_ in spec.targets)
    assert len(persistence_indices(spec))==6
    return {"context_width":len(group[0].context),"future_width":len(group[0].future),
            "public_windows":len(group)}
