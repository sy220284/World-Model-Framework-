"""Causal windows over independent, observed inventory and knowledge tables.

A window uses only prior observations of one source/episode/entity; its forecast
label is a later observation of that same entity. ``ahead`` is the number of
observation events, not an assumed regular time duration. The actual future
observation time is retained for provenance, never used as an input feature.
Missing numeric observations remain None plus False masks. Types/units and the
vector layout are explicitly declared; no vocabulary or scale is fitted here.
Use episode-level roles selected independently of outcomes. Construct only the
requested role for learning; raw identities may be registered in Memory before
forming windows, including episodes too short to generate a training pair.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import math

from .world import DOMAINS, World


ABI = 1
ROLES = frozenset(("train", "validation", "blind"))
MAX_CONTEXT = 128
MAX_FUTURE = 32
MAX_WINDOW = 64
MAX_AHEAD = 4096
MAX_OBSERVATIONS = 100_000
MAX_SAMPLES = 16_384


def _text(value, name):
    if (not isinstance(value,str) or not value.strip() or value != value.strip()
            or len(value)>256 or "\0" in value):
        raise ValueError(f"invalid {name}")
    return value


def _number(value):
    if type(value) not in (int,float):
        raise ValueError("expected a finite representable number")
    try:
        result=float(value)
    except OverflowError as exc:
        raise ValueError("number outside finite representation") from exc
    if not math.isfinite(result) or (type(value) is int and result != value):
        raise ValueError("nonfinite or inexact numeric representation")
    return 0.0 if result == 0 else result


def _time(value):
    if type(value) is not int or value<0:
        raise ValueError("expected nonnegative integral logical time")
    return value


def _canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)


def _digest(value):
    return sha256(_canonical(value).encode("utf-8")).hexdigest()


def _columns(values, name):
    if not isinstance(values,(tuple,list)) or not 1<=len(values)<=MAX_FUTURE:
        raise ValueError(f"invalid {name} columns")
    columns={}
    for pair in values:
        if not isinstance(pair,(tuple,list)) or len(pair)!=2:
            raise ValueError("columns require (name,unit) pairs")
        field,unit=pair
        _text(field,"column name")
        if field in columns:
            raise ValueError("duplicate column name")
        columns[field]=None if unit is None else _text(unit,"unit")
    return tuple(sorted(columns.items()))


@dataclass(frozen=True,slots=True)
class TemporalSpec:
    """Fixed numeric input/output semantics, independent of observed labels.

    Historical values of a forecast target may be explicitly selected as lagged
    features. The future target row never becomes part of its own context.
    Non-numeric knowledge facts need an explicit numeric feature design; implicit
    categorical encodings are intentionally excluded.
    """
    domain: str
    features: tuple[tuple[str,str|None],...]
    targets: tuple[tuple[str,str|None],...]
    window: int=3
    ahead: int=1
    time_unit: str="logical-step"

    def __post_init__(self):
        if _text(self.domain,"domain") not in DOMAINS:
            raise ValueError("unsupported research domain")
        features=_columns(self.features,"historical")
        targets=_columns(self.targets,"future")
        if type(self.window) is not int or not 1<=self.window<=MAX_WINDOW:
            raise ValueError("window outside supported range")
        if type(self.ahead) is not int or not 1<=self.ahead<=MAX_AHEAD:
            raise ValueError("ahead must be a supported positive observation count")
        if self.window*(len(features)+1)>MAX_CONTEXT:
            raise ValueError("context width exceeds representation contract")
        _text(self.time_unit,"declared time unit")
        # One fact cannot change its unit merely because it becomes a forecast target.
        known=dict(features)
        if any(name in known and known[name]!=unit for name,unit in targets):
            raise ValueError("historical and future units conflict for the same column")
        object.__setattr__(self,"features",features)
        object.__setattr__(self,"targets",targets)

    @property
    def context_schema(self):
        return tuple(column for slot in range(self.window)
                     for column in (*((f"past[{slot}].attr:{name}",unit) for name,unit in self.features),
                                    (f"past[{slot}].age_to_anchor",self.time_unit)))

    @property
    def future_schema(self):
        return tuple((f"future.attr:{name}",unit) for name,unit in self.targets)

    def to_record(self):
        return {"abi":ABI,"domain":self.domain,"features":[list(x) for x in self.features],
                "targets":[list(x) for x in self.targets],"window":self.window,"ahead":self.ahead,
                "time_unit":self.time_unit}

    @classmethod
    def from_record(cls,value):
        keys={"abi","domain","features","targets","window","ahead","time_unit"}
        if not isinstance(value,dict) or set(value)!=keys or type(value["abi"]) is not int or value["abi"]!=ABI:
            raise ValueError("invalid temporal specification record")
        return cls(value["domain"],value["features"],value["targets"],value["window"],value["ahead"],value["time_unit"])

    def signature(self):
        return _digest({"temporal":self.to_record(),"context_schema":self.context_schema,
                        "future_schema":self.future_schema,"forecast_index":"same-entity-observation-offset"})


def _sample_identity(source,episode,entity,signature,history_ids,future_id):
    # Data/role are excluded: editing values or moving an event to another role
    # must not silently produce a fresh sample identity. The raw observation
    # lineage records below guard episode/identity reassignment too.
    return "temporal:"+_digest({"abi":ABI,"source":source,"episode":episode,"entity":entity,
                                 "signature":signature,"history":history_ids,"future":future_id})


def _vector(values,mask,limit):
    if (not isinstance(values,(tuple,list)) or not isinstance(mask,(tuple,list))
            or not 1<=len(values)<=limit or len(mask)!=len(values)):
        raise ValueError("invalid temporal vector shape")
    checked=[]
    for value,visible in zip(values,mask,strict=True):
        if type(visible) is not bool or (value is None)==visible:
            raise ValueError("mask must be True exactly for a known numeric value")
        checked.append(_number(value) if visible else None)
    return tuple(checked),tuple(mask)


@dataclass(frozen=True,slots=True)
class TemporalSample:
    sample_id: str
    episode: str
    entity: str
    source: str
    role: str
    signature: str
    history_ids: tuple[str,...]
    history_times: tuple[int,...]
    future_id: str
    anchor_time: int
    future_time: int
    context: tuple[float|None,...]
    context_mask: tuple[bool,...]
    future: tuple[float|None,...]
    future_mask: tuple[bool,...]

    def __post_init__(self):
        for name in ("sample_id","episode","entity","source","future_id"):
            _text(getattr(self,name),name)
        if self.role not in ROLES:
            raise ValueError("invalid experiment role")
        if (type(self.signature) is not str or len(self.signature)!=64
                or any(c not in "0123456789abcdef" for c in self.signature)):
            raise ValueError("invalid temporal signature")
        if (not isinstance(self.history_ids,(tuple,list)) or not isinstance(self.history_times,(tuple,list))
                or not 1<=len(self.history_ids)<=MAX_WINDOW or len(self.history_ids)!=len(self.history_times)):
            raise ValueError("invalid history lineage")
        ids=tuple(_text(x,"history id") for x in self.history_ids)
        times=tuple(_time(x) for x in self.history_times)
        if (len(set(ids))!=len(ids) or self.future_id in ids
                or any(a>=b for a,b in zip(times,times[1:]))
                or times[-1]!=_time(self.anchor_time) or _time(self.future_time)<=self.anchor_time):
            raise ValueError("history must precede the future observation")
        if _sample_identity(self.source,self.episode,self.entity,self.signature,ids,self.future_id)!=self.sample_id:
            raise ValueError("sample identity does not match source and history lineage")
        context,c_mask=_vector(self.context,self.context_mask,MAX_CONTEXT)
        future,f_mask=_vector(self.future,self.future_mask,MAX_FUTURE)
        object.__setattr__(self,"history_ids",ids)
        object.__setattr__(self,"history_times",times)
        object.__setattr__(self,"context",context)
        object.__setattr__(self,"context_mask",c_mask)
        object.__setattr__(self,"future",future)
        object.__setattr__(self,"future_mask",f_mask)

    @property
    def has_target(self):
        """False denotes a completely unlabelled future; no supervised loss."""
        return any(self.future_mask)

    def to_record(self):
        return {"sample_id":self.sample_id,"episode":self.episode,"entity":self.entity,
                "source":self.source,"role":self.role,"signature":self.signature,
                "history_ids":list(self.history_ids),"history_times":list(self.history_times),
                "future_id":self.future_id,"anchor_time":self.anchor_time,"future_time":self.future_time,
                "context":list(self.context),"context_mask":list(self.context_mask),
                "future":list(self.future),"future_mask":list(self.future_mask)}

    @classmethod
    def from_record(cls,record):
        fields=set(cls.__dataclass_fields__)
        if not isinstance(record,dict) or set(record)!=fields:
            raise ValueError("invalid temporal sample record")
        return cls(**record)

    def memory_record(self):
        """Record only through the Memory role argument matching this sample's role."""
        return {"source":self.source,"episode":self.episode,"sample_id":self.sample_id,
                "payload":self.to_record()}


def _roles(world,episode_roles,role):
    if not isinstance(world,World):
        raise ValueError("expected an observed World")
    if len(world.observations)>MAX_OBSERVATIONS:
        raise ValueError("too many observations; use explicit independent episode batches")
    episodes={_text(row.episode,"episode") for row in world.observations}
    if (not isinstance(episode_roles,Mapping) or set(episode_roles)!=episodes
            or any(not isinstance(value,str) or value not in ROLES for value in episode_roles.values())):
        raise ValueError("assign an exact experiment role to every source episode")
    if role is not None and role not in ROLES:
        raise ValueError("invalid requested role")
    return dict(episode_roles)


def _read(row,name,unit):
    value=row.attributes.get(name)
    if value is None:
        return None
    if value.kind=="unknown":
        if value.unit is not None and value.unit!=unit:
            raise ValueError(f"{row.id}: unknown value asserts incompatible unit for {name}")
        return None
    if value.kind!="number" or value.unit!=unit:
        raise ValueError(f"{row.id}: incompatible kind or unit for {name}")
    return _number(value.value)


@dataclass(frozen=True,slots=True)
class TemporalContext:
    """Prediction-only input and trace; never contains future labels or intervals."""
    source: str
    episode: str
    entity: str
    signature: str
    history_ids: tuple[str,...]
    history_times: tuple[int,...]
    anchor_time: int
    context: tuple[float|None,...]
    context_mask: tuple[bool,...]

    def to_record(self):
        return {"source":self.source,"episode":self.episode,"entity":self.entity,
                "signature":self.signature,"history_ids":list(self.history_ids),
                "history_times":list(self.history_times),"anchor_time":self.anchor_time,
                "context":list(self.context),"context_mask":list(self.context_mask)}


def _history_vector(history,spec):
    anchor=history[-1]
    values=tuple(value for row in history for value in
                 (*(_read(row,name,unit) for name,unit in spec.features),
                  _number(anchor.time-row.time)))
    return values,tuple(value is not None for value in values)


def _query_check(world,spec,source,at):
    _text(source,"data source")
    if not isinstance(world,World) or not isinstance(spec,TemporalSpec) or world.domain!=spec.domain:
        raise ValueError("temporal query domain mismatch")
    if len(world.observations)>MAX_OBSERVATIONS:
        raise ValueError("too many observations; use explicit independent episode batches")
    if at is not None:
        _time(at)


def _make_context(rows,spec,source):
    if len(rows)<spec.window:
        return None
    history=sorted(rows,key=lambda row:row.time)[-spec.window:]
    anchor=history[-1]
    values,mask=_history_vector(history,spec)
    return TemporalContext(source,_text(anchor.episode,"episode"),_text(anchor.entity,"entity"),
                           spec.signature(),tuple(_text(row.id,"observation id") for row in history),
                           tuple(row.time for row in history),anchor.time,values,mask)


def latest_context(world:World,spec:TemporalSpec,episode:str,entity:str,at:int|None=None,*,source:str):
    """Return the latest sufficient history of one entity at/before an explicit time.

    No future observation or target column is needed. Insufficient past history
    returns None rather than inventing earlier values.
    """
    _query_check(world,spec,source,at)
    _text(episode,"episode"); _text(entity,"entity")
    rows=[o for o in world.observations if o.episode==episode and o.entity==entity
          and (at is None or o.time<=at)]
    return _make_context(rows,spec,source)


def build_temporal_contexts(world:World,spec:TemporalSpec,source:str,*,at:int|None=None):
    """Latest prediction-only context of each sufficiently observed episode/entity."""
    _query_check(world,spec,source,at)
    groups={}
    for observation in world.observations:
        if at is None or observation.time<=at:
            groups.setdefault((observation.episode,observation.entity),[]).append(observation)
    result=[]
    for _,rows in sorted(groups.items()):
        context=_make_context(rows,spec,source)
        if context is not None:
            if len(result)>=MAX_SAMPLES:
                raise ValueError("temporal query budget exceeded; use explicit entity query")
            result.append(context)
    return tuple(result)


def build_temporal_samples(world:World,spec:TemporalSpec,*,source:str,episode_roles:Mapping[str,str],
                           role:str|None=None,include_unlabelled:bool=True,max_samples:int=MAX_SAMPLES):
    """Generate deterministic windows, filtering entire roles before value access.

    Overlapping windows within a single split are valid. Whole-episode splits are
    required instead of splitting adjacent windows as independent samples. If the
    caller sets include_unlabelled=False, windows with no known future target are
    explicitly omitted; this can change coverage, and should be reported.
    """
    source=_text(source,"data source")
    roles=_roles(world,episode_roles,role)
    if not isinstance(spec,TemporalSpec) or spec.domain!=world.domain:
        raise ValueError("temporal specification domain mismatch")
    if type(include_unlabelled) is not bool or type(max_samples) is not int or not 1<=max_samples<=MAX_OBSERVATIONS:
        raise ValueError("invalid sample budget or missing-target policy")
    groups={}
    for observation in world.observations:
        if role is not None and roles[observation.episode]!=role:
            continue
        _text(observation.id,"observation id")
        _text(observation.entity,"entity")
        groups.setdefault((observation.episode,observation.entity),[]).append(observation)
    result=[]
    signature=spec.signature()
    for (episode,entity),rows in sorted(groups.items()):
        rows.sort(key=lambda o:o.time)
        for anchor_index in range(spec.window-1,len(rows)-spec.ahead):
            history=rows[anchor_index-spec.window+1:anchor_index+1]
            anchor=history[-1]
            later=rows[anchor_index+spec.ahead]
            future=tuple(_read(later,name,unit) for name,unit in spec.targets)
            if not include_unlabelled and all(value is None for value in future):
                continue
            if len(result)>=max_samples:
                raise ValueError("temporal sample budget exceeded; no partial result returned")
            context,context_mask=_history_vector(history,spec)
            ids=tuple(row.id for row in history)
            result.append(TemporalSample(_sample_identity(source,episode,entity,signature,ids,later.id),
                                         episode,entity,source,roles[episode],signature,ids,
                                         tuple(row.time for row in history),later.id,anchor.time,later.time,
                                         context,context_mask,future,
                                         tuple(x is not None for x in future)))
    return tuple(result)


def validate_split_isolation(*batches):
    """Check all selected windows together; identical values are not event identity.

    An observation may appear in overlapping windows of its one role, source,
    episode, entity and time. A sample itself must not be counted twice. Reliable
    external source IDs are still a caller obligation; relabelling a copied data
    source as independent cannot be detected from numeric values alone.
    """
    samples=set()
    episodes={}
    observations={}
    counts={r:0 for r in sorted(ROLES)}
    for batch in batches:
        for row in batch:
            if not isinstance(row,TemporalSample):
                raise ValueError("expected temporal samples")
            key=(row.source,row.sample_id)
            if key in samples:
                raise ValueError("duplicate temporal sample identity")
            samples.add(key)
            ep=(row.source,row.episode)
            old=episodes.setdefault(ep,row.role)
            if old!=row.role:
                raise ValueError("source episode assigned to different splits")
            lineage=zip((*row.history_ids,row.future_id),(*row.history_times,row.future_time),strict=True)
            for ident,time in lineage:
                raw=(row.source,ident)
                claim=(row.episode,row.entity,time,row.role)
                if observations.setdefault(raw,claim)!=claim:
                    raise ValueError("raw observation identity reassigned across history or split")
            counts[row.role]+=1
    return {"samples":len(samples),"episodes":len(episodes),"observations":len(observations),"roles":counts}


def observation_ledger_records(world:World,*,source:str,episode_roles:Mapping[str,str],role:str|None=None):
    """Raw observation receipts, including short episodes, for the data ledger.

    Construct and register these independently of learning. Pass the selected
    role argument when creating a role-specific batch; never send another role's
    raw record payloads to the learner. Memory stores fingerprints, not labels.
    """
    source=_text(source,"data source")
    roles=_roles(world,episode_roles,role)
    grouped={r:[] for r in sorted(ROLES)}
    for row in world.observations:
        assigned=roles[row.episode]
        if role is None or assigned==role:
            grouped[assigned].append({"source":source,"episode":row.episode,
                                      "sample_id":_text(row.id,"observation id"),"payload":row.to_record()})
    return {r:tuple(rows) for r,rows in grouped.items()}
