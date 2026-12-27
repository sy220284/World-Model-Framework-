"""Small masked predictive representation for causal tabular research.

This is not a full JEPA implementation. A tanh bottleneck and linear forecast
head learn to predict later observed attributes from earlier observed
attributes, without downstream task labels. The encoder never receives future
values or masks. A variance floor and covariance penalty train against
collapsed latents; independent selection diagnostics can veto publication.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import random
from time import perf_counter, process_time

from .world import DOMAINS


ABI = 1
MAX_CONTEXT = 128
MAX_FUTURE = 32
MAX_LATENT = 8
MAX_ROWS = 4096
MAX_WORK = 30_000_000
MAX_MAGNITUDE = 1e12


def _text(value):
    if not isinstance(value,str) or not value.strip() or value!=value.strip():
        raise ValueError("expected nonempty unpadded text")
    return value


def _number(value):
    if type(value) not in (int,float):
        raise ValueError("finite scalar required")
    try:
        n=float(value)
    except OverflowError as exc:
        raise ValueError("numeric overflow") from exc
    if not math.isfinite(n) or (type(value) is int and n!=value):
        raise ValueError("nonfinite or inexact scalar")
    return 0.0 if n==0.0 else n


def _digest(record):
    return sha256(json.dumps(record,sort_keys=True,ensure_ascii=False,separators=(",",":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


def _is_digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def _record(value,keys):
    if not isinstance(value,dict) or set(value)!=set(keys):
        raise ValueError("invalid representation record")
    return value


def _vector(values,width):
    if not isinstance(values,(tuple,list)) or len(values)!=width:
        raise ValueError("invalid parameter vector")
    return tuple(_number(v) for v in values)


def _masked(values,mask,width):
    if (not isinstance(values,(tuple,list)) or not isinstance(mask,(tuple,list))
            or len(values)!=width or len(mask)!=width):
        raise ValueError("invalid masked vector shape")
    result=[]
    for value,visible in zip(values,mask,strict=True):
        if type(visible) is not bool:
            raise ValueError("mask entries must be boolean")
        if not visible:
            if value is not None:
                raise ValueError("hidden value must be None")
            result.append(None)
        else:
            n = _number(value)
            if abs(n)>MAX_MAGNITUDE:
                raise ValueError("observed magnitude outside supported research scale")
            result.append(n)
    if not any(mask):
        raise ValueError("no visible observation in vector")
    return tuple(result),tuple(mask)


def _schema(columns,limit):
    if not isinstance(columns,(tuple,list)) or not 1<=len(columns)<=limit:
        raise ValueError("invalid semantic column count")
    result=[]
    names=set()
    for item in columns:
        if not isinstance(item,(tuple,list)) or len(item)!=2:
            raise ValueError("invalid semantic column")
        name,unit=item
        _text(name)
        if unit is not None:
            _text(unit)
        if name in names:
            raise ValueError("duplicate column")
        names.add(name)
        result.append((name,unit))
    return tuple(result)


@dataclass(frozen=True,slots=True)
class RepresentationSpec:
    """Ordered context/future schemas from one temporal observation contract."""

    domain: str
    context_schema: tuple[tuple[str,str|None],...]
    future_schema: tuple[tuple[str,str|None],...]
    temporal_signature: str

    def __post_init__(self):
        if _text(self.domain) not in DOMAINS or not _is_digest(self.temporal_signature):
            raise ValueError("invalid temporal semantic contract")
        object.__setattr__(self,"context_schema",_schema(self.context_schema,MAX_CONTEXT))
        object.__setattr__(self,"future_schema",_schema(self.future_schema,MAX_FUTURE))

    @classmethod
    def from_temporal(cls,spec):
        return cls(spec.domain,spec.context_schema,spec.future_schema,spec.signature())

    def signature(self):
        return _digest(self.to_record())

    def to_record(self):
        return {"domain":self.domain,"context_schema":[list(x) for x in self.context_schema],
                "future_schema":[list(x) for x in self.future_schema],
                "temporal_signature":self.temporal_signature}

    @classmethod
    def from_record(cls,record):
        return cls(**_record(record,{"domain","context_schema","future_schema","temporal_signature"}))


@dataclass(frozen=True,slots=True)
class _Pair:
    sample_id: str
    source: str
    episode: str
    history_ids: tuple[str,...]
    future_id: str
    context: tuple
    context_mask: tuple[bool,...]
    future: tuple
    future_mask: tuple[bool,...]


def _pairs(samples,spec,role):
    if not isinstance(samples,Sequence) or isinstance(samples,(str,bytes)) or not 2<=len(samples)<=MAX_ROWS:
        raise ValueError("expected at least two bounded temporal samples")
    result=[]
    seen=set()
    windows=set()
    for sample in samples:
        if getattr(sample,"role",None)!=role or getattr(sample,"signature",None)!=spec.temporal_signature:
            raise ValueError(f"expected {role} samples with matching temporal semantics")
        try:
            source,episode,identifier=map(_text,(sample.source,sample.episode,sample.sample_id))
            if (not isinstance(sample.history_ids,(tuple,list)) or
                    not isinstance(sample.history_times,(tuple,list))):
                raise ValueError("history identity and time lists required")
            history=tuple(map(_text,sample.history_ids))
            future_id=_text(sample.future_id)
            times=tuple(sample.history_times)
            anchor,future_time=sample.anchor_time,sample.future_time
            context,cmask=_masked(sample.context,sample.context_mask,len(spec.context_schema))
            future,fmask=_masked(sample.future,sample.future_mask,len(spec.future_schema))
        except (AttributeError,TypeError) as exc:
            raise ValueError("invalid temporal sample contract") from exc
        if (not history or len(set(history))!=len(history) or future_id in history or
                len(times)!=len(history) or any(type(t) is not int or t<0 for t in times) or
                any(a>=b for a,b in zip(times,times[1:])) or type(anchor) is not int
                or type(future_time) is not int or times[-1]!=anchor or future_time<=anchor):
            raise ValueError("future observation must be strictly after the context history")
        key=(source,identifier)
        window=(source,history,future_id)
        if key in seen or window in windows:
            raise ValueError("duplicate temporal sample identity")
        seen.add(key)
        windows.add(window)
        result.append(_Pair(identifier,source,episode,history,future_id,context,cmask,future,fmask))
    return tuple(result)


def _exposure(rows):
    return ({(s.source,s.episode) for s in rows},
            {(s.source,identifier) for s in rows for identifier in (*s.history_ids,s.future_id)},
            {(s.source,s.sample_id) for s in rows},
            {_digest([s.context,s.context_mask]) for s in rows})


def _disjoint(left,right,strict_context):
    if any(a&b for a,b in zip(left[:3],right[:3],strict=True)):
        raise ValueError("episode, observation or sample identity crosses representation partitions")
    if strict_context and left[3]&right[3]:
        raise ValueError("exact context repeated across strict data partitions")


def _identity_pairs(values):
    if not isinstance(values,(tuple,list)):
        raise ValueError("invalid exposure pairs")
    result=[]
    for item in values:
        if not isinstance(item,(tuple,list)) or len(item)!=2:
            raise ValueError("invalid exposure identity")
        result.append(tuple(map(_text,item)))
    if len(set(result))!=len(result):
        raise ValueError("duplicate exposure identity")
    return tuple(sorted(result))


@dataclass(frozen=True,slots=True)
class RepresentationMetrics:
    rows: int
    episodes: int
    observed_targets: int
    future_counts: tuple[int,...]
    normalized_mse: float
    baseline_normalized_mse: float
    feature_mse: tuple[tuple[str,float|None],...]
    latent_variances: tuple[float,...]
    effective_rank: float
    collapsed: bool

    def to_record(self):
        return {"rows":self.rows,"episodes":self.episodes,"observed_targets":self.observed_targets,
                "future_counts":list(self.future_counts),"normalized_mse":self.normalized_mse,
                "baseline_normalized_mse":self.baseline_normalized_mse,
                "feature_mse":[list(x) for x in self.feature_mse],
                "latent_variances":list(self.latent_variances),"effective_rank":self.effective_rank,
                "collapsed":self.collapsed}


def _covariance(z):
    n,k=len(z),len(z[0])
    means=[sum(row[i] for row in z)/n for i in range(k)]
    centered=[[v-m for v,m in zip(row,means,strict=True)] for row in z]
    cov=[[sum(row[i]*row[j] for row in centered)/n for j in range(k)] for i in range(k)]
    return centered,cov


def _participation_rank(cov):
    # Effective rank by covariance participation ratio, not eigenvalue entropy.
    trace=sum(cov[i][i] for i in range(len(cov)))
    norm2=sum(v*v for row in cov for v in row)
    return trace*trace/norm2 if norm2>0 else 0.0


def _stat(rows,attr,mask_attr,width):
    centers=[]
    scales=[]
    for i in range(width):
        observed=[getattr(row,attr)[i] for row in rows if getattr(row,mask_attr)[i]]
        if not observed:
            raise ValueError("training column is entirely unknown")
        if any(abs(v)>MAX_MAGNITUDE for v in observed):
            raise ValueError("training value outside supported numeric scale")
        center=math.fsum(observed)/len(observed)
        sd=math.sqrt(math.fsum((v-center)**2/len(observed) for v in observed))
        centers.append(center)
        scales.append(sd if sd>1e-12 else 1.0)
    return tuple(centers),tuple(scales)


@dataclass(frozen=True,slots=True)
class PredictiveRepresentation:
    spec: RepresentationSpec
    context_means: tuple[float,...]
    context_scales: tuple[float,...]
    future_means: tuple[float,...]
    future_scales: tuple[float,...]
    encoder_weights: tuple[tuple[float,...],...]
    encoder_bias: tuple[float,...]
    predictor_weights: tuple[tuple[float,...],...]
    predictor_bias: tuple[float,...]
    minimum_variance: float
    minimum_effective_rank: float
    strict_context_isolation: bool
    exposed_episodes: tuple[tuple[str,str],...]
    exposed_observations: tuple[tuple[str,str],...]
    exposed_samples: tuple[tuple[str,str],...]
    exposed_contexts: tuple[str,...]
    training_digest: str

    def __post_init__(self):
        if not isinstance(self.spec,RepresentationSpec):
            raise ValueError("invalid representation spec")
        d,f=len(self.spec.context_schema),len(self.spec.future_schema)
        if (not isinstance(self.encoder_weights,(tuple,list)) or
                not 1<=len(self.encoder_weights)<=min(d,MAX_LATENT)):
            raise ValueError("invalid latent width")
        k=len(self.encoder_weights)
        if not isinstance(self.predictor_weights,(tuple,list)) or len(self.predictor_weights)!=f:
            raise ValueError("invalid predictor shape")
        object.__setattr__(self,"encoder_weights",tuple(_vector(row,2*d) for row in self.encoder_weights))
        object.__setattr__(self,"predictor_weights",tuple(_vector(row,k) for row in self.predictor_weights))
        for name,width in (("context_means",d),("context_scales",d),("future_means",f),
                           ("future_scales",f),("encoder_bias",k),("predictor_bias",f)):
            object.__setattr__(self,name,_vector(getattr(self,name),width))
        if min(*self.context_scales,*self.future_scales)<=0:
            raise ValueError("normalization scale must be positive")
        v,r=_number(self.minimum_variance),_number(self.minimum_effective_rank)
        if not 0<v<1 or not 0<r<=k or type(self.strict_context_isolation) is not bool:
            raise ValueError("invalid collapse threshold or isolation setting")
        object.__setattr__(self,"minimum_variance",v)
        object.__setattr__(self,"minimum_effective_rank",r)
        for name in ("exposed_episodes","exposed_observations","exposed_samples"):
            object.__setattr__(self,name,_identity_pairs(getattr(self,name)))
        if (not isinstance(self.exposed_contexts,(tuple,list)) or
                not all(map(_is_digest,self.exposed_contexts)) or
                len(set(self.exposed_contexts))!=len(self.exposed_contexts) or not _is_digest(self.training_digest)):
            raise ValueError("invalid exposure or training fingerprint")
        object.__setattr__(self,"exposed_contexts",tuple(sorted(self.exposed_contexts)))

    @property
    def feature_names(self):
        return tuple(f"latent_{i}" for i in range(len(self.encoder_weights)))

    def normalized_context(self,context,mask):
        values,mask=_masked(context,mask,len(self.context_means))
        normalized=tuple(_number((v-c)/s) if visible else 0.0
                         for v,c,s,visible in zip(values,self.context_means,self.context_scales,mask,strict=True))
        return normalized+tuple(float(v) for v in mask)

    def encode(self,context,mask):
        x=self.normalized_context(context,mask)
        return tuple(math.tanh(_number(sum(w*v for w,v in zip(row,x,strict=True))+b))
                     for row,b in zip(self.encoder_weights,self.encoder_bias,strict=True))

    def extract(self,context,mask):
        return self.encode(context,mask)

    def predict_future(self,context,mask):
        z=self.encode(context,mask)
        return tuple(_number(c+s*(sum(w*v for w,v in zip(row,z,strict=True))+b))
                     for row,b,c,s in zip(self.predictor_weights,self.predictor_bias,
                                          self.future_means,self.future_scales,strict=True))

    def evaluate(self,holdout):
        rows=_pairs(holdout,self.spec,"blind")
        known=(set(self.exposed_episodes),set(self.exposed_observations),set(self.exposed_samples),
               set(self.exposed_contexts))
        _disjoint(known,_exposure(rows),self.strict_context_isolation)
        return _metrics(self,rows)

    def semantic_digest(self):
        return _digest(self.to_record())

    def to_record(self):
        return {"abi":ABI,"spec":self.spec.to_record(),
                "context_means":list(self.context_means),"context_scales":list(self.context_scales),
                "future_means":list(self.future_means),"future_scales":list(self.future_scales),
                "encoder_weights":[list(x) for x in self.encoder_weights],"encoder_bias":list(self.encoder_bias),
                "predictor_weights":[list(x) for x in self.predictor_weights],"predictor_bias":list(self.predictor_bias),
                "minimum_variance":self.minimum_variance,"minimum_effective_rank":self.minimum_effective_rank,
                "strict_context_isolation":self.strict_context_isolation,
                "exposed_episodes":[list(x) for x in self.exposed_episodes],
                "exposed_observations":[list(x) for x in self.exposed_observations],
                "exposed_samples":[list(x) for x in self.exposed_samples],
                "exposed_contexts":list(self.exposed_contexts),"training_digest":self.training_digest}

    @classmethod
    def from_record(cls,record):
        keys={"abi","spec","context_means","context_scales","future_means","future_scales",
              "encoder_weights","encoder_bias","predictor_weights","predictor_bias","minimum_variance",
              "minimum_effective_rank","strict_context_isolation","exposed_episodes",
              "exposed_observations","exposed_samples","exposed_contexts","training_digest"}
        data=dict(_record(record,keys))
        if type(data.pop("abi")) is not int or record["abi"]!=ABI:
            raise ValueError("incompatible representation ABI")
        data["spec"]=RepresentationSpec.from_record(data["spec"])
        return cls(**data)


def _metrics(model,rows):
    latent=[model.encode(s.context,s.context_mask) for s in rows]
    pred=[model.predict_future(s.context,s.context_mask) for s in rows]
    _,cov=_covariance(latent)
    variances=tuple(cov[i][i] for i in range(len(cov)))
    rank=_participation_rank(cov)
    normalized=[]
    baseline=[]
    errors=[]
    counts=[]
    for i,(name,_) in enumerate(model.spec.future_schema):
        actual=[(p[i],s.future[i]) for p,s in zip(pred,rows,strict=True) if s.future_mask[i]]
        counts.append(len(actual))
        if not actual:
            errors.append((name,None))
            continue
        col=[_number((p-y)**2) for p,y in actual]
        errors.append((name,_number(math.fsum(v/len(col) for v in col))))
        normalized.extend(_number(((p-y)/model.future_scales[i])**2) for p,y in actual)
        baseline.extend(_number(((y-model.future_means[i])/model.future_scales[i])**2) for _,y in actual)
    if not normalized:
        raise ValueError("no observed future evaluation values")
    mse=_number(math.fsum(v/len(normalized) for v in normalized))
    base=_number(math.fsum(v/len(baseline) for v in baseline))
    return RepresentationMetrics(len(rows),len({(s.source,s.episode) for s in rows}),sum(counts),tuple(counts),
        mse,base,tuple(errors),variances,rank,
        min(variances)<model.minimum_variance or rank+1e-12<model.minimum_effective_rank)


@dataclass(frozen=True,slots=True)
class RepresentationFit:
    model: PredictiveRepresentation|None
    status: str
    reason: str
    train: RepresentationMetrics
    selection: RepresentationMetrics
    sample_count: int
    epochs: int
    wall_seconds: float
    cpu_seconds: float
    comparison: dict

    def to_record(self):
        return {"comparison":self.comparison,"model":self.model.to_record() if self.model else None,"status":self.status,
                "reason":self.reason,"train":self.train.to_record(),"selection":self.selection.to_record(),
                "sample_count":self.sample_count,"epochs":self.epochs,"wall_seconds":self.wall_seconds,
                "cpu_seconds":self.cpu_seconds}


def fit_representation(train,selection,*,spec:RepresentationSpec,latent_dim:int=2,seed:int=0,
                       epochs:int=250,learning_rate:float=.04,variance_floor:float=.05,
                       variance_weight:float=1.0,covariance_weight:float=.3,
                       minimum_variance:float=.005,minimum_effective_rank:float|None=None,
                       min_relative_gain:float=.01,strict_context_isolation:bool=False,require_superiority:bool=True):
    """Learn a frozen representation using future observations, not task labels.

    Selection is used once to veto the candidate; it never enters normalization
    or weight updates. Entirely masked contexts or futures are rejected.
    Exact repeated values are allowed across independently identified events
    unless optional strict_context_isolation is explicitly set.
    """
    started,cpu=perf_counter(),process_time()
    if type(require_superiority) is not bool:
        raise ValueError("require_superiority must be an explicit boolean")
    if not isinstance(spec,RepresentationSpec):
        raise ValueError("explicit temporal representation spec required")
    d,f=len(spec.context_schema),len(spec.future_schema)
    if (type(latent_dim) is not int or not 1<=latent_dim<=min(d,MAX_LATENT) or
            type(seed) is not int or type(epochs) is not int or not 1<=epochs<=1000
            or type(strict_context_isolation) is not bool):
        raise ValueError("invalid representation configuration")
    lr,vfloor,vweight,cweight,vmin,gain=map(_number,(learning_rate,variance_floor,
                              variance_weight,covariance_weight,minimum_variance,min_relative_gain))
    rank_min=_number(minimum_effective_rank) if minimum_effective_rank is not None else 1+.3*(latent_dim-1)
    if not (0<lr<=.1 and 0<vmin<=vfloor<1 and 0<vweight<=10 and 0<=cweight<=10
            and 0<rank_min<=latent_dim and 0<=gain<1):
        raise ValueError("invalid optimization or admission threshold")
    rows=_pairs(train,spec,"train")
    val=_pairs(selection,spec,"validation")
    exposures,selection_exposure=_exposure(rows),_exposure(val)
    _disjoint(exposures,selection_exposure,strict_context_isolation)
    n,k=len(rows),latent_dim
    if n*epochs*k*(2*d+f+k)>MAX_WORK:
        raise ValueError("representation work exceeds bounded research budget")
    xm,xs=_stat(rows,"context","context_mask",d)
    ym,ys=_stat(rows,"future","future_mask",f)
    x=[tuple((v-c)/s if known else 0.0 for v,c,s,known in zip(row.context,xm,xs,row.context_mask,strict=True))
       +tuple(float(v) for v in row.context_mask) for row in rows]
    y=[tuple((v-c)/s if known else 0.0 for v,c,s,known in zip(row.future,ym,ys,row.future_mask,strict=True))
       for row in rows]
    visible=sum(sum(r.future_mask) for r in rows)
    rng=random.Random(seed)
    ew=[[rng.uniform(-.7,.7)/math.sqrt(d) for _ in range(d)]+[0.0]*d for _ in range(k)]
    eb=[0.0]*k
    dw=[[rng.uniform(-.5,.5)/math.sqrt(k) for _ in range(k)] for _ in range(f)]
    db=[0.0]*f
    for _ in range(epochs):
        z=[[math.tanh(sum(w*v for w,v in zip(weights,row))+bias)
            for weights,bias in zip(ew,eb)] for row in x]
        centered,cov=_covariance(z)
        dz=[[0.0]*k for _ in rows]
        dwg=[[0.0]*k for _ in range(f)]
        dbg=[0.0]*f
        for index,latent in enumerate(z):
            for j in range(f):
                if not rows[index].future_mask[j]:
                    continue
                pred=sum(w*v for w,v in zip(dw[j],latent))+db[j]
                grad=2*(pred-y[index][j])/visible
                dbg[j]+=grad
                for h in range(k):
                    dwg[j][h]+=grad*latent[h]
                    dz[index][h]+=grad*dw[j][h]
            # Variance floor and off-diagonal covariance penalties. No
            # artificially supplied labels or target encoder are used.
            for h in range(k):
                gap=max(0.0,vfloor-cov[h][h])
                dz[index][h]-=4*vweight*gap*centered[index][h]/n
                dz[index][h]+=2*cweight*sum(cov[h][j]*centered[index][j]
                                            for j in range(k) if j!=h)/n
        ewg=[[0.0]*(2*d) for _ in range(k)]
        ebg=[0.0]*k
        for index,row in enumerate(x):
            for h in range(k):
                grad=dz[index][h]*(1-z[index][h]**2)
                ebg[h]+=grad
                for i in range(2*d):
                    ewg[h][i]+=grad*row[i]
        for h in range(k):
            eb[h]-=lr*ebg[h]
            for i in range(2*d):
                ew[h][i]-=lr*ewg[h][i]
        for j in range(f):
            db[j]-=lr*dbg[j]
            for h in range(k):
                dw[j][h]-=lr*dwg[j][h]
    combined=tuple(tuple(sorted(a|b)) for a,b in zip(exposures,selection_exposure,strict=True))
    training_digest=_digest({"spec":spec.to_record(),"rows":[[r.source,r.episode,r.sample_id,
                            r.history_ids,r.future_id,r.context,r.context_mask,r.future,r.future_mask]
                            for r in rows]})
    candidate=PredictiveRepresentation(spec,xm,xs,ym,ys,ew,eb,dw,db,vmin,rank_min,
                                        strict_context_isolation,*combined,training_digest)
    train_metrics=_metrics(candidate,rows)
    val_metrics=_metrics(candidate,val)
    result=candidate
    reason="independent_prediction_and_representation_checks_passed"
    if train_metrics.collapsed:
        result,reason=None,"collapsed_training_representation"
    elif val_metrics.collapsed:
        result,reason=None,"collapsed_selection_representation"
    elif not all(val_metrics.future_counts):
        result,reason=None,"insufficient_future_column_evidence"
    elif val_metrics.normalized_mse+1e-12>=val_metrics.baseline_normalized_mse*(1-gain):
        result,reason=None,"no_independent_prediction_gain"
    comparison={"preferred":False,"reason":reason}
    if result is not None:
        from .comparators import compare
        try:
            comparison=compare(candidate,rows,val,val_metrics,gain)
        except (ArithmeticError,ValueError):
            comparison={"preferred":False,"reason":"comparator_unavailable"}
        if require_superiority and not comparison["preferred"]:
            result,reason=None,"no_strong_baseline_gain"
    return RepresentationFit(result,"accepted" if result else "rejected",reason,train_metrics,val_metrics,n,
                             epochs,perf_counter()-started,process_time()-cpu,comparison)
