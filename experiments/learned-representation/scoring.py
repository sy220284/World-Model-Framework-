"""Independent frozen protocol readouts and scores. Standard library only.

Evaluation labels are consumed only by score() or explicit train/selection
readout calls. This module does not import YWM or use its losses as evidence.
"""
from collections import defaultdict
from math import isfinite, sqrt
from statistics import fmean, pstdev
from time import perf_counter, process_time
import resource

LAMBDAS = (.01, .1, 1., 10.)
FAILURE = 10.
PASS_NRMSE = .65

def _vfinite(x):
    return type(x) in (int,float) and isfinite(x)

def _check_rows(rows):
    if not rows:
        raise ValueError("empty independent sample group")
    ids=set()
    for r in rows:
        if r["sample_id"] in ids:
            raise ValueError("duplicate sample ID")
        ids.add(r["sample_id"])
        for axis in ("context","future"):
            values=r[axis];mask=r[axis+"_mask"]
            if len(values)!=len(mask) or not all(type(flag) is bool for flag in mask):
                raise ValueError("invalid value-mask shape")
            if not all(_vfinite(v) if flag else v is None for v,flag in zip(values,mask,strict=True)):
                raise ValueError("unknown must not carry a value, observed must be finite")

def source_target_stats(source):
    _check_rows(source)
    columns=zip(*(r["future"] for r in source),strict=True)
    means=[];scales=[]
    for col in columns:
        visible=[v for v in col if v is not None]
        if len(visible)<2:
            raise ValueError("source requires at least 2 observed values per target")
        means.append(fmean(visible))
        sd=pstdev(visible);scales.append(sd if sd>=1e-9 else 1.)
    return tuple(means), tuple(scales)

def source_context_stats(source):
    _check_rows(source)
    means=[];scales=[]
    for col in zip(*(r["context"] for r in source),strict=True):
        visible=[v for v in col if v is not None]
        means.append(fmean(visible) if visible else 0.)
        sd=pstdev(visible) if visible else 0.
        scales.append(sd if sd>=1e-9 else 1.)
    return tuple(means),tuple(scales)

def raw_features(rows,stats):
    means,scales=stats
    return [tuple((v-m)/s if flag else 0. for v,flag,m,s in zip(
        r["context"],r["context_mask"],means,scales,strict=True))
        +tuple(float(flag) for flag in r["context_mask"]) for r in rows]

def last_visible(rows, means, *, target_context_indices):
    """The caller binds corresponding current history fields to future targets.

    Indices in each tuple are ordered newest to oldest. This remains a genuine
    persistence baseline even if the newest measurement is missing.
    """
    return [tuple(next((r["context"][i] for i in indexes if r["context_mask"][i]), mu)
                  for mu,indexes in zip(means,target_context_indices,strict=True))
            for r in rows]

def mean_predictions(rows, means):
    return [means for _ in rows]

def score(rows, predictions, scales):
    """Unknown targets omitted, missing/bad predicted values get fixed penalty.

    Weight targets equally within episode; weight episodes equally. Never
    replace missing true targets with the model output or the source mean.
    """
    _check_rows(rows)
    if len(rows)!=len(predictions):
        raise ValueError("prediction row count does not match independent group")
    sums=defaultdict(lambda: defaultdict(list))
    failures=0;observed=0
    for r,p in zip(rows,predictions,strict=True):
        shape=isinstance(p,(list,tuple)) and len(p)==len(scales)
        for j,(y,flag,s) in enumerate(zip(r["future"],r["future_mask"],scales,strict=True)):
            if not flag: continue
            observed+=1
            if not shape or not _vfinite(p[j]):
                errorsq=FAILURE**2;failures+=1
            else:
                residual=(p[j]-y)/s
                if not _vfinite(residual) or not _vfinite(residual*residual):
                    errorsq=FAILURE**2;failures+=1
                else:
                    errorsq=residual*residual
            sums[r["episode"]][j].append(errorsq)
    if not sums:
        raise ValueError("no observed future facts available for evaluation")
    episode_scores={}
    target_scores=defaultdict(list)
    for ep,cols in sorted(sums.items()):
        normalized_mse={j:fmean(errors) for j,errors in cols.items()}
        episode_scores[ep]=sqrt(fmean(normalized_mse.values()))
        for j,mse in normalized_mse.items():
            target_scores[j].append(sqrt(mse))
    n=len(episode_scores)
    nrmse=fmean(episode_scores.values())
    passing=sum(v<=PASS_NRMSE for v in episode_scores.values())
    return {"nrmse":nrmse,"episode_count":n,"passed_episodes":passing,"pass_rate":passing/n,
            "episode_nrmse":episode_scores,
            "target_nrmse":{str(j):fmean(vals) for j,vals in sorted(target_scores.items())},
            "observable_targets":observed,"failed_targets":failures}

def _solve(matrix,rhs):
    # Partial pivoted Gauss-Jordan on a small positive ridge system.
    n=len(rhs)
    a=[list(row)+[v] for row,v in zip(matrix,rhs,strict=True)]
    for k in range(n):
        i=max(range(k,n),key=lambda i:abs(a[i][k]))
        if abs(a[i][k])<1e-12: raise ValueError("singular ridge system")
        a[k],a[i]=a[i],a[k]
        pivot=a[k][k]
        for j in range(k,n+1): a[k][j]/=pivot
        for i in range(n):
            if i==k: continue
            s=a[i][k]
            if s:
                for j in range(k,n+1): a[i][j]-=s*a[k][j]
    return tuple(row[-1] for row in a)

def _standardization(features):
    cols=list(zip(*features,strict=True))
    for col in cols:
        if not all(_vfinite(v) for v in col): raise ValueError("nonfinite readout coordinates")
    mean=tuple(fmean(c) for c in cols)
    std=tuple(max(pstdev(c),1e-9) for c in cols)
    return mean,std

def _norm(features,mean,std):
    return [tuple((x-m)/s for x,m,s in zip(f,mean,std,strict=True)) for f in features]

def prepare_readout(rows, features):
    """Labelled sufficient statistics, computed once for each allowed fit set."""
    _check_rows(rows)
    if len(rows)!=len(features) or not features:
        raise ValueError("invalid frozen ridge configuration")
    xm,xs=_standardization(features)
    x=_norm(features,xm,xs)
    out=[]
    for j in range(len(rows[0]["future"])):
        pairs=[(f,r["future"][j]) for f,r in zip(x,rows,strict=True) if r["future_mask"][j]]
        if len(pairs)<2:
            raise ValueError("fewer than 2 observed target values in fitting support")
        z,y=zip(*pairs,strict=True)
        n=len(z);d=len(xm)
        cx=tuple(fmean(c) for c in zip(*z,strict=True));cy=fmean(y)
        centered=[tuple(v-m for v,m in zip(row,cx,strict=True)) for row in z]
        columns=list(zip(*centered,strict=True))
        t=[q-cy for q in y]
        cov=[[sum(a*b for a,b in zip(c1,c2,strict=True))/n
              for c2 in columns] for c1 in columns]
        cross=[sum(a*b for a,b in zip(c,t,strict=True))/n for c in columns]
        out.append((cx,cy,cov,cross))
    return xm,xs,out

def fit_prepared(prepared, alpha):
    if alpha not in LAMBDAS:
        raise ValueError("invalid frozen ridge configuration")
    xm,xs,stats=prepared
    out=[]
    for cx,cy,cov,cross in stats:
        matrix=[[value+(alpha if i==j else 0.) for j,value in enumerate(row)]
                for i,row in enumerate(cov)]
        w=_solve(matrix,cross)
        bias=cy-sum(a*b for a,b in zip(w,cx,strict=True))
        out.append((bias,w))
    return {"means":xm,"scales":xs,"outputs":out,"alpha":alpha}

def fit_readout(rows, features, alpha):
    return fit_prepared(prepare_readout(rows,features),alpha)

def predict_readout(model, features):
    scaled=_norm(features,model["means"],model["scales"])
    return [tuple(b+sum(w*v for w,v in zip(weights,x,strict=True))
                  for b,weights in model["outputs"]) for x in scaled]

def readout_search(fit_options, selection_rows, selection_features, scales):
    """Choose only on independent selection, with deterministic tie handling."""
    independent={r["episode"] for r in selection_rows}
    if not independent: raise ValueError("empty selection")
    trials=[]
    best=None
    model=None
    for name,rows,features in fit_options:
        if independent & {r["episode"] for r in rows}:
            raise ValueError("fit/selection episode overlap")
        try:
            prepared=prepare_readout(rows,features)
            preparation_error=None
        except (ValueError, OverflowError, TypeError) as exc:
            prepared=None; preparation_error=str(exc)
        for alpha in LAMBDAS:
            try:
                if prepared is None: raise ValueError(preparation_error)
                fitted=fit_prepared(prepared,alpha)
                report=score(selection_rows,predict_readout(fitted,selection_features),scales)
                row={"fit_mode":name,"alpha":alpha,"nrmse":report["nrmse"],
                     "training_windows":len(rows),"training_episodes":len({r["episode"] for r in rows}),
                     "observed_training_targets":sum(sum(r["future_mask"]) for r in rows),
                     "failed_targets":report["failed_targets"]}
                # Prefer fewer failures, lower observed selection error, simpler
                # fit mode, stronger ridge if exactly tied.
                key=(row["failed_targets"],row["nrmse"],len(rows),-alpha,name)
                if best is None or key<best:
                    best=key;model=fitted;chosen=row
            except (ValueError, OverflowError, TypeError) as exc:
                row={"fit_mode":name,"alpha":alpha,"error":str(exc)}
            trials.append(row)
    if model is None: return None,{"trials":trials,"selected":None}
    return model,{"trials":trials,"selected":chosen}

def latent_diagnostics(features):
    """Participation ratio of centered covariance, with absolute variance floor."""
    if len(features)<2:
        raise ValueError("need two independent rows for latent diagnostics")
    for row in features:
        if not all(_vfinite(v) for v in row): raise ValueError("nonfinite embedding")
    cols=list(zip(*features,strict=True))
    centered=[tuple(v-fmean(col) for v in col) for col in cols]
    cov=[[fmean(x*y for x,y in zip(a,b,strict=True)) for b in centered] for a in centered]
    variances=[cov[i][i] for i in range(len(cols))]
    trace=sum(variances)
    frob_sq=sum(value*value for row in cov for value in row)
    effective_rank=trace**2/frob_sq if frob_sq>0 else 0.
    return {"rows":len(features),"dimensions":len(cols),"centered_covariance_trace":trace,
            "per_dimension_variance":variances,"effective_rank":effective_rank,
            "noncollapsed":trace>1e-6 and effective_rank>=2.0}

def measure(function,*args,**kwargs):
    wall=perf_counter(); CPU=process_time()
    result=function(*args,**kwargs)
    return result,{"wall_seconds":perf_counter()-wall,"cpu_seconds":process_time()-CPU,
                   "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
