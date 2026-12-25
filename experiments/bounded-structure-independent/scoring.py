"""Frozen independent low-cost statistical readout and numerical error scoring."""
from statistics import fmean,pstdev
from math import isfinite,sqrt
import time

def clock():return time.perf_counter(),time.process_time()
def elapsed(t):return {"wall_seconds":time.perf_counter()-t[0],"cpu_seconds":time.process_time()-t[1]}

def scale_of(y):
    s=pstdev(y) if len(y)>=2 else 0.
    return s if s>=1e-9 else 1.

def score(y,p,scale,enabled=True):
    if len(y)!=len(p):p=[None]*len(y)
    errors=[];absolute=[];fails=0
    for label,val in zip(y,p,strict=True):
        if not enabled or type(val) not in (int,float) or not isfinite(val):
            e=10.;fails+=1
        else:
            e=abs(label-val)/scale
            if not isfinite(e*e):e=10.;fails+=1
        errors.append(e*e);absolute.append(e*scale)
    nrmse=sqrt(fmean(errors));max_error=max(absolute)
    return {"nrmse":nrmse,"max_abs_error":max_error,"failed_targets":fails,"targets":len(y),
            "passes_error_threshold":bool(enabled and not fails and nrmse<=1e-6 and max_error<=1e-6*max(1.,scale))}

def _solve(matrix,rhs):
    n=len(rhs);a=[list(row)+[v] for row,v in zip(matrix,rhs,strict=True)]
    for k in range(n):
        i=max(range(k,n),key=lambda i:abs(a[i][k]))
        if abs(a[i][k])<1e-16:raise ValueError("singular ridge system")
        a[k],a[i]=a[i],a[k];c=a[k][k]
        for j in range(k,n+1):a[k][j]/=c
        for i in range(n):
            if i==k:continue
            z=a[i][k]
            for j in range(k,n+1):a[i][j]-=z*a[k][j]
    return tuple(row[-1] for row in a)

def _features(row,names,quadratic):
    x=tuple(row[n] for n in names)
    return x+tuple(x[i]*x[j] for i in range(len(x)) for j in range(i,len(x))) if quadratic else x

def fit_stat(rows,y,mode):
    if not rows or len(rows)!=len(y):raise ValueError("empty/mismatched statistical training")
    names=tuple(sorted(rows[0]))
    if any(tuple(sorted(r))!=names for r in rows):raise ValueError("inconsistent predictor schema")
    ym=fmean(y)
    if mode=="training-mean" or len(rows)<2:return {"mean":ym,"names":names,"mode":"training-mean"}
    quadratic=mode=="quadratic-ridge"
    if mode not in ("raw-linear-ridge","quadratic-ridge"):raise ValueError("unknown baseline")
    design=[_features(r,names,quadratic) for r in rows]
    columns=list(zip(*design,strict=True));xm=tuple(fmean(c) for c in columns)
    xs=tuple(scale_of(c) for c in columns)
    normalized=[tuple((z-m)/s for z,m,s in zip(c,xm,xs,strict=True)) for c in design]
    cols=list(zip(*normalized,strict=True));d=len(cols);n=len(rows)
    target=[v-ym for v in y]
    covariance=[[fmean(a*b for a,b in zip(c1,c2,strict=True))+(1e-8 if i==j else 0.)
                 for j,c2 in enumerate(cols)] for i,c1 in enumerate(cols)]
    cross=[fmean(a*b for a,b in zip(c,target,strict=True)) for c in cols]
    weights=_solve(covariance,cross)
    return {"mean":ym,"names":names,"mode":mode,"feature_means":xm,"feature_scales":xs,"weights":weights}

def predict_stat(model,row):
    if model is None:return None
    if model["mode"]=="training-mean":return model["mean"]
    x=_features(row,model["names"],model["mode"]=="quadratic-ridge")
    return model["mean"]+sum(w*(z-m)/s for w,z,m,s in zip(model["weights"],x,model["feature_means"],model["feature_scales"],strict=True))
