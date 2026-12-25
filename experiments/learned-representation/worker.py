"""One fresh-process independent batch runner for the presealed benchmark.

The implementation under test receives only source train/validation to fit its
encoder. Final observations are used for immutable feature extraction and for
the independent scorer, never for admission, learning or hyperparameter choice.
No raw labels, contexts, predictions, latent vectors or fitted weights appear
in the returned results.
"""
import json
import random
import sys
from time import perf_counter, process_time
import resource
from statistics import fmean

from corpus import PLAN
from binding import make_spec, bind, rows, persistence_indices, validate_split_isolation
from scoring import (measure, source_target_stats, source_context_stats, score, raw_features,
                     last_visible, mean_predictions, readout_search, predict_readout,
                     latent_diagnostics)

ARMS=tuple(PLAN["arms"])

def timing_start():
    return perf_counter(),process_time()

def timing_end(start):
    return {"wall_seconds":perf_counter()-start[0],
            "cpu_seconds":process_time()-start[1]}

def unscored(rows_,scales):
    return score(rows_,[None]*len(rows_),scales)

def observed_means(group, fallback):
    return tuple(fmean(visible) if (visible:=[r["future"][j] for r in group if r["future_mask"][j]]) else m
                 for j,m in enumerate(fallback))

def store_prediction(rows_,fun,scales):
    started=timing_start()
    predicted=fun()
    elapsed=timing_end(started)
    return score(rows_,predicted,scales),elapsed

def accumulated(results, elapsed):
    for k,v in elapsed.items(): results[k]=results.get(k,0.)+v

def partition(batch):
    domain=batch["domain"];fields=batch["fields"];source=batch["batch_id"]
    spec=make_spec(domain,fields)
    source_groups={k:bind(eps,fields,spec,source,
                          "train" if k=="train" else "validation" if k=="selection" else "blind")
                   for k,eps in batch["source"].items()}
    shift_groups=[]
    for shift in batch["shift"]:
        group={k:bind(eps,fields,spec,source,
                      "train" if k=="support" else "validation" if k=="selection" else "blind")
               for k,eps in shift.items()}
        groups=[*group.values()]
        # Preserve the preregistered support episode prefix, not a rank based
        # on target values or observations selected from the test episode.
        ordered_ep=[ep["episode"] for ep in shift["support"]]
        shift_groups.append((group,ordered_ep))
    isolation=validate_split_isolation(*source_groups.values(),
                                      *(g for group,_ in shift_groups for g in group.values()))
    return spec,source_groups,shift_groups,isolation

def bind_rows(source_groups,shift_groups):
    source={k:rows(g) for k,g in source_groups.items()}
    shifts=[({k:rows(g) for k,g in group.items()},ordered_ep) for group,ordered_ep in shift_groups]
    return source,shifts

def fixed_predictions(arm, rows_, means, idx, model):
    if arm=="mean": return mean_predictions(rows_,means)
    if arm=="last-visible": return last_visible(rows_,means,target_context_indices=idx)
    if arm=="encoder-direct":
        if model is None: return [None]*len(rows_)
        return [model.predict_future(r["context"],r["context_mask"]) for r in rows_]
    raise ValueError("not an independent fixed arm")

def choose_mean_or_last(arm, source_train, support, selection, idx, means, scales):
    trials=[]
    for name, training in (("support-only",support),("source+support",source_train+support)):
        m=observed_means(training,means)
        result=score(selection,fixed_predictions(arm,selection,m,idx,None),scales)
        trials.append({"fit_mode":name,"nrmse":result["nrmse"],"training_windows":len(training),
                       "observed_training_targets":sum(sum(r["future_mask"]) for r in training)})
        key=(result["nrmse"],len(training),name)
        if len(trials)==1 or key<best:
            best=key; chosen=m; selected=trials[-1]
    return chosen,{"selected":selected,"trials":trials}

def fixed_arm(arm,source,shifts,stats,idx,model):
    means,scales=stats
    res={"status":"completed" if model is not None or arm!="encoder-direct" else "unavailable",
         "source":{},"shift":[],"stage_timing":{"search":{},"predict":{}}}
    for name in ("clean_test","missing_test"):
        res["source"][name],elapsed=store_prediction(source[name],lambda name=name:
            fixed_predictions(arm,source[name],means,idx,model),scales)
        accumulated(res["stage_timing"]["predict"],elapsed)
    for group,ordered_ep in shifts:
        outcomes={}
        for k in ([0] if arm=="encoder-direct" else PLAN["support_episode_budgets"]):
            selected=set(ordered_ep[:k])
            support=[r for r in group["support"] if r["episode"] in selected]
            elapsed=timing_start()
            if arm!="encoder-direct":
                predicted_mean,search=choose_mean_or_last(arm,source["train"],support,
                                                           group["selection"],idx,means,scales)
            else:
                predicted_mean=means;search={"selected":None,"trials":[]}
            accumulated(res["stage_timing"]["search"],timing_end(elapsed))
            report,elapsed=store_prediction(group["test"],lambda:
                fixed_predictions(arm,group["test"],predicted_mean,idx,model),scales)
            accumulated(res["stage_timing"]["predict"],elapsed)
            outcomes[str(k)]={"metrics":report,"readout_search":search,"support_episodes":k,
                              "support_windows":len(support),
                              "observed_support_targets":sum(sum(r["future_mask"]) for r in support)}
        res["shift"].append(outcomes)
    return res

def feature_rows(arm, r, context_stats, model):
    if arm=="raw":
        return raw_features(r,context_stats)
    if model is None:
        raise ValueError("no admitted frozen representation")
    latent=[model.encode(x["context"],x["context_mask"]) for x in r]
    if arm=="latent":
        return latent
    if arm=="raw+latent":
        return [tuple(a)+tuple(b) for a,b in zip(raw_features(r,context_stats),latent,strict=True)]
    raise ValueError("unknown feature arm")

def readout_arm(arm,source,shifts,stats,model):
    means,scales=stats
    res={"status":"completed","source":{},"shift":[],
         "stage_timing":{"transform_train_selection":{},"transform_test":{},"search":{},"predict":{}}}
    ctx=source_context_stats(source["train"])
    def transform(group,test=False):
        started=timing_start()
        out=feature_rows(arm,group,ctx,model)
        accumulated(res["stage_timing"]["transform_test" if test else "transform_train_selection"],timing_end(started))
        return out
    def search(options,select,select_features):
        started=timing_start()
        m,r=readout_search(options,select,select_features,scales)
        accumulated(res["stage_timing"]["search"],timing_end(started))
        return m,r
    def predict(m,r,x):
        result,elapsed=store_prediction(r,lambda:predict_readout(m,x) if m else [None]*len(r),scales)
        accumulated(res["stage_timing"]["predict"],elapsed)
        return result
    failure=None
    try:
        x_source=transform(source["train"])
        x_select=transform(source["selection"])
        fitted,selection=search([("source",source["train"],x_source)],source["selection"],x_select)
        res["source_readout_search"]=selection
        for name in ("clean_test","missing_test"):
            res["source"][name]=predict(fitted,source[name],transform(source[name],test=True))
        for group,ordered_ep in shifts:
            x_support=transform(group["support"])
            x_selection=transform(group["selection"])
            x_test=transform(group["test"],test=True)
            outcomes={}
            for k in PLAN["support_episode_budgets"]:
                ep=set(ordered_ep[:k])
                support=[]; feats=[]
                for r,x in zip(group["support"],x_support,strict=True):
                    if r["episode"] in ep:
                        support.append(r); feats.append(x)
                opts=[("support-only",support,feats),("source+support",source["train"]+support,x_source+feats)]
                readout,selection=search(opts,group["selection"],x_selection)
                outcomes[str(k)]={"metrics":predict(readout,group["test"],x_test),"readout_search":selection,
                    "support_episodes":k,"support_windows":len(support),
                    "observed_support_targets":sum(sum(r["future_mask"]) for r in support)}
            res["shift"].append(outcomes)
    except (ValueError,TypeError,ArithmeticError) as exc:
        failure=f"{type(exc).__name__}: {exc}"
    if failure:
        res["status"]="unavailable"
        res["error"]=failure
        # Preserve completed outcomes; disclose rather than skip failed units.
        for name in ("clean_test","missing_test"):
            if name not in res["source"]:res["source"][name]=unscored(source[name],scales)
        for i,(group,ordered_ep) in enumerate(shifts):
            if i>=len(res["shift"]):res["shift"].append({})
            for k in PLAN["support_episode_budgets"]:
                key=str(k)
                if key not in res["shift"][i]:
                    res["shift"][i][key]={"metrics":unscored(group["test"],scales),
                                          "support_episodes":k,"error":failure}
    return res

def evaluate_batch(batch):
    from ywm_research.representation import RepresentationSpec,fit_representation,PredictiveRepresentation
    begin=timing_start()
    spec,source_groups,shift_groups,isolation=partition(batch)
    source,shifts=bind_rows(source_groups,shift_groups)
    data_timing=timing_end(begin)
    means_scales=source_target_stats(source["train"])
    idx=persistence_indices(spec)
    pretraining=timing_start()
    fit=None; error=None; model=None
    try:
        fit=fit_representation(source_groups["train"],source_groups["selection"],
                               spec=RepresentationSpec.from_temporal(spec),seed=batch["seed"],**PLAN["model"])
        model=fit.model
    except (ValueError,ArithmeticError,TypeError) as exc:
        error=f"{type(exc).__name__}: {exc}"
    pretraining_time=timing_end(pretraining)
    if fit:
        admission={"status":fit.status,"reason":fit.reason,"sample_count":fit.sample_count,
                   "epochs":fit.epochs,"train":fit.train.to_record(),"selection":fit.selection.to_record(),
                   "internal_cpu_seconds":fit.cpu_seconds,"internal_wall_seconds":fit.wall_seconds}
    else:
        admission={"status":"error","reason":error}
    diagnostics={}
    if model is not None:
        expected_exposure={(s.source,s.episode) for g in (source_groups["train"],source_groups["selection"]) for s in g}
        if set(model.exposed_episodes)!=expected_exposure:
            raise ValueError("pretrained representation exposure differs from source-only inputs")
        # The prediction API accepts only context and mask. Round-trip a frozen
        # model before readout; verify digest and exact output immutability.
        model_digest=model.semantic_digest()
        rebuilt=PredictiveRepresentation.from_record(model.to_record())
        assert rebuilt.semantic_digest()==model_digest
        sample=source_groups["clean_test"][0]
        assert rebuilt.encode(sample.context,sample.context_mask)==model.encode(sample.context,sample.context_mask)
        model=rebuilt
        for name in ("clean_test","missing_test"):
            g=source_groups[name]
            model.evaluate(g) # independent exposure contract; model does not mutate or fit
            diagnostics[name]=latent_diagnostics([model.encode(s.context,s.context_mask) for s in g])
        for j,(group,_) in enumerate(shift_groups):
            g=group["test"]
            model.evaluate(g)
            diagnostics[f"shift_{j}_test"]=latent_diagnostics([model.encode(s.context,s.context_mask) for s in g])
        assert model.semantic_digest()==model_digest
    else:
        model_digest=None
    results={}
    order=list(ARMS)
    random.Random(batch["seed"]+9001).shuffle(order)
    for arm in order:
        started=timing_start()
        if arm in ("mean","last-visible","encoder-direct"):
            res=fixed_arm(arm,source,shifts,means_scales,idx,model)
        else:
            res=readout_arm(arm,source,shifts,means_scales,model)
        res["end_to_end_excluding_shared_pretrain"]=timing_end(started)
        res["peak_rss_kib_process"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if model is not None and model.semantic_digest()!=model_digest:
            raise ValueError("frozen encoder changed during evaluation")
        results[arm]=res
    from transfer_secondary import evaluate_secondary
    secondary=evaluate_secondary(fit,spec,shift_groups,means_scales[1])
    if model is not None and model.semantic_digest()!=model_digest:
        raise ValueError("frozen encoder changed during actual transfer evaluation")
    return {"batch_id":batch["batch_id"],"domain":batch["domain"],"seed":batch["seed"],
            "spec_signature":spec.signature(),"data_binding":data_timing,
            "partition_isolation":isolation,
            "pretrain":{**admission,**pretraining_time,"model_sha256":model_digest},
            "latent_diagnostics":diagnostics,"arm_order":order,"arms":results,"secondary_transfer":secondary,
            "model_unchanged_after_evaluation":model is None or model.semantic_digest()==model_digest,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}

if __name__=="__main__":
    payload=json.load(sys.stdin)
    print(json.dumps(evaluate_batch(payload),ensure_ascii=False,sort_keys=True,allow_nan=False))
