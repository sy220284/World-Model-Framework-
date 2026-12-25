"""Optional actual YWM downstream transfer, evaluated as a separate secondary arm."""
import json
from pathlib import Path
from time import process_time,perf_counter

from scoring import score,FAILURE

SECOND=json.loads((Path(__file__).resolve().parent/"secondary_protocol.json").read_text())
NAMES=("raw","latent","hybrid")

def evaluate_secondary(fit,spec,shift_groups,scales):
    from ywm_research.representation_transfer import TransferSample,compare_transfer
    idx=tuple(name for name,_ in spec.targets).index(SECOND["target_field_by_domain"][spec.domain])
    outcomes=[]
    for mechanism_id,(groups,order) in enumerate(shift_groups):
        mechanism=f"shift-{mechanism_id}"
        test=[]
        for sample in groups["test"]:
            r=sample.to_record()
            r["future"]=(r["future"][idx],)
            r["future_mask"]=(r["future_mask"][idx],)
            test.append(r)
        def convert(samples):
            return [TransferSample.from_temporal(s,spec,mechanism=mechanism,target_index=idx)
                    for s in samples if s.future_mask[idx]]
        for k in SECOND["support_episode_budgets"]:
            es=set(order[:k])
            support=[s for s in groups["support"] if s.episode in es]
            outcome={"shift":mechanism_id,"support_episodes":k,
                     "target":SECOND["target_field_by_domain"][spec.domain],
                     "observed_support":sum(s.future_mask[idx] for s in support),
                     "observed_selection":sum(s.future_mask[idx] for s in groups["selection"]),
                     "observed_test":sum(s.future_mask[idx] for s in groups["test"]),
                     "support_windows":len(support),"selection_windows":len(groups["selection"]),
                     "test_windows":len(test),"arms":{}}
            start_cpu,start_wall=process_time(),perf_counter()
            try:
                if fit is None or fit.model is None:
                    raise ValueError("no admitted frozen representation")
                support_rows,selection_rows,test_rows=map(convert,(support,groups["selection"],groups["test"]))
                if not all((support_rows,selection_rows,test_rows)):
                    raise ValueError("no observed designated target in a split")
                report=compare_transfer(fit,support_rows,selection_rows,test_rows,
                    target=support_rows[0].target_contract,budget=SECOND["symbolic_candidate_budget"])
                internal=report.to_record()
                outcome["internal_comparison_cpu_seconds"]=report.cpu_seconds
                outcome["internal_comparison_wall_seconds"]=report.wall_seconds
                outcome["symbolic_enabled"]=report.symbolic_enabled
                outcome["effective_candidate_limit_per_arm"]=internal["effective_candidate_limit_per_arm"]
                outcome["readout_candidates"]=internal["readout_candidates"]
                outcome["symbolic_unavailable_reason"]=internal.get("symbolic_unavailable_reason")
                outcome["feature_widths"]={"raw":2*len(fit.model.spec.context_schema),
                    "latent":len(fit.model.feature_names),
                    "hybrid":2*len(fit.model.spec.context_schema)+len(fit.model.feature_names)}
                for arm in NAMES:
                    actual=report.arms[arm]
                    preds=[]
                    for r in test:
                        try:
                            p=actual.readout.predict(fit.model,r["context"],r["context_mask"]) if actual.readout else None
                        except (ValueError,ArithmeticError,TypeError):
                            p=None
                        preds.append((p,))
                    outcome["arms"][arm]={"metrics":score(test,preds,(scales[idx],)),
                        "selected_kind":actual.selected_kind,"candidate_trials":actual.candidate_trials,
                        "training_cpu_seconds":actual.training_cpu_seconds,
                        "selection_cpu_seconds":actual.selection_cpu_seconds,
                        "test_cpu_seconds":actual.test_cpu_seconds,
                        "internal_test": {"mse":actual.test.mse,"evaluated":actual.test.evaluated,
                                          "observations":actual.test.observations}}
                outcome["status"]="completed"
            except (ValueError,ArithmeticError,TypeError,AttributeError) as exc:
                outcome["status"]="unavailable"
                outcome["error"]=f"{type(exc).__name__}: {exc}"
                for arm in NAMES:
                    if arm not in outcome["arms"]:
                        outcome["arms"][arm]={"metrics":score(test,[None]*len(test),(scales[idx],))}
            outcome["measured_cpu_seconds"]=process_time()-start_cpu
            outcome["measured_wall_seconds"]=perf_counter()-start_wall
            outcomes.append(outcome)
    return outcomes
