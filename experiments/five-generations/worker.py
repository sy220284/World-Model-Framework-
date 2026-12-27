"""Training sequence only. Emit the full candidate history to the scorer."""
import json
import signal
import sys
import time

signal.setitimer(signal.ITIMER_PROF,30.)
from ywm_research.joint_transfer import TransferStudy

# Ablations live only in this isolated experiment process.
audit = sys.argv[1] if len(sys.argv)>1 else None
if audit:
    from ywm_research import joint_transfer as transfer
    if audit == "history_only":
        transfer._DUAL = {}
    elif audit == "selector_only":
        transfer._shared_modules = lambda history, known: ()
    elif audit not in ("baseline","combined"):
        raise ValueError("unknown ablation")

mode,batches = json.load(sys.stdin)
study = TransferStudy(('u','v'),mode='protected' if mode=='wide' else mode)
records = []
for turn,batch in enumerate(batches):
    group = []
    for row in study.generation(batch,budget=65 if mode in ('wide','reserve','recursive') else 64):
        cap = row['capability']
        group.append(dict(source=row['source'],verified=row['verified'],
                          trials=row['trials'],nodes=row['nodes'],
                          sample_work=row['screening'].get('sketch_node_rows',0),
                          extra=row['screening'].get('reserve_trials',0),
                          columns=row['screening'].get('reserve_columns',0),
                          recovered=row['screening'].get('recovered',False),
                          parents=row['screening'].get('supplement',[]),
                          linked=bool(row['matched_parents']),model=cap.to_json() if cap else None))
        if audit:
            group[-1].update(donors=row["matched_parents"],
                             shared=row["screening"].get("shared",[]),
                             dual=row["screening"].get("dual",False))
    policy = getattr(study,'policy',None)
    records.append(dict(group=group,modules=len(study.modules),
        evidence={m.capability.id:list(m.sources) for m in study.supplement},
        hits=sum(policy.hits.values()) if policy else 0,
        delayed=sum(policy.delayed.values()) if policy else 0))
    if audit:
        records[-1]["sources"] = {m.capability.id:list(m.sources) for m in
            (*study.modules,*study.supplement,*getattr(study,"shared",()))}
print(json.dumps(dict(cpu=time.process_time(),records=records),allow_nan=False))
