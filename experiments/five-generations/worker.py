"""Training sequence only. Emit the full candidate history to the scorer."""
import json
import signal
import sys
import time

signal.setitimer(signal.ITIMER_PROF,30.)
from ywm_research.joint_transfer import TransferStudy

mode,batches = json.load(sys.stdin)
study = TransferStudy(('u','v'),mode=mode)
records = []
for turn,batch in enumerate(batches):
    group = []
    for row in study.generation(batch,budget=64):
        cap = row['capability']
        group.append(dict(source=row['source'],verified=row['verified'],
                          trials=row['trials'],nodes=row['nodes'],
                          sample_work=row['screening'].get('sketch_node_rows',0),
                          linked=bool(row['matched_parents']),model=cap.to_json() if cap else None))
    policy = getattr(study,'policy',None)
    records.append(dict(group=group,modules=len(study.modules),
        hits=sum(policy.hits.values()) if policy else 0,
        delayed=sum(policy.delayed.values()) if policy else 0))
print(json.dumps(dict(cpu=time.process_time(),records=records),allow_nan=False))
