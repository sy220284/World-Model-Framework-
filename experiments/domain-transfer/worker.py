"""A single arm, with no access to the synthetic rules or final observations."""
import json
import signal
import sys
import time

signal.setitimer(signal.ITIMER_PROF,30.)
from ywm_research.joint_transfer import TransferStudy

mode,batches = json.load(sys.stdin)
study = TransferStudy(batches[0][1],mode=mode)
records = []
for i,(domain,schema,tasks) in enumerate(batches):
    reports = study.domain(domain,schema,tasks,budget=64)
    for report in reports:
        model = report.pop('capability')
        records.append(dict(**report,generation=i,domain=domain,
                            model=model.to_json() if model else None,
                            library=len(study.modules)))
print(json.dumps(dict(cpu=time.process_time(),records=records,scores=study.scores),allow_nan=False))
