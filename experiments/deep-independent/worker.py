"""Reads only an arm name and its training records from stdin."""
import json
import signal
import sys
import time

signal.setitimer(signal.ITIMER_PROF, 5.)
from ywm_research.bounded_structure import fit_structure

arm, data = json.load(sys.stdin)
x, y = zip(*data)
if arm not in ('nested','deep'):
    raise ValueError("unknown arm")
result = fit_structure(x,y,budget=256,max_nodes=64,joint=True,nested=True,deep=arm=='deep')
model = result.capability
info = dict(fit_cpu=result.cpu_seconds,
            gain_probes=sum(s.get('gain_probes',0) for s in result.stages),
            updates=sum(s.get('updates',0) for s in result.stages),
            model=model.to_json() if model else None, trials=result.trials,
            nodes=getattr(result, 'expanded_nodes', None), node_rows=result.node_row_cost,
            projection_rows=sum(s.get('orthogonalization_rows', 0)
                                for s in getattr(result, 'stages', ())))
info['cpu'] = time.process_time()
print(json.dumps(info, allow_nan=False))
