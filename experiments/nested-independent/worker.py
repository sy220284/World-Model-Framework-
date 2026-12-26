"""Reads only an arm name and its training records from stdin."""
import json
import signal
import sys
import time

signal.setitimer(signal.ITIMER_PROF, 5.)
from ywm_research.birth import fit
from ywm_research.bounded_structure import fit_structure

arm, data = json.load(sys.stdin)
x, y = zip(*data)
if arm == 'fixed':
    result = fit(x, y, budget=256, max_nodes=64)
else:
    result = fit_structure(x, y, budget=256, max_nodes=64, joint=True, nested=arm == 'nested')
model = result.capability
info = dict(model=model.to_json() if model else None, trials=result.trials,
            nodes=getattr(result, 'expanded_nodes', None), node_rows=result.node_row_cost,
            projection_rows=sum(s.get('orthogonalization_rows', 0)
                                for s in getattr(result, 'stages', ())))
info['cpu'] = time.process_time()
print(json.dumps(info, allow_nan=False))
