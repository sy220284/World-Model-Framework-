"""A single anonymous scalar fit with no validation or final records."""
import json
import signal
import sys
import time

signal.setitimer(signal.ITIMER_PROF, 6.)
from ywm_research.bounded_structure import fit_structure

mode,training = json.load(sys.stdin)
base,extra = {'base':(256,0),'wide':(512,0),'grow':(256,256)}[mode]
x,y = zip(*training)
r = fit_structure(x,y,budget=base,joint=True,nested=True,deep=True,growth_budget=extra)
tail = next((s for s in r.stages if s['stage']=='residual_graph'),{})
print(json.dumps(dict(model=r.capability.to_json() if r.capability else None,
                      cpu=time.process_time(),fit_cpu=r.cpu_seconds,nodes=r.expanded_nodes,
                      trials=r.trials,tail=tail,node_rows=r.node_row_cost),allow_nan=False))
