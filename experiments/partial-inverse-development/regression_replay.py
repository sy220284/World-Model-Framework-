"""Additional post-freeze check on earlier PUBLIC developer fixtures, not blind."""
import argparse
import json
from pathlib import Path
from replay import measure,summarize,digest
import replay
from tests_research.test_bounded_structure import _FAMILIES,task

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    # Original public comparison used 12 tasks x 3 seeds, budget 240,
    # 24 train / 16 validation. Do not retune the new backend from this check.
    replay.BUDGET=240
    replay.ARMS={k:v for k,v in replay.ARMS.items() if k!="fixed"}
    tasks=[]
    for seed in (101,102,103):
        for case in range(len(_FAMILIES)):
            domain,name,rows,y,vr,vy=task(case,seed)
            order=("bounded","decomposed") if (seed+case)%2==0 else ("decomposed","bounded")
            arms={arm:measure(arm,rows,y,vr,vy) for arm in order}
            tasks.append({"domain":domain,"name":name,"seed":seed,"case":case,
                          "training_digest":digest([rows,y]),"validation_digest":digest([vr,vy]),
                          "run_order":order,"arms":arms})
            print(domain,name,seed,[(a,arms[a]["status"],round(arms[a]["cpu_seconds"],3)) for a in order],flush=True)
    summary=summarize(tasks)
    print("SUMMARY",json.dumps(summary,sort_keys=True),flush=True)
    args.output.write_text(json.dumps({
        "scope":"additional post-freeze public regression check, not part of predeclared primary gate",
        "algorithm_frozen_commit":"9bdc3d9ec1fc1f08aa261f414b6eeb85cfaa057f",
        "fixture_source":"tests_research.test_bounded_structure at b740f76",
        "candidate_budget":240,"max_nodes":64,"train_rows":24,"validation_rows":16,
        "seeds":[101,102,103],"summary":summary,"tasks":tasks
    },ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n")

if __name__=="__main__": main()
