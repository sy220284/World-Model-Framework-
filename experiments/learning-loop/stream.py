"""Twenty generations. Score the frozen capabilities only after their last update."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "five-generations"))
import evaluate_five
import recursive
from ywm_research.joint_transfer import TransferStudy
from ywm_research.structure import Capability

ARMS = ("cold","frozen","whole","no-write","recursive","fixed","random","frequency","learn")


def session(job):
    i, arm = job
    seed = 731000+1000*i
    generate = (evaluate_five.task, recursive.shifted, recursive.task)[i%3]
    batches = [[(*generate(seed,t,j,"train"),generate(seed,t,j,"validation")[2])
                for j in range(4)] for t in range(20)]
    cpu,wall = time.process_time(), time.monotonic()
    study = TransferStudy(("u","v"),mode="recursive",writeback=arm!="no-write",
                          edits=arm if arm in ARMS[5:] else None)
    rows, library = [], []
    for t,batch in enumerate(batches):
        if arm=="cold":
            study = TransferStudy(("u","v"),mode="recursive")
        if arm=="whole":
            # Whole, independently verified programs only, with no subtree mining.
            from types import SimpleNamespace
            study.modules = tuple(SimpleNamespace(capability=c) for c in library)
            study.supplement = study.shared = study.history = ()
        frozen = (study.modules, study.supplement, study.history, study.shared)
        results = study.generation(batch,budget=65)
        if arm=="frozen" and t:
            study.modules, study.supplement, study.history, study.shared = frozen
        for r in results:
            cap = r["capability"]
            if arm=="whole" and r["verified"]:
                library = [cap,*library][:12]
            assert r["trials"]<=65 and r["screening"]["reserve_columns"]<=192
            rows.append(dict(r,capability=cap.to_json() if cap else None))
    cpu,wall = time.process_time()-cpu, time.monotonic()-wall
    for k,r in enumerate(rows):
        t,j=divmod(k,4)
        name,_,test=generate(seed,t,j,"final")
        assert r["source"]==name
        train,valid=batches[t][j][2:]
        assert len({tuple(x.values()) for x,y in train+valid+test})==68
        cap=Capability.from_json(r["capability"]) if r["capability"] else None
        r["passed"]=False
        if cap and r["verified"]:
            r["error"]=max(abs(cap.expr.evaluate(x)-y) for x,y in test)
            r["passed"]=r["error"]<=1e-6
    return dict(history=i,arm=arm,cpu=cpu,wall=wall,rows=rows)


if __name__=="__main__":
    jobs=[(i,a) for i in range(30) for a in ARMS]
    random.Random(731000).shuffle(jobs)
    with ProcessPoolExecutor(6) as pool,gzip.open(sys.argv[1],"xt") as out:
        for k,result in enumerate(pool.map(session,jobs)):
            print(json.dumps(result,separators=(",",":")),file=out)
            if k%15==0:
                print(k,flush=True)
