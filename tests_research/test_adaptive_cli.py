"""Real CLI routing and serialization on independently authored inventory rows."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def dataset(path, episode, pairs, labelled=True):
    rows = []
    for i, (a, b) in enumerate(pairs):
        attrs = {"opening": {"kind":"number","unit":"items","value":a},
                 "incoming":{"kind":"number","unit":"items","value":b}}
        if labelled:
            attrs["closing"]={"kind":"number","unit":"items","value":a+b}
        rows.append({"id":f"{episode}:{i}","episode":f"{episode}:{i}",
                     "domain":"inventory","entity":"item","time":0,"attributes":attrs})
    path.write_text("\n".join(map(json.dumps,rows)),encoding="utf-8")


class AdaptiveCLI(unittest.TestCase):
    def test_route_roundtrip_and_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            train,selection,query,model=[root/name for name in ("train.jsonl","selection.jsonl","query.jsonl","route.json")]
            dataset(train,"train",[(2,3),(5,2),(6,5),(9,7),(10,6),(4,1)])
            dataset(selection,"selection",[(12,3),(7,7),(6,2),(11,8)])
            dataset(query,"query",[(4,9),(14,1)],labelled=False)
            call=subprocess.run([sys.executable,"-m","ywm_research","route",
                        "--train",str(train),"--selection",str(selection),
                        "--features","opening","incoming","--target","closing",
                        "--max-mse","0.000001","--max-abs-error","0.001",
                        "--strategy","staged","--symbolic-schedule","adaptive",
                        "--max-inference-seconds-per-row","0.1",
                        "--output",str(model)],capture_output=True,text=True,check=True)
            self.assertTrue(model.exists())
            routed=json.loads(call.stdout)
            self.assertEqual(routed["strategy"],"staged")
            self.assertEqual(routed["symbolic_schedule"],"adaptive")
            self.assertEqual(routed["selected_backend"],"symbolic")
            call=subprocess.run([sys.executable,"-m","ywm_research","route-predict",
                        "--model",str(model),"--observations",str(query)],
                        capture_output=True,text=True,check=True)
            result=json.loads(call.stdout)
            self.assertAlmostEqual(result["predictions"]["query:0"],13,places=5)
            self.assertAlmostEqual(result["predictions"]["query:1"],15,places=5)


    def test_diagnose_records_open_gap_on_repeated_independent_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"feedback.jsonl"
            path.write_text("\n".join(json.dumps({"event_id":f"e{i}", "context":"inventory",
                "episode":f"count{i}","features":{"stock":10},"prediction":10,
                "outcome":14,"role":"learning","model_id":"baseline"}) for i in range(8)))
            call=subprocess.run([sys.executable,"-m","ywm_research","diagnose",
                                  "--feedback",str(path),"--abs-tol","0.5"],
                                capture_output=True,text=True,check=True)
            report=json.loads(call.stdout)
            self.assertEqual(report["decisions"][-1]["classification"],"systematic_bias")
            self.assertEqual(report["decisions"][-1]["action"],"open")


if __name__=="__main__":
    unittest.main()
