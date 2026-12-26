"""Real training and future prediction CLI, with independently invented inventory records."""
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def records(path, split, n, seed, count=4):
    rng=random.Random(seed)
    rows=[]
    for i in range(n):
        start=rng.uniform(30,80)
        rate=rng.uniform(1,7)
        for t in range(count):
            rows.append({"id":f"{split}:{i}:{t}","episode":f"{split}:{i}",
                         "domain":"inventory","entity":f"{split}-item:{i}","time":t,
                         "attributes":{"stock":{"kind":"number","unit":"items","value":start+rate*t},
                                       "rate":{"kind":"number","unit":"items","value":rate}}})
    path.write_text("\n".join(map(json.dumps,rows)),encoding="utf-8")


class RepresentationCLI(unittest.TestCase):
    def test_train_save_and_forecast_uses_only_past(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            train,selection,query,model=[root/p for p in ("train.jsonl","selection.jsonl","query.jsonl","model.json")]
            records(train,"train",32,17)
            records(selection,"selection",12,23)
            records(query,"query",2,31,count=2)
            cmd=[sys.executable,"-m","ywm_research","train-representation",
                        "--train",str(train),"--selection",str(selection),"--source","synthetic-test",
                        "--features","stock","rate","--targets","stock","rate","--window","2",
                        "--epochs","350","--latent-dim","2","--seed","7","--output",str(model)]
            strict=json.loads(subprocess.check_output(cmd))
            self.assertEqual(strict["fit"]["reason"],"no_strong_baseline_gain")
            self.assertIsNone(strict["fit"]["model"])
            train_run=subprocess.run(cmd[:-1]+[str(root/"research.json"),"--allow-weak-baseline"],
                                     check=True,capture_output=True,text=True)
            model=root/"research.json"
            result=json.loads(train_run.stdout)
            self.assertEqual(result["fit"]["status"],"accepted",result["fit"]["reason"])
            self.assertIsNotNone(result["fit"]["model"])
            call=subprocess.run([sys.executable,"-m","ywm_research","predict-future",
                        "--model",str(model),"--observations",str(query),"--source","synthetic-test"],
                        check=True,capture_output=True,text=True)
            forecasts=json.loads(call.stdout)["forecasts"]
            self.assertEqual(len(forecasts),2)
            for x in forecasts:
                self.assertEqual(x["anchor_time"],1)
                self.assertEqual(set(x["prediction"]),{"stock","rate"})
                self.assertEqual(len(x["latent"]),2)
                self.assertEqual(len(x["history_ids"]),2)
                self.assertNotIn("future_time",x)


if __name__=="__main__":
    unittest.main()
