"""Externally supplied inventory records exercise the same research contracts."""
import json
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path

from ywm_research.runtime import learn, predict


def dataset(path, episode, pairs, labels=True):
    records = []
    for i, (a,b) in enumerate(pairs):
        attrs = {"stock": {"kind":"number","unit":"items","value":a},
                 "received":{"kind":"number","unit":"items","value":b}}
        if labels:
            attrs["total"] = {"kind":"number","unit":"items","value":a+b}
        records.append({"id":f"{episode}-{i}","episode":episode,"domain":"inventory",
                        "entity":"item","time":i,"attributes":attrs})
    path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")


class ExternalTests(unittest.TestCase):
    def test_learn_and_predict_unlabelled_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, unlabeled = [root/name for name in ("train.jsonl","valid.jsonl","query.jsonl")]
            store = root/"research.sqlite"
            dataset(train, "train", [(3,3),(7,1),(2,8),(1,4)])
            dataset(validation, "validation", [(10,2),(3,8),(5,5)])
            dataset(unlabeled, "query", [(8,2),(7,6)], labels=False)
            result = learn(store=store, train_path=train, validation_path=validation,
                           features=("stock","received"), target="total",
                           source="fixture-A", context="inventory:fixture", budget=100)
            self.assertTrue(result["published"])
            responses = predict(store=store, release_id=result["release_id"], observations_path=unlabeled)
            self.assertAlmostEqual(responses["predictions"]["query-0"],10)
            self.assertAlmostEqual(responses["predictions"]["query-1"],13)
            call = subprocess.run([sys.executable,"-m","ywm_research","predict",
                                   "--store",str(store),"--release",result["release_id"],
                                   "--observations",str(unlabeled)],
                                  capture_output=True,text=True,check=True)
            self.assertEqual(json.loads(call.stdout),responses)
            # Explicitly reused validation episode cannot be presented as fresh training.
            with self.assertRaises(ValueError):
                learn(store=store, train_path=validation, validation_path=train,
                      features=("stock","received"), target="total",
                      source="fixture-A", context="inventory:other", budget=100)


if __name__ == "__main__":
    unittest.main()
