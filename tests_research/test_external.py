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


    def test_revalidation_of_same_active_version_and_raw_exposure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root/"research.sqlite"
            # Use target=stock so changing the input projection still learns
            # the same mechanism and the observation identity stays unchanged.
            def make(name, pairs):
                path=root/(name+".jsonl")
                dataset(path,name,pairs)
                rows=[json.loads(x) for x in path.read_text().splitlines()]
                for row in rows:
                    row["attributes"]["total"]["value"]=row["attributes"]["stock"]["value"]
                path.write_text("\n".join(map(json.dumps,rows)))
                return path
            train=make("train",[(3,3),(7,1),(2,8)])
            val=make("val",[(9,2),(6,8),(5,3)])
            def run(train,val,fields=("stock","received"),context="stock1"):
                return learn(store=store,train_path=train,validation_path=val,
                             features=fields,target="total",source="fixture-reuse",context=context,budget=30)
            first=run(train,val)
            train2=make("train2",[(4,3),(1,1),(8,8)])
            val2=make("val2",[(10,2),(4,8),(11,3)])
            second=run(train2,val2)
            self.assertTrue(second["published"])
            self.assertEqual(first["release_id"],second["release_id"])
            self.assertTrue(second["revalidated"])
            # Same observed training facts are reusable with a different feature
            # projection, using yet another independent validation episode.
            val3=make("val3",[(12,3),(15,9),(14,2)])
            self.assertTrue(run(train,val3,("stock",),"stock2")["published"])

    def test_copy_relabelled_as_validation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            train,val=root/"t.jsonl",root/"v.jsonl"
            pairs=[(3,3),(7,1),(2,8)]
            dataset(train,"train",pairs)
            dataset(val,"different-ids",pairs)
            with self.assertRaisesRegex(ValueError,"overlap"):
                learn(store=root/"bad.sqlite",train_path=train,validation_path=val,
                      features=("stock","received"),target="total",source="fixture-copy",
                      context="copy",budget=10)


if __name__ == "__main__":
    unittest.main()
