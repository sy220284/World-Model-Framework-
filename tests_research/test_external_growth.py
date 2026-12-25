import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ywm_research.memory import Memory
from ywm_research.runtime import learn,predict


def world(path,tag,xs,ys,features=("x","y"),target="cost",labeled=True):
    rows=[]
    for i,(x,y) in enumerate((u,v) for u in xs for v in ys):
        attrs={features[0]:{"kind":"number","unit":"items","value":x},
               features[1]:{"kind":"number","unit":"currency/item","value":y}}
        if labeled: attrs[target]={"kind":"number","unit":"currency","value":x*y}
        rows.append({"id":f"{tag}-{i}","episode":f"{tag}-{i}","domain":"inventory",
                     "entity":f"line-{i}","time":i,"attributes":attrs})
    path.write_text("\n".join(json.dumps(r) for r in rows)+"\n")
    return path


class DurableExternalGrowthTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name); self.db=self.p/"lab.sqlite"
        self.src="test-inventory"
        self.parent=learn(store=self.db,train_path=world(self.p/"t.jsonl","g0",[2,4,7],[1,3,5]),
              validation_path=world(self.p/"v.jsonl","g0v",[9,11],[2,6]),features=["x","y"],target="cost",
              source=self.src,context="inventory.total",stage="理",budget=100)
        self.assertTrue(self.parent["published"])

    def test_reuses_verified_release_after_reopen_with_explicit_semantics(self):
        binding={"release_id":self.parent["release_id"],"target_context":"inventory.renamed",
                 "inputs":[["x","qty"],["y","unit_cost"]],"output":["cost","total"]}
        train=world(self.p/"new.jsonl","g1",[13,17,19],[2,7,11],("qty","unit_cost"),"total")
        validation=world(self.p/"newv.jsonl","g1v",[21,23],[4,8],("qty","unit_cost"),"total")
        r=learn(store=self.db,train_path=train,validation_path=validation,features=["qty","unit_cost"],
                target="total",source=self.src,context="inventory.renamed",stage="理",budget=6,
                reuse=True,reuse_bindings=[binding])
        self.assertTrue(r["published"])
        with Memory(self.db) as m:
            record=m.get(r["release_id"])
            self.assertEqual(record["dependencies"],[self.parent["release_id"]])
            self.assertEqual(record["evidence"]["reuse_bindings"],[binding])
        q=world(self.p/"q.jsonl","query",[29],[12],("qty","unit_cost"),"total",labeled=False)
        self.assertEqual(predict(store=self.db,release_id=r["release_id"],observations_path=q)["predictions"]["query-0"],348)

    def test_exact_forwarding_revalidates_existing_without_wrapper(self):
        r=learn(store=self.db,train_path=world(self.p/"same.jsonl","s1",[31,37,41],[1,4,7]),
              validation_path=world(self.p/"samev.jsonl","s1v",[43,47],[2,3]),features=["x","y"],
              target="cost",source=self.src,context="inventory.total",stage="理",budget=6,reuse=True)
        self.assertTrue(r["published"])
        self.assertEqual(r["release_id"],self.parent["release_id"])
        self.assertTrue(r["revalidated"])

