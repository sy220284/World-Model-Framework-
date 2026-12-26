import tempfile
import unittest
from pathlib import Path

from ywm_research.runtime import learn,predict
from test_external_growth import world


class BoundedExternalTests(unittest.TestCase):
    def test_explicit_research_schedule_runs_verified_release(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);db=p/"memory.sqlite"
            train=world(p/"train.jsonl","bounded-train",[2,5,9],[1,3,8])
            validation=world(p/"validation.jsonl","bounded-validation",[11,13],[2,7])
            result=learn(store=db,train_path=train,validation_path=validation,
                source="inventory-test",context="inventory.cost",features=["x","y"],
                target="cost",budget=100,schedule="bounded")
            self.assertTrue(result["published"])
            self.assertEqual(result["schedule"],"bounded")
            self.assertTrue(result["experimental"])
            self.assertGreater(result["candidate_resources"]["expanded_node_budget"],0)
            query=world(p/"query.jsonl","bounded-query",[17],[6],labeled=False)
            self.assertEqual(predict(store=db,release_id=result["release_id"],
                                     observations_path=query)["predictions"]["bounded-query-0"],102)

