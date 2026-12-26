"""Independent labelled inventory experiments; no external model dependencies."""
import copy
import json
import math
from statistics import mean
import unittest

from ywm_research.backends import LearnedBackend, NumericContract, SymbolicBackend
from ywm_research.structure import Capability, Expr
from ywm_research.world import ModelBackend, Observation, Value, World


FEATURES = ("opening", "received")
TARGET = "closing"


def inventory(pairs, episode, *, labelled=True, domain="inventory", unit="items"):
    rows = []
    for i, (opening, received) in enumerate(pairs):
        attrs = {name: Value("number", value, unit)
                 for name, value in zip(FEATURES, (opening, received))}
        if labelled:
            attrs[TARGET] = Value("number", opening + received, unit)
        rows.append(Observation(f"{episode}:{i}", episode, domain, "stationery-A", i, attrs))
    return World(domain, tuple(rows))


def mse(model, world):
    actual = world.examples(FEATURES, TARGET)
    return mean((model.predict(o.features) - o.target) ** 2 for o in actual)


class TestBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = inventory([(a,b) for a in range(2,12,2) for b in range(1,9,2)], "train")
        cls.test = inventory([(3,2),(9,6),(7,4),(5,8)], "holdout")
        cls.model = LearnedBackend.fit(cls.train, FEATURES, TARGET, seed=7, hidden=6,
                                       epochs=400, learning_rate=0.04)

    def test_actual_held_out_prediction_beats_naive_baseline(self):
        baseline = mean((o.features["opening"]-o.target)**2
                        for o in self.test.examples(FEATURES,TARGET))
        error = mse(self.model,self.test)
        self.assertLess(error, baseline * 0.05)
        self.assertEqual(self.model.contract.signature(),self.train.task_signature(FEATURES,TARGET))
        self.assertIsInstance(self.model, ModelBackend)

    def test_deterministic_training_and_learned_representation(self):
        repeat = LearnedBackend.fit(self.train,FEATURES,TARGET,seed=7,hidden=6,
                                   epochs=400,learning_rate=0.04)
        early = LearnedBackend.fit(self.train,FEATURES,TARGET,seed=7,hidden=6,
                                  epochs=1,learning_rate=0.04)
        row = {"opening":5.0,"received":4.0}
        self.assertEqual(repeat.to_record(),self.model.to_record())
        self.assertNotEqual(early.latent_features(row),self.model.latent_features(row))
        self.assertLess(mse(self.model,self.test),mse(early,self.test))
        self.assertEqual(len(self.model.latent_features(row)),6)

    def test_predict_does_not_read_target(self):
        one = self.test.observations[0]
        different = Observation(one.id,one.episode,one.domain,one.entity,one.time,
            {**one.attributes,TARGET:Value("number",999.0,"items")})
        self.assertEqual(self.model.predict_observation(one),self.model.predict_observation(different))
        unlabelled = inventory([(3,2),(9,6)], "forecast",labelled=False)
        result = self.model.predict_world(unlabelled)
        self.assertEqual(len(result),2)
        self.assertEqual(result["forecast:0"],self.model.predict({"opening":3,"received":2}))

    def test_missing_unknown_nonnumeric_or_label_input_rejected(self):
        for row in ({"opening":1},{"opening":1,"received":2,TARGET:3},
                    {"opening":True,"received":2},{"opening":math.nan,"received":2},
                    {"opening":"1","received":2}):
            with self.subTest(row=row),self.assertRaises(ValueError):
                self.model.predict(row)
        row=Observation("x","o","inventory","SKU-A",0,
                        {"opening":Value("number",3,"items"),"received":Value("unknown",unit="items")})
        with self.assertRaises(ValueError):
            self.model.predict_observation(row)
        for world in (inventory([(3,2)],"prediction",domain="numeric",labelled=False),
                      inventory([(3,2)],"prediction",unit="kg",labelled=False)):
            with self.assertRaises(ValueError):
                self.model.predict_world(world)

    def test_exact_finite_scalars_match_world_contract(self):
        row = {"opening": 2**53 + 1, "received": 1}
        symbolic = SymbolicBackend(self.model.contract, Capability(
            ("opening", "received"), Expr.call("add", Expr.var("opening"), Expr.var("received"))))
        for backend in (self.model, symbolic):
            with self.subTest(backend=type(backend).__name__), self.assertRaises(ValueError):
                backend.predict(row)
        bad = self.model.to_record()
        bad["bias"] = 2**53 + 1
        with self.assertRaises(ValueError):
            LearnedBackend.from_record(bad)

    def test_signed_zero_is_canonical_and_padded_contract_names_rejected(self):
        vector = self.model.contract.vector({"opening": -0.0, "received": 0.0})
        self.assertEqual([math.copysign(1, value) for value in vector], [1.0, 1.0])
        for feature in ((" opening", "items"), ("opening ", "items"), ("opening", " items")):
            with self.subTest(feature=feature), self.assertRaises(ValueError):
                NumericContract("inventory", (feature,), "closing", "items")

    def test_serialized_model_has_exact_roundtrip_and_validates_shape(self):
        record=self.model.to_record()
        restored=LearnedBackend.from_record(json.loads(json.dumps(record,allow_nan=False)))
        self.assertEqual(record,restored.to_record())
        self.assertEqual(restored.predict_world(self.test),self.model.predict_world(self.test))
        bad=copy.deepcopy(record)
        bad["weights"]=[[]]
        with self.assertRaises(ValueError):
            LearnedBackend.from_record(bad)
        bad=copy.deepcopy(record)
        bad["feature_scales"]=[0,1]
        with self.assertRaises(ValueError):
            LearnedBackend.from_record(bad)

    def test_training_rejects_missing_labels_and_invalid_config(self):
        incomplete=inventory([(3,2)],"forecast",labelled=False)
        with self.assertRaises(ValueError):
            LearnedBackend.fit(incomplete,FEATURES,TARGET)
        for kwargs in ({"hidden":0},{"epochs":0},{"seed":False},{"learning_rate":0},
                       {"epochs":999999},{"hidden":999}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                LearnedBackend.fit(self.train,FEATURES,TARGET,**kwargs)

    def test_symbolic_backend_uses_same_feat_contract_and_roundtrips(self):
        capability=Capability(("received","opening"),Expr.call("add",Expr.var("received"),
                                                              Expr.var("opening")))
        contract=NumericContract.from_world(self.train,FEATURES,TARGET)
        symbolic=SymbolicBackend(contract,capability)
        self.assertEqual(symbolic.contract.signature(),self.model.contract.signature())
        self.assertEqual(mse(symbolic,self.test),0.0)
        self.assertIsInstance(symbolic,ModelBackend)
        restored=SymbolicBackend.from_record(json.loads(json.dumps(symbolic.to_record())))
        self.assertEqual(restored.predict_world(self.test),symbolic.predict_world(self.test))
        with self.assertRaises(ValueError):
            SymbolicBackend(contract,Capability(("other",),Expr.var("other")))
        with self.assertRaises(ValueError):
            symbolic.predict({"opening":1,"received":2,TARGET:3})
        with self.assertRaises(ValueError):
            symbolic.predict_world(inventory([(3,2)],"forecast",unit="kg",labelled=False))


if __name__=="__main__":
    unittest.main()
