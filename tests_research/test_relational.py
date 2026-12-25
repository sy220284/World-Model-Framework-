"""Relation encoding is tested only on independent inventory/document facts."""
import json
import unittest

from ywm_research.relational import RelationEncoder, RelationFeatureSpec
from ywm_research.world import Observation, Relation, Value, World


def obs(identifier, entity, time, attributes=None, relations=(), *,
        episode="e", domain="inventory"):
    return Observation(identifier, episode, domain, entity, time, attributes or {},
                       tuple(Relation(kind, target) for kind, target in relations))


def qty(value, unit="piece"):
    return Value("number", value, unit)


def features(max_age=None):
    relation = "contains"
    return (
        RelationFeatureSpec("declared", relation, "declared_count"),
        RelationFeatureSpec("known", relation, "known_count", "qty", unit="piece", max_age=max_age),
        RelationFeatureSpec("unknown", relation, "unknown_count", "qty", unit="piece", max_age=max_age),
        RelationFeatureSpec("quantity", relation, "sum", "qty", unit="piece", max_age=max_age),
        RelationFeatureSpec("average", relation, "mean", "qty", unit="piece", max_age=max_age),
        RelationFeatureSpec("lowest", relation, "min", "qty", unit="piece", max_age=max_age),
        RelationFeatureSpec("highest", relation, "max", "qty", unit="piece", max_age=max_age),
    )


def inventory():
    return World("inventory", (
        obs("s3", "bin", 3, {"label": qty(100)}, [("contains", "a"), ("contains", "b")]),
        obs("a1", "a", 1, {"qty": qty(5), "label": qty(100)}),
        obs("b3", "b", 3, {"qty": qty(7)}),
        obs("b2-other", "b", 2, {"qty": qty(999)}, episode="another"),
    ))


class RelationalTests(unittest.TestCase):
    def test_as_of_neighbor_values_and_source_time_are_explicit(self):
        world = inventory()
        encoder = RelationEncoder("inventory", features(), forbidden_attributes=("label",))
        frame = encoder.encode(world, "s3")
        self.assertEqual(frame.numeric_features(), {
            "average": 6.0, "declared": 2.0, "highest": 7.0, "known": 2.0,
            "lowest": 5.0, "quantity": 12.0, "unknown": 0.0,
        })
        self.assertEqual(frame.features["quantity"].unit, "piece")
        self.assertEqual(frame.source_observation_id, "s3")
        self.assertEqual(frame.source_entity, "bin")
        self.assertEqual(frame.source_time, 3)
        evidence = [e for e in frame.evidence if e.feature == "quantity"]
        self.assertEqual([(e.target_entity, e.target_observation_id, e.target_time, e.target_age, e.status)
                          for e in evidence], [("a","a1",1,2,"known"), ("b","b3",3,0,"known")])
        self.assertTrue(all(e.source_time == 3 and e.source_entity == "bin" for e in evidence))
        # Future records (including a changed source relationship) cannot alter this answer.
        extended = world.with_observations(
            obs("a4", "a", 4, {"qty": qty(800)}),
            obs("s4", "bin", 4, {}, [("contains", "z")]),
            obs("z4", "z", 4, {"qty": qty(30)}),
        )
        self.assertEqual(encoder.encode(extended, "s3").to_record(), frame.to_record())
        self.assertEqual(encoder.encode(extended, "s4").numeric_features()["quantity"], 30)

    def test_latest_unknown_and_unobserved_neighbor_do_not_fall_back_or_look_ahead(self):
        world = World("inventory", (
            obs("s3","bin",3,{},[("contains","a"),("contains","b"),("contains","c")]),
            obs("a1","a",1,{"qty":qty(8)}),
            obs("a3","a",3,{"qty":Value("unknown",unit="piece")}),
            obs("b1","b",1,{"qty":qty(4)}),
            obs("b3","b",3,{}),
            obs("c4","c",4,{"qty":qty(10)}),
            obs("c2-other","c",2,{"qty":qty(99)},episode="other"),
        ))
        frame = RelationEncoder("inventory", features()).encode(world, "s3")
        self.assertEqual(frame.numeric_features(), {"declared":3.,"known":0.,"unknown":3.})
        self.assertEqual(frame.features["quantity"], Value("unknown",unit="piece"))
        self.assertEqual(frame.feature_status["quantity"], "incomplete_neighbors")
        evidence = {e.target_entity:e for e in frame.evidence if e.feature == "quantity"}
        self.assertEqual(evidence["a"].status,"unknown_attribute")
        self.assertEqual(evidence["a"].target_time,3)
        self.assertEqual(evidence["b"].status,"missing_attribute")
        self.assertEqual(evidence["b"].target_time,3)
        self.assertEqual(evidence["c"].status,"missing_target")
        self.assertIsNone(evidence["c"].target_observation_id)
        self.assertIsNone(evidence["c"].target_time)
        with self.assertRaises(ValueError):
            frame.numeric_features(require_complete=True)

    def test_aggregates_do_not_assert_zero_for_no_declared_edges(self):
        world = World("inventory",(obs("s","bin",0,{}),))
        frame = RelationEncoder("inventory",features()).encode(world,"s")
        self.assertEqual(frame.features["declared"].value,0)
        self.assertEqual(frame.feature_status["declared"],"declared_members_only")
        self.assertEqual(frame.features["quantity"],Value("unknown",unit="piece"))
        self.assertEqual(frame.feature_status["quantity"],"no_declared_edges")
        self.assertFalse(frame.evidence)

    def test_age_window_is_distinct_from_unknown_or_future(self):
        encoder = RelationEncoder("inventory",features(max_age=1))
        frame = encoder.encode(inventory(),"s3")
        self.assertEqual(frame.numeric_features(),{"declared":2.,"known":1.,"unknown":1.})
        self.assertEqual(frame.features["quantity"].kind,"unknown")
        stale = next(e for e in frame.evidence if e.feature == "quantity" and e.target_entity == "a")
        self.assertEqual((stale.status,stale.target_time,stale.target_age),("stale",1,2))
        self.assertEqual(stale.value, Value("unknown",unit="piece"))

    def test_aliases_are_explicit_and_canonical_duplicates_rejected(self):
        encoder = RelationEncoder("inventory",features(), aliases=(("has_item","contains"),))
        rows = (
            obs("s","bin",1,{},[("has_item","a"),("contains","a")]),
            obs("a","a",1,{"qty":qty(2)}),
        )
        with self.assertRaisesRegex(ValueError,"duplicate"):
            encoder.encode(World("inventory",rows),"s")
        with self.assertRaises(ValueError):
            RelationEncoder("inventory",features(),aliases=(("has_item","other"),))
        unrelated = World("inventory",(obs("s","bin",1,{},[("has_item","a")]),rows[1]))
        no_alias = RelationEncoder("inventory",features()).encode(unrelated,"s")
        self.assertEqual(no_alias.features["quantity"].kind,"unknown")
        self.assertEqual(encoder.encode(unrelated,"s").numeric_features()["quantity"],2.)

    def test_entity_and_vocab_rename_preserve_semantic_contract_but_not_provenance(self):
        first = inventory()
        second = World("inventory",(
            obs("v3","renamed-bin",3,{},[("has_item","other-a"),("has_item","other-b")]),
            obs("v1","other-a",1,{"qty":qty(5)}),
            obs("v2","other-b",3,{"qty":qty(7)}),
        ))
        plain=RelationEncoder("inventory",features())
        aliased=RelationEncoder("inventory",features(),aliases=(("has_item","contains"),))
        self.assertEqual(plain.semantic_signature(),aliased.semantic_signature())
        self.assertNotEqual(plain.contract_digest(),aliased.contract_digest())
        self.assertEqual(plain.encode(first,"s3").features,aliased.encode(second,"v3").features)
        self.assertNotEqual(plain.encode(first,"s3").to_record(),aliased.encode(second,"v3").to_record())
        changed = RelationEncoder("inventory",features(max_age=1))
        self.assertNotEqual(plain.semantic_signature(),changed.semantic_signature())

    def test_types_units_and_targets_are_not_guessed_or_coerced(self):
        spec=RelationFeatureSpec("weight","contains","sum","qty",unit="kg")
        encoder=RelationEncoder("inventory",(spec,))
        frame=encoder.encode(inventory(),"s3")
        self.assertEqual(frame.features["weight"],Value("unknown",unit="kg"))
        self.assertTrue(all(e.status=="incompatible_type" for e in frame.evidence))
        with self.assertRaises(ValueError):
            RelationFeatureSpec("name","contains","mean","title",kind="string")
        with self.assertRaises(ValueError):
            RelationEncoder("inventory",(RelationFeatureSpec("leaky","contains","sum","label",unit="piece"),),
                            forbidden_attributes=("label",))
        with self.assertRaises(ValueError):
            RelationEncoder("inventory",(RelationFeatureSpec("label","contains","declared_count"),),
                            forbidden_attributes=("label",))
        with self.assertRaises(ValueError):
            RelationEncoder("knowledge",features()).encode(inventory(),"s3")
        with self.assertRaises(ValueError):
            encoder.encode(inventory(),"missing")

    def test_document_relationship_uses_only_typed_knownness(self):
        world=World("knowledge",(
            obs("d","chapter",2,{},[("cites","a"),("cites","b")],domain="knowledge"),
            obs("a","a",1,{"title":Value("string","Observed heading")},domain="knowledge"),
            obs("b","b",2,{"title":Value("unknown")},domain="knowledge"),
        ))
        encoder=RelationEncoder("knowledge",(
            RelationFeatureSpec("titles","cites","known_count","title",kind="string"),
            RelationFeatureSpec("missing_titles","cites","unknown_count","title",kind="string"),
        ))
        frame=encoder.encode(world,"d")
        self.assertEqual(frame.numeric_features(),{"missing_titles":1.,"titles":1.})
        self.assertEqual([e.value.kind for e in frame.evidence if e.feature=="titles"],["string","unknown"])

    def test_malformed_contract_and_forged_future_evidence_are_rejected(self):
        from dataclasses import replace
        for args,kwargs in ((("bad","contains",[]),{}),
                            (("bad","contains","sum","qty"),{"kind":[]})):
            with self.subTest(args=args,kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RelationFeatureSpec(*args,**kwargs)
        frame=RelationEncoder("inventory",features()).encode(inventory(),"s3")
        forged=replace(frame.evidence[0],target_time=4,target_age=-1)
        for changes in ({"source_time":0},{"evidence":(forged,*frame.evidence[1:])}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    replace(frame,**changes)

    def test_persistent_contract_and_world_replay_reconstruct_identical_frame(self):
        encoder=RelationEncoder("inventory",features(max_age=4),
                                aliases=(("has_item","contains"),), forbidden_attributes=("label",))
        record=json.loads(json.dumps(encoder.to_record(),ensure_ascii=False))
        restored=RelationEncoder.from_record(record)
        self.assertEqual(restored.contract_digest(),encoder.contract_digest())
        self.assertEqual(restored.semantic_signature(),encoder.semantic_signature())
        world=inventory()
        replay=World.from_jsonl(world.to_jsonl())
        self.assertEqual(restored.encode(replay,"s3").to_record(),
                         encoder.encode(world,"s3").to_record())
        with self.assertRaises(TypeError):
            restored.encode(replay,"s3").features["quantity"] = qty(99)
        invalid={**record,"abi":999}
        with self.assertRaises(ValueError):
            RelationEncoder.from_record(invalid)


if __name__ == "__main__":
    unittest.main()
