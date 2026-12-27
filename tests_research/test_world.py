import csv
from dataclasses import FrozenInstanceError
import io
import json
import math
import unittest

from ywm_research.world import ModelBackend, Observation, Relation, SixStage, Value, World


class SharedTextTests(unittest.TestCase):
    def test_text_contracts_keep_labels_and_boundaries(self):
        from ywm_research import (active_discovery, backends, birth, gaps, growth_memory,
                                  memory, relational, representation, representation_transfer,
                                  stage_tasks, structure, temporal, world)
        plain = (
            (lambda x: world._text(x, name="unit"), "unit: expected nonempty, unpadded text"),
            (lambda x: relational._name(x, label="unit"), "unit: expected nonempty, unpadded text"),
            (backends._text, "expected nonempty unpadded text"),
            (representation._text, "expected nonempty unpadded text"),
            (representation_transfer._text, "nonempty unpadded identifier required"),
            (birth._identifier, "expected nonempty identifier"),
        )
        bounded = (
            (lambda x: memory._text(x, name="source"), "invalid source"),
            (lambda x: temporal._text(x, name="source"), "invalid source"),
            (gaps._id, "expected a nonempty, bounded identifier"),
            (active_discovery._identifier, "expected a bounded nonempty identifier"),
            (growth_memory._text, "expected nonempty unpadded identifier"),
            (stage_tasks._text, "expected bounded task identifier"),
        )
        for check, message in (*plain, *bounded, (structure._name, "nonempty identifier required")):
            self.assertEqual(check("库 存"), "库 存")
            for value in (None, 1, b"x", "", " ", " x", "x\n", "\u3000x"):
                with self.subTest(check=check, value=value), self.assertRaises(ValueError) as error:
                    check(value)
                self.assertEqual(str(error.exception), message)
        for check, _ in plain:
            self.assertEqual(check("库"*257), "库"*257)
            self.assertEqual(check("a\0b"), "a\0b")
        for check, message in bounded:
            self.assertEqual(check("库"*256), "库"*256)
            for value in ("库"*257, "a\0b"):
                with self.assertRaises(ValueError) as error:
                    check(value)
                self.assertEqual(str(error.exception), message)
        self.assertEqual(structure._name("x"*128), "x"*128)
        with self.assertRaises(ValueError):
            structure._name("x"*129)

    def test_offline_publication_rejects_nontext_source_before_search(self):
        from ywm_research.offline_tasks import publish_offline
        world = World("inventory", (stock(),))
        with self.assertRaisesRegex(ValueError, "explicit field selector and source required"):
            publish_offline(None, world, world, world, world, source=123, context="test", fields=["x"])


def stock(record_id="o1", *, episode="supply-01", time=0, domain="inventory", entity="SKU-A"):
    return Observation(record_id, episode, domain, entity, time, {
        "received": Value("number", 3, "items"),
        "opening": Value("number", 7, "items"),
        "closing": Value("number", 10, "items"),
        "category": Value("string", "stationery"),
        "preorder": Value("boolean", False),
    }, (Relation("stored_at", "warehouse-02"),))


def csv_text(rows, fieldnames):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


class TestValues(unittest.TestCase):
    def test_numeric_canonicalization(self):
        self.assertEqual(Value("number", 3, "items"), Value("number", 3.0, "items"))
        self.assertEqual(math.copysign(1, Value("number", -0.0).value), 1.0)

    def test_invalid_values(self):
        invalid = [
            ("number", True, None), ("number", math.inf, None), ("number", math.nan, None),
            ("number", 10**1000, None), ("number", 2**53+1, None), ("number", "3", None),
            ("number", 3, ""), ("string", 4, None), ("string", "x", "items"),
            ("boolean", 1, None), ("boolean", False, "items"), ("unknown", 0, None),
            ("anything", 3, None),
        ]
        for args in invalid:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Value(*args)

    def test_copy_and_unknown_are_explicit(self):
        attrs = {"count": Value("unknown", unit="items")}
        o = Observation("a", "history", "inventory", "SKU-A", 0, attrs)
        attrs["count"] = Value("number", 3, "items")
        self.assertEqual(o.attributes["count"].kind, "unknown")
        with self.assertRaises(TypeError):
            o.attributes["new"] = Value("number", 0)
        with self.assertRaises(FrozenInstanceError):
            o.attributes["count"].value = 0

    def test_bad_observation(self):
        for domain, entity, t in [("inventory","",0), ("inventory","SKU",-1),
                                  ("inventory","SKU",True), ("unsupported","SKU",0)]:
            with self.subTest(t=t), self.assertRaises(ValueError):
                Observation("a","history",domain,entity,t,{"count": Value("number",1)})
        with self.assertRaises(ValueError):
            Observation("a","history","inventory","SKU",1,{"count":1})
        with self.assertRaises(ValueError):
            Observation("a","history","inventory","SKU",1,{},(
                Relation("stored_at","warehouse"), Relation("stored_at","warehouse")))


class TestWorld(unittest.TestCase):
    def test_canonical_and_as_of(self):
        old,new = stock("a"),stock("b",time=2)
        first,second = World("inventory",(new,old)),World("inventory",(old,new))
        self.assertEqual(first.canonical_json(),second.canonical_json())
        self.assertEqual(first.digest(),second.digest())
        self.assertEqual(first.observations,(old,new))
        self.assertIs(first.get("a"),old)
        self.assertIs(first.latest("supply-01","SKU-A",1),old)
        self.assertIs(first.latest("supply-01","SKU-A",2),new)
        self.assertIsNone(first.latest("unknown","SKU-A"))
        self.assertIsNone(first.latest("supply-01","SKU-B"))
        with self.assertRaises(KeyError):
            first.get("unknown")
        with self.assertRaises(FrozenInstanceError):
            first.domain="numeric"

    def test_no_duplicates_or_domain_mixing(self):
        original=stock()
        for other in (stock(time=2),stock("different"),stock("different",domain="numeric")):
            with self.assertRaises(ValueError):
                World("inventory",(original,other))

    def test_no_incompatible_types_or_units(self):
        for value in (Value("number",1,"kg"),Value("string","ten"),Value("unknown",unit="kg")):
            different=Observation("other","another","inventory","SKU-A",0,{"opening":value})
            with self.subTest(value=value), self.assertRaises(ValueError):
                World("inventory",(stock(),different))

    def test_append_and_record_copy_are_immutable(self):
        first=World("inventory",(stock(),))
        second=first.with_observations(stock("b",time=2))
        self.assertEqual(len(first.observations),1)
        self.assertEqual(len(second.observations),2)
        rec=second.get("b").to_record()
        rec["attributes"]["received"]["value"]=500
        self.assertEqual(second.get("b").attributes["received"].value,3)
        with self.assertRaises(ValueError):
            first.with_observations(first.get("o1"))

    def test_csv_jsonl_equivalence(self):
        observation=Observation("inventory-010","jan-batch","inventory","SKU-RED",4,{
            "stock":Value("number",18,"items"),"reserved":Value("unknown",unit="items"),
            "description":Value("string","蓝色笔，B5"),"available":Value("boolean",True)},
            (Relation("stored_at","east"),))
        record=observation.to_record()
        fields=["id","episode","domain","entity","time","relations","attr:available:boolean",
                "attr:description:string","attr:stock:number:items","attr:reserved:number:items"]
        row={k:record[k] for k in fields[:5]}
        row.update(relations=json.dumps(record["relations"],ensure_ascii=False))
        row.update({"attr:available:boolean":"true","attr:description:string":"蓝色笔，B5",
                    "attr:stock:number:items":"18","attr:reserved:number:items":""})
        from_csv=World.from_csv(csv_text([row],fields))
        from_jsonl=World.from_jsonl(json.dumps(record,ensure_ascii=False))
        self.assertEqual(from_csv.digest(),from_jsonl.digest())
        self.assertEqual(from_csv.get("inventory-010"),observation)

    def test_reject_bad_stream_and_table(self):
        record=stock().to_record()
        for text in ("","{}",'{"id":"a","id":"b"}',
                     json.dumps({**record,"extra":1}),json.dumps({**record,"time":True}),
                     json.dumps({**record,"attributes":{"opening":{"kind":"number","value":math.nan}}})):
            with self.subTest(text=text[:50]), self.assertRaises(ValueError):
                World.from_jsonl(text)
        fields=["id","episode","domain","entity","time","attr:n:number:items"]
        row=["a","history","inventory","SKU-A","1"]
        for table in [
            ",".join(fields)+"\n"+",".join(row+["x"]),
            ",".join(fields)+"\n"+",".join(row),
            ",".join(fields)+"\n"+",".join(row+["3","4"]),
            ",".join(fields+["attr:n:number:kg"])+"\n"+",".join(row+["3","4"]),
            "id,episode,domain,entity,time,unused\n"+",".join(row+["3"]),
        ]:
            with self.subTest(table=table), self.assertRaises(ValueError):
                World.from_csv(table)

    def test_knowledge_relations_without_numeric_coercion(self):
        fields=["id","episode","domain","entity","time","attr:name:string","attr:published:boolean","relations"]
        row=dict(id="doc-a",episode="catalog-1",domain="knowledge",entity="book-01",time=0,
                 relations=json.dumps([{"kind":"catalogued_in","target":"science"}]))
        row.update({"attr:name:string":"001","attr:published:boolean":"false"})
        record=World.from_csv(csv_text([row],fields)).get("doc-a")
        self.assertEqual(record.attributes["name"].value,"001")
        self.assertIs(record.attributes["published"].value,False)
        self.assertEqual(record.relations,(Relation("catalogued_in","science"),))


class TestSharedContract(unittest.TestCase):
    def test_observed_numeric_examples(self):
        world=World("inventory",(stock(),stock("b",episode="supply-02",time=2)))
        examples=world.examples(("opening","received"),"closing")
        self.assertEqual(len(examples),2)
        e=examples[0]
        self.assertEqual(dict(e.features),{"opening":7.0,"received":3.0})
        self.assertEqual(e.target,10.0)
        self.assertEqual((e.episode,e.observation_id,e.entity,e.time),("supply-01","o1","SKU-A",0))
        self.assertEqual(dict(world.get("o1").numeric_features(("opening","received"))),dict(e.features))
        with self.assertRaises(TypeError):
            e.features["opening"]=9
        for names,label in [(("opening","closing"),"closing"),(("opening","opening"),"closing"),
                            (("category",),"closing")]:
            with self.assertRaises(ValueError):
                world.examples(names,label)

    def test_unknown_or_missing_is_not_numeric(self):
        for attrs in [{"opening":Value("unknown",unit="items"),"closing":Value("number",10,"items")},
                      {"closing":Value("number",10,"items")},
                      {"opening":Value("number",7,"items"),"closing":Value("unknown",unit="items")}]:
            incomplete=Observation("b","supply-02","inventory","SKU-A",1,attrs)
            with self.assertRaises(ValueError):
                World("inventory",(stock(),incomplete)).examples(("opening",),"closing")

    def test_task_signature_includes_domain_and_units(self):
        world=World("inventory",(stock(),))
        same=World.from_jsonl(json.dumps(stock().to_record()))
        self.assertEqual(world.task_signature(("opening","received"),"closing"),
                         same.task_signature(("received","opening"),"closing"))
        self.assertNotEqual(world.task_signature(("opening",),"closing"),
                            world.task_signature(("received",),"closing"))
        alt=World("numeric",(stock(domain="numeric"),))
        self.assertNotEqual(world.task_signature(("opening",),"closing"),
                            alt.task_signature(("opening",),"closing"))
        different=World("inventory",(Observation("a","supply","inventory","SKU-A",0,
                    {"opening":Value("number",7,"kg"),"closing":Value("number",10,"kg")}),))
        self.assertNotEqual(world.task_signature(("opening",),"closing"),
                            different.task_signature(("opening",),"closing"))

    def test_symbolic_and_learnable_backend_use_same_facts(self):
        class Symbolic:
            def predict(self, features):
                return features["opening"]+features["received"]
        class Learned:
            def __init__(self, example):
                self.factor=example.target/sum(example.features.values())
            def predict(self, features):
                return self.factor*sum(features.values())
        e=World("inventory",(stock(),)).examples(("opening","received"),"closing")[0]
        for backend in (Symbolic(),Learned(e)):
            self.assertIsInstance(backend,ModelBackend)
            self.assertEqual(backend.predict(e.features),e.target)
        self.assertEqual(tuple(stage.value for stage in SixStage),("象","数","理","变","势","用"))


if __name__=="__main__":
    unittest.main()
