"""Independent development fixtures for masked future-observation learning."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import random
import unittest

from ywm_research.representation import RepresentationSpec, PredictiveRepresentation, fit_representation
from ywm_research.temporal import TemporalSpec, build_temporal_samples
from ywm_research.world import Observation, Value, World


@dataclass(frozen=True)
class Sample:
    sample_id: str
    source: str
    episode: str
    role: str
    signature: str
    history_ids: tuple
    history_times: tuple
    future_id: str
    anchor_time: int
    future_time: int
    context: tuple
    context_mask: tuple
    future: tuple
    future_mask: tuple


def spec(domain="inventory"):
    return RepresentationSpec(domain,
        (("past[0].attr:quantity", "items"), ("past[0].attr:rate","items"),
         ("past[0].age_to_anchor","day"), ("past[1].attr:quantity","items"),
         ("past[1].attr:rate","items"), ("past[1].age_to_anchor","day")),
        (("future.attr:quantity","items"),("future.attr:rate","items")),
        sha256(("dev-temporal-"+domain).encode()).hexdigest())


def windows(contract,n,seed,role,*,constant=None):
    rng=random.Random(seed)
    rows=[]
    for i in range(n):
        level=rng.uniform(30,80)
        rate=rng.uniform(1,7)
        context=(level-2*rate,rate,1.,level-rate,rate,0.)
        future=(level,rate)
        cm=[True]*6
        fm=[True]*2
        if constant is not None:
            context=(constant,)*6
        elif i%7==0:
            cm[0]=False
            if i%14==0:
                cm[1]=False
        if i%5==0:
            fm[1]=False
        key=f"{seed}:{i}"
        rows.append(Sample(key,"invented-events-v1",key,role,contract.temporal_signature,
                           (key+":h0",key+":h1"),(0,1),key+":future",1,2,
                           tuple(v if visible else None for v,visible in zip(context,cm)),
                           tuple(cm),
                           tuple(v if visible else None for v,visible in zip(future,fm)),
                           tuple(fm)))
    return tuple(rows)


class TestRepresentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec=spec()
        cls.train=windows(cls.spec,64,41,"train")
        cls.selection=windows(cls.spec,24,51,"validation")
        cls.blind=windows(cls.spec,24,61,"blind")
        cls.fit=fit_representation(cls.train,cls.selection,spec=cls.spec,require_superiority=False,
                                   latent_dim=2,seed=7,epochs=350,learning_rate=0.04)
        cls.model=cls.fit.model

    def test_learned_multi_future_representation_and_independent_error(self):
        self.assertEqual(self.fit.status,"accepted",self.fit.reason)
        self.assertIsInstance(self.model,PredictiveRepresentation)
        self.assertEqual(self.model.feature_names,("latent_0","latent_1"))
        self.assertLess(self.fit.selection.normalized_mse,
                        self.fit.selection.baseline_normalized_mse*0.5)
        self.assertFalse(self.fit.selection.collapsed)
        self.assertGreater(self.fit.selection.effective_rank,1.5)
        self.assertEqual(len(self.fit.selection.latent_variances),2)
        held=self.model.evaluate(self.blind)
        self.assertLess(held.normalized_mse,held.baseline_normalized_mse*0.5)
        self.assertEqual(len(held.feature_mse),2)
        self.assertEqual(held.observed_targets,sum(sum(s.future_mask) for s in self.blind))

    def test_context_mask_does_not_encode_hidden_or_future_values(self):
        x=self.blind[0]
        z=self.model.encode(x.context,x.context_mask)
        self.assertEqual(z,self.model.extract(x.context,x.context_mask))
        self.assertEqual(len(z),2)
        normalized=self.model.normalized_context(x.context,x.context_mask)
        self.assertEqual(len(normalized),12)
        self.assertEqual(normalized[0],0)
        self.assertEqual(normalized[6],0)
        y=self.model.predict_future(x.context,x.context_mask)
        changed=replace(x,future=(999.,999.),future_mask=(True,True))
        self.assertEqual(y,self.model.predict_future(changed.context,changed.context_mask))
        hidden=(999.,*x.context[1:])
        with self.assertRaises(ValueError):
            self.model.encode(hidden,x.context_mask)
        with self.assertRaises(ValueError):
            self.model.encode((None,)*6,(False,)*6)

    def test_repeat_seed_frozen_serialization(self):
        repeat=fit_representation(self.train,self.selection,spec=self.spec,require_superiority=False,
                                  latent_dim=2,seed=7,epochs=350,learning_rate=.04)
        self.assertEqual(repeat.model.to_record(),self.model.to_record())
        restored=PredictiveRepresentation.from_record(json.loads(json.dumps(self.model.to_record(),allow_nan=False)))
        self.assertEqual(restored.semantic_digest(),self.model.semantic_digest())
        self.assertEqual(restored.predict_future(self.blind[0].context,self.blind[0].context_mask),
                         self.model.predict_future(self.blind[0].context,self.blind[0].context_mask))
        before=restored.to_record()
        restored.evaluate(self.blind)
        self.assertEqual(restored.to_record(),before)
        bad=json.loads(json.dumps(before))
        bad["encoder_weights"]=[[]]
        with self.assertRaises(ValueError):
            PredictiveRepresentation.from_record(bad)

    def test_held_partitions_and_causal_mask_contract(self):
        with self.assertRaises(ValueError):
            fit_representation(self.train,self.blind,spec=self.spec,epochs=1)
        reused=replace(self.train[0],role="validation",sample_id="renamed")
        with self.assertRaises(ValueError):
            fit_representation(self.train,(reused,*self.selection[1:]),spec=self.spec,epochs=1)
        copied=replace(self.selection[0],role="blind",sample_id="renamed",
                       episode="other",history_ids=(self.selection[0].history_ids[0],"other1"),future_id="other2")
        with self.assertRaises(ValueError):
            self.model.evaluate((copied,*self.blind[1:]))
        bad=replace(self.train[0],future_time=1)
        with self.assertRaises(ValueError):
            fit_representation((bad,*self.train[1:]),self.selection,spec=self.spec,epochs=1)
        bad=replace(self.train[0],history_ids="ab")
        with self.assertRaises(ValueError):
            fit_representation((bad,*self.train[1:]),self.selection,spec=self.spec,epochs=1)
        bad=replace(self.selection[1],context=(1e100,*self.selection[1].context[1:]))
        with self.assertRaises(ValueError):
            fit_representation(self.train,(bad,*self.selection[2:]),spec=self.spec,epochs=1)
        bad=replace(self.train[0],future=(99.,99.))
        with self.assertRaises(ValueError):
            fit_representation((bad,*self.train[1:]),self.selection,spec=self.spec,epochs=1)
        with self.assertRaises(ValueError):
            self.model.evaluate(self.selection)

    def test_collapsed_latent_with_constant_context_is_rejected(self):
        train=windows(self.spec,12,71,"train",constant=1.0)
        sel=windows(self.spec,8,72,"validation",constant=1.0)
        with self.assertRaises(ValueError):
            fit_representation(train,sel,spec=self.spec,latent_dim=2,epochs=1,
                               strict_context_isolation=True)
        result=fit_representation(train,sel,spec=self.spec,latent_dim=2,epochs=60,seed=4)
        self.assertEqual(result.status,"rejected")
        self.assertIsNone(result.model)
        self.assertTrue(result.train.collapsed)
        self.assertLess(result.train.effective_rank,1.5)

    def test_actual_temporal_sequences_in_distinct_domains(self):
        # Real observation-to-temporal adapter, with independently generated
        # inventory and document/edge development event mechanisms.
        for domain,columns,seed in (
            ("inventory",(("stock","items"),("rate","items")),41),
            ("knowledge",(("documents","records"),("references","edges")),81),
        ):
            with self.subTest(domain=domain):
                rng=random.Random(seed)
                observations=[]
                roles={}
                for role,count in (("train",18),("validation",8),("blind",8)):
                    for j in range(count):
                        episode=f"{domain}:{role}:{j}"
                        roles[episode]=role
                        a=rng.uniform(30,80)
                        b=rng.uniform(2,7) if domain=="inventory" else rng.uniform(30,100)
                        for t in range(6):
                            values=(a+b*t,b) if domain=="inventory" else (
                                    a+3*t,b+sum((a+3*k)/8 for k in range(t)))
                            attrs={name:Value("number",value,unit)
                                   for (name,unit),value in zip(columns,values)}
                            if j%7==0 and t==1:
                                attrs[columns[0][0]]=Value("unknown",unit=columns[0][1])
                            observations.append(Observation(f"{episode}:{t}",episode,domain,
                                                            "table-entity",t,attrs))
                world=World(domain,observations)
                temporal=TemporalSpec(domain,columns,columns,window=2,ahead=1,time_unit="day")
                samples={role:build_temporal_samples(world,temporal,source="public-development",
                            episode_roles=roles,role=role,include_unlabelled=False)
                         for role in ("train","validation","blind")}
                result=fit_representation(samples["train"],samples["validation"],require_superiority=False,
                    spec=RepresentationSpec.from_temporal(temporal),latent_dim=2,seed=7,epochs=350)
                self.assertEqual(result.status,"accepted",result.reason)
                held=result.model.evaluate(samples["blind"])
                self.assertEqual(held.rows,32)
                self.assertLess(held.normalized_mse,held.baseline_normalized_mse*.25)
                self.assertGreater(held.effective_rank,1.5)
                self.assertFalse(held.collapsed)


if __name__=="__main__":
    unittest.main()
