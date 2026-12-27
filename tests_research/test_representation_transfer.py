"""Independent invented inventory events; no previous experiment or blind labels."""
from dataclasses import replace
import json
import math
import random
import unittest

from ywm_research.representation_transfer import (
    TransferReadout, TransferSample, TransferTarget, compare_transfer,
)
from ywm_research.representation import RepresentationSpec, fit_representation
from ywm_research.temporal import TemporalSpec, build_temporal_samples
from ywm_research.world import Observation, Value, World


def events(source, count, seed, role, *, transfer=False, shifted=False, window=2):
    rng = random.Random(seed)
    observations, roles = [], {}
    for i in range(count):
        quantity = rng.uniform(30, 80)
        rate = rng.uniform(1, 7)
        episode = f"{source}:{seed}:{i}"
        roles[episode] = role
        for t in range(window+1):
            fields = {
                "quantity": Value("number", quantity + (t-window)*rate, "items"),
                "rate": Value("number", rate, "items"),
            }
            if not transfer:
                if t == 0 and i % 7 == 0:
                    fields["quantity"] = Value("unknown", unit="items")
                    if i % 14 == 0:
                        fields["rate"] = Value("unknown", unit="items")
                if t == window and i % 5 == 0:
                    fields["rate"] = Value("unknown", unit="items")
            if transfer and t == window:
                # A downstream label not used as an encoder input or pretraining target.
                estimate = quantity - 3*rate if shifted else 0.7*quantity + 2*rate
                fields["estimate"] = Value("number", estimate, "items")
            observations.append(Observation(f"{episode}:{t}", episode, "inventory",
                                            "invented-shelf", t, fields))
    future = (("estimate","items"),) if transfer else (("quantity","items"),("rate","items"))
    spec = TemporalSpec("inventory", (("quantity","items"),("rate","items")),
                        future, window=window, ahead=1, time_unit="day")
    samples = build_temporal_samples(World("inventory", tuple(observations)), spec,
                                     source=source, episode_roles=roles, role=role,
                                     include_unlabelled=False)
    return spec, samples


class RepresentationTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec, cls.pretrain = events("pretrain-development",64,41,"train")
        _, select = events("pretrain-development",24,51,"validation")
        cls.fitted = fit_representation(cls.pretrain, select,require_superiority=False,
                                       spec=RepresentationSpec.from_temporal(spec),
                                       latent_dim=2, seed=7, epochs=350, learning_rate=.04)
        if cls.fitted.model is None:
            raise AssertionError(f"development encoder did not pass selection: {cls.fitted.reason}")
        cls.model = cls.fitted.model
        tr_spec, tr = events("transfer-development",18,111,"train",transfer=True)
        _, sel = events("transfer-development",10,112,"validation",transfer=True)
        _, te = events("transfer-development",8,113,"blind",transfer=True)
        _, shifted = events("transfer-development",5,114,"blind",transfer=True,shifted=True)
        cls.support = tuple(TransferSample.from_temporal(s,tr_spec,mechanism="linear-estimate") for s in tr)
        cls.selection = tuple(TransferSample.from_temporal(s,tr_spec,mechanism="linear-estimate") for s in sel)
        cls.test = tuple(TransferSample.from_temporal(s,tr_spec,mechanism="linear-estimate") for s in te)
        cls.test += tuple(TransferSample.from_temporal(s,tr_spec,mechanism="changed-estimate") for s in shifted)
        cls.target = cls.support[0].target_contract
        cls.transfer_spec = tr_spec
        cls.temporal_test = te

    def run_transfer(self, **kwargs):
        actual = dict(representation_fit=self.fitted, support=self.support,
                      selection=self.selection, test=self.test, target=self.target,
                      budget=24)
        actual.update(kwargs)
        return compare_transfer(**actual)

    def test_three_fair_feature_arms_executable_reuse_and_costs(self):
        before = self.model.to_record()
        result = self.run_transfer()
        self.assertEqual(set(result.arms), {"raw", "latent", "hybrid"})
        self.assertEqual(result.encoder_digest, self.model.semantic_digest())
        self.assertEqual(result.pretraining["cpu_seconds"], self.fitted.cpu_seconds)
        self.assertEqual(result.reuse["encoded_contexts"],
                         len(self.support) + len(self.selection) + len(self.test))
        self.assertEqual(self.model.to_record(), before)
        report = result.to_record()
        json.dumps(report, allow_nan=False)
        counts = {name:len(arm.readout.capability.params) for name,arm in result.arms.items()}
        raw_width = len(self.model.normalized_context(self.support[0].context,
                                                      self.support[0].context_mask))
        self.assertEqual(counts, {"raw":raw_width,"latent":2,"hybrid":raw_width+2})
        for name, arm in result.arms.items():
            self.assertLessEqual(arm.candidate_trials, 24)
            self.assertGreaterEqual(arm.training_cpu_seconds, 0)
            self.assertGreaterEqual(arm.test_cpu_seconds, 0)
            self.assertEqual(arm.test.evaluated, len(self.test))
            readout = arm.readout
            self.assertEqual(readout.target, self.target)
            self.assertEqual(readout.context_schema, self.model.spec.context_schema)
            sample = self.test[0]
            prediction = readout.predict(self.model, sample.context, sample.context_mask)
            self.assertTrue(math.isfinite(prediction))
            restored = TransferReadout.from_record(json.loads(json.dumps(readout.to_record())))
            self.assertEqual(restored.semantic_digest(),readout.semantic_digest())
            self.assertEqual(restored.predict(self.model,sample.context,sample.context_mask),prediction)
            self.assertTrue(arm.test_by_mechanism["changed-estimate"]["unseen_mechanism"])
        self.assertLess(result.arms["raw"].test_by_mechanism["linear-estimate"]["mse"], 1e-8)
        self.assertGreater(result.arms["raw"].test_by_mechanism["changed-estimate"]["mse"], 0)

    def test_future_test_labels_cannot_choose_or_train_readout(self):
        first = self.run_transfer()
        changed = tuple(replace(s,target=s.target+1000) for s in self.test)
        second = self.run_transfer(test=changed)
        for name in first.arms:
            a,b = first.arms[name],second.arms[name]
            self.assertEqual(a.readout.semantic_digest(),b.readout.semantic_digest())
            self.assertEqual([c.capability_id for c in a.candidates],
                             [c.capability_id for c in b.candidates])
            self.assertEqual(a.candidate_trials,b.candidate_trials)
            self.assertEqual(a.selection.mse,b.selection.mse)
            self.assertNotEqual(a.test.mse,b.test.mse)

    def test_selection_cannot_fit_new_readout_candidates(self):
        first = self.run_transfer()
        changed = tuple(replace(s,target=s.target-50) for s in self.selection)
        second = self.run_transfer(selection=changed)
        for name in first.arms:
            a,b = first.arms[name],second.arms[name]
            self.assertEqual([(c.capability_id,c.train_mse,c.trials) for c in a.candidates],
                             [(c.capability_id,c.train_mse,c.trials) for c in b.candidates])

    def test_pretrain_and_transfer_episode_and_observation_replay_rejected(self):
        source,episode = self.model.exposed_episodes[0]
        replay = replace(self.support[0], source=source, episode=episode)
        with self.assertRaises(ValueError):
            self.run_transfer(support=(replay,*self.support[1:]))
        source,observation_id = self.model.exposed_observations[0]
        replay = replace(self.support[0], source=source, observation_ids=(observation_id,))
        with self.assertRaises(ValueError):
            self.run_transfer(support=(replay,*self.support[1:]))
        replay = replace(self.test[0], source=self.support[0].source,
                         observation_ids=(self.support[0].observation_ids[0],))
        with self.assertRaises(ValueError):
            self.run_transfer(test=(replay,*self.test[1:]))
        replay = replace(self.test[0], episode=self.support[0].episode)
        with self.assertRaises(ValueError):
            self.run_transfer(test=(replay,*self.test[1:]))

    def test_invalid_role_target_schema_and_encoder_fingerprint(self):
        with self.assertRaises(ValueError):
            self.run_transfer(support=(replace(self.support[0], role="test"), *self.support[1:]))
        with self.assertRaises(ValueError):
            self.run_transfer(target=TransferTarget(self.target.name,"seconds",1))
        with self.assertRaises(ValueError):
            self.run_transfer(support=(replace(self.support[0], context_schema=self.support[0].context_schema[::-1]),
                                       *self.support[1:]))
        with self.assertRaises(ValueError):
            self.run_transfer(representation_fit=replace(self.fitted,model=None,status="rejected"))
        readout = self.run_transfer().arms["latent"].readout
        bad = replace(readout,encoder_digest="0"*64)
        with self.assertRaises(ValueError):
            bad.predict(self.model,self.test[0].context,self.test[0].context_mask)

    def test_exposed_sample_and_readout_temporal_signature_are_checked(self):
        source,sample_id = self.model.exposed_samples[0]
        replay = replace(self.support[0],source=source,sample_id=sample_id)
        with self.assertRaises(ValueError):
            self.run_transfer(support=(replay,*self.support[1:]))
        readout=self.run_transfer().arms["latent"].readout
        bad=replace(readout,temporal_signature="different-temporal-contract")
        with self.assertRaises(ValueError):
            bad.predict(self.model,self.test[0].context,self.test[0].context_mask)

    def test_wide_interface_uses_same_linear_only_candidates_without_truncation(self):
        spec, train = events("wide-pretrain",48,141,"train",window=6)
        _, select = events("wide-pretrain",20,142,"validation",window=6)
        fitted=fit_representation(train,select,spec=RepresentationSpec.from_temporal(spec),require_superiority=False,
                                  latent_dim=2,seed=7,epochs=300,learning_rate=.04)
        self.assertIsNotNone(fitted.model,fitted.reason)
        ts,a=events("wide-transfer",12,151,"train",transfer=True,window=6)
        _,b=events("wide-transfer",7,152,"validation",transfer=True,window=6)
        _,c=events("wide-transfer",6,153,"blind",transfer=True,window=6)
        support,selection,test=(tuple(TransferSample.from_temporal(s,ts,mechanism="estimate")
                                     for s in seq) for seq in (a,b,c))
        result=compare_transfer(fitted,support,selection,test,target=support[0].target_contract,budget=24)
        self.assertFalse(result.symbolic_enabled)
        self.assertEqual(result.to_record()["readout_candidates"],["linear"])
        self.assertTrue(result.to_record()["symbolic_unavailable_reason"])
        for arm,width in (("raw",36),("latent",2),("hybrid",38)):
            report=result.arms[arm]
            self.assertEqual(report.candidate_trials,1)
            self.assertEqual([c.kind for c in report.candidates],["linear"])
            self.assertEqual(len(report.readout.capability.params),width)
            self.assertEqual(report.test.evaluated,len(test))

    def test_temporal_adapter_rejects_missing_target_and_noncausal_record(self):
        sample = self.temporal_test[0]
        with self.assertRaises(ValueError):
            TransferSample.from_temporal(replace(sample, future=(None,),future_mask=(False,)),
                                         self.transfer_spec,mechanism="demo")
        with self.assertRaises(ValueError):
            TransferSample.from_temporal(replace(sample,future_time=sample.anchor_time),
                                         self.transfer_spec,mechanism="demo")
        transferred = TransferSample.from_temporal(sample,self.transfer_spec,mechanism="demo")
        self.assertEqual(transferred.context,sample.context)
        self.assertEqual(transferred.context_mask,sample.context_mask)
        self.assertEqual(transferred.role,"test")


if __name__ == "__main__":
    unittest.main()

