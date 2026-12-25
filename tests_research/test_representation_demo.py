"""Public development fixtures; these are not the independent blind evaluator."""
import json
import unittest
from dataclasses import dataclass

from ywm_research.representation_demo import (
    make_demo_dataset, persistence_predictions, run_demo, score_masked_comparison,
)
from ywm_research.temporal import validate_split_isolation
from ywm_research.world import World


class RepresentationDemoTests(unittest.TestCase):
    def test_reproducible_typed_inventory_events_and_episode_disjointness(self):
        data = make_demo_dataset('inventory', seed=73)
        self.assertEqual(data.to_jsonl(), make_demo_dataset('inventory', seed=73).to_jsonl())
        self.assertNotEqual(data.to_jsonl(), make_demo_dataset('inventory', seed=74).to_jsonl())
        restored = World.from_jsonl(data.to_jsonl())
        self.assertEqual(restored.digest(), data.world.digest())
        train = data.samples('train')
        selection = data.samples('validation')
        unseen = data.samples('blind')
        isolation = validate_split_isolation(train, selection, unseen)
        self.assertGreater(isolation['episodes'], 5)
        self.assertTrue(all(s.context_mask.count(False) >= 0 for s in train))
        self.assertTrue(any(not all(s.context_mask) for s in train))
        self.assertTrue(any(not all(s.future_mask) for s in unseen))
        self.assertTrue(any(v == 0.0 and known for s in train for v, known in zip(s.context, s.context_mask)))
        self.assertFalse({s.entity for s in train} & {s.entity for s in unseen})
        self.assertTrue(all(s.anchor_time < s.future_time and s.future_id not in s.history_ids for s in train+selection+unseen))
        self.assertTrue(any(b-a > 1 for s in train for a,b in zip(s.history_times,s.history_times[1:])))
        # State really evolves over several observations of the same entity.
        self.assertTrue(any(s.context[0] != s.context[-len(data.spec.features)-1] for s in train
                            if s.context[0] is not None and s.context[-len(data.spec.features)-1] is not None))

    def test_knowledge_edges_are_actual_observed_relations_not_hidden_future(self):
        data = make_demo_dataset('knowledge', seed=73)
        docs = [o for o in data.world.observations if 'declared_links' in o.attributes]
        self.assertTrue(docs)
        for row in docs:
            self.assertEqual(row.attributes['declared_links'].value,
                             sum(r.kind == 'cites' for r in row.relations))
        self.assertTrue(any(r.kind == 'cites' for row in docs for r in row.relations))
        train, unseen = data.samples('train'), data.samples('blind')
        self.assertFalse({s.entity for s in train} & {s.entity for s in unseen})
        self.assertTrue(any(not all(s.future_mask) for s in unseen))
        self.assertTrue(any(not all(s.context_mask) for s in train))
        self.assertTrue(any(len({len(o.relations) for o in docs if o.entity == s.entity and o.episode == s.episode}) > 1
                            for s in train))

    def test_masked_scores_compare_identical_visible_cells(self):
        @dataclass(frozen=True)
        class Obs:
            future: tuple
            future_mask: tuple
        rows = [Obs((10., None), (True,False)), Obs((20.,3.),(True,True))]
        result = score_masked_comparison(rows, [(8.,123.),(18.,5.)], [(6.,5.),(None,1.)],
                                         (('stock','items'),('score',None)), (2.,2.))
        self.assertEqual(result['observed_targets'], 3)
        self.assertEqual(result['common_scored'], 2)
        self.assertEqual(result['model_scored'], 3)
        self.assertEqual(result['baseline_scored'], 2)
        self.assertAlmostEqual(result['model_normalized_mse'], 1.)
        self.assertAlmostEqual(result['baseline_normalized_mse'], 2.5)
        self.assertEqual(result['per_target']['stock']['common_scored'],1)
        self.assertEqual(result['per_target']['score']['common_scored'],1)
        # Masked cells must not contribute even with a large forecast.
        changed = score_masked_comparison(rows, [(8.,999999.),(18.,5.)], [(6.,5.),(None,1.)],
                                          (('stock','items'),('score',None)), (2.,2.))
        self.assertEqual(changed, result)

    def test_persistence_uses_only_known_context_not_future(self):
        from dataclasses import replace
        data = make_demo_dataset('inventory',seed=73)
        rows = data.samples('blind')
        baseline = persistence_predictions(data.spec, rows)
        changed = tuple(replace(s, future=tuple(10000. if m else None for m in s.future_mask)) for s in rows)
        self.assertEqual(baseline,persistence_predictions(data.spec,changed))
        self.assertEqual(len(baseline),len(rows))

    def test_end_to_end_reports_truthful_admission_masks_and_frozen_prediction(self):
        result=run_demo('both',seed=73,epochs=35,latent_dim=2)
        self.assertEqual(set(result['domains']),{'inventory','knowledge'})
        self.assertEqual(result['scope'],'public_development_demonstration_not_independent_blind_evaluation')
        for domain,r in result['domains'].items():
            rep=r['representation']
            self.assertIn(rep['status'],('accepted','rejected'))
            self.assertIn('effective_rank',rep['selection'])
            self.assertGreater(r['comparison']['observed_targets'],0)
            self.assertGreater(r['comparison']['baseline_scored'],0)
            self.assertGreater(r['dataset']['new_forecast_entities'],0)
            self.assertGreater(r['cost']['fit']['cpu_seconds'],0)
            if rep['status']=='accepted':
                self.assertTrue(rep['frozen_digest_unchanged'])
                self.assertIsNotNone(rep['unseen'])
                self.assertGreater(r['comparison']['common_scored'],0)
                self.assertGreaterEqual(r['cost']['inference']['rows'],1)
            else:
                self.assertIsNone(rep['unseen'])
                self.assertIsNone(rep['model_digest'])
                self.assertEqual(r['comparison']['model_scored'],0)
                self.assertEqual(r['outcome'],'representation_rejected')
        rel=result['domains']['knowledge']['relation_example']
        self.assertGreaterEqual(rel['numeric_features']['declared_cites'],1)
        self.assertEqual(rel['numeric_features']['known_titles']+rel['numeric_features']['unknown_titles'],
                         rel['numeric_features']['declared_cites'])
        self.assertIsInstance(json.dumps(result,allow_nan=False),str)


if __name__=='__main__': unittest.main()
