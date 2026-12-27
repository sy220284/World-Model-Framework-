"""Active acquisition contracts, real budget accounting and independent evaluation."""
import json
import math
import unittest

from ywm_research.active_discovery import (
    ObservableField, ObservationOffer, QueryLedger, enumerate_contracts,
    EvaluationCase, run_discovery, evaluate_discovery,
)
from ywm_research.active_demo import make_public_pool, run_active_demo


class ActiveDiscoveryTests(unittest.TestCase):
    def test_default_matches_explicit_random_discovery(self):
        pool = make_public_pool("inventory", seed=84, pool_size=24)
        def observe(**options):
            return run_discovery(pool.domain, pool.fields, pool.offers, pool.measure,
                                 seed=84, budget=40, fit_budget=16, **options)
        default = observe()
        self.assertEqual(default.arm, "random-random")
        self.assertGreater(default.spent, 0)
        self.assertEqual(default.digest, observe(arm="random-random").digest)

    def fields(self):
        return (
            ObservableField('current', 'count', visible=True, horizons=(1,), alias_group='value'),
            ObservableField('proxy', 'count', visible=True, alias_group='value'),
            ObservableField('other', 'count', visible=True),
            ObservableField('measure', 'count', horizons=(0,)),
        )

    def pool(self, n=16):
        fields = self.fields()
        contracts = enumerate_contracts('numeric', fields)
        offers = []
        truth = {}
        for c in contracts:
            for i in range(n):
                v = 0.5 + i / 4
                row = {'current': v, 'proxy': v, 'other': 1.+v}
                identity = f'train:{c.target}:{i}'
                offers.append(ObservationOffer(
                    identity, f'train:{i}', 0, c.horizon, c.target,
                    tuple((name, 0, row[name]) for name in c.features), cost=1))
                truth[identity] = (3*row['other']+1 if c.target=='measure'
                                  else 2*row['current']+1)
        return fields, tuple(offers), truth

    def test_contracts_come_from_declared_observability_not_named_tasks(self):
        contracts = enumerate_contracts('numeric', self.fields())
        self.assertEqual({(c.target,c.horizon) for c in contracts},
                         {('current',1),('measure',0)})
        h0 = next(c for c in contracts if c.horizon==0)
        h1 = next(c for c in contracts if c.horizon==1)
        self.assertEqual(h0.features, ('current','other','proxy'))
        self.assertIn('current', h1.features)
        added = self.fields() + (ObservableField('new_scalar','kg',horizons=(0,)),)
        self.assertIn('new_scalar', {c.target for c in enumerate_contracts('numeric',added)})

    def test_feature_units_participate_in_contract_identity(self):
        initial=enumerate_contracts('numeric',self.fields())
        changed=tuple(ObservableField('other','grams',visible=True) if f.name=='other'
                      else f for f in self.fields())
        revised=enumerate_contracts('numeric',changed)
        self.assertNotEqual({c.id for c in initial},{c.id for c in revised})
        for c in revised:
            self.assertIn(['other','grams'],c.to_record()['feature_units'])
        with self.assertRaises(ValueError):
            ObservableField('tiny','count',resolution=1e-300)

    def test_cpu_poststage_ceiling_stops_before_full_budget(self):
        fields,offers,truth=self.pool()
        result=run_discovery('numeric',fields,offers,truth.__getitem__,budget=24,
                             fit_budget=16,cpu_limit_seconds=1e-6)
        self.assertLess(result.spent,24)
        self.assertIn('cpu',result.resources['budget_violations'])
        self.assertEqual(result.resources['cpu_time_ceiling_seconds'],1e-6)
        self.assertLessEqual(result.resources['candidate_row_evaluations'],
                             result.resources['candidate_row_evaluation_ceiling'])

    def test_offer_cannot_include_future_or_target_alias(self):
        fields, offers, truth = self.pool(4)
        original = next(o for o in offers if o.target=='measure')
        with self.assertRaises(ValueError):
            ObservationOffer('bad','episode',0,0,'measure',
                             (('other',1,4.0),))
        forged = ObservationOffer(original.id,original.episode,0,0,'measure',
                                  (('current',0,4.),('other',0,4.),('proxy',0,4.),('measure',0,4.)))
        with self.assertRaises(ValueError):
            run_discovery('numeric',fields,tuple(forged if o.id==original.id else o for o in offers),
                          truth.__getitem__,budget=8,fit_budget=8)

    def test_unknown_and_failures_cost_and_replay_does_not_acquire(self):
        _, offers, _ = self.pool(2)
        first, second, third = offers[:3]
        seen = []
        def oracle(offer_id):
            seen.append(offer_id)
            if offer_id==first.id:
                return None
            if offer_id==second.id:
                raise RuntimeError('unavailable')
            return 42.
        ledger=QueryLedger(offers,budget=2,measure=oracle)
        missing=ledger.query(first.id)
        self.assertEqual((missing.status,missing.value,ledger.spent),('unknown',None,1))
        self.assertEqual(ledger.query(first.id),missing)
        self.assertEqual(ledger.spent,1)
        self.assertEqual(ledger.query(second.id).status,'failed')
        self.assertEqual(ledger.spent,2)
        with self.assertRaises(ValueError):
            ledger.query(third.id)
        self.assertEqual(seen,[first.id,second.id])
        ledger.freeze()
        with self.assertRaises(ValueError):
            ledger.query(third.id)

    def test_variable_cost_budget_is_enforced_before_oracle(self):
        offers=tuple(ObservationOffer(f'o{i}',f'e{i}',0,0,'measure',
                                     (('other',0,1.+i),),cost=2) for i in range(3))
        ledger=QueryLedger(offers,budget=3,measure=lambda _:1.)
        ledger.query('o0')
        with self.assertRaises(ValueError):
            ledger.query('o1')
        self.assertEqual(ledger.spent,2)

    def test_acquisition_is_budgeted_and_four_arms_use_real_models(self):
        fields,offers,truth=self.pool()
        arms=[run_discovery('numeric',fields,offers,truth.__getitem__,seed=17,arm=a,
                            budget=24,fit_budget=16)
              for a in ('random-random','active-random','random-active','active-active')]
        for result in arms:
            self.assertEqual(result.spent,24)
            self.assertEqual(len(result.receipts),24)
            self.assertEqual(len({r.offer_id for r in result.receipts}),24)
            self.assertLessEqual(len(result.nominations),2)
            self.assertGreater(result.resources['training_fits'],0)
            self.assertFalse(result.resources['budget_violations'])
            self.assertEqual(len(result.tasks),2)
            json.dumps(result.to_record(),allow_nan=False)
        common=[r.offer_id for r in arms[0].receipts[:8]]
        self.assertTrue(all([r.offer_id for r in a.receipts[:8]]==common for a in arms))
        self.assertEqual(arms[0].resources['committee_fits'],0)
        self.assertGreater(arms[2].resources['committee_fits'],0)
        self.assertGreater(arms[3].resources['scored_offers'],0)
        self.assertTrue(any(d['prequential_improvement'] is not None
                            for d in arms[3].decisions))
        repeat=run_discovery('numeric',fields,offers,truth.__getitem__,seed=17,
                             arm='active-active',budget=24,fit_budget=16)
        self.assertEqual(arms[3].digest,repeat.digest)

    def test_evaluation_independent_after_frozen_learning_and_all_contracts_count(self):
        fields,offers,truth=self.pool()
        result=run_discovery('numeric',fields,offers,truth.__getitem__,seed=17,
                             budget=24,fit_budget=32)
        before=result.digest
        self.assertTrue(result.nominations)
        accesses=[]
        def provider(role,n):
            def cases(contract):
                self.assertEqual(result.digest,before)
                accesses.append((role,contract.id))
                rows=[]
                for i in range(n):
                    v=20.+i/3+(0.123 if role=='final' else 0.234)
                    row={'current':v,'proxy':v,'other':1.+v}
                    y=(3*row['other']+1 if contract.target=='measure' else 2*v+1)
                    rows.append(EvaluationCase(f'{role}:{contract.target}:{i}',
                                               f'{role}:{i}',
                                               tuple((name,row[name]) for name in contract.features),y))
                return tuple(rows)
            return cases
        report=evaluate_discovery(result,provider('validation',8),provider('final',12),
                                  validation_count=8,final_count=12)
        self.assertEqual(report['eligible_contracts'],len(result.tasks))
        self.assertEqual(report['validation_labels'],8*len(result.nominations))
        self.assertEqual(report['final_labels'],12*len(result.tasks))
        self.assertEqual(len(report['tasks']),len(result.tasks))
        self.assertEqual(report['frozen_digest'],before)
        self.assertGreaterEqual(report['effective_discoveries'],1)
        self.assertEqual(result.digest,before)
        self.assertTrue(all(r=='validation' for r,_ in accesses[:len(result.nominations)]))
        self.assertTrue(all(r=='final' for r,_ in accesses[len(result.nominations):]))
        def leaking(contract):
            return tuple(EvaluationCase(f'forged:{contract.id}:{i}',f'train:{i}',
                        tuple((name,100.+i) for name in contract.features),100.+i) for i in range(8))
        with self.assertRaises(ValueError):
            evaluate_discovery(result,leaking,provider('final',12),validation_count=8,final_count=12)

    def test_public_environment_has_no_visible_payload_label_and_paired_results_complete(self):
        for domain in ('inventory','knowledge','puzzle'):
            pool=make_public_pool(domain,seed=37,pool_size=16)
            self.assertTrue(pool.offers)
            self.assertTrue(all(not hasattr(o,'label') and not hasattr(o,'target_value') for o in pool.offers))
            self.assertGreaterEqual(len(enumerate_contracts(domain,pool.fields)),3)
        report=run_active_demo(seeds=(37,),domains=('inventory','knowledge','puzzle'),
                               budget=24,fit_budget=12,pool_size=24)
        self.assertEqual(report['scope'],'public_development_not_independent_blind')
        self.assertEqual(len(report['runs']),12)
        self.assertEqual(set(report['summary']),{'random-random','active-random','random-active','active-active'})
        for run in report['runs']:
            self.assertEqual(run['discovery']['spent'],24)
            self.assertEqual(run['evaluation']['eligible_contracts'],len(run['discovery']['tasks']))
            self.assertLessEqual(run['evaluation']['validation_labels'],16)
        json.dumps(report,allow_nan=False)


if __name__=='__main__':
    unittest.main()
