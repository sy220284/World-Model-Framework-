"""Invented public-only integrity regressions for active scalar evidence acquisition."""
from dataclasses import replace
import unittest

from ywm_research.active_discovery import (ObservableField,ObservationOffer,QueryLedger,
    EvaluationCase,enumerate_contracts,run_discovery,evaluate_discovery)


def pool(two=False):
    fields=(ObservableField('stock','items',visible=True),ObservableField('total_a','items',horizons=(0,)))
    if two:fields+= (ObservableField('total_b','items',horizons=(0,)),)
    offers=[];labels={}
    for c in enumerate_contracts('inventory',fields):
        for i in range(24):
            o=ObservationOffer(f'{c.target}-{i}',f'pool-week-{i}',0,0,c.target,(('stock',0,float(i+1)),))
            offers.append(o);labels[o.id]=(2 if c.target=='total_a' else 3)*(i+1)+1
    return fields,tuple(offers),labels


def provider(role,base,*,sparse=False):
    def cases(c):
        coef=2 if c.target=='total_a' else 3
        return tuple(EvaluationCase(f'{role}-{c.target}-{i}',f'{role}-episode-{i}',(('stock',base+i),),
                                    coef*(base+i)+1 if not sparse or i==0 else None) for i in range(4))
    return cases


class ActiveIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fields,cls.offers,labs=pool()
        cls.learned=run_discovery('inventory',cls.fields,cls.offers,labs.__getitem__,seed=9,budget=12,fit_budget=64,rounds=3)
        cls.two_fields,cls.two_offers,labs2=pool(True)
        cls.two=run_discovery('inventory',cls.two_fields,cls.two_offers,labs2.__getitem__,seed=29,budget=32,fit_budget=64,max_nominations=1)

    def test_manifest_digest_and_evaluator_trust_anchor(self):
        good=self.learned
        self.assertTrue(good.nominations)
        forged=replace(good,pool_offer_ids=(),pool_episodes=(),pool_inputs=tuple((c,()) for c,_ in good.pool_inputs))
        self.assertNotEqual(forged.digest,good.digest)
        calls=[]
        def leaking(c):
            calls.append(c.id)
            return provider('relabelled',1)(c)
        with self.assertRaises(ValueError):
            evaluate_discovery(forged,leaking,leaking,validation_count=4,final_count=4,
                               expected_digest=good.digest,expected_offers=self.offers,expected_fields=self.fields)
        self.assertEqual(calls,[])
        with self.assertRaises(ValueError):
            evaluate_discovery(forged,leaking,leaking,validation_count=4,final_count=4)
        self.assertEqual(calls,[])
        review=evaluate_discovery(good,provider('val',50),provider('final',100),validation_count=4,final_count=4,
                                  expected_digest=good.digest,expected_offers=self.offers,expected_fields=self.fields)
        self.assertEqual(review['effective_discoveries'],1)
        damaged=replace(good,resources=dict(good.resources,budget_violations=('candidate',)))
        self.assertNotEqual(damaged.digest,good.digest)
        with self.assertRaises(ValueError):
            evaluate_discovery(damaged,leaking,leaking,validation_count=4,final_count=4)

    def test_reentrant_query_never_double_charges_and_exception_receipt_is_final(self):
        calls=[];state={}
        def measure(offer_id):
            calls.append(offer_id)
            if len(calls)==1:
                with self.assertRaises(ValueError):state['ledger'].query(offer_id)
            return 9.
        ledger=QueryLedger(self.offers[:1],budget=3,measure=measure);state['ledger']=ledger
        first=ledger.query(self.offers[0].id)
        self.assertEqual(first.value,9.)
        self.assertEqual(ledger.spent,1)
        self.assertEqual(calls,[self.offers[0].id])
        self.assertEqual(ledger.query(self.offers[0].id),first)
        def interrupted(_):raise KeyboardInterrupt()
        ledger=QueryLedger(self.offers[:1],budget=3,measure=interrupted)
        with self.assertRaises(KeyboardInterrupt):ledger.query(self.offers[0].id)
        self.assertEqual(ledger.spent,1)
        self.assertEqual(ledger.query(self.offers[0].id).status,'failed')
        self.assertEqual(ledger.spent,1)

    def test_insufficient_label_coverage_is_not_primary_low_error(self):
        report=evaluate_discovery(self.learned,provider('val',80),provider('final',100,sparse=True),validation_count=4,final_count=4)
        final=report['tasks'][0]['final']
        self.assertEqual(final['observed'],1)
        self.assertFalse(final['sufficient_observations'])
        self.assertIsNone(final['selected_normalized_mse'])
        self.assertIsNotNone(final['observed_selected_mse'])
        self.assertEqual(report['nonabstained_contracts'],0)
        self.assertEqual(report['abstained_contracts'],1)
        self.assertEqual(report['insufficient_coverage_contracts'],1)
        self.assertEqual(report['effective_discoveries'],0)

    def test_visible_same_time_alias_not_a_discovery_target(self):
        fields=(ObservableField('stock','items',visible=True,horizons=(0,1),alias_group='quantity'),
                ObservableField('stock_alias','items',horizons=(0,),alias_group='quantity'),
                ObservableField('other','items',visible=True),ObservableField('hidden','items',horizons=(0,)))
        contracts=enumerate_contracts('inventory',fields)
        self.assertEqual({(c.target,c.horizon) for c in contracts},{('stock',1),('hidden',0)})
        self.assertIn('stock',next(c for c in contracts if c.horizon==1).features)
        incompatible=(ObservableField('a','kg',visible=True,alias_group='x'),
                      ObservableField('b','item',visible=True,alias_group='x'))
        with self.assertRaises(ValueError):enumerate_contracts('inventory',incompatible)

    def test_episode_entity_time_feature_and_alias_consistency(self):
        fields=(ObservableField('stock','items',visible=True,alias_group='quantity'),
                ObservableField('alias','items',visible=True,alias_group='quantity'),
                ObservableField('a','items',horizons=(0,)),ObservableField('b','items',horizons=(0,)))
        calls=[]
        def m(id):calls.append(id);return 1.
        def offer(id,target,stock,alias=None,*,entity='a',anchor=0):
            return ObservationOffer(id,'episode-1',anchor,anchor,target,
                                    (('stock',anchor,stock),('alias',anchor,stock if alias is None else alias)),entity=entity)
        bad_groups=((offer('o1','a',1.),offer('o2','b',2.)),
                    (offer('o1','a',1.,99.),offer('o2','b',1.)),
                    (offer('o1','a',1.),offer('o2','b',1.,anchor=1)))
        for offers in bad_groups:
            with self.subTest(offers=offers),self.assertRaises(ValueError):
                run_discovery('inventory',fields,offers,m,budget=2,fit_budget=8)
        self.assertEqual(calls,[])
        # Distinct entities in the same episode can have independent values;
        # same numeric measurements alone never merge event identities.
        allowed=(offer('o1','a',1.),offer('o2','b',2.,entity='b'),
                 offer('o3','a',1.,entity='c'))
        result=run_discovery('inventory',fields,allowed,m,budget=3,fit_budget=8)
        self.assertEqual(result.spent,3)
        self.assertEqual(len(result.receipts),3)

    def test_evaluation_generator_rejected_without_extra_label_consumption(self):
        read=[]
        def excessive(c):
            for i in range(40):
                read.append(i)
                yield EvaluationCase(f'id{i}',f'ep{i}',(('stock',50.+i),),2*(50.+i)+1)
        with self.assertRaises(ValueError):evaluate_discovery(self.learned,excessive,provider('fin',100),validation_count=4,final_count=4)
        self.assertEqual(read,[])

    def test_cross_contract_same_schema_phase_overlap_and_unadmitted_model_hidden(self):
        self.assertEqual(len(self.two.nominations),1)
        un=next(t.contract for t in self.two.tasks if t.contract.id not in self.two.nominations)
        def copied(c):
            return provider('final',50 if c.id==un.id else 100)(c)
        with self.assertRaises(ValueError):evaluate_discovery(self.two,provider('val',50),copied,validation_count=4,final_count=4)
        report=evaluate_discovery(self.two,provider('val',50),provider('final',100),validation_count=4,final_count=4)
        task=next(t for t in report['tasks'] if t['admission']=='not_nominated')
        self.assertEqual(task['final']['model_predictions'],0)
        self.assertIsNone(task['final']['model_mse'])
        self.assertEqual(report['eligible_contracts'],2)

    def test_expected_offer_manifest_checks_receipt_cost_and_identity(self):
        fields,offers,labels=pool()
        offers=tuple(replace(offer,cost=2) for offer in offers)
        legit=run_discovery('inventory',fields,offers,labels.__getitem__,seed=9,budget=24,fit_budget=64,rounds=3)
        receipt=replace(legit.receipts[0],cost=1)
        decision=dict(legit.decisions[0],receipt=receipt.to_record())
        forged=replace(legit,receipts=(receipt,*legit.receipts[1:]),decisions=(decision,*legit.decisions[1:]),spent=legit.spent-1)
        touched=[]
        def val(c):
            touched.append(c.id);return provider('validation',50)(c)
        with self.assertRaises(ValueError):
            evaluate_discovery(forged,val,provider('final',100),validation_count=4,final_count=4,
                               expected_offers=offers,expected_fields=fields)
        self.assertEqual(touched,[])

    def test_multiple_causal_anchors_without_future_public_features_are_valid(self):
        fields=(ObservableField('stock','items',visible=True),ObservableField('future_count','items',horizons=(1,)))
        offers=(ObservationOffer('first','ep',0,1,'future_count',(('stock',0,4.),)),
                ObservationOffer('second','ep',1,2,'future_count',(('stock',0,4.),)))
        result=run_discovery('inventory',fields,offers,lambda _:3.,budget=2,fit_budget=8)
        self.assertEqual(result.spent,2)
        self.assertEqual(result.tasks[0].known_episodes,1)
        # Same target cell at a different offer ID is not a fresh measurement.
        repeated=replace(offers[0],id='copy')
        with self.assertRaises(ValueError):run_discovery('inventory',fields,(*offers,repeated),lambda _:3.,budget=3,fit_budget=8)
        bad=replace(offers[1],features=(('stock',1,5.),))
        with self.assertRaises(ValueError):run_discovery('inventory',fields,(offers[0],bad),lambda _:3.,budget=2,fit_budget=8)

    def test_metadata_iterables_bounded_before_full_consumption(self):
        read=[]
        def endless_fields():
            for i in range(100):
                read.append(i);yield ObservableField(f'f{i}',visible=True)
        with self.assertRaises(ValueError):enumerate_contracts('inventory',endless_fields())
        self.assertLessEqual(len(read),33)
        with self.assertRaises(ValueError):run_discovery('inventory',[object()],self.offers,lambda _:1,budget=1,fit_budget=1)

    def test_evaluation_time_and_units_must_match_declared_contract(self):
        with self.assertRaises(ValueError):
            EvaluationCase('id','ep',(('stock',3.),),1.,anchor_time=0,feature_times=(('stock',1),))
        def wrong_horizon(c):
            return tuple(EvaluationCase(f'i{i}',f'e{i}',(('stock',50.+i),),3.,anchor_time=2,target_time=3,
                                        feature_times=(('stock',2),),feature_units=c.feature_units) for i in range(4))
        with self.assertRaises(ValueError):
            evaluate_discovery(self.learned,wrong_horizon,provider('final',100),validation_count=4,final_count=4)
        def wrong_units(c):
            return tuple(EvaluationCase(f'i{i}',f'e{i}',(('stock',50.+i),),3.,feature_units=(('stock','kg'),)) for i in range(4))
        with self.assertRaises(ValueError):
            evaluate_discovery(self.learned,wrong_units,provider('final',100),validation_count=4,final_count=4)


if __name__=='__main__':unittest.main()
