"""Causal, typed temporal vectors over independently invented data tables."""
from dataclasses import replace
import json
import unittest

from ywm_research.memory import Memory
from ywm_research.temporal import (TemporalSample, TemporalSpec, build_temporal_samples,
                                   observation_ledger_records, validate_split_isolation)
from ywm_research.world import Observation, Value, World


def obs(ident, episode, time, *, entity='shelf', stock=None, demand=None,
        domain='inventory', unit='items'):
    attributes = {}
    for name,val in [('stock',stock),('demand',demand)]:
        if val == 'absent': continue
        attributes[name] = Value('unknown',unit=unit) if val is None else Value('number',val,unit)
    return Observation(ident,episode,domain,entity,time,attributes)


def contract(**kwargs):
    return TemporalSpec('inventory',(('stock','items'),),(('demand','items'),),**kwargs)


def build(rows,spec=None,**kwargs):
    world=World('inventory',tuple(rows))
    roles=kwargs.pop('episode_roles',{o.episode:'train' for o in rows})
    return build_temporal_samples(world,spec or contract(window=2), source=kwargs.pop('source','invented-inventory'),
                                  episode_roles=roles,**kwargs)


class TemporalTests(unittest.TestCase):
    def test_past_windows_strictly_same_episode_entity_and_irregular_time(self):
        rows=[obs('a0','week1',1,stock=10,demand=100),obs('a1','week1',4,stock=11,demand=101),
              obs('a2','week1',9,stock=99,demand=102),obs('a3','week1',15,stock=97,demand=103),
              obs('b0','week1',2,entity='other-shelf',stock=50,demand=201),
              obs('b1','week1',5,entity='other-shelf',stock=51,demand=202),
              obs('b2','week1',6,entity='other-shelf',stock=52,demand=203),
              obs('c0','week2',20,stock=30,demand=301),obs('c1','week2',21,stock=31,demand=302)]
        spec=contract(window=2,time_unit='day')
        roles={'week1':'train','week2':'blind'}
        samples=build(rows,spec,episode_roles=roles)
        self.assertEqual(len(samples),3)
        a0=next(s for s in samples if s.future_id=='a2')
        self.assertEqual(a0.history_ids,('a0','a1'))
        self.assertEqual(a0.history_times,(1,4))
        self.assertEqual(a0.context,(10.0,3.0,11.0,0.0))
        self.assertEqual(a0.future,(102.0,))
        self.assertEqual(a0.anchor_time,4)
        self.assertEqual(a0.future_time,9)
        self.assertEqual(a0.context_mask,(True,)*4)
        self.assertEqual(spec.context_schema,(('past[0].attr:stock','items'),('past[0].age_to_anchor','day'),
                                              ('past[1].attr:stock','items'),('past[1].age_to_anchor','day')))
        self.assertEqual(spec.future_schema,(('future.attr:demand','items'),))
        self.assertEqual(spec.signature(),a0.signature)
        self.assertEqual(samples,build(rows[::-1],spec,episode_roles=roles))
        self.assertEqual(samples,build(rows,spec,episode_roles=roles,role='train'))
        self.assertEqual(build(rows,spec,episode_roles=roles,role='blind'),())

    def test_future_values_never_in_context_or_identity(self):
        rows=[obs('a','week',1,stock=1,demand=2),obs('b','week',3,stock=3,demand=4),
              obs('c','week',10,stock=999,demand=6)]
        spec=TemporalSpec('inventory',(('demand','items'),('stock','items')),
                          (('demand','items'),),window=2)
        first=build(rows,spec)[0]
        rows[-1]=obs('c','week',10,stock=777,demand=900)
        changed=build(rows,spec)[0]
        self.assertEqual(first.context,changed.context)
        self.assertEqual(first.context_mask,changed.context_mask)
        self.assertEqual(first.sample_id,changed.sample_id)
        self.assertEqual(first.context,(2.0,1.0,2.0,4.0,3.0,0.0))
        self.assertEqual(changed.future,(900.0,))
        self.assertNotEqual(first.future,changed.future)
        # Historical target values are allowed explicitly; a future value is not.
        self.assertNotIn(900.0,changed.context)

    def test_missing_mask_distinguishes_zero_unknown_and_absent(self):
        rows=[obs('a','week',0,stock=0,demand=3),obs('b','week',1,stock=None,demand=4),
              obs('c','week',2,stock='absent',demand=None)]
        spec=contract(window=2)
        one=build(rows,spec)[0]
        self.assertEqual(one.context,(0.0,1.0,None,0.0))
        self.assertEqual(one.context_mask,(True,True,False,True))
        self.assertEqual(one.future,(None,))
        self.assertEqual(one.future_mask,(False,))
        self.assertFalse(one.has_target)
        self.assertEqual(build(rows,spec,include_unlabelled=False),())
        # Another window with an absent feature is also explicit unknown.
        rows.append(obs('d','week',3,stock=10,demand=1))
        second=build(rows,spec)[1]
        self.assertEqual(second.context,(None,1.0,None,0.0))
        self.assertTrue(second.has_target)
        self.assertEqual(second.future,(1.0,))

    def test_role_filter_precedes_numeric_conversion_for_holdout(self):
        rows=[obs('a','train-week',1,stock=2,demand=4),obs('b','train-week',2,stock=4,demand=6),
              obs('c','blind-week',0,stock=10,demand=1),obs('d','blind-week',10**80,stock=11,demand=2),
              obs('e','blind-week',10**80+1,stock=12,demand=3)]
        world=World('inventory',tuple(rows)); spec=contract(window=1)
        roles={'train-week':'train','blind-week':'blind'}
        # Role filtering also means no conversion of out-of-scope extreme history.
        self.assertEqual(len(build_temporal_samples(world,spec,source='source',episode_roles=roles,role='train')),1)
        with self.assertRaises(ValueError):
            build_temporal_samples(world,contract(window=2),source='source',episode_roles=roles,role='blind')

    def test_split_roles_complete_and_cross_batch_provenance(self):
        rows=[obs('a','week1',0,stock=1,demand=2),obs('b','week1',1,stock=2,demand=3),
              obs('c','week1',2,stock=3,demand=4)]
        for bad in ({},{'week1':'test'},{'week1':'train','unseen':'blind'}):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                build(rows,episode_roles=bad)
        a=build(rows,contract(window=1),episode_roles={'week1':'train'})
        b=build(rows,contract(window=2),episode_roles={'week1':'blind'})
        with self.assertRaisesRegex(ValueError,'episode'):
            validate_split_isolation(a,b)
        with self.assertRaises(ValueError):
            validate_split_isolation(a,a)
        # Renaming the episode does not release raw observation identities.
        c=build([replace(row,episode='renamed') for row in rows],contract(window=1),
                episode_roles={'renamed':'blind'})
        with self.assertRaisesRegex(ValueError,'observation'):
            validate_split_isolation(a,c)
        # Equal numbers from an independent declared source are not duplicate events.
        other=build(rows,contract(window=1),source='independent-source',episode_roles={'week1':'blind'})
        report=validate_split_isolation(a,other)
        self.assertEqual(report['samples'],4)
        self.assertEqual(report['episodes'],2)
        self.assertEqual(report['observations'],6)
        self.assertNotEqual(a[0].sample_id,other[0].sample_id)

    def test_raw_observation_registration_isolates_insufficient_history_episode(self):
        rows=[obs('a','week1',0,stock=1,demand=2),obs('b','week1',1,stock=2,demand=3)]
        world=World('inventory',tuple(rows)); spec=contract(window=3)
        self.assertEqual(build(rows,spec),())
        ledger=observation_ledger_records(world,source='source',episode_roles={'week1':'train'})
        with Memory(':memory:') as mem:
            mem.record_samples(ledger['train'],'train','train-data')
            changed=build(rows,contract(window=1),source='source',episode_roles={'week1':'blind'})
            self.assertEqual(len(changed),1)
            with self.assertRaises(ValueError):
                mem.record_samples([changed[0].memory_record()],'blind','wrong-split')
            self.assertEqual(mem.status()['samples'],2)

    def test_record_roundtrip_schema_signatures_unit_validation(self):
        a=TemporalSpec('knowledge',(('y',None),('x','count')),(('z','count'),),window=2,ahead=2,time_unit='day')
        b=TemporalSpec('knowledge',(('x','count'),('y',None)),(('z','count'),),window=2,ahead=2,time_unit='day')
        self.assertEqual(a.signature(),b.signature())
        self.assertEqual(a,TemporalSpec.from_record(json.loads(json.dumps(a.to_record()))))
        self.assertNotEqual(a.signature(),replace(a,ahead=1).signature())
        self.assertNotEqual(a.signature(),replace(a,time_unit='week').signature())
        self.assertNotEqual(a.signature(),replace(a,features=(('x','kg'),('y',None))).signature())
        # Independent abstract knowledge-table values use the same numeric contract.
        world=World('knowledge',tuple(Observation(f'row-{i}','table-day','knowledge','record',i,
                       {'x':Value('number',i,'count'),'y':Value('number',i*2),'z':Value('number',i+4,'count')})
                      for i in (1,3,5,9)))
        row=build_temporal_samples(world,a,source='knowledge-table',episode_roles={'table-day':'train'})[0]
        self.assertEqual(row.future_time,9)
        self.assertEqual(row.history_ids,('row-1','row-3'))
        self.assertEqual(row.future,(13.0,))
        restored=TemporalSample.from_record(json.loads(json.dumps(row.to_record())))
        self.assertEqual(restored,row)
        with self.assertRaises(ValueError):
            build_temporal_samples(world,replace(a,features=(('x','kg'),('y',None))),source='knowledge-table',episode_roles={'table-day':'train'})
        with self.assertRaises(ValueError):
            TemporalSample.from_record({**row.to_record(),'context_mask':[False]+list(row.context_mask[1:])})
        with self.assertRaises(ValueError):
            TemporalSample.from_record({**row.to_record(),'sample_id':'forged'})

    def test_non_numeric_and_invalid_contract_are_not_guessed(self):
        world=World('knowledge',tuple(Observation(f'a{i}','example','knowledge','row',i,
                     {'flag':Value('boolean',True),'count':Value('number',i,'items')}) for i in (0,1)))
        spec=TemporalSpec('knowledge',(('flag',None),),(('count','items'),),window=1)
        with self.assertRaises(ValueError):
            build_temporal_samples(world,spec,source='flag-table',episode_roles={'example':'train'})
        for kwargs in ({'window':0},{'ahead':0},{'window':65},{'window':True}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError): contract(**kwargs)
        with self.assertRaises(ValueError): TemporalSpec('inventory',(('x',None),('x',None)),(('y',None),))

    def test_pure_history_query_needs_no_future_row_or_label_column(self):
        from ywm_research.temporal import build_temporal_contexts, latest_context
        spec=contract(window=2,time_unit='day')
        a=obs('a','week1',0,stock=1,demand='absent')
        b=obs('b','week1',4,stock=None,demand='absent')
        c=obs('c','week1',8,stock=2,demand=5)
        other=obs('o','week1',1,entity='other-shelf',stock=30,demand='absent')
        query=World('inventory',(other,b,a))
        contexts=build_temporal_contexts(query,spec,'inventory-source')
        self.assertEqual(len(contexts),1)
        ctx=contexts[0]
        self.assertEqual(ctx.context,(1.0,4.0,None,0.0))
        self.assertEqual(ctx.context_mask,(True,True,False,True))
        self.assertEqual(ctx.history_ids,('a','b'))
        self.assertEqual(ctx.anchor_time,4)
        self.assertEqual(ctx.signature,spec.signature())
        self.assertNotIn('future',ctx.to_record())
        self.assertEqual(ctx,latest_context(query,spec,'week1','shelf',source='inventory-source'))
        self.assertIsNone(latest_context(query,spec,'week1','other-shelf',source='inventory-source'))
        self.assertIsNone(latest_context(query,spec,'week1','shelf',at=0,source='inventory-source'))
        # Past query and training pair are byte-identical inputs at the same anchor.
        full=World('inventory',(a,b,c,other))
        historic=latest_context(full,spec,'week1','shelf',at=4,source='inventory-source')
        self.assertEqual(ctx,historic)
        train=build_temporal_samples(full,spec,source='inventory-source',episode_roles={'week1':'train'})[0]
        self.assertEqual(train.context,ctx.context)
        self.assertEqual(train.context_mask,ctx.context_mask)
        with self.assertRaises(ValueError):
            latest_context(query,replace(spec,features=(('stock','kg'),)), 'week1','shelf',source='inventory-source')

    def test_real_typed_csv_window_keeps_unknowns_and_units(self):
        csv='id,episode,domain,entity,time,attr:stock:number:items,attr:demand:number:items\n'
        csv+='one,first,inventory,shelf,1,0,2\n'
        csv+='two,first,inventory,shelf,4,,3\n'
        csv+='three,first,inventory,shelf,8,6,4\n'
        result=build_temporal_samples(World.from_csv(csv),contract(window=2,time_unit='day'),
                     source='typed-csv',episode_roles={'first':'validation'},role='validation')
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].context,(0.0,3.0,None,0.0))
        self.assertEqual(result[0].future,(4.0,))
        self.assertEqual(result[0].role,'validation')


if __name__=='__main__': unittest.main()
