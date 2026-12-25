"""Public workflow contract tests, not the independent sealed evaluator."""
import json
import unittest
from unittest.mock import patch

from ywm_research.growth_demo import GrowthTask, make_growth_plan, fit_seed_task, run_growth_demo
from ywm_research.structure import ValidationExample


class GrowthDemoTests(unittest.TestCase):
    def test_public_data_has_independent_episode_roles_and_actual_domain_rows(self):
        plan=make_growth_plan(seed=41)
        self.assertEqual(plan,make_growth_plan(seed=41))
        self.assertNotEqual(plan,make_growth_plan(seed=42))
        self.assertEqual({t.domain for t in plan},{'inventory','knowledge','puzzle'})
        self.assertEqual({t.generation for t in plan},{0,1,2})
        cases=[c for t in plan for role in ('train','validation','final') for c in t.cases(role)]
        self.assertEqual(len(cases),len({c.episode_id for c in cases}))
        self.assertEqual(len(cases),len({c.sample_id for c in cases}))
        for t in plan:
            sets=[{ValidationExample.from_row(c.row(),c.target).signature for c in t.cases(role)}
                  for role in ('train','validation','final')]
            self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
            self.assertEqual(tuple(t.cases('train')[0].row()),t.features)
            self.assertTrue(t.cases('train')[0].observation)

    def test_witness_is_the_actual_fitted_capability_with_disjoint_validation(self):
        task=next(t for t in make_growth_plan(seed=17) if t.mechanism=='inventory-quadratic-risk')
        result=fit_seed_task(task,budget=64)
        self.assertEqual(result.fit.status,'admitted')
        self.assertIsNotNone(result.witness)
        self.assertEqual(result.witness.expr.digest(),result.fit.capability.expr.digest())
        self.assertEqual(result.fit.schedule,'fixed')
        self.assertTrue(result.witness.verify({}))
        self.assertEqual(result.witness.examples,tuple(ValidationExample.from_row(c.row(),c.target) for c in task.cases('validation')))
        validation={v.signature for v in result.witness.examples}
        final={ValidationExample.from_row(c.row(),c.target).signature for c in task.cases('final')}
        self.assertFalse(validation & set(result.witness.training_signatures))
        self.assertFalse(final & validation or final & set(result.witness.training_signatures))

    def test_end_to_end_final_holdout_after_all_learning_and_compression(self):
        import ywm_research.growth_demo as demo
        real_cases=GrowthTask.cases
        seen=[]
        real_fit=demo.fit
        real_grow=demo.grow_library
        real_search=demo.search_with_reuse
        def tracked_cases(task,role):
            seen.append((task.task_id,role))
            return real_cases(task,role)
        def before_final(fn):
            def check(*args,**kwargs):
                self.assertFalse(any(role=='final' for _,role in seen),'final observations reached learning phase')
                return fn(*args,**kwargs)
            return check
        with patch.object(GrowthTask,'cases',tracked_cases), patch.object(demo,'fit',before_final(real_fit)), \
             patch.object(demo,'grow_library',before_final(real_grow)), patch.object(demo,'search_with_reuse',before_final(real_search)):
            report=run_growth_demo(seed=17,budget=64,growth_budget=64,max_generations=2)
        self.assertEqual(report['scope'],'public_development_demo_not_independent_blind_evaluation')
        self.assertEqual([g['generation'] for g in report['generations']],[0,1])
        self.assertTrue(any(role=='final' for _,role in seen))
        transfer=report['generations'][1]
        self.assertEqual(transfer['summary']['tasks'],len(transfer['tasks']))
        self.assertTrue(all(t['comparison']['cold']['trials']<=64 and t['comparison']['reuse']['trials']<=64
                            for t in transfer['tasks']))
        self.assertEqual(transfer['summary']['verified_cold_programs'],sum(t['verified_cold_witness'] for t in transfer['tasks']))
        self.assertTrue(all('independent_cold_witness' in t['cost'] for t in transfer['tasks']))
        for t in transfer['tasks']:
            self.assertFalse(t['final']['cold']['passed'] and not t['verified_cold_witness'])
            self.assertFalse(t['final']['reuse']['passed'] and not t['verified_reuse_witness'])
        self.assertTrue(report['cost_accounting']['includes_growth_and_holdout'])
        self.assertEqual(len(report['retention']['tasks']),len(report['generations'][0]['tasks']))
        self.assertEqual(report['retention']['planned_tasks'],len(report['generations'][0]['tasks']))
        self.assertTrue(all(t['before']['passed']==t['after']['passed'] for t in report['retention']['tasks']
                            if t['retained_after_growth']))
        self.assertIsInstance(json.dumps(report,allow_nan=False),str)

    def test_failed_tiny_budget_tasks_are_counted_and_no_growth_fabricated(self):
        report=run_growth_demo(seed=17,budget=1,growth_budget=8,max_generations=3)
        seed=report['generations'][0]
        self.assertGreater(seed['summary']['tasks'],0)
        self.assertEqual(seed['summary']['verified_witnesses'],0)
        self.assertEqual(report['final_active_modules'],0)
        self.assertEqual(len(report['generations']),2)
        self.assertFalse(report['generations'][1]['summary']['continued'])
        self.assertEqual(report['generations'][1]['summary']['actual_validated_reuse'],0)
        self.assertTrue(all(t['after']['passed'] is False for t in report['retention']['tasks']))


if __name__=='__main__': unittest.main()
