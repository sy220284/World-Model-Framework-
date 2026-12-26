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
        planned=sum(len(g['tasks']) for g in report['generations'])
        self.assertEqual(len(report['retention']['tasks']),planned)
        self.assertEqual(report['retention']['planned_tasks'],planned)
        self.assertEqual(len({identity for identity,role in seen if role=='final'}),planned)
        self.assertEqual(sum(role=='final' for _,role in seen),planned)
        self.assertEqual(report['retention']['scope'],'all_executed_generations')
        self.assertEqual(report['retention']['verified_history_programs'],
                         report['retention']['verified_seed_programs']+
                         sum(g['summary']['verified_reuse_programs'] for g in report['generations'][1:]))
        seed_rows=[r for r in report['retention']['tasks'] if r['generation']==0]
        later_rows=[r for r in report['retention']['tasks'] if r['generation']!=0]
        transfer_rows=[t for g in report['generations'][1:] for t in g['tasks']]
        latest_cpu=sum(t['after']['cost']['cpu_seconds'] for t in later_rows)
        cost=report['cost_accounting']
        self.assertAlmostEqual(cost['latest_library_transfer_retention_cpu_seconds'],latest_cpu)
        self.assertAlmostEqual(cost['cold_holdout_cpu_seconds'],
            sum(t['before']['cost']['cpu_seconds'] for t in seed_rows)+
            sum(t['final']['cold']['cost']['cpu_seconds'] for t in transfer_rows))
        self.assertAlmostEqual(cost['reuse_holdout_cpu_seconds'],
            sum(t['after']['cost']['cpu_seconds'] for t in seed_rows)+
            sum(t['final']['reuse']['cost']['cpu_seconds'] for t in transfer_rows)+latest_cpu)
        self.assertTrue(all(t['before']['passed']==t['after']['passed'] for t in report['retention']['tasks']
                            if t['retained_after_growth']))
        self.assertIsInstance(json.dumps(report,allow_nan=False),str)

    def test_final_retention_includes_middle_missing_failed_and_last_generation(self):
        from dataclasses import replace
        from types import SimpleNamespace
        from collections import Counter
        from ywm_research import growth_demo as demo
        from ywm_research.structure import Capability, Expr, ModuleStore, ProgramWitness
        plan={t.mechanism:t for t in make_growth_plan(seed=51)}
        store=ModuleStore()
        def program(task, which):
            a,b=(Expr.var(n) for n in task.features)
            o=Expr.call
            c=Expr.const
            squared=o("mul",a,a)
            if which=="seed":
                return squared
            if which=="middle":
                return o("mul",squared,b)
            if which=="missing":
                return o("sub",o("add",squared,o("mul",o("mul",c(1.5),b),b)),o("mul",c(.25),b))
            total=o("add",squared,b)
            return o("mul",total,total)
        def make_witness(name,which):
            task=plan[name]
            expr=program(task,which)
            validation=task.cases("validation")
            result=ProgramWitness(task.task_id,task.mechanism,expr,
                tuple(ValidationExample.from_row(case.row(),case.target) for case in validation))
            self.assertTrue(result.verify({}))
            return task,result
        def transfer(name,which=None):
            if which is None:
                task,witness,cap=plan[name],None,None
            else:
                task,witness=make_witness(name,which)
                cap=Capability(task.features,witness.expr)
            comparison=SimpleNamespace(cold=SimpleNamespace(capability=None),
                reuse=SimpleNamespace(capability=cap,reference_ids=()))
            return demo._Transfer(task,comparison,witness,store,
                {"verified_cold_witness":False,"verified_reuse_witness":witness is not None})
        seed_task,seed=make_witness("inventory-quadratic-risk","seed")
        middle=transfer("knowledge-modulated-squared-evidence","middle")
        missing=transfer("inventory-combined-quadratic-adjustment","missing")
        failed=transfer("puzzle-max-penalty")
        last=transfer("inventory-logical-double-square","last")
        current=(seed,replace(middle.witness,expr=Expr.const(0)))
        seen=[]
        real_cases=GrowthTask.cases
        def track(task,role):
            self.assertEqual(role,"final")
            seen.append(task.task_id)
            return real_cases(task,role)
        with patch.object(GrowthTask,"cases",track):
            report=demo._finalize((SimpleNamespace(task=seed_task,witness=seed),),
                                  current,store,((middle,missing,failed),(last,)))
        rows={item["task_id"]:item for item in report["tasks"]}
        ids={seed_task.task_id,middle.task.task_id,missing.task.task_id,
             failed.task.task_id,last.task.task_id}
        self.assertEqual(set(rows),ids)
        self.assertEqual(Counter(seen),Counter({identity:1 for identity in ids}))
        self.assertEqual(report["planned_tasks"],5)
        self.assertEqual(report["verified_seed_programs"],1)
        self.assertEqual(report["verified_history_programs"],4)
        self.assertEqual(report["before_passed"],4)
        self.assertEqual(report["after_passed"],2)
        self.assertEqual(report["retained_program_regressions"],2)
        self.assertEqual(report["missing_admitted_programs"],1)
        self.assertTrue(rows[middle.task.task_id]["before"]["passed"])
        self.assertFalse(rows[middle.task.task_id]["after"]["passed"])
        self.assertEqual(rows[middle.task.task_id]["after"]["evaluated_rows"],14)
        self.assertEqual(rows[missing.task.task_id]["after"]["status"],"missing_retained_program")
        self.assertFalse(rows[failed.task.task_id]["admitted_before_growth"])
        self.assertEqual(rows[failed.task.task_id]["retention_mode"],"not_admitted")
        self.assertEqual(rows[last.task.task_id]["retention_mode"],"carry_forward")
        self.assertTrue(rows[last.task.task_id]["outputs_unchanged"])
        for item in (middle,missing,failed,last):
            self.assertEqual(rows[item.task.task_id]["final"],item.record["final"]["evidence"])
            self.assertEqual(rows[item.task.task_id]["final"]["samples"],14)
            self.assertEqual(rows[item.task.task_id]["before"],item.record["final"]["reuse"])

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
        self.assertEqual(report['retention']['planned_tasks'],sum(len(g['tasks']) for g in report['generations']))
        self.assertEqual(report['retention']['verified_history_programs'],0)


if __name__=='__main__': unittest.main()
