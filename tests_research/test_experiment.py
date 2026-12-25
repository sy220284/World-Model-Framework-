import json
import unittest
from dataclasses import dataclass

from ywm_research.experiment import (
    BudgetLimits, DefaultAdapter, ExperimentConfig, Proposal, make_plan, paired_statistics, run_experiment, run_default,
)


@dataclass(frozen=True)
class Constant:
    id: str = 'constant-zero'


class RecordingAdapter:
    """A deliberately incapable learner: cannot use labels it was not passed."""
    def __init__(self, records, over_budget=False):
        self.records = records
        self.over_budget = over_budget

    def initial_library(self):
        return {}

    def initial_policy(self):
        return 0

    def propose(self, rows, targets, library, policy, candidate_limit):
        self.records.append(('fit', tuple(tuple(r.items()) for r in rows), tuple(library), policy))
        return Proposal(Constant(), 0.0, candidate_limit + 1 if self.over_budget else 1,
                        len(rows), 0, 'proposed')

    def predict(self, capability, row, library):
        self.records.append(('predict', tuple(row.items())))
        return 0.0

    def adapt_policy(self, policy, proposal):
        self.records.append(('adapt', policy))
        return policy + 1


class ExperimentTests(unittest.TestCase):
    def config(self, **overrides):
        options = dict(seed=42, repeats=1, generations=5, support_size=6,
                       validation_size=3, test_size=4,
                       limits=BudgetLimits(candidate_limit=4), tolerance=1e9)
        options.update(overrides)
        return ExperimentConfig(**options)

    def test_plan_mechanism_and_episode_isolation(self):
        plan = make_plan(self.config())
        self.assertEqual(plan, make_plan(self.config()))
        self.assertNotEqual(plan, make_plan(self.config(seed=43)))
        role_mechanisms = {role: {t.mechanism_id for t in plan if t.role == role}
                           for role in ('development', 'selection', 'blind')}
        self.assertTrue(all(len(v) >= 4 for v in role_mechanisms.values()))
        self.assertFalse(role_mechanisms['development'] & role_mechanisms['selection'])
        self.assertFalse(role_mechanisms['development'] & role_mechanisms['blind'])
        self.assertFalse(role_mechanisms['selection'] & role_mechanisms['blind'])
        self.assertEqual({t.generation for t in plan if t.role == 'development'}, set(range(5)))
        ids = [c.episode_id for t in plan for c in (*t.support, *t.validation, *t.test)]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len({t.task_id for t in plan}), len(plan))

    def test_factorial_and_frozen_snapshot_evaluation_never_learns_from_blind(self):
        records = []
        report = run_experiment(self.config(), lambda: RecordingAdapter(records))
        logs = report['records']
        self.assertEqual({r['arm'] for r in logs}, {'A', 'B', 'C', 'D', 'F', 'G'})
        development = [r for r in logs if r['role'] == 'development']
        for arm in 'ABCD':
            rows = [r for r in development if r['arm'] == arm]
            self.assertGreater(len(rows), 10)
            self.assertEqual(rows[-1]['library_after'] > 0, arm in 'BD')
            self.assertEqual(rows[-1]['policy_after'] != rows[0]['policy_before'], arm in 'CD')
        expected_adapts = sum(r['arm'] in 'CD' for r in development)
        self.assertEqual(sum(r[0] == 'adapt' for r in records), expected_adapts)
        for r in logs:
            if r['role'] != 'development':
                self.assertEqual(r['library_before'], r['library_after'])
                self.assertEqual(r['policy_before'], r['policy_after'])
            self.assertTrue(r['passed'])
        blind = {a: [r for r in logs if r['arm'] == a and r['role'] == 'blind'] for a in 'ABCDFG'}
        self.assertTrue(blind['A'])
        self.assertTrue(all([r['task_id'] for r in rows] == [r['task_id'] for r in blind['A']]
                            for rows in blind.values()))
        self.assertEqual([r['library_digest_before'] for r in blind['F']],
                         [r['library_digest_before'] for r in blind['G']])
        training_rows = {x for r in records if r[0] == 'fit' for x in r[1]}
        test_rows = {tuple(c.row().items()) for task in make_plan(self.config()) for c in (*task.test, *task.validation)}
        self.assertFalse(training_rows & test_rows)
        self.assertIsInstance(json.dumps(report, allow_nan=False), str)

    def test_budget_breach_revokes_admission_and_counts_as_failure(self):
        records = []
        report = run_experiment(self.config(), lambda: RecordingAdapter(records, over_budget=True))
        self.assertTrue(all(not r['passed'] and 'candidate_limit' in r['budget_violations']
                            for r in report['records']))
        self.assertTrue(all(r['library_after'] == 0 for r in report['records']))
        self.assertTrue(all(r['policy_before'] == r['policy_after'] for r in report['records']))
        self.assertFalse(any(r[0] == 'adapt' for r in records))

    def test_paired_stats_group_by_mechanism_and_seed(self):
        rows = []
        for mechanism, seed, a, b in [('m1', 1, False, True), ('m1', 2, False, True),
                                       ('m2', 1, True, False), ('m2', 2, True, False)]:
            for arm, passed in [('A', a), ('B', b)]:
                rows.append(dict(task_id=f'{mechanism}/{seed}', role='blind', mechanism_id=mechanism,
                                 seed=seed, arm=arm, passed=passed))
        stats = paired_statistics(rows, 'A', 'B', role='blind')
        self.assertEqual(stats['pairs'], 4)
        self.assertEqual(stats['mechanism_clusters'], 2)
        self.assertEqual(stats['win_loss_tie'], [2, 2, 0])
        self.assertAlmostEqual(stats['delta_success'], 0.0)
        self.assertLessEqual(stats['cluster_bootstrap_95'][0], 0.0)
        self.assertGreaterEqual(stats['cluster_bootstrap_95'][1], 0.0)
        with self.assertRaises(ValueError):
            paired_statistics(rows[:-1], 'A', 'B', role='blind')

    def test_fresh_adapter_state_for_each_task_including_blind(self):
        records = []
        class SingleUse(RecordingAdapter):
            used = False
            def propose(self, *args):
                if self.used:
                    raise AssertionError('adapter reused outside explicit state snapshot')
                self.used = True
                return super().propose(*args)
        report = run_experiment(self.config(), lambda: SingleUse(records))
        self.assertTrue(report['records'])

    def test_row_budget_refusal_does_not_inflate_completed_evaluations(self):
        report = run_experiment(self.config(limits=BudgetLimits(candidate_limit=4, row_evaluation_limit=6)),
                                lambda: RecordingAdapter([]))
        self.assertTrue(all('row_evaluation_limit' in r['budget_violations'] for r in report['records']))
        self.assertTrue(all(r['resources']['row_evaluations'] == 6 and not r['passed'] for r in report['records']))

    def test_actual_large_candidate_evidence_is_valid(self):
        from ywm_research.structure import OPS
        t = next(task for task in make_plan(ExperimentConfig(seed=17))
                 if task.role == 'development' and task.generation == 0 and task.domain == 'puzzle')
        agent = DefaultAdapter()
        r = agent.propose([c.row() for c in t.support], [c.target for c in t.support],
                          agent.initial_library(), agent.initial_policy(), 100)
        self.assertIsNotNone(r.capability)
        self.assertEqual(r.candidate_evaluations, 100)
        self.assertTrue(r.evidence)
        self.assertTrue(all(e.op in OPS and len(e.pattern) <= 16 and 0 <= e.successes <= e.attempts
                            for e in r.evidence))

    def test_real_default_protocol_completes(self):
        report = run_default(seed=17, generations=5, budget=12)
        self.assertEqual(report['config']['generations'], 5)
        self.assertEqual(set(report['summaries']), {'A','B','C','D','F','G'})
        self.assertTrue(report['records'])
        self.assertTrue(all(r['resources']['candidate_evaluations'] <= 12 for r in report['records']))
        self.assertTrue(all(r['resources']['candidate_evaluations'] >= 1 for r in report['records']))
        self.assertIsInstance(json.dumps(report, allow_nan=False), str)

    def test_reject_insufficient_generations(self):
        with self.assertRaises(ValueError):
            self.config(generations=4)


if __name__ == '__main__':
    unittest.main()
