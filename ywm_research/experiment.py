"""Paired, synthetic scalar-learning protocol; no physical/control experiments.

All labels are held by the evaluator. Adaptation on a new mechanism receives
only its disjoint support set; its validation and test labels are never passed
to the learner. This is in-process protocol isolation, not a security sandbox
against a malicious learner that reads the evaluator's source.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
import tracemalloc
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from statistics import mean
from types import MappingProxyType
from typing import Any, Callable


@dataclass(frozen=True)
class BudgetLimits:
    candidate_limit: int = 96
    row_evaluation_limit: int = 100_000
    coefficient_fit_limit: int = 10_000
    sample_limit: int = 256
    cpu_seconds: float = 20.0
    wall_seconds: float = 40.0
    peak_python_bytes: int = 64 * 1024 * 1024

    def __post_init__(self):
        for value in (self.candidate_limit, self.row_evaluation_limit,
                      self.coefficient_fit_limit, self.sample_limit, self.peak_python_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError('count budgets must be positive integers')
        for value in (self.cpu_seconds, self.wall_seconds):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError('time budgets must be positive and finite')


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 71000
    repeats: int = 1
    generations: int = 5
    support_size: int = 12
    validation_size: int = 8
    test_size: int = 12
    limits: BudgetLimits = field(default_factory=BudgetLimits)
    tolerance: float = 1e-8

    def __post_init__(self):
        for value, minimum in ((self.seed, 0), (self.repeats, 1), (self.generations, 5),
                               (self.support_size, 2), (self.validation_size, 1), (self.test_size, 1)):
            if type(value) is not int or value < minimum:
                raise ValueError('invalid seed, episode size or generations (at least five)')
        if (isinstance(self.tolerance, bool) or not isinstance(self.tolerance, (float, int)) or
                not math.isfinite(self.tolerance) or self.tolerance <= 0):
            raise ValueError('invalid tolerance')
        if not isinstance(self.limits, BudgetLimits):
            raise ValueError('invalid resource limits')
        if self.support_size + self.validation_size + self.test_size > self.limits.sample_limit:
            raise ValueError('task sample allocation exceeds sample budget')


@dataclass(frozen=True)
class Example:
    episode_id: str
    values: tuple[float, ...]
    target: float

    def row(self):
        return {f'x{i}': x for i, x in enumerate(self.values)}


@dataclass(frozen=True)
class Task:
    task_id: str
    mechanism_id: str
    domain: str
    role: str
    seed: int
    generation: int
    support: tuple[Example, ...]
    validation: tuple[Example, ...]
    test: tuple[Example, ...]


@dataclass(frozen=True)
class _Mechanism:
    domain: str
    name: str
    label: Callable[[float, float, float], float]


# Different analytic structures across development/selection/blind. The learner
# receives numerical rows, never this mechanism name, formula, or oracle.
_DEVELOPMENT = (
    _Mechanism('inventory', 'net-stock', lambda a, b, c: a + b - c),
    _Mechanism('tabular', 'bilinear-offset', lambda a, b, c: a*b + c),
    _Mechanism('knowledge', 'maximum-relative-score', lambda a, b, c: max(a, b) - c),
    _Mechanism('puzzle', 'weighted-distance', lambda a, b, c: abs(a-b)*c),
)
_SELECTION = (
    _Mechanism('inventory', 'bounded-stock', lambda a, b, c: min(a+b, c)),
    _Mechanism('tabular', 'difference-of-products', lambda a, b, c: a*a - b*c),
    _Mechanism('knowledge', 'minimum-relative-score', lambda a, b, c: min(a, b) + c),
    _Mechanism('puzzle', 'mean-score', lambda a, b, c: (a+b+c)/3),
)
_BLIND = (
    _Mechanism('inventory', 'unfilled-plus-reserve', lambda a, b, c: max(0, b-a)+c),
    _Mechanism('inventory', 'bounded-quantity-factor', lambda a, b, c: min(a,b)*c),
    _Mechanism('tabular', 'periodic-plus-product', lambda a, b, c: math.sin(a)+b*c),
    _Mechanism('tabular', 'saturated-difference', lambda a, b, c: math.tanh(a+b)-c),
    _Mechanism('knowledge', 'relational-disparity', lambda a, b, c: min(a,b)-max(b,c)),
    _Mechanism('knowledge', 'quadratic-evidence', lambda a, b, c: abs(a)+b*b-c),
    _Mechanism('puzzle', 'two-leg-distance', lambda a, b, c: abs(a-b)+abs(b-c)),
    _Mechanism('puzzle', 'larger-composed-score', lambda a, b, c: max(a*b,c)),
)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _task(config, mechanism, role, seed, generation):
    mechanism_id = f'{mechanism.domain}/{mechanism.name}'
    task_id = _digest(['ywm-scalar-v1', seed, role, generation, mechanism_id])[:24]

    def examples(stage, n):
        for index in range(n):
            eid = _digest([task_id, stage, index])
            rng = random.Random(int(eid, 16))
            # Evaluation has wider input range; inventory has nonnegative inputs.
            scale = 2.0 if stage == 'test' else 1.0
            lo = 0.0 if mechanism.domain == 'inventory' else -scale
            values = tuple(rng.uniform(lo, scale) for _ in range(3))
            yield Example(eid, values, float(mechanism.label(*values)))

    return Task(task_id, mechanism_id, mechanism.domain, role, seed, generation,
                tuple(examples('support', config.support_size)),
                tuple(examples('validation', config.validation_size)),
                tuple(examples('test', config.test_size)))


def make_plan(config: ExperimentConfig) -> tuple[Task, ...]:
    """Stable episode IDs and a precommitted mechanism split; no shared RNG state."""
    tasks = []
    for seed in range(config.seed, config.seed + config.repeats):
        for g in range(config.generations):
            order = list(_DEVELOPMENT)
            random.Random(int(_digest([seed, g, 'order']), 16)).shuffle(order)
            tasks.extend(_task(config, m, 'development', seed, g) for m in order)
        for role, mechanisms in (('retention', _DEVELOPMENT), ('selection', _SELECTION), ('blind', _BLIND)):
            tasks.extend(_task(config, m, role, seed, config.generations) for m in mechanisms)
    return tuple(tasks)


@dataclass(frozen=True)
class Proposal:
    capability: Any
    train_loss: float | None
    candidate_evaluations: int
    row_evaluations: int
    coefficient_fits: int
    status: str
    evidence: tuple[Any, ...] = ()
    generated_candidates: int = 0
    node_row_cost: int = 0
    prior_trials: int = 0
    invalid_trials: int = 0


class _Meter:
    """Measured in-process costs; time/memory are post-stage gates, not preemptive limits."""
    def __init__(self, limits, samples):
        self.limits = limits
        self.samples = samples
        self.candidates = self.rows = self.fits = self.prediction_rows = 0
        self.generated = self.node_cost = self.prior_trials = self.invalid_trials = 0
        self.denied = set()
        self.cpu_start = time.process_time()
        self.wall_start = time.perf_counter()
        self.owns_trace = not tracemalloc.is_tracing()
        if self.owns_trace:
            tracemalloc.start()
        self.start_bytes = tracemalloc.get_traced_memory()[0]

    def info(self):
        return dict(candidate_evaluations=self.candidates, candidate_row_evaluations=self.rows,
                    generated_candidates=self.generated, candidate_node_row_cost=self.node_cost,
                    prior_trials=self.prior_trials, invalid_trials=self.invalid_trials,
                    coefficient_fits=self.fits, evaluation_rows=self.prediction_rows,
                    row_evaluations=self.rows + self.prediction_rows, allocated_samples=self.samples,
                    cpu_seconds=time.process_time()-self.cpu_start,
                    wall_seconds=time.perf_counter()-self.wall_start,
                    peak_python_bytes=max(0, tracemalloc.get_traced_memory()[1]-self.start_bytes))

    def violations(self):
        info = self.info()
        pairs = (('candidate_limit', 'candidate_evaluations'), ('row_evaluation_limit', 'row_evaluations'),
                 ('coefficient_fit_limit', 'coefficient_fits'), ('sample_limit', 'allocated_samples'),
                 ('cpu_seconds', 'cpu_seconds'), ('wall_seconds', 'wall_seconds'),
                 ('peak_python_bytes', 'peak_python_bytes'))
        return [limit for limit, metric in pairs if limit in self.denied or info[metric] > getattr(self.limits, limit)]

    def add(self, proposal):
        counts = (proposal.candidate_evaluations, proposal.row_evaluations, proposal.coefficient_fits,
                  proposal.generated_candidates, proposal.node_row_cost, proposal.prior_trials, proposal.invalid_trials)
        if any(type(x) is not int or x < 0 for x in counts):
            raise ValueError('learner returned invalid resource counters')
        (self.candidates, self.rows, self.fits, self.generated, self.node_cost,
         self.prior_trials, self.invalid_trials) = counts

    def close(self):
        if self.owns_trace:
            tracemalloc.stop()


def _snapshot_digest(value):
    if hasattr(value, 'to_json'):
        return _digest(value.to_json())
    return _digest(value)


def _library_digest(library):
    # Default Capability IDs are content-addressed, so sorted IDs bind the snapshot.
    return _digest(sorted(library))


def _mse(adapter, capability, cases, library, meter):
    errors = []
    if capability is None:
        return None
    for c in cases:
        if meter.violations() or meter.rows + meter.prediction_rows + 1 > meter.limits.row_evaluation_limit:
            # Record a refused evaluation separately from completed row counts.
            if meter.rows + meter.prediction_rows + 1 > meter.limits.row_evaluation_limit:
                meter.denied.add('row_evaluation_limit')
            return None
        meter.prediction_rows += 1
        try:
            v = float(adapter.predict(capability, c.row(), library))
            err = (v - c.target) ** 2
        except (ArithmeticError, TypeError, ValueError, KeyError):
            return None
        if not math.isfinite(err):
            return None
        errors.append(err)
    return mean(errors)


_ARMS = {'A': (False, False), 'B': (True, False), 'C': (False, True), 'D': (True, True),
         'F': (False, False), 'G': (False, False)}


def _run_task(agent_factory, config, task, arm, library, policy):
    grow, adapt = _ARMS[arm]
    develop = task.role == 'development'
    meter = _Meter(config.limits, len(task.support)+len(task.validation)+len(task.test))
    try:
        adapter = agent_factory()
        lib_before, pol_before = _library_digest(library), _snapshot_digest(policy)
        # A disposable snapshot protects persisted state from candidate side effects.
        local_library = MappingProxyType(copy.deepcopy(library))
        local_policy = copy.deepcopy(policy)
        proposal = adapter.propose([c.row() for c in task.support],
                                   [c.target for c in task.support],
                                   local_library, local_policy, config.limits.candidate_limit)
        if not isinstance(proposal, Proposal):
            raise ValueError('adapter must return Proposal')
        meter.add(proposal)
        candidate = proposal.capability
        next_library, next_policy = library, policy
        validation_loss = test_loss = None
        admitted = False
        train_loss = None
        proposed_train_loss = proposal.train_loss
        if proposed_train_loss is not None:
            proposed_train_loss = float(proposed_train_loss)
            if not math.isfinite(proposed_train_loss) or proposed_train_loss < 0:
                proposed_train_loss = None
        if not meter.violations():
            # Independently verify the declared training winner as well.
            train_loss = _mse(adapter, candidate, task.support, local_library, meter)
            # Crucially, validation targets stay here, not in the adapter.
            if not meter.violations():
                validation_loss = _mse(adapter, candidate, task.validation, local_library, meter)
            admitted = (train_loss is not None and train_loss <= config.tolerance and
                        validation_loss is not None and validation_loss <= config.tolerance and
                        proposal.status not in ('rejected', 'abstain'))
            if develop and not meter.violations():
                if grow and admitted:
                    candidate_id = getattr(candidate, 'id', None)
                    if not isinstance(candidate_id, str) or not candidate_id:
                        raise ValueError('candidate lacks a stable capability id')
                    next_library = {**library, candidate_id: copy.deepcopy(candidate)}
                if adapt:
                    # Selection decisions/test labels never form policy-training evidence.
                    next_policy = adapter.adapt_policy(copy.deepcopy(policy), proposal)
            if admitted and not meter.violations():
                # No state update can use the score from this final test set.
                test_loss = _mse(adapter, candidate, task.test, local_library, meter)
        violations = meter.violations()
        if violations:
            next_library, next_policy = library, policy
            admitted = False
        next_lib_digest = _library_digest(next_library)
        next_pol_digest = _snapshot_digest(next_policy)
        resources = meter.info()
        violations = meter.violations()
        if violations:
            next_library, next_policy = library, policy
            next_lib_digest, next_pol_digest = lib_before, pol_before
            admitted = False
        passed = bool(admitted and test_loss is not None and test_loss <= config.tolerance and not violations)
        status = ('budget_exceeded' if violations else 'passed' if passed else
                  'test_failed' if admitted else 'not_admitted')
        record = dict(arm=arm, task_id=task.task_id, mechanism_id=task.mechanism_id, domain=task.domain,
                      role=task.role, seed=task.seed, generation=task.generation,
                      support_ids=[c.episode_id for c in task.support],
                      validation_ids=[c.episode_id for c in task.validation],
                      test_ids=[c.episode_id for c in task.test],
                      support_labels_consumed=len(task.support), candidate_id=getattr(candidate, 'id', None),
                      proposal_status=proposal.status, proposed_train_loss=proposed_train_loss, train_loss=train_loss, validation_loss=validation_loss,
                      test_loss=test_loss, passed=passed, admitted=admitted, status=status,
                      budget_violations=violations, resources=resources,
                      library_before=len(library), library_after=len(next_library),
                      library_digest_before=lib_before, library_digest_after=next_lib_digest,
                      policy_before=pol_before, policy_after=next_pol_digest)
        return record, next_library, next_policy
    finally:
        meter.close()


def paired_statistics(records, baseline, candidate, *, role='blind', bootstrap=1000):
    """Paired difference over task IDs; bootstrap mechanism clusters then seeds."""
    subsets = []
    for arm in (baseline, candidate):
        rows = [r for r in records if r['role'] == role and r['arm'] == arm]
        by_id = {r['task_id']: r for r in rows}
        if not by_id or len(by_id) != len(rows):
            raise ValueError('absent or duplicate paired tasks')
        subsets.append(by_id)
    left, right = subsets
    if left.keys() != right.keys():
        raise ValueError('paired task sets must agree')
    groups = defaultdict(lambda: defaultdict(list))
    diffs = []
    for key, row in left.items():
        other = right[key]
        if (row['mechanism_id'], row['seed']) != (other['mechanism_id'], other['seed']):
            raise ValueError('paired metadata mismatch')
        delta = int(other['passed']) - int(row['passed'])
        diffs.append(delta)
        groups[row['mechanism_id']][row['seed']].append(delta)
    rng = random.Random(32871)
    mechanisms = sorted(groups)
    sample = []
    for _ in range(bootstrap):
        draw = []
        for m in rng.choices(mechanisms, k=len(mechanisms)):
            seeds = sorted(groups[m])
            for s in rng.choices(seeds, k=len(seeds)):
                draw.extend(groups[m][s])
        sample.append(mean(draw))
    sample.sort()
    ci = ([sample[math.floor(.025*(len(sample)-1))], sample[math.ceil(.975*(len(sample)-1))]]
          if len(mechanisms) > 1 and sample else None)
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    n = wins + losses
    p_value = min(1., 2*sum(math.comb(n, i) for i in range(min(wins, losses)+1))/(2**n)) if n else 1.0
    return dict(baseline=baseline, candidate=candidate, role=role, pairs=len(diffs),
                mechanism_clusters=len(groups), unique_seeds=len({r['seed'] for r in left.values()}),
                delta_success=mean(diffs), cluster_bootstrap_95=ci,
                win_loss_tie=[wins, losses, len(diffs)-n], descriptive_sign_p=p_value,
                uncertainty_note='Synthetic mechanism clusters; descriptive only with small numbers of families or seeds.')


def _summary(records):
    resources = [r['resources'] for r in records]
    total = {k: sum(v[k] for v in resources) for k in resources[0] if k != 'peak_python_bytes'}
    total['peak_python_bytes'] = max(v['peak_python_bytes'] for v in resources)
    return dict(tasks=len(records), passed=sum(r['passed'] for r in records),
                success_rate=mean(r['passed'] for r in records),
                admitted=sum(r['admitted'] for r in records),
                budget_failures=sum(bool(r['budget_violations']) for r in records), resources=total)


def run_experiment(config: ExperimentConfig, agent_factory: Callable[[], Any]) -> dict:
    """Fit dev tasks, freeze all states, then evaluate retention/selection/blind.

    The adapter gets disjoint support rows and labels, disposable snapshots, and
    the candidate cap. It never receives a target formula or validation/test
    labels. No outcome of the frozen phase is passed to an updater.
    """
    if tracemalloc.is_tracing():
        raise ValueError('experiment requires exclusive tracemalloc peak accounting')
    t, c = time.perf_counter(), time.process_time()
    plan = make_plan(config)
    setup = dict(wall_seconds=time.perf_counter()-t, cpu_seconds=time.process_time()-c)
    records = []
    for seed in range(config.seed, config.seed+config.repeats):
        dev = [task for task in plan if task.seed == seed and task.role == 'development']
        held = [task for task in plan if task.seed == seed and task.role != 'development']
        initial = agent_factory()
        base_library, base_policy = initial.initial_library(), initial.initial_policy()
        states = {arm: (copy.deepcopy(base_library), copy.deepcopy(base_policy)) for arm in 'ABCD'}
        # Interleave the arms in identical task order. All task data are pre-generated.
        for task in dev:
            for arm in 'ABCD':
                r, lib, policy = _run_task(agent_factory, config, task, arm, *states[arm])
                records.append(r)
                states[arm] = lib, policy
        # Fixed/learned generator on exactly the same D capability snapshot.
        library, learned_policy = states['D']
        states['F'] = copy.deepcopy(library), copy.deepcopy(base_policy)
        states['G'] = copy.deepcopy(library), copy.deepcopy(learned_policy)
        for task in held:
            for arm in _ARMS:
                r, _, _ = _run_task(agent_factory, config, task, arm, *states[arm])
                records.append(r)
    summaries = {arm: {role: _summary(rows) for role in ('all', 'development', 'retention', 'selection', 'blind')
                       if (rows := [r for r in records if r['arm'] == arm and (role == 'all' or r['role'] == role)])}
                 for arm in _ARMS}
    paired = [paired_statistics(records, a, b, role=role)
              for a, b in [('A','B'), ('A','C'), ('A','D'), ('B','D'), ('F','G')]
              for role in ('retention', 'selection', 'blind')]
    thresholds = dict(min_blind_delta=0.05, min_total_cpu_saving=0.15, max_retention_loss=0.02,
                      paired_confidence=0.95, recommended_min_seeds=20,
                      required_no_budget_breaches=True)
    comparison = next(p for p in paired if p['baseline']=='A' and p['candidate']=='D' and p['role']=='blind')
    retained = next(p for p in paired if p['baseline']=='A' and p['candidate']=='D' and p['role']=='retention')
    a = summaries['A']['all']['resources']['cpu_seconds']; d = summaries['D']['all']['resources']['cpu_seconds']
    savings = 1-d/a if a else None
    ci = comparison['cluster_bootstrap_95']
    qualified_size = comparison['unique_seeds'] >= thresholds['recommended_min_seeds']
    no_breaches = not any(r['budget_violations'] for r in records)
    retention_ci = retained['cluster_bootstrap_95']
    screen = bool(ci and retention_ci and retention_ci[0] >= -thresholds['max_retention_loss'] and no_breaches and
                  ((comparison['delta_success'] >= thresholds['min_blind_delta'] and ci[0] > 0) or
                   (savings is not None and savings >= thresholds['min_total_cpu_saving'] and
                    ci[0] >= -thresholds['max_retention_loss'])))
    return dict(protocol='ywm-independent-scalar-v1', config=asdict(config), setup=setup,
                roles={role: sorted({t.mechanism_id for t in plan if t.role == role})
                       for role in ('development','selection','blind','retention')},
                arms={'A':'fixed library / fixed generator', 'B':'growing library / fixed generator',
                      'C':'fixed library / adapted generator', 'D':'growing library / adapted generator',
                      'F':'frozen D library / fixed generator', 'G':'frozen D library / adapted generator'},
                summaries=summaries, paired=paired, records=records, acceptance_thresholds=thresholds,
                acceptance=dict(observed_total_cpu_saving=savings, screen_passed=screen,
                                adequately_repeated=qualified_size,
                                conclusion='exploratory only; independent external sealed evaluator required'),
                limitations=['Examples are scalar synthetic tabular laws, not autonomous environment discovery.',
                             'Held-out mechanisms permit ephemeral few-shot support fitting; no blind labels or persistent updates.',
                             'Formula definitions in source are not inaccessible to hostile in-process code.',
                             'Same candidate cap and resource gates, not equal actual compute. CPU/wall and Python allocation peak are measured, not hard preemptive process limits or total RSS.',
                             'Candidate/row/fit counters rely on adapter instrumentation; evaluator prediction rows are metered separately.',
                             'Shared dataset preparation and one initial-state construction per seed are separate overhead; per-task adapter creation is included, and F/G are diagnostic runs outside A-D totals.',
                             'No threshold success alone proves autonomous primitive creation or general-purpose self-evolution.'])


class DefaultAdapter:
    """Production adapter over the generic birth/structure modules."""
    def initial_library(self):
        return {}

    def initial_policy(self):
        from .structure import GeneratorPolicy
        return GeneratorPolicy.fixed()

    def propose(self, rows, targets, library, policy, candidate_limit):
        from .birth import fit
        result = fit(rows, targets, budget=candidate_limit, library=library, policy=policy)
        # Real training-trial evidence is emitted by the birth search itself.
        # In particular, no oversized winner pattern or non-operation ID can be
        # reinterpreted as an operator trial by this adapter.
        return Proposal(result.capability, result.train_loss, result.spent, result.row_evaluations,
                        result.coefficient_fits, result.status, result.generation_evidence,
                        result.generated_candidates, result.node_row_cost, result.prior_trials,
                        result.invalid_trials)

    def predict(self, capability, row, library):
        return capability.expr.evaluate(row, library)

    def adapt_policy(self, policy, proposal):
        return policy.adapted(proposal.evidence)


def run_default(seed=71000, generations=5, budget=96, repeats=1):
    return run_experiment(ExperimentConfig(seed=seed, generations=generations, repeats=repeats,
                                           limits=BudgetLimits(candidate_limit=budget)), DefaultAdapter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=71000)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--generations', type=int, default=5)
    parser.add_argument('--candidate-limit', '--budget', type=int, default=96)
    parser.add_argument('--output')
    args = parser.parse_args()
    result = run_default(seed=args.seed, generations=args.generations, budget=args.candidate_limit, repeats=args.repeats)
    rendered = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(rendered+'\n', encoding='utf8')
    else:
        print(rendered)


if __name__ == '__main__':
    main()
