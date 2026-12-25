"""Bounded, independent scalar-table capability discovery.

Only training data selects expressions. An optional separate validation set
can veto the single training winner; it cannot select another candidate.
Budget counts attempted candidate training scores, not FLOPs or elapsed time.
"""

from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice, permutations, product
import math
from time import perf_counter
from types import MappingProxyType

from .structure import Capability, Expr, GenerationEvidence, GeneratorPolicy, OP_ARITY


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected finite scalar number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError("scalar out of range") from exc
    if not math.isfinite(out):
        raise ValueError("non-finite scalar")
    if isinstance(value, int) and out != value:
        raise ValueError("integer cannot be represented exactly")
    return 0.0 if out == 0.0 else out


def _identifier(value):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("expected nonempty identifier")
    return value


def _row(row):
    if not isinstance(row, Mapping) or not row or len(row) > 32:
        raise ValueError("expected 1–32 named scalar features")
    for key in row:
        _identifier(key)
    return {key: _number(row[key]) for key in sorted(row)}


def _data(rows, targets):
    rows = tuple(_row(row) for row in rows)
    targets = tuple(_number(value) for value in targets)
    if not 0 < len(rows) <= 4096 or len(rows) != len(targets):
        raise ValueError("expected matching nonempty rows and targets")
    names = tuple(rows[0])
    if any(tuple(row) != names for row in rows):
        raise ValueError("inconsistent feature schema")
    return rows, targets, names


def _mean(values):
    return math.fsum(v / len(values) for v in values)


def _mse(predictions, targets):
    try:
        mse = math.fsum((a - b) ** 2 / len(targets)
                        for a, b in zip(predictions, targets, strict=True))
    except (OverflowError, ValueError):
        return math.inf
    return mse if math.isfinite(mse) else math.inf


@dataclass(frozen=True)
class Prediction:
    event_id: str
    context: str
    row: Mapping
    prediction: float
    model_id: str | None


@dataclass(frozen=True)
class Gap:
    context: str
    model_id: str | None
    event_ids: tuple[str, ...]
    rows: tuple[Mapping, ...]
    targets: tuple[float, ...]
    residuals: tuple[float, ...]
    baseline_mean_squared_error: float


class PredictionTracker:
    """Transient learning-event pairing; persistent exposure belongs in memory.

    For each context/model/interface, repeated consecutive absolute residuals
    above a declared threshold emit one gap. This is a gap *hypothesis*, not
    proof that the representation is deficient (noise or drift may also cause it).
    """

    def __init__(self, min_repeats=3, threshold=0.1):
        if type(min_repeats) is not int or not 2 <= min_repeats <= 4096:
            raise ValueError("min_repeats must be in [2, 4096]")
        threshold = _number(threshold)
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self.min_repeats = min_repeats
        self.threshold = threshold
        self._pending = {}
        self._seen = set()
        self._runs = {}

    def predict(self, event_id, context, row, prediction, *, model_id=None,
                role="learning"):
        event_id, context = _identifier(event_id), _identifier(context)
        if role not in ("learning", "train"):
            raise ValueError("only learning observations may enter gap tracker")
        if event_id in self._seen:
            raise ValueError("duplicate prediction event")
        if model_id is not None:
            _identifier(model_id)
        record = Prediction(event_id, context, MappingProxyType(_row(row)),
                            _number(prediction), model_id)
        self._pending[event_id] = record
        self._seen.add(event_id)
        return record

    def observe(self, event_id, target):
        if event_id not in self._pending:
            raise ValueError("unknown or already observed prediction event")
        target = _number(target)
        record = self._pending[event_id]
        residual = target - record.prediction
        if not math.isfinite(residual):
            raise ValueError("non-finite residual")
        del self._pending[event_id]
        key = record.context, record.model_id, tuple(record.row)
        if abs(residual) <= self.threshold:
            self._runs.pop(key, None)
            return None
        run = self._runs.setdefault(key, [])
        run.append((record, target, residual))
        if len(run) < self.min_repeats:
            return None
        del self._runs[key]
        return Gap(
            record.context, record.model_id,
            tuple(p.event_id for p, _, _ in run),
            tuple(p.row for p, _, _ in run),
            tuple(y for _, y, _ in run),
            tuple(e for _, _, e in run),
            _mse(tuple(p.prediction for p, _, _ in run),
                 tuple(y for _, y, _ in run)),
        )


class EvidenceLedger:
    """Optional local session ledger. Use the persistent memory for durable IDs.

    One validation identity is consumed at most once and never becomes training.
    Replaying an unchanged training identity is allowed.
    """

    def __init__(self):
        self._samples = {}

    def reserve(self, train_ids, train_rows, train_y, validation_ids=(),
                validation_rows=(), validation_y=()):
        staged = {}
        for role, ids, rows, ys in (
            ("train", train_ids, train_rows, train_y),
            ("validation", validation_ids, validation_rows, validation_y),
        ):
            ids = tuple(ids)
            if len(ids) != len(rows) or len(rows) != len(ys):
                raise ValueError("sample identity count does not match rows")
            for key, row, y in zip(ids, rows, ys, strict=True):
                key = _identifier(key)
                entry = role, tuple(sorted(row.items())), y
                if key in staged:
                    raise ValueError("duplicate sample identity in fit")
                previous = self._samples.get(key)
                if previous is not None and not (role == "train" and previous == entry):
                    raise ValueError("sample identity reused or changed split/data")
                staged[key] = entry
        self._samples.update(staged)


@dataclass(frozen=True)
class FitResult:
    capability: Capability | None
    train_loss: float | None
    validation_loss: float | None
    status: str
    trials: int
    elapsed_seconds: float
    row_evaluations: int
    validation_evaluations: int
    coefficient_fits: int
    operator_trials: dict
    operator_successes: dict
    invalid_trials: int
    generated_candidates: int
    node_row_cost: int
    validation_seconds: float
    prior_trials: int
    generation_evidence: tuple[GenerationEvidence, ...]

    @property
    def spent(self):
        return self.trials


@dataclass(frozen=True)
class _Candidate:
    expr: Expr
    predictions: tuple[float, ...]
    loss: float
    size: int


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _affine(features, target):
    """Fit an intercept and independent columns by scaled Gram–Schmidt.

    No validation data or task labels are used. Rank-deficient columns are skipped.
    """
    if not features:
        return Expr.const(_mean(target))
    ym = _mean(target)
    centered_y = tuple(y - ym for y in target)
    qs, columns, means, scales, triangular = [], [], [], [], []
    for f in features:
        mean = _mean(f.predictions)
        centered = tuple(value - mean for value in f.predictions)
        scale = math.hypot(*centered)
        if not math.isfinite(scale) or scale == 0:
            continue
        unit = tuple(value / scale for value in centered)
        vector = list(unit)
        projections = []
        for q in qs:
            coef = _dot(q, vector)
            projections.append(coef)
            vector = [v - coef * qv for v, qv in zip(vector, q, strict=True)]
        norm = math.hypot(*vector)
        if norm < 1e-10:
            continue
        qs.append(tuple(v / norm for v in vector))
        triangular.append(projections + [norm])
        columns.append(f.expr)
        means.append(mean)
        scales.append(scale)
    weights = [_dot(q, centered_y) for q in qs]
    for i in reversed(range(len(qs))):
        weights[i] = (weights[i] - math.fsum(
            triangular[j][i] * weights[j] for j in range(i + 1, len(qs))
        )) / triangular[i][i]
    weights = [w / s for w, s in zip(weights, scales, strict=True)]
    bias = ym - _dot(weights, means)
    if not all(map(math.isfinite, (*weights, bias))):
        raise ValueError("non-finite regression coefficient")
    parts = []
    for expr, weight in zip(columns, weights, strict=True):
        if weight == 0:
            continue
        parts.append(expr if weight == 1 else
                     Expr.call("neg", expr) if weight == -1 else
                     Expr.call("mul", Expr.const(weight), expr))
    if bias != 0 or not parts:
        parts.append(Expr.const(bias))
    out = parts[0]
    for part in parts[1:]:
        out = Expr.call("add", out, part)
    return out


def _correlation(feature, target):
    try:
        xmean, ymean = _mean(feature.predictions), _mean(target)
        a = tuple(x - xmean for x in feature.predictions)
        b = tuple(y - ymean for y in target)
        na, nb = math.hypot(*a), math.hypot(*b)
        if not math.isfinite(na) or not math.isfinite(nb) or min(na, nb) == 0:
            return 0.0
        return abs(_dot(tuple(x/na for x in a), tuple(y/nb for y in b)))
    except (ArithmeticError, ValueError):
        return 0.0


def _interleave(streams):
    streams = deque(iter(s) for s in streams)
    while streams:
        stream = streams.popleft()
        item = next(stream, None)
        if item is not None:
            yield item
            streams.append(stream)


def _expansions(frontier, atoms, ops):
    def candidates(op):
        if OP_ARITY[op] == 1:
            for x in frontier:
                yield Expr.call(op, x)
        elif OP_ARITY[op] == 2:
            for x, y in product(frontier, atoms):
                yield Expr.call(op, x, y)
    return _interleave(candidates(op) for op in ops)


def _op_path(expr):
    # A reusable proposal is a sequence of primitive operators along the first
    # argument, rooted at the outer operator. The other arguments remain slots.
    path = []
    while expr.kind == "op" and len(path) < 16:
        path.append(expr.name)
        expr = expr.args[0]
    return tuple(path)


def _prior_candidates(pattern, atoms):
    # Materialize the inner-to-outer first-argument composition with variable
    # leaves. The same prior can be rebound to a completely different interface.
    if not 2 <= len(pattern) <= 4 or any(op not in OP_ARITY for op in pattern):
        return
    n = 1 + sum(OP_ARITY[op] - 1 for op in pattern)
    for leaves in islice(product(atoms, repeat=n), 64):
        it = iter(leaves)
        expr = next(it)
        for op in reversed(pattern):
            rest = tuple(next(it) for _ in range(OP_ARITY[op] - 1))
            expr = Expr.call(op, expr, *rest)
        yield expr


def fit(rows, targets, *, budget, validation_rows=None,
        validation_targets=None, library=None, tolerance=1e-8, max_nodes=64,
        operator_order=None, policy=None, evidence=None,
        train_ids=None, validation_ids=None):
    """Discover one executable scalar function under a candidate score budget.

    The grammar is fixed; coefficients, compositions and references are learned/
    selected from data. A positive validation outcome is local, not proof of
    cross-family transfer. A reusable capability requires a separate durable
    publication gate. Without validation, status is always 'proposed' (if
    executable). A rejected candidate remains inspectable, not admitted.
    """
    started = perf_counter()
    if type(budget) is not int or not 1 <= budget <= 100000:
        raise ValueError("budget is a candidate trial count in [1,100000]")
    if type(max_nodes) is not int or not 1 <= max_nodes <= 128:
        raise ValueError("max_nodes out of range")
    tolerance = _number(tolerance)
    if tolerance < 0:
        raise ValueError("negative tolerance")
    rows, targets, names = _data(rows, targets)
    if (validation_rows is None) != (validation_targets is None):
        raise ValueError("supply both validation rows and targets")
    vr, vy = (), ()
    if validation_rows is not None:
        vr, vy, vn = _data(validation_rows, validation_targets)
        if vn != names:
            raise ValueError("incompatible validation feature schema")
    if evidence is not None:
        if not isinstance(evidence, EvidenceLedger) or train_ids is None or (vr and validation_ids is None):
            raise ValueError("evidence ledger requires explicit sample identities")
        evidence.reserve(train_ids, rows, targets, validation_ids or (), vr, vy)
    elif train_ids is not None or validation_ids is not None:
        raise ValueError("explicit identities require a session evidence ledger")
    elif {tuple(row.items()) for row in rows} & {tuple(row.items()) for row in vr}:
        # Conservative fallback for raw tables with no episode identities.
        raise ValueError("overlapping inputs require independently declared sample identities")
    lib = dict(library or {})
    if any(not isinstance(value, Capability) or key != value.id
           for key, value in lib.items()):
        raise ValueError("invalid capability library")
    if policy is not None:
        if not isinstance(policy, GeneratorPolicy):
            raise ValueError("expected frozen GeneratorPolicy")
        if operator_order is not None:
            raise ValueError("use policy or operator_order, not both")
        operator_order = policy.ordered_ops()
    order = tuple(operator_order or OP_ARITY)
    if len(set(order)) != len(order) or not set(order) <= OP_ARITY.keys():
        raise ValueError("invalid operator ordering")
    order += tuple(op for op in OP_ARITY if op not in order)

    attempts, successes = Counter(), Counter()
    pattern_attempts, pattern_successes, pattern_costs = Counter(), Counter(), Counter()
    seen, board = set(), []
    trials = row_evaluations = coefficient_fits = invalid = generated = node_cost = 0
    prior_trials = 0
    best = None

    def ready():
        return trials < budget and (best is None or best.loss > tolerance)

    def consider(expr):
        nonlocal trials, row_evaluations, invalid, generated, node_cost, best
        if not ready():
            return None
        generated += 1
        # Reference expansion is bounded independently of the compact syntax.
        count = expr.size(lib, expanded=True)
        key = expr.digest()
        if count > max_nodes or key in seen:
            return None
        seen.add(key)
        op = expr.name if expr.kind == "op" else expr.kind
        attempts[op] += 1
        pattern = _op_path(expr)
        if pattern:
            pattern_attempts[pattern] += 1
        trials += 1
        ps = []
        try:
            for row in rows:
                row_evaluations += 1
                node_cost += count
                if pattern:
                    pattern_costs[pattern] += count
                ps.append(_number(expr.evaluate(row, lib)))
            error = _mse(ps, targets)
        except (ArithmeticError, ValueError):
            error = math.inf
        if not math.isfinite(error):
            invalid += 1
            return None
        candidate = _Candidate(expr, tuple(ps), error, count)
        board.append(candidate)
        if best is None or (error, count, key) < (best.loss, best.size, best.expr.digest()):
            if best is None or error < best.loss:
                successes[op] += 1
                if pattern:
                    pattern_successes[pattern] += 1
            best = candidate
        return candidate

    def learn_coefficients(features):
        nonlocal coefficient_fits
        if not ready() or not features:
            return
        coefficient_fits += 1
        try:
            expr = _affine(features, targets)
        except (ArithmeticError, ValueError):
            return
        consider(expr)

    def regress(limit):
        # Rank columns by association with training targets. Greedy residual
        # pursuit also proposes combinations of features whose standalone errors
        # are poor; refitting uses all chosen training columns, not holdouts.
        if not ready():
            return
        cols = [c for c in board if c.expr.kind != "const"]
        cols.sort(key=lambda c: (-_correlation(c, targets), c.loss, c.size, c.expr.digest()))
        # At most eight distinct individually promising columns.
        for c in cols[:8]:
            if trials >= limit or not ready():
                break
            learn_coefficients([c])
        selected = []
        residual = targets
        for _ in range(min(5, len(cols))):
            if trials >= limit or not ready():
                break
            available = [c for c in cols if c not in selected]
            if not available:
                break
            chosen = max(available, key=lambda c: (_correlation(c, residual), -c.size))
            if _correlation(chosen, residual) < 1e-10:
                break
            selected.append(chosen)
            learn_coefficients(selected)
            if best:
                residual = tuple(y - p for y, p in zip(targets, best.predictions, strict=True))

    # At least one candidate is scored, even under a unit trial budget.
    consider(Expr.const(_mean(targets)))
    variables = tuple(Expr.var(name) for name in names)
    base_columns = []
    for variable in variables:
        if not ready():
            break
        c = consider(variable)
        if c is not None:
            base_columns.append(c)
    # First-class learned functions are actual reference calls, not strings
    # describing the prior formula. Permutations offer renamed interfaces.
    for key, capability in sorted(lib.items()):
        if not ready() or trials >= max(len(variables) + 2, budget // 4):
            break
        n = len(capability.params)
        if n > len(variables):
            continue
        bindings = permutations(variables, n)
        for args in islice(bindings, 64):
            if not ready() or trials >= max(len(variables) + 2, budget // 4):
                break
            consider(Expr.ref(key, *args))
    learn_coefficients(base_columns)
    # A learned composition prior gets a limited proposal allowance, not a new
    # primitive or unrestricted override of the generic operator search.
    if ready() and policy is not None:
        allowance = max(1, budget // 6)
        for expr in _interleave(_prior_candidates(prior.pattern, variables)
                                for prior in policy.ordered_patterns()[:8]):
            if not ready() or prior_trials >= allowance:
                break
            before = trials
            consider(expr)
            prior_trials += trials - before
    if ready():
        shallow = max(trials + 1, int(budget * 0.55))
        atoms = tuple(dict.fromkeys((*variables, *(c.expr for c in board if c.expr.kind == "call"))))
        for expr in _expansions(atoms, atoms, order):
            if not ready() or trials >= shallow:
                break
            consider(expr)
        regress(max(trials + 1, int(budget * 0.78)))
    for _ in range(3):
        if not ready():
            break
        before = trials
        ranked = sorted(board, key=lambda c: (c.loss, c.size, c.expr.digest()))
        frontier = tuple(c.expr for c in ranked[:6])
        atoms = tuple(dict.fromkeys((*variables, *frontier)))
        # Keep some budget for the remaining rounds; use an independent frontier
        # of raw expressions and learned readouts instead of a single greedy chain.
        limit = min(budget, trials + max(1, (budget - trials + 1) // (3 - _)))
        for expr in _expansions(frontier, atoms, order):
            if not ready() or trials >= limit:
                break
            consider(expr)
        if trials == before:
            break
        regress(min(budget, trials + max(1, (budget - trials) // 4)))

    capability = Capability(names, best.expr) if best is not None else None
    train_loss = best.loss if best is not None else None
    status = "proposed" if capability is not None else "abstain"
    validation_loss = None
    validation_count = 0
    validation_start = perf_counter()
    if capability is not None and vr:
        # Freeze the training winner. The validation set is evaluated once; a
        # failure cannot select an alternate model or trigger more search.
        predictions = []
        try:
            for row in vr:
                validation_count += 1
                predictions.append(_number(best.expr.evaluate(row, lib)))
            observed = _mse(predictions, vy)
            validation_loss = observed if math.isfinite(observed) else None
        except (ArithmeticError, ValueError):
            pass
        status = ("admitted" if validation_loss is not None and
                  train_loss <= tolerance and validation_loss <= tolerance
                  else "rejected")
    validation_seconds = perf_counter() - validation_start if vr else 0.0
    generation_evidence = tuple(
        GenerationEvidence(pattern[0], n, pattern_successes[pattern], pattern,
                           pattern_costs[pattern])
        for pattern, n in sorted(pattern_attempts.items())
    )
    return FitResult(capability, train_loss, validation_loss, status, trials,
                     perf_counter() - started, row_evaluations, validation_count,
                     coefficient_fits, dict(attempts), dict(successes), invalid,
                     generated, node_cost, validation_seconds, prior_trials,
                     generation_evidence)
