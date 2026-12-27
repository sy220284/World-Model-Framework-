"""Bounded, independent scalar-table capability discovery.

Only training data selects expressions. An optional separate validation set
can veto the single training winner; it cannot select another candidate.
Budget counts attempted candidate training scores, not FLOPs or elapsed time.
"""

from collections import Counter, OrderedDict, deque
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations, islice, permutations, product
import math
from time import perf_counter
from types import MappingProxyType

from .structure import Capability, Expr, GenerationEvidence, GeneratorPolicy, OPS, OP_ARITY
from .world import is_unpadded_text


DEFAULT_SCHEDULE = "fixed"
SYMBOLIC_SCHEDULES = ("fixed", "adaptive")
# Contrast and increment probes have separate acquisition and stage protocols.
FIT_SCHEDULES = (*SYMBOLIC_SCHEDULES, "contrast", "increments")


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
    if not is_unpadded_text(value):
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
    schedule: str
    execution_node_rows: int
    cache_hits: int
    residual_probes: int
    stop_reason: str
    alternatives: tuple = ()

    @property
    def spent(self):
        return self.trials


@dataclass(frozen=True)
class _Candidate:
    expr: Expr
    predictions: tuple[float, ...]
    loss: float
    size: int


class _TrainingColumns:
    """Per-fit, bounded cache of scalar expression columns.

    The library is a frozen mapping for this fit and no validation values enter
    the cache. A call body is evaluated with the actual bound argument tuple,
    so identical names in different modules cannot alias. Work counts cached
    materializations, not theoretical visits saved by memoization.
    """
    def __init__(self, rows, library):
        self.rows = rows
        self.library = library
        self.cache = OrderedDict()
        self.capacity = max(8, min(256, 262144 // len(rows)))
        self.hits = 0
        self.node_rows = 0

    def predict(self, expr):
        if expr in self.cache:
            self.hits += 1
            self.cache.move_to_end(expr)
            result = self.cache[expr]
        else:
            try:
                result = self._compute(expr)
            except (ArithmeticError, ValueError, KeyError):
                result = None
            self.cache[expr] = result
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        if result is None:
            raise ValueError("invalid training expression")
        return result

    def _compute(self, expr):
        if expr.kind == "var":
            self.node_rows += len(self.rows)
            return tuple(row[expr.name] for row in self.rows)
        if expr.kind == "const":
            self.node_rows += len(self.rows)
            return (expr.value,) * len(self.rows)
        columns = tuple(self.predict(arg) for arg in expr.args)
        result = []
        if expr.kind == "op":
            operation = OPS[expr.name][1]
            for values in zip(*columns):
                self.node_rows += 1
                result.append(_number(operation(*values)))
        elif expr.kind == "call":
            capability = self.library[expr.name]
            if len(columns) != len(capability.params) or capability.id != expr.name:
                raise ValueError("invalid bound call")
            body = capability.expr.size(self.library, expanded=True)
            values_by_row = zip(*columns) if columns else [()] * len(self.rows)
            for values in values_by_row:
                # Eager body visits are charged conservatively even on failure.
                self.node_rows += body + 1
                result.append(_number(capability.evaluate(values, self.library)))
        else:
            raise ValueError("unknown expression")
        return tuple(result)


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


def _adaptive_expansions(frontier, atoms, ops):
    """Diverse small compositions before repeating a single operand.

    Identity operations whose result is already a simpler primitive are skipped.
    Division and subtraction explore both operand orders.
    """
    def binary(op, x):
        others = [y for y in atoms if y != x]
        # Diagonal products (powers) are as cheap as cross terms. Interleave
        # them across variables rather than exhausting cross-slot variants first.
        same = [x] if x in atoms else []
        choices = (same + others if op == "mul"
                   else others[:1] + same + others[1:])
        for y in choices:
            if x == y and op in ("sub", "div", "min", "max"):
                continue
            if y.kind == "const":
                if (y.value == 0 and op in ("add", "sub", "mul", "div")
                        or y.value == 1 and op in ("mul", "div")):
                    continue
            if x.kind == "const" and x.value == 0 and op in ("add", "mul"):
                continue
            yield Expr.call(op, x, y)
            if op in ("sub", "div") and x != y and y.kind != "const":
                yield Expr.call(op, y, x)

    def candidates(op):
        if OP_ARITY[op] == 1:
            for x in frontier:
                if x.kind != "const" and not (op == "neg" and x.kind == "op" and x.name == "neg"):
                    yield Expr.call(op, x)
        else:
            yield from _interleave(binary(op, x) for x in frontier)

    return _interleave(candidates(op) for op in ops)


def _library_candidates(library, variables, cap_limit):
    """Prefer matching declared parameter names and smaller executable modules.

    Name agreement is only a retrieval prior; every candidate is still scored
    on actual training rows. Interleave a bounded number of alternative bindings.
    """
    by_name = {x.name: x for x in variables}
    ranked = []
    for key, cap in library.items():
        if len(cap.params) > len(variables):
            continue
        try:
            size = cap.expr.size(library, expanded=True)
        except ValueError:
            continue
        overlap = sum(name in by_name for name in cap.params)
        ranked.append((-overlap, size, key, cap))
    ranked.sort(key=lambda item: item[:3])

    def bindings(key, cap):
        reserved = {by_name[name] for name in cap.params if name in by_name}
        remaining = iter(x for x in variables if x not in reserved)
        preferred = tuple(by_name[name] if name in by_name else next(remaining)
                          for name in cap.params)
        yield Expr.ref(key, *preferred)
        # Only two alternate slot orders in this short retrieval phase.
        seen = {preferred}
        for args in islice(permutations(variables, len(cap.params)), 12):
            if args not in seen:
                seen.add(args)
                yield Expr.ref(key, *args)
                if len(seen) == 3:
                    break

    return _interleave(bindings(key, cap) for _, _, key, cap in ranked[:cap_limit])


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
        train_ids=None, validation_ids=None, schedule=DEFAULT_SCHEDULE):
    """Discover one executable scalar function under a candidate score budget.

    The grammar is fixed; coefficients, compositions and references are learned/
    selected from data. A positive validation outcome is local, not proof of
    cross-family transfer. A reusable capability requires a separate durable
    publication gate. Without validation, status is always 'proposed' (if
    executable). A rejected candidate remains inspectable, not admitted.
    """
    started = perf_counter()
    if schedule not in FIT_SCHEDULES:
        raise ValueError("unknown search schedule")
    adaptive = schedule == "adaptive"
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
    residual_probes = 0
    stop_reason = "exhausted"
    training_columns = _TrainingColumns(rows, lib) if adaptive else None
    raw_board = []
    residual_index = {}
    correlation_cache = {}
    fitted_sets = set()
    best = None

    contrasting = schedule=="contrast"

    def ready():
        return trials < budget and (contrasting or best is None or best.loss > tolerance)

    def considered_signature(values):
        if not all(map(math.isfinite, values)):
            return None
        return tuple(round(x, 10) for x in values)

    def consider(expr, *, derived=False, match_residual=True):
        nonlocal trials, row_evaluations, invalid, generated, node_cost, best, residual_probes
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
            if adaptive:
                # Preserve a conservative scored-row allowance for every
                # candidate, including failure. Actual cached execution is
                # reported separately and cannot inflate the trial budget.
                row_evaluations += len(rows)
                node_cost += count * len(rows)
                if pattern:
                    pattern_costs[pattern] += count * len(rows)
                ps = training_columns.predict(expr)
            else:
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
        if adaptive and not derived:
            raw_board.append(candidate)
            sig = considered_signature(candidate.predictions)
            old = residual_index.get(sig)
            if old is None or candidate.size < old.size:
                residual_index[sig] = candidate
            if match_residual and ready():
                # Lookup additive residuals among actual computed training
                # columns. A match is only a proposal, scored under the same
                # candidate budget. Validation never enters the lookup.
                for op, reverse, residual in (
                    ("add", False, (y - p for y, p in zip(targets, ps, strict=True))),
                    ("sub", False, (p - y for y, p in zip(targets, ps, strict=True))),
                    ("sub", True, (y + p for y, p in zip(targets, ps, strict=True))),
                ):
                    residual_probes += 1
                    other = residual_index.get(considered_signature(tuple(residual)))
                    if other is None:
                        continue
                    a, b = (other.expr, expr) if reverse else (expr, other.expr)
                    consider(Expr.call(op, a, b), match_residual=False)
                    if not ready():
                        break
        return candidate

    def learn_coefficients(features):
        nonlocal coefficient_fits
        if not ready() or not features:
            return
        if adaptive:
            identity = tuple(sorted(c.expr.digest() for c in features))
            if identity in fitted_sets:
                return
            fitted_sets.add(identity)
        coefficient_fits += 1
        try:
            expr = _affine(features, targets)
        except (ArithmeticError, ValueError):
            return
        consider(expr, derived=adaptive)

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
    if schedule=="increments" and len(names)==1 and ready():
        # Infer two plateaus of y-x on an integer sensor. Never infer a
        # threshold inside an unobserved gap. Charge the normal training score.
        pairs=sorted((r[names[0]],y-r[names[0]]) for r,y in zip(rows,targets))
        lo,hi=pairs[0][1],pairs[-1][1]
        cuts=[x for (x,a),(z,b) in zip(pairs,pairs[1:])
              if z==x+1 and a==lo and b==hi]
        if (lo!=hi and len(cuts)==1 and all(float(x).is_integer() for x,_ in pairs)
                and all(d==(lo if x<=cuts[0] else hi) for x,d in pairs)):
            C,K=Expr.call,Expr.const
            x=variables[0]
            gate=C("min",K(1),C("max",K(0),C("sub",x,K(cuts[0]))))
            consider(C("add",x,C("add",K(lo),C("mul",gate,K(hi-lo)))))
    if schedule=="contrast":
        # Preserve distinct orders of composition even at zero in-sample loss.
        seeds=list(variables)
        for i,x in enumerate(variables):
            for y in variables[i+1:]:
                seeds.extend(Expr.call(op,x,y) for op in ("add","sub","mul"))
        for seed in seeds:
            if not ready():
                break
            for op in ("abs","sin","cos","tanh"):
                node=Expr.call(op,seed)
                consider(node)
                for outer in ("abs","sin","cos","tanh"):
                    if op!=outer and (op=="abs" or outer=="abs" or op=="sin"):
                        consider(Expr.call(outer,node))
        # An exact candidate only stops the ordinary fallback, not the
        # bounded composition sweep. Do not invent aliases like min(f,f).
        contrasting = False

    def correlation(c):
        key = c.expr.digest()
        if key not in correlation_cache:
            correlation_cache[key] = _correlation(c, targets)
        return correlation_cache[key]

    def useful_columns():
        # Training-equivalent columns are redundant for regression, but not
        # assumed semantically equivalent or removed from the library.
        unique = {}
        for c in raw_board:
            if c.expr.kind == "const":
                continue
            old = unique.get(c.predictions)
            if old is None or c.size < old.size:
                unique[c.predictions] = c
        return sorted(unique.values(), key=lambda c: (-correlation(c), c.size, c.loss,
                                                       c.expr.digest()))

    def adaptive_regress(limit):
        if not ready():
            return
        cols = useful_columns()
        for c in cols[:3]:
            if trials >= limit or not ready():
                return
            learn_coefficients([c])
        # Small residual-selected library of raw nonlinear features, not
        # repeated regressions over large learned readouts.
        for c in (c for c in cols[:4] if c.expr.kind not in ("var", "const")):
            if trials >= limit or not ready():
                return
            learn_coefficients([*base_columns, c] if c not in base_columns else base_columns)
        if not cols:
            return
        selected = [cols[0]]
        residual = targets
        for _ in range(min(3, max(0, len(cols) - 1))):
            if trials >= limit or not ready():
                return
            if best is not None:
                residual = tuple(y - p for y, p in zip(targets, best.predictions, strict=True))
            available = [c for c in cols[:24] if c not in selected]
            if not available:
                return
            scored = [(_correlation(c, residual), c) for c in available]
            score, chosen = max(scored, key=lambda item: (item[0], -item[1].size))
            if score < 1e-10:
                return
            selected.append(chosen)
            learn_coefficients(selected)

    if adaptive:
        # Cheap exact low-order expressions before paying for recursive modules
        # and arbitrary learned coefficients. Distinct slots and all primitive
        # categories remain eligible in the wider exploration.
        first = min(budget, trials + max(1, min(8, budget // 8)))
        for expr in _adaptive_expansions(variables, variables, order):
            if not ready() or trials >= first:
                break
            consider(expr)
        learn_coefficients(base_columns)
        # A small second-order basis keeps squares AND cross terms available
        # before correlation-based pruning. Neither requires a task name,
        # and a weak term may become useful as a residual complement.
        quadratic_limit = min(budget, trials + max(1, min(12, budget // 8)))
        diagonal = (Expr.call("mul", x, x) for x in variables)
        cross = (Expr.call("mul", x, y) for x, y in combinations(variables, 2))
        for expr in _interleave((diagonal, cross)):
            if not ready() or trials >= quadratic_limit:
                break
            consider(expr)

        # Prefer compatible, low-cost named bindings; never assume slot names
        # prove correctness. Limit time spent on an irrelevant large library.
        if ready():
            limit = min(budget, trials + max(1, min(12, budget // 8)))
            for expr in _library_candidates(lib, variables, max(1, min(16, budget // 8))):
                if not ready() or trials >= limit:
                    break
                consider(expr)
        if ready() and policy is not None:
            allowance = max(1, budget // 8)
            stagnant = 0
            for expr in _interleave(_prior_candidates(prior.pattern, variables)
                                    for prior in policy.ordered_patterns()[:8]):
                if not ready() or prior_trials >= allowance or stagnant >= 3:
                    break
                before, before_loss = trials, best.loss
                consider(expr, match_residual=False)
                prior_trials += trials - before
                if trials > before:
                    stagnant = 0 if best.loss < before_loss else stagnant + 1

        refs = sorted((c for c in raw_board if c.expr.kind == "call"),
                      key=lambda c: (-correlation(c), c.size, c.loss))
        base_atoms = tuple(dict.fromkeys((*variables, *(c.expr for c in refs[:3]),
                                         Expr.const(0), Expr.const(1))))
        shallow = max(trials + 1, int(budget * 0.56))
        for expr in _adaptive_expansions(tuple(x for x in base_atoms if x.kind != "const"),
                                         base_atoms, order):
            if not ready() or trials >= shallow:
                break
            consider(expr)
        adaptive_regress(min(budget, trials + max(2, budget // 8)))
        stagnant = 0
        for depth in range(3):
            if not ready():
                break
            before, before_loss = trials, best.loss
            ranked = sorted((c for c in raw_board if c.expr.kind != "const"),
                            key=lambda c: (c.loss, c.size, c.expr.digest()))
            correlated = useful_columns()
            frontier = tuple(dict.fromkeys(c.expr for c in (*ranked[:4], *correlated[:4])))
            if best.expr not in frontier and best.size <= max_nodes // 2:
                frontier += (best.expr,)
            atoms = tuple(dict.fromkeys((*base_atoms, *frontier)))
            limit = min(budget, trials + max(1, (budget - trials + 1) // (3 - depth)))
            for expr in _adaptive_expansions(frontier, atoms, order):
                if not ready() or trials >= limit:
                    break
                consider(expr)
            if trials == before:
                break
            adaptive_regress(min(budget, trials + max(1, (budget - trials) // 5)))
            improvement = before_loss - best.loss
            stagnant = 0 if improvement > max(1e-12, before_loss * 1e-6) else stagnant + 1
            # Finish at least two distinct deeper passes, and only stop after
            # most of the allowance when neither brings training benefit.
            if stagnant >= 2 and trials >= budget * 0.75:
                stop_reason = "stagnated"
                break
    else:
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

    if best is not None and best.loss <= tolerance:
        stop_reason = "fitted"
    elif trials >= budget:
        stop_reason = "budget"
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
    alternatives=()
    if schedule=="contrast" and best and best.loss<=tolerance:
        tied=sorted((c for c in board if c.loss<=tolerance and c is not best),
                    key=lambda c:(c.loss,c.size,c.expr.digest()))
        alternatives=tuple(Capability(names,c.expr) for c in tied[:2])
    return FitResult(capability, train_loss, validation_loss, status, trials,
                     perf_counter() - started, row_evaluations, validation_count,
                     coefficient_fits, dict(attempts), dict(successes), invalid,
                     generated, node_cost, validation_seconds, prior_trials,
                     generation_evidence, schedule,
                     training_columns.node_rows if adaptive else node_cost,
                     training_columns.hits if adaptive else 0,
                     residual_probes, stop_reason, alternatives)
