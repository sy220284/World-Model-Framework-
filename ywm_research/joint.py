"""Training-only separable regression inside the bounded expression scheduler.

Fit P(x) - y D(x) = y by twice-reorthogonalized QR. A fitted equation is
only a proposal: score P/(1+D) in the original interpreter, never the
cross-multiplied error. No clipping, protected division or hidden test queries.
"""
from itertools import combinations, combinations_with_replacement, chain, islice
import math

from .structure import Expr

C = Expr.call
K = Expr.const


def _sum(parts):
    parts = list(parts)
    if not parts:
        return K(0)
    while len(parts) > 1:
        parts = [C("add", parts[i], parts[i+1]) if i+1 < len(parts) else parts[i]
                 for i in range(0, len(parts), 2)]
    return parts[0]


def _scaled(expr, value):
    # Snap roundoff for reproducible subexpression identities. The forward
    # training score still has to pass, even when inputs have a large scale.
    simple = round(value, 11)
    if abs(value-simple) <= 1e-12 * max(1., abs(value)):
        value = simple
    if expr == K(1):
        return K(value)
    if value == 1:
        return expr
    if value == -1:
        return C("neg", expr)
    return C("mul", K(value), expr)


class _Basis:
    def __init__(self, target, counters):
        self.target = target
        self.counters = counters
        self.q = []
        self.r = []
        self.terms = []
        self.qty = []

    def project(self, values):
        self.counters["projections"] += 1
        length = math.hypot(*values)
        if not length or not math.isfinite(length):
            return None
        residual = values
        offsets = [0.] * len(self.q)
        for _ in range(2):
            for i, u in enumerate(self.q):
                dot = math.sumprod(u, residual)
                offsets[i] += dot
                residual = [a-dot*b for a,b in zip(residual, u)]
                self.counters["orthogonalization_rows"] += len(values)
        norm = math.hypot(*residual)
        if not math.isfinite(norm) or norm <= 1e-9*length:
            self.counters["dependent"] += 1
            return None
        u = [a/norm for a in residual]
        return u, offsets+[norm], math.sumprod(u, self.target)

    def append(self, term, projected):
        u, r, dot = projected
        self.q.append(u)
        self.r.append(r)
        self.qty.append(dot)
        self.terms.append(term)

    def expression(self):
        weights = self.qty.copy()
        for i in reversed(range(len(weights))):
            weights[i] /= self.r[i][i]
            for j in range(i):
                weights[j] -= self.r[i][j]*weights[i]
        groups = [[], [K(1)]]
        for (expr, denom), weight in zip(self.terms, weights, strict=True):
            if abs(weight) > 1e-10:
                groups[denom].append(_scaled(expr, weight))
        num, den = map(_sum, groups)
        return num if den == K(1) else C("div", num, den)


def _nonlinear(xs):
    for x in xs:
        for op in ("abs", "sin", "cos", "tanh"):
            yield C(op, x)
    for x,y in combinations(xs, 2):
        yield C("abs", C("sub", x,y))
        for op in ("min", "max"):
            yield C(op, C("mul", x,x), C("mul", y,y))
        for op in ("sin", "cos", "tanh"):
            for inner in ("add", "sub", "mul"):
                yield C(op, C(inner, x,y))


def propose(search, *, priors=(), protect=False):
    """Limit auxiliary work independently of full forward candidate scores."""
    n = len(search.rows)
    if n < 6 or n > 2048 or len(search.names) > 8 or search.budget < 8:
        return
    xs = tuple(map(Expr.var, search.names))
    cross = tuple(C("mul", a,b) for a,b in combinations_with_replacement(xs, 2))
    ceiling = min(n-3, 40, search.budget)
    width = min(128, search.budget, 65536//n)
    stats = dict(columns=0, projections=0, orthogonalization_rows=0, dependent=0,
                 denominator_rows=0, failed_columns=0, oversized=0, fits=0)
    search.begin("joint")
    basis = _Basis(search.targets, stats)
    cache = {}

    def values(term):
        expr, denom = term
        if term not in cache:
            if len(cache) >= width:
                return None
            stats["columns"] += 1
            try:
                column = search.cache.predict(expr)
                if denom:
                    stats["denominator_rows"] += n
                    column = tuple(-v*y for v,y in zip(column,search.targets))
                cache[term] = column
            except (ArithmeticError, ValueError):
                stats["failed_columns"] += 1
                cache[term] = None
        return cache[term]

    def offer():
        search.coefficients += 1
        stats["fits"] += 1
        expr = basis.expression()
        if expr.size() > search.max_nodes:
            stats["oversized"] += 1
        search.score(expr, expand=False)

    try:
        # Coefficients of low-order interactions are solved together, without
        # ranking individual factors against the final label.
        for group, den in [((K(1), *xs), False), (cross, False), (xs, True)]:
            before = len(basis.q)
            for expr in group:
                if len(basis.q) >= ceiling:
                    break
                term = (expr, den)
                column = values(term)
                projection = basis.project(column) if column is not None else None
                if projection:
                    basis.append(term, projection)
            if len(basis.q) > before:
                offer()
            if not search.ready() or len(basis.q) >= ceiling:
                return

        # Partial regression measures conditional contribution after removing
        # the span of all selected terms. At most three greedy additions.
        pool = []
        for expr in chain(() if protect else islice(priors,12), _nonlinear(xs), cross):
            flags = (True,) if expr in cross else (False, True)
            for den in flags:
                term = (expr, den)
                if term in cache:
                    continue
                if len(cache) >= width:
                    break
                if values(term) is not None:
                    pool.append(term)
            if len(cache) >= width:
                break
        if priors:
            stats["prior_digests"] = [] if protect else [p.digest() for p in priors if (p,False) in pool]
        for iteration in range(3):
            if not search.ready() or len(basis.q) >= ceiling:
                return
            best = None
            for term in pool:
                projected = basis.project(cache[term])
                if projected and (best is None or abs(projected[2]) > abs(best[1][2])):
                    best = term, projected
            # Keep the full native dictionary. Project at most 36 borrowed
            # columns once on the already fitted basis, without displacing
            # native columns or fitting a second model. Ties stay local.
            if iteration == 0 and protect and priors:
                energy = math.sumprod(search.targets,search.targets)
                remaining = energy-math.sumprod(basis.qty,basis.qty)
                if not best or remaining-best[1][2]**2 > 1e-13*energy:
                    for prior in priors:
                        term = (prior,False)
                        if term in cache:
                            continue
                        try:
                            proposal = basis.project(search.cache.predict(prior))
                        except (ArithmeticError,ValueError):
                            stats["failed_columns"] += 1
                            continue
                        stats["prior_digests"].append(prior.digest())
                        if proposal and (not best or abs(proposal[2]) > abs(best[1][2])+1e-12):
                            best = term,proposal
            if not best:
                break
            if best[0] in pool:
                pool.remove(best[0])
            basis.append(*best)
            offer()
    except (ArithmeticError, ValueError):
        stats["numerical_failure"] = True
    finally:
        if priors:
            stats["selected_priors"] = [p.digest() for p,den in basis.terms if p in priors]
        search.end()
        search.stages[-1].update(stats, rank=len(basis.q))
