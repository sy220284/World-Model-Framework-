"""Isolated, finite scalar expressions and evidence-bearing reusable modules.

This module is a standalone abstract-data research scaffold. Its budgets count
expression visits, not measured CPU time. Evidence checks establish agreement
with supplied examples; they do not establish the provenance of those examples.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
import operator
from types import MappingProxyType
from typing import Mapping, Sequence

OPS = MappingProxyType({
    "add": (2, operator.add), "sub": (2, operator.sub),
    "mul": (2, operator.mul), "div": (2, operator.truediv),
    "neg": (1, operator.neg), "abs": (1, abs),
    "min": (2, min), "max": (2, max),
    "tanh": (1, math.tanh), "sin": (1, math.sin), "cos": (1, math.cos),
})
OP_ARITY = MappingProxyType({name: arity for name, (arity, _) in OPS.items()})
COMMUTATIVE = frozenset({"add", "mul", "min", "max"})
MAX_DEPTH = 64
MAX_VISITS = 20000
# Canonical encodings are memoized only on their immutable owning expression.
# Large encodings remain transient; no global graph or prediction cache.
MAX_CANONICAL_CACHE = 4096


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("finite scalar number required")
    original = value
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("finite scalar number required") from exc
    if not math.isfinite(value):
        raise ValueError("finite scalar number required")
    if type(original) is int and int(value) != original:
        raise ValueError("integer is not exactly representable as a scalar")
    return 0.0 if value == 0 else value


def _name(value):
    if not isinstance(value, str) or not value or len(value) > 128 or value != value.strip():
        raise ValueError("nonempty identifier required")
    return value


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _take(counter):
    counter[0] += 1
    if counter[0] > MAX_VISITS:
        raise ValueError("expression visit limit exceeded")


@dataclass(frozen=True, slots=True)
class Expr:
    kind: str
    name: str | None = None
    value: float | None = None
    args: tuple[Expr, ...] = ()
    _canonical_cache: str | None = field(default=None, init=False, compare=False, hash=False, repr=False)
    _digest_cache: str | None = field(default=None, init=False, compare=False, hash=False, repr=False)

    def __post_init__(self):
        if type(self.args) is not tuple or any(not isinstance(x, Expr) for x in self.args):
            raise ValueError("arguments must be expressions")
        if self.kind == "const":
            if self.name is not None or self.args:
                raise ValueError("constant cannot have name or arguments")
            object.__setattr__(self, "value", _number(self.value))
        elif self.kind == "var":
            _name(self.name)
            if self.value is not None or self.args:
                raise ValueError("variable cannot have value or arguments")
        elif self.kind in ("op", "call"):
            _name(self.name)
            if self.value is not None:
                raise ValueError("call cannot have a scalar value")
            if self.kind == "op" and OP_ARITY.get(self.name) != len(self.args):
                raise ValueError("unknown operation or incompatible arity")
        else:
            raise ValueError("unknown expression kind")

    @classmethod
    def var(cls, name):
        return cls("var", name=name)

    @classmethod
    def const(cls, value):
        return cls("const", value=value)

    @classmethod
    def call(cls, op, *args):
        return cls("op", name=op, args=args)

    @classmethod
    def ref(cls, capability_id, *args):
        return cls("call", name=capability_id, args=args)

    @classmethod
    def from_json(cls, data):
        count = [0]
        def read(item, depth):
            _take(count)
            if depth > MAX_DEPTH or not isinstance(item, dict):
                raise ValueError("invalid or excessive expression")
            if set(item) == {"const"}:
                return cls.const(item["const"])
            if set(item) == {"var"}:
                return cls.var(item["var"])
            if set(item) in ({"op", "args"}, {"call", "args"}):
                if not isinstance(item["args"], list):
                    raise ValueError("arguments must be a JSON array")
                args = tuple(read(x, depth + 1) for x in item["args"])
                return cls.call(item["op"], *args) if "op" in item else cls.ref(item["call"], *args)
            raise ValueError("invalid expression fields")
        return read(data, 0)

    def to_json(self):
        if self.kind == "const":
            return {"const": self.value}
        if self.kind == "var":
            return {"var": self.name}
        return {self.kind: self.name, "args": [x.to_json() for x in self.args]}

    def _canonical_encoding(self):
        cached = self._canonical_cache
        if cached is not None:
            return cached
        if self.kind in ("const", "var"):
            encoded = _json(self.to_json())
        else:
            # The sorted child strings are exactly the historical canonical
            # JSON keys used to order commutative arguments. No reassociation.
            args = [arg._canonical_encoding() for arg in self.args]
            if self.kind == "op" and self.name in COMMUTATIVE:
                args.sort()
            encoded = '{"args":[' + ",".join(args) + '],"' + self.kind + '":' + _json(self.name) + "}"
        if len(encoded) <= MAX_CANONICAL_CACHE:
            object.__setattr__(self, "_canonical_cache", encoded)
        return encoded

    def digest(self):
        value = self._digest_cache
        if value is None:
            value = hashlib.sha256(self._canonical_encoding().encode()).hexdigest()
            object.__setattr__(self, "_digest_cache", value)
        return value

    def validate(self, library=None, allowed_vars=None):
        validate(self, library=library, allowed_vars=allowed_vars)
        return self

    def evaluate(self, row, library=None):
        return evaluate(self, row, library)

    def size(self, library=None, expanded=False):
        return size(self, library, expanded=expanded)

    def cost(self, library=None):
        """Actual eager scalar interpreter node visits, including call bodies."""
        return size(self, library, expanded=True)


def canonical(expr):
    """Only structural/commutative equivalences; no reassociation or sample hashing."""
    if expr.kind in ("const", "var"):
        return expr.to_json()
    args = [canonical(x) for x in expr.args]
    if expr.kind == "op" and expr.name in COMMUTATIVE:
        args.sort(key=_json)
    return {expr.kind: expr.name, "args": args}


def _nodes(expr, depth=0, count=None):
    if count is None:
        count = [0]
    _take(count)
    if depth > MAX_DEPTH:
        raise ValueError("expression depth exceeded")
    yield expr
    for arg in expr.args:
        yield from _nodes(arg, depth + 1, count)


def _refs(expr):
    return frozenset(x.name for x in _nodes(expr) if x.kind == "call")


@dataclass(frozen=True, slots=True)
class Capability:
    """Positional module contract with a typed (finite scalar) expression body."""
    params: tuple[str, ...]
    expr: Expr
    _id_cache: str | None = field(default=None, init=False, compare=False, hash=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.expr, Expr) or type(self.params) is not tuple:
            raise ValueError("invalid capability")
        for param in self.params:
            _name(param)
        if len(set(self.params)) != len(self.params):
            raise ValueError("duplicate parameters")
        if any(x.kind == "var" and x.name not in self.params for x in _nodes(self.expr)):
            raise ValueError("unbound module variable")

    @property
    def id(self):
        value = self._id_cache
        if value is None:
            # Sorted key order matches the original content address exactly.
            encoded = '{"expr":' + self.expr._canonical_encoding() + ',"params":' + _json(list(self.params)) + "}"
            value = hashlib.sha256(encoded.encode()).hexdigest()
            object.__setattr__(self, "_id_cache", value)
        return value

    def to_json(self):
        return {"params": list(self.params), "expr": self.expr.to_json()}

    @classmethod
    def from_json(cls, data):
        if not isinstance(data, dict) or set(data) != {"params", "expr"} or not isinstance(data["params"], list):
            raise ValueError("invalid capability fields")
        return cls(tuple(data["params"]), Expr.from_json(data["expr"]))

    def evaluate(self, args, library=None):
        if len(args) != len(self.params):
            raise ValueError("incompatible capability arity")
        return self.expr.evaluate(dict(zip(self.params, args)), library)


def _capability(library, key, arity, active):
    if key in active:
        raise ValueError("cyclic capability call")
    cap = library.get(key)
    if not isinstance(cap, Capability) or cap.id != key:
        raise ValueError("missing or corrupt capability")
    if len(cap.params) != arity:
        raise ValueError("incompatible capability arity")
    return cap


def validate(expr, library=None, allowed_vars=None):
    if not isinstance(expr, Expr):
        raise ValueError("expression required")
    library = library if library is not None else {}
    checked = set()
    def visit(root, variables, active=()):
        for node in _nodes(root):
            if node.kind == "var" and variables is not None and node.name not in variables:
                raise ValueError("unknown variable")
            if node.kind == "call":
                cap = _capability(library, node.name, len(node.args), active)
                if node.name not in checked:
                    if len(active) >= MAX_DEPTH:
                        raise ValueError("capability nesting exceeded")
                    visit(cap.expr, cap.params, (*active, node.name))
                    checked.add(node.name)
    visit(expr, allowed_vars)
    return True


def size(expr, library=None, expanded=False):
    if not expanded:
        return sum(1 for _ in _nodes(expr))
    library = library if library is not None else {}
    count = [0]
    def walk(root, active=(), depth=0):
        _take(count)
        if depth > MAX_DEPTH:
            raise ValueError("expression depth exceeded")
        for arg in root.args:
            walk(arg, active, depth + 1)
        if root.kind == "call":
            cap = _capability(library, root.name, len(root.args), active)
            walk(cap.expr, (*active, root.name), depth + 1)
    walk(expr)
    return count[0]


def evaluate(expr, row, library=None):
    library = library if library is not None else {}
    count = [0]
    def calculate(node, values, active=(), depth=0):
        _take(count)
        if depth > MAX_DEPTH:
            raise ValueError("expression depth exceeded")
        if node.kind == "const":
            return node.value
        if node.kind == "var":
            if node.name not in values:
                raise ValueError("missing variable: " + node.name)
            return _number(values[node.name])
        args = tuple(calculate(x, values, active, depth + 1) for x in node.args)
        if node.kind == "call":
            cap = _capability(library, node.name, len(args), active)
            return calculate(cap.expr, dict(zip(cap.params, args)), (*active, node.name), depth + 1)
        try:
            return _number(OPS[node.name][1](*args))
        except (ArithmeticError, ValueError) as exc:
            raise ValueError("invalid scalar operation: " + node.name) from exc
    return calculate(expr, row)


@dataclass(frozen=True, slots=True)
class ValidationExample:
    values: tuple[tuple[str, float], ...]
    target: float

    def __post_init__(self):
        row = dict(self.values)
        if len(row) != len(self.values):
            raise ValueError("duplicate validation variable")
        object.__setattr__(self, "values", tuple(sorted((_name(k), _number(v)) for k,v in row.items())))
        object.__setattr__(self, "target", _number(self.target))

    @classmethod
    def from_row(cls, row, target):
        return cls(tuple(row.items()), target)

    @property
    def row(self):
        return MappingProxyType(dict(self.values))

    @property
    def signature(self):
        # Conservative duplicate detection also catches renamed or permuted columns.
        return _digest(sorted(value for _,value in self.values))


@dataclass(frozen=True, slots=True)
class ProgramWitness:
    source_id: str
    family: str
    expr: Expr
    examples: tuple[ValidationExample, ...]
    training_signatures: tuple[str, ...] = ()

    def __post_init__(self):
        _name(self.source_id)
        _name(self.family)
        object.__setattr__(self, "examples", tuple(self.examples))
        object.__setattr__(self, "training_signatures", tuple(self.training_signatures))
        if not isinstance(self.expr, Expr) or not all(isinstance(x, ValidationExample) for x in self.examples):
            raise ValueError("invalid witness")

    def effective_signatures(self):
        used = {node.name for node in _nodes(self.expr) if node.kind == "var"}
        # Extra unused columns cannot make the same executing inputs independent.
        if not used:
            return tuple(case.signature for case in self.examples)
        return tuple(
            _digest(sorted(value for name,value in case.values if name in used))
            for case in self.examples
        )

    def verify(self, library=None):
        if len(self.examples) < 2:
            raise ValueError("at least two validation examples required")
        signatures = [case.signature for case in self.examples]
        effective = self.effective_signatures()
        if (len(signatures) != len(set(signatures)) or len(effective) != len(set(effective))
                or (set(signatures) | set(effective)).intersection(self.training_signatures)):
            raise ValueError("duplicate or exposed validation sample")
        for case in self.examples:
            self.expr.validate(library, case.row.keys())
            actual = self.expr.evaluate(case.row, library)
            if not math.isclose(actual, case.target, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("validation witness disagrees with expression")
        return True


def _verify_witnesses(witnesses, library):
    sources, rows, training = set(), set(), set()
    for witness in witnesses:
        witness.verify(library)
        if witness.source_id in sources:
            raise ValueError("duplicate evidence source")
        current = {case.signature for case in witness.examples} | set(witness.effective_signatures())
        if current.intersection(rows | training) or set(witness.training_signatures).intersection(rows):
            raise ValueError("validation evidence overlaps another source")
        sources.add(witness.source_id)
        rows.update(current)
        training.update(witness.training_signatures)


def _abstract(expr):
    names = {}
    def visit(node):
        if node.kind == "var":
            if node.name not in names:
                names[node.name] = "p" + str(len(names))
            return Expr.var(names[node.name])
        if not node.args:
            return node
        return Expr(node.kind, name=node.name, args=tuple(visit(x) for x in node.args))
    body = visit(expr)
    return Capability(tuple(names.values()), body), tuple(Expr.var(name) for name in names)


@dataclass(frozen=True, slots=True)
class Abstraction:
    capability: Capability
    sources: tuple[str, ...]
    families: tuple[str, ...]
    evidence: tuple[ProgramWitness, ...]


def mine_abstractions(witnesses, library=None, min_support=2):
    """Mine alpha-renamed subexpressions supported by distinct validated families."""
    witnesses = tuple(witnesses)
    library = library if library is not None else {}
    if type(min_support) != int or min_support < 2:
        raise ValueError("multiple independent families required")
    _verify_witnesses(witnesses, library)
    candidates = {}
    for witness in witnesses:
        for node in _nodes(witness.expr):
            if node.kind != "op" or node.size() < 3:
                continue
            cap, _ = _abstract(node)
            if not cap.params:
                continue
            item = candidates.setdefault(cap.id, [cap, {}])
            item[1][witness.source_id] = witness
    out = []
    for cap, support in candidates.values():
        evidence = tuple(support.values())
        families = tuple(sorted({x.family for x in evidence}))
        if len(families) >= min_support:
            out.append(Abstraction(cap, tuple(support), families, evidence))
    return tuple(sorted(out, key=lambda x: (-x.capability.expr.size(), -len(x.families), x.capability.id)))


def _replace(expr, cap):
    if expr.kind == "op":
        candidate, bound = _abstract(expr)
        if candidate.id == cap.id:
            return Expr.ref(cap.id, *bound)
    if expr.args:
        return Expr(expr.kind, name=expr.name, args=tuple(_replace(x, cap) for x in expr.args))
    return expr


def _representation(expressions, library):
    return sum(expr.size() for expr in expressions) + sum(
        cap.expr.size() + len(cap.params) + 1 for cap in library.values()
    )


@dataclass(frozen=True, slots=True)
class CompressionReport:
    accepted: bool
    expressions: tuple[Expr, ...]
    library: Mapping[str, Capability]
    before_representation: int
    after_representation: int
    before_execution: int
    after_execution: int
    proposed_representation: int
    proposed_execution: int


def compress(witnesses, abstraction, library=None):
    """Extract a module only when structural representation actually shrinks.

    Execution cost is reported separately (and may increase); structural
    compression is never called a speedup without measured evaluation evidence.
    """
    witnesses = tuple(witnesses)
    original = dict(library or {})
    found = mine_abstractions(witnesses, original)
    if not any(x.capability.id == abstraction.capability.id for x in found):
        raise ValueError("abstraction lacks independently checked support")
    cap = abstraction.capability
    merged = {**original, cap.id: cap}
    before = tuple(x.expr for x in witnesses)
    proposed = tuple(_replace(x, cap) for x in before)
    after_examples = tuple(replace(w, expr=expr) for w,expr in zip(witnesses, proposed))
    _verify_witnesses(after_examples, merged)
    old_repr = _representation(before, original)
    new_repr = _representation(proposed, merged)
    old_exec = sum(expr.cost(original) for expr in before)
    new_exec = sum(expr.cost(merged) for expr in proposed)
    accepted = new_repr < old_repr
    return CompressionReport(
        accepted, proposed if accepted else before,
        MappingProxyType(merged if accepted else original),
        old_repr, new_repr if accepted else old_repr, old_exec,
        new_exec if accepted else old_exec, new_repr, new_exec,
    )


@dataclass(frozen=True, slots=True)
class ModuleRecord:
    capability: Capability
    evidence: tuple[ProgramWitness, ...]
    parents: tuple[str, ...] = ()
    retired: bool = False

    @property
    def execution_dependencies(self):
        """Actual calls in the module body, independent of its proof context."""
        return _refs(self.capability.expr)

    @property
    def dependencies(self):
        # Compatibility: callers historically see execution plus parent lineage.
        return self.execution_dependencies | frozenset(self.parents)

    @property
    def evidence_dependencies(self):
        """Earlier modules needed to replay complete source witnesses."""
        return frozenset().union(*(_refs(witness.expr) for witness in self.evidence))

    @property
    def retention_dependencies(self):
        """Preserve executable/lineage and proof-only closures when pruning."""
        return self.dependencies | self.evidence_dependencies


@dataclass(frozen=True, slots=True)
class ModuleStore:
    records: tuple[ModuleRecord, ...] = ()
    _library_index: dict[str, Capability] = field(init=False, compare=False, hash=False, repr=False)
    _active_index: dict[str, Capability] = field(init=False, compare=False, hash=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "records", tuple(self.records))
        known, retired = {}, set()
        for record in self.records:
            if (not isinstance(record, ModuleRecord) or not isinstance(record.capability, Capability)
                    or not record.evidence or not all(isinstance(w, ProgramWitness) for w in record.evidence)
                    or type(record.retired) is not bool or type(record.parents) is not tuple):
                raise ValueError("invalid module record")
            cap = record.capability
            if cap.id in known or not record.retention_dependencies <= known.keys():
                raise ValueError("duplicate module or invalid dependency")
            cap.expr.validate(known, cap.params)
            # Historical source programs may need archived modules not called
            # by this abstract's body. Their reference closure must still
            # exist and type-check; active evidence need not be an active root.
            for witness in record.evidence:
                witness.expr.validate(known)
            if record.retired:
                retired.add(cap.id)
            elif record.dependencies.intersection(retired):
                raise ValueError("active module depends on retired module")
            known[cap.id] = cap
        # Snapshot-local indexes are built after validating every dependency.
        # Only read-only proxies leave this store; any new revision rebuilds
        # its own indexes. Never cache a caller-supplied library during eval.
        object.__setattr__(self, "_library_index", known)
        object.__setattr__(self, "_active_index", {
            key: cap for key, cap in known.items() if key not in retired
        })

    @property
    def library(self):
        return MappingProxyType(self._library_index)

    @property
    def active_library(self):
        return MappingProxyType(self._active_index)

    def _append(self, record):
        cap = record.capability
        if cap.id in self.library or not record.retention_dependencies <= self.active_library.keys():
            raise ValueError("duplicate module or inactive dependency")
        cap.expr.validate(self.active_library, cap.params)
        return ModuleStore((*self.records, record))

    def publish_abstraction(self, abstraction):
        found = mine_abstractions(abstraction.evidence, self.active_library)
        checked = next((x for x in found if x.capability.id == abstraction.capability.id
                        and x.sources == abstraction.sources and x.families == abstraction.families), None)
        if checked is None:
            raise ValueError("invalid abstraction lineage evidence")
        return self._append(ModuleRecord(checked.capability, checked.evidence))

    def differentiate(self, parent_id, candidate, witness):
        parent = self.active_library.get(parent_id)
        if parent is None or len(candidate.params) != len(parent.params) or candidate.id == parent_id:
            raise ValueError("incompatible differentiation")
        if witness.expr.digest() != candidate.expr.digest():
            raise ValueError("witness does not describe candidate")
        witness.verify(self.active_library)
        # A new variant must add a verified behavior that the parent does not solve.
        improved = False
        for case in witness.examples:
            args = [case.row[name] for name in candidate.params]
            try:
                old = parent.evaluate(args, self.active_library)
                improved |= not math.isclose(old, case.target, rel_tol=1e-9, abs_tol=1e-9)
            except ValueError:
                improved = True
        if not improved:
            raise ValueError("variant provides no demonstrated new behavior")
        return self._append(ModuleRecord(candidate, (witness,), (parent_id,)))

    def _protected(self, roots=(), omit=(), *, retain_evidence=False):
        by_id = {r.capability.id:r for r in self.records}
        pending = [key for key,r in by_id.items() if not r.retired and key not in omit]
        for root in roots:
            root.validate(self.library)
            pending.extend(_refs(root))
        keep = set()
        while pending:
            key = pending.pop()
            if key not in keep:
                if key not in by_id:
                    raise ValueError("missing module dependency")
                keep.add(key)
                record = by_id[key]
                pending.extend(record.retention_dependencies if retain_evidence else record.dependencies)
        return keep

    def retire(self, capability_id, roots=()):
        if capability_id not in self.active_library:
            raise ValueError("unknown or retired module")
        if capability_id in self._protected(roots, omit=(capability_id,)):
            raise ValueError("module required by surviving dependency")
        return ModuleStore(tuple(replace(r, retired=True) if r.capability.id == capability_id else r
                                 for r in self.records))

    def prune(self, roots=()):
        # Evidence-only modules can retire from search but remain replayable
        # while any surviving record depends on them. Their archived proof
        # and execution dependencies are kept transitively.
        keep = self._protected(roots, retain_evidence=True)
        return ModuleStore(tuple(r for r in self.records if r.capability.id in keep))


@dataclass(frozen=True, slots=True)
class GenerationEvidence:
    """Training-only aggregate; successes cannot exceed attempted candidates."""
    op: str
    attempts: int
    successes: int
    pattern: tuple[str, ...] = ()
    cost: int = 0

    def __post_init__(self):
        object.__setattr__(self, "pattern", tuple(self.pattern))
        if (self.op not in OPS or type(self.attempts) != int or type(self.successes) != int
                or self.attempts < 1 or not 0 <= self.successes <= self.attempts
                or type(self.cost) != int or self.cost < 0 or len(self.pattern) > 16
                or any(op not in OPS for op in self.pattern)
                or (self.pattern and self.pattern[0] != self.op)):
            raise ValueError("invalid generator evidence")

    def to_json(self):
        return {"op":self.op,"attempts":self.attempts,"successes":self.successes,
                "pattern":list(self.pattern),"cost":self.cost}


@dataclass(frozen=True, slots=True)
class CompositionPrior:
    pattern: tuple[str, ...]
    support: int
    confidence: float
    cost: int


@dataclass(frozen=True, slots=True)
class GeneratorPolicy:
    """Immutable training-derived order and compositional proposals.

    Snapshotting this policy cannot change the fixed primitive alphabet, nor
    certify that applying the learned prior improves unseen tasks.
    """
    history: tuple[GenerationEvidence, ...] = ()
    learned: bool = False

    def __post_init__(self):
        object.__setattr__(self, "history", tuple(self.history))
        if (type(self.learned) != bool or (self.history and not self.learned)
                or any(not isinstance(row, GenerationEvidence) for row in self.history)):
            raise ValueError("invalid generator policy")

    @classmethod
    def fixed(cls):
        return cls()

    def adapted(self, records: Sequence[GenerationEvidence]):
        return GeneratorPolicy((*self.history, *tuple(records)), True)

    def ordered_ops(self, arity=None):
        names = [name for name in OPS if arity is None or OP_ARITY[name] == arity]
        if not self.learned:
            return tuple(names)
        def score(name):
            rows = [r for r in self.history if r.op == name]
            uses, wins = sum(r.attempts for r in rows), sum(r.successes for r in rows)
            return (wins + 1) / (uses + 2)
        return tuple(sorted(names, key=score, reverse=True))

    def ordered_patterns(self):
        if not self.learned:
            return ()
        totals = {}
        for row in self.history:
            if len(row.pattern) >= 2:
                item = totals.setdefault(row.pattern, [0,0,0])
                item[0] += row.attempts
                item[1] += row.successes
                item[2] += row.cost
        proposals = [CompositionPrior(pattern,wins,(wins+1)/(uses+2),cost)
                     for pattern,(uses,wins,cost) in totals.items() if wins]
        return tuple(sorted(proposals,key=lambda p:(-p.confidence,-p.support,p.cost,p.pattern)))

    def to_json(self):
        return {"learned":self.learned,"history":[r.to_json() for r in self.history]}

    @classmethod
    def from_json(cls, data):
        if not isinstance(data,dict) or set(data)!={"learned","history"} or not isinstance(data["history"],list):
            raise ValueError("invalid policy data")
        items = []
        for row in data["history"]:
            if not isinstance(row,dict) or set(row)!={"op","attempts","successes","pattern","cost"}:
                raise ValueError("invalid evidence fields")
            items.append(GenerationEvidence(**row))
        return cls(tuple(items), data["learned"])
