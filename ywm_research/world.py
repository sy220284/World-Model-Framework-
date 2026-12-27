"""Immutable, observed facts for independent inventory and knowledge research.

The domain, column meaning, type and unit are part of the model's contract.
Data may be incomplete; no observation is filled from labels, predictions, or
an older record. Time denotes a nonnegative logical time within an episode.
This module contains no environment execution or physical control interface.
"""

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
import io
import json
import math
from types import MappingProxyType
from typing import Protocol, TypeGuard, runtime_checkable


DOMAINS = frozenset(("inventory", "numeric", "knowledge", "puzzle"))
KINDS = frozenset(("number", "string", "boolean", "unknown"))
ABI = 1


def is_unpadded_text(value: object) -> TypeGuard[str]:
    """Check the supplied text without normalizing stored identities."""
    return isinstance(value, str) and bool(value) and value == value.strip()


def is_bounded_identifier(value: object) -> TypeGuard[str]:
    """Identifiers in the ledger and discovery protocol share this limit."""
    return is_unpadded_text(value) and len(value) <= 256 and "\0" not in value


def require_identifier(value, name):
    if not is_bounded_identifier(value):
        raise ValueError(f"invalid {name}")
    return value


def require_text(value):
    if not is_unpadded_text(value):
        raise ValueError("expected nonempty unpadded text")
    return value


def _text(value: object, name: str) -> str:
    if not is_unpadded_text(value):
        raise ValueError(f"{name}: expected nonempty, unpadded text")
    return value


def _domain(domain: str) -> str:
    if _text(domain, "domain") not in DOMAINS:
        raise ValueError("unsupported research domain")
    return domain


def _time(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("time: expected a nonnegative integer")
    return value


def _number(value: object) -> float:
    if type(value) not in (int, float):
        raise ValueError("expected a real numeric scalar, not a boolean or text")
    try:
        n = float(value)
    except OverflowError as exc:
        raise ValueError("number outside finite representation") from exc
    if not math.isfinite(n) or (type(value) is int and n != value):
        raise ValueError("nonfinite or inexact numeric scalar")
    return 0.0 if n == 0 else n


def _names(names: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(names, Sequence) or isinstance(names, (str, bytes)):
        raise ValueError("provide a sequence of field names")
    checked = tuple(_text(name, "field") for name in names)
    if not checked or len(set(checked)) != len(checked):
        raise ValueError("fields must be nonempty and unique")
    return tuple(sorted(checked))


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _read_json(text: str) -> object:
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON member: {key}")
            result[key] = value
        return result

    def reject_constant(token):
        raise ValueError(f"nonfinite JSON constant: {token}")

    return json.loads(text, object_pairs_hook=unique, parse_constant=reject_constant)


def _object(record: object, required: set[str], optional: set[str]) -> dict:
    if (not isinstance(record, dict) or not required <= record.keys()
            or not record.keys() <= required | optional):
        raise ValueError("invalid record fields")
    return record


@dataclass(frozen=True, slots=True)
class Value:
    """An atomic observed value. Unknown is not zero, false, or a string."""

    kind: str
    value: float | int | str | bool | None = None
    unit: str | None = None

    def __post_init__(self):
        if _text(self.kind, "kind") not in KINDS:
            raise ValueError("unknown value kind")
        if self.unit is not None:
            _text(self.unit, "unit")
            if self.kind not in ("number", "unknown"):
                raise ValueError("units apply only to numeric facts or unknowns")
        if self.kind == "number":
            object.__setattr__(self, "value", _number(self.value))
        elif self.kind == "string":
            if not isinstance(self.value, str):
                raise ValueError("expected string")
        elif self.kind == "boolean":
            if type(self.value) is not bool:
                raise ValueError("expected boolean")
        elif self.value is not None:
            raise ValueError("unknown cannot carry an observed value")

    def to_record(self) -> dict:
        return {"kind": self.kind, "value": self.value, "unit": self.unit}

    @classmethod
    def from_record(cls, record: object) -> "Value":
        obj = _object(record, {"kind"}, {"value", "unit"})
        return cls(obj["kind"], obj.get("value"), obj.get("unit"))


@dataclass(frozen=True, slots=True, order=True)
class Relation:
    """Observed named edge from a record's entity to another entity ID.

    An edge may refer to an entity with no attribute observation. The world
    does not invent its attributes or infer inverse or transitive edges.
    """

    kind: str
    target: str

    def __post_init__(self):
        _text(self.kind, "relation kind")
        _text(self.target, "relation target")

    def to_record(self) -> dict:
        return {"kind": self.kind, "target": self.target}

    @classmethod
    def from_record(cls, record: object) -> "Relation":
        obj = _object(record, {"kind", "target"}, set())
        return cls(obj["kind"], obj["target"])


@dataclass(frozen=True, slots=True)
class Observation:
    id: str
    episode: str
    domain: str
    entity: str
    time: int
    attributes: Mapping[str, Value]
    relations: tuple[Relation, ...] = ()

    def __post_init__(self):
        _text(self.id, "observation id")
        _text(self.episode, "episode")
        _domain(self.domain)
        _text(self.entity, "entity")
        _time(self.time)
        if not isinstance(self.attributes, Mapping):
            raise ValueError("attributes must be a mapping")
        attributes = {}
        for name, value in self.attributes.items():
            _text(name, "attribute name")
            if not isinstance(value, Value):
                raise ValueError("attributes require typed Value objects")
            attributes[name] = value
        if not isinstance(self.relations, (tuple, list)) or any(
            not isinstance(r, Relation) for r in self.relations
        ):
            raise ValueError("relations require Relation objects")
        if len(set(self.relations)) != len(self.relations):
            raise ValueError("duplicate relation")
        object.__setattr__(self, "attributes", MappingProxyType(dict(sorted(attributes.items()))))
        object.__setattr__(self, "relations", tuple(sorted(self.relations)))

    def numeric_features(self, names: Sequence[str]) -> Mapping[str, float]:
        result = {}
        for name in _names(names):
            value = self.attributes.get(name)
            if value is None or value.kind != "number":
                raise ValueError(f"{self.id}: {name} is missing, unknown or nonnumeric")
            result[name] = value.value
        return MappingProxyType(result)

    def to_record(self) -> dict:
        return {"id": self.id, "episode": self.episode, "domain": self.domain,
                "entity": self.entity, "time": self.time,
                "attributes": {name: value.to_record() for name, value in self.attributes.items()},
                "relations": [r.to_record() for r in self.relations]}

    @classmethod
    def from_record(cls, record: object) -> "Observation":
        obj = _object(record, {"id", "episode", "domain", "entity", "time", "attributes"},
                      {"relations"})
        attrs, relations = obj["attributes"], obj.get("relations", [])
        if not isinstance(attrs, dict) or not isinstance(relations, list):
            raise ValueError("expected attributes object and relations array")
        return cls(obj["id"], obj["episode"], obj["domain"], obj["entity"], obj["time"],
                   {name: Value.from_record(value) for name, value in attrs.items()},
                   tuple(Relation.from_record(r) for r in relations))


@dataclass(frozen=True, slots=True)
class Example:
    """A labelled numeric view of a single observed record, not a forecast."""

    observation_id: str
    episode: str
    entity: str
    time: int
    features: Mapping[str, float]
    target: float

    def __post_init__(self):
        _text(self.observation_id, "observation id")
        _text(self.episode, "episode")
        _text(self.entity, "entity")
        _time(self.time)
        if not isinstance(self.features, Mapping):
            raise ValueError("features must be a mapping")
        copied = {name: _number(self.features[name]) for name in _names(tuple(self.features))}
        object.__setattr__(self, "features", MappingProxyType(copied))
        object.__setattr__(self, "target", _number(self.target))


@runtime_checkable
class ModelBackend(Protocol):
    """Prediction-only interface. Symbolic and learned backends use one view."""

    def predict(self, features: Mapping[str, float]) -> float: ...


class SixStage(str, Enum):
    OBSERVE = "象"
    ORGANIZE = "数"
    INFER = "理"
    CHANGE = "变"
    PROJECT = "势"
    USE = "用"


@dataclass(frozen=True, slots=True)
class World:
    """Canonical immutable facts shared by the six semantic stages.

    The schema is derived from observed values, not guessed from names. Within
    this world's domain, one column has one kind and unit. Unknowns can precede
    knowledge but cannot erase a known type or assert a contradictory unit.
    """

    domain: str
    observations: tuple[Observation, ...]
    _index: Mapping[str, Observation] = field(init=False, repr=False, compare=False)
    _schema: Mapping[str, tuple[str, str | None]] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        _domain(self.domain)
        if not isinstance(self.observations, (tuple, list)) or any(
            not isinstance(o, Observation) for o in self.observations
        ):
            raise ValueError("world requires observations")
        rows = tuple(sorted(self.observations, key=lambda o: (o.episode, o.time, o.entity, o.id)))
        index = {}
        instants = set()
        known = {}
        unknown_units = {}
        for o in rows:
            if o.domain != self.domain:
                raise ValueError("mixed domain records")
            instant = (o.episode, o.entity, o.time)
            if o.id in index or instant in instants:
                raise ValueError("duplicate observation id or episode/entity/time")
            index[o.id] = o
            instants.add(instant)
            for name, value in o.attributes.items():
                if value.kind == "unknown":
                    if value.unit is not None:
                        if name in unknown_units and unknown_units[name] != value.unit:
                            raise ValueError(f"incompatible unknown units: {name}")
                        unknown_units[name] = value.unit
                    continue
                spec = (value.kind, value.unit)
                if name in known and known[name] != spec:
                    raise ValueError(f"incompatible kind or unit: {name}")
                known[name] = spec
        for name, unit in unknown_units.items():
            if name in known and known[name] != ("number", unit):
                raise ValueError(f"unknown unit conflicts with observed column: {name}")
        object.__setattr__(self, "observations", rows)
        object.__setattr__(self, "_index", MappingProxyType(index))
        object.__setattr__(self, "_schema", MappingProxyType(dict(sorted(known.items()))))

    @property
    def schema(self) -> Mapping[str, tuple[str, str | None]]:
        """Known types and units only; entirely unknown columns stay unresolved."""
        return self._schema

    def get(self, observation_id: str) -> Observation:
        return self._index[observation_id]

    def latest(self, episode: str, entity: str, at: int | None = None) -> Observation | None:
        _text(episode, "episode")
        _text(entity, "entity")
        if at is not None:
            _time(at)
        return next((o for o in reversed(self.observations) if o.episode == episode
                     and o.entity == entity and (at is None or o.time <= at)), None)

    def with_observations(self, *observations: Observation) -> "World":
        return World(self.domain, self.observations + observations)

    def canonical_json(self) -> str:
        return _json({"abi": ABI, "domain": self.domain,
                      "observations": [o.to_record() for o in self.observations]})

    def digest(self) -> str:
        return sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def to_jsonl(self) -> str:
        return "".join(_json(o.to_record()) + "\n" for o in self.observations)

    def stage(self, stage: SixStage) -> "StageView":
        # A stage receives the same immutable facts, not a duplicate truth store.
        return StageView(stage, self)

    def task_signature(self, feature_names: Sequence[str], target_name: str) -> str:
        features = _names(feature_names)
        target = _text(target_name, "target")
        if target in features:
            raise ValueError("target must not also be a feature")
        for name in (*features, target):
            if name not in self.schema or self.schema[name][0] != "number":
                raise ValueError(f"numeric field not established: {name}")
        contract = {"abi": ABI, "domain": self.domain,
                    "features": [[name, *self.schema[name]] for name in features],
                    "target": [target, *self.schema[target]]}
        return sha256(_json(contract).encode("utf-8")).hexdigest()

    def examples(self, feature_names: Sequence[str], target_name: str) -> tuple[Example, ...]:
        features = _names(feature_names)
        self.task_signature(features, target_name)
        result = []
        for o in self.observations:
            target = o.numeric_features((target_name,))[target_name]
            result.append(Example(o.id, o.episode, o.entity, o.time,
                                  o.numeric_features(features), target))
        return tuple(result)

    @classmethod
    def _from_rows(cls, rows: list[Observation]) -> "World":
        if not rows:
            raise ValueError("expected at least one observation record")
        return cls(rows[0].domain, tuple(rows))

    @classmethod
    def from_jsonl(cls, text: str) -> "World":
        if not isinstance(text, str):
            raise ValueError("expected JSONL text")
        rows = []
        for line, raw in enumerate(text.splitlines(), 1):
            if not raw.strip():
                continue
            try:
                rows.append(Observation.from_record(_read_json(raw)))
            except ValueError as exc:
                raise ValueError(f"JSONL line {line}: {exc}") from exc
        return cls._from_rows(rows)

    @classmethod
    def from_csv(cls, text: str) -> "World":
        """Read typed wide CSV without inferring units/types from cell contents.

        Required columns: id,episode,domain,entity,time. Optional: relations
        (JSON list). Attribute headers: attr:NAME:KIND[:UNIT], KIND is number,
        string or boolean. Blank cells represent explicit unknown; a numeric
        unknown inherits its header's declared unit. Boolean text is true/false.
        """
        if not isinstance(text, str):
            raise ValueError("expected CSV text")
        rows = []
        required = {"id", "episode", "domain", "entity", "time"}
        try:
            reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
            header = reader.fieldnames
            if not header or len(set(header)) != len(header) or not required <= set(header):
                raise ValueError("invalid or duplicate CSV headers")
            typed = {}
            for col in header:
                if col in required or col == "relations":
                    continue
                pieces = col.split(":")
                if len(pieces) not in (3, 4) or pieces[0] != "attr":
                    raise ValueError(f"invalid typed attribute column: {col}")
                _, name, kind, *unit = pieces
                _text(name, "attribute name")
                unit = _text(unit[0], "unit") if unit else None
                if (kind not in ("number", "string", "boolean")
                        or (unit is not None and kind != "number")
                        or name in typed):
                    raise ValueError(f"invalid or duplicate attribute: {name}")
                typed[name] = (col, kind, unit)
            for row in reader:
                try:
                    if None in row or any(v is None for v in row.values()):
                        raise ValueError("row width does not match header")
                    attrs = {}
                    for name, (col, kind, unit) in typed.items():
                        cell = row[col]
                        if cell == "":
                            attrs[name] = Value("unknown", unit=unit)
                        else:
                            if kind == "number":
                                try:
                                    val = int(cell)
                                except ValueError:
                                    val = float(cell)
                            elif kind == "boolean":
                                if cell not in ("true", "false"):
                                    raise ValueError("boolean text must be true or false")
                                val = cell == "true"
                            else:
                                val = cell
                            attrs[name] = Value(kind, val, unit)
                    time = int(row["time"])
                    raw_relations = _read_json(row["relations"]) if row.get("relations") else []
                    if not isinstance(raw_relations, list):
                        raise ValueError("relations must be a JSON array")
                    rows.append(Observation(row["id"], row["episode"], row["domain"], row["entity"],
                                            time, attrs, tuple(Relation.from_record(r) for r in raw_relations)))
                except ValueError as exc:
                    raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
        except csv.Error as exc:
            raise ValueError(f"invalid CSV: {exc}") from exc
        return cls._from_rows(rows)


@dataclass(frozen=True, slots=True)
class StageView:
    """Evidence available to one semantic stage; no stage is executed here."""

    stage: SixStage
    world: World

    def __post_init__(self):
        if not isinstance(self.stage, SixStage) or not isinstance(self.world, World):
            raise ValueError("expected a semantic stage and shared World")
