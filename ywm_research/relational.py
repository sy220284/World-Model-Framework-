"""As-of encodings of declared one-hop relationships in typed research worlds.

No relation is inferred, inverted, made transitive, or treated as exhaustive.
Older target rows are explicitly last-observed facts (with source time and age),
never current observations. A newer record with a missing/unknown attribute
does not fall back to older values. The encoder never consults the global
World.schema, which can contain a type established by a future observation.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from types import MappingProxyType

from .world import DOMAINS, Value, World


RELATION_ABI = 1
_COUNTS = frozenset(("declared_count", "known_count", "unknown_count"))
_AGGREGATES = frozenset(("sum", "mean", "min", "max"))
_KINDS = frozenset(("number", "string", "boolean"))


def _name(value, label):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label}: expected nonempty, unpadded text")
    return value


def _sequence(value, label):
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{label}: expected sequence")
    return tuple(value)


def _object(record, keys):
    if not isinstance(record, dict) or record.keys() != keys:
        raise ValueError("invalid relational record")
    return record


def _hash(record):
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class RelationFeatureSpec:
    """A typed feature over explicitly declared neighbors of one relation kind.

    Counts describe records/knownness among declared edges, not all real-world
    neighbors. A numerical aggregate is unknown if any declared member is
    unavailable or if no members were declared. max_age=None permits explicit
    last-observed values; max_age=0 requires same-time target observations.
    """

    name: str
    relation: str
    reducer: str
    attribute: str | None = None
    kind: str = "number"
    unit: str | None = None
    max_age: int | None = None

    def __post_init__(self):
        _name(self.name, "feature name")
        _name(self.relation, "relation kind")
        if _name(self.reducer,"relation reducer") not in _COUNTS | _AGGREGATES:
            raise ValueError("unsupported relation reducer")
        if _name(self.kind,"attribute kind") not in _KINDS:
            raise ValueError("unknown attribute kind")
        if self.unit is not None:
            _name(self.unit, "attribute unit")
            if self.kind != "number":
                raise ValueError("unit requires numeric attribute kind")
        if self.max_age is not None and (type(self.max_age) is not int or self.max_age < 0):
            raise ValueError("max_age must be a nonnegative integer or None")
        if self.reducer == "declared_count":
            if (self.attribute is not None or self.kind != "number"
                    or self.unit is not None or self.max_age is not None):
                raise ValueError("declared_count has no target attribute, unit, or age window")
        else:
            _name(self.attribute, "target attribute")
        if self.reducer in _AGGREGATES and self.kind != "number":
            raise ValueError("numeric aggregate requires numeric attributes")

    def to_record(self):
        return {"name": self.name, "relation": self.relation, "reducer": self.reducer,
                "attribute": self.attribute, "kind": self.kind, "unit": self.unit,
                "max_age": self.max_age}

    @classmethod
    def from_record(cls, record):
        row = _object(record, {"name","relation","reducer","attribute","kind","unit","max_age"})
        return cls(**row)


@dataclass(frozen=True, slots=True)
class RelationEvidence:
    """Evidence for an individual feature's contribution from a declared edge."""
    feature: str
    raw_relation_kind: str
    relation_kind: str
    source_entity: str
    source_observation_id: str
    source_time: int
    target_entity: str
    target_observation_id: str | None
    target_time: int | None
    target_age: int | None
    attribute: str | None
    status: str
    value: Value | None
    observed_kind: str | None = None
    observed_unit: str | None = None

    def to_record(self):
        return {"feature":self.feature, "raw_relation_kind":self.raw_relation_kind,
                "relation_kind":self.relation_kind, "source_entity":self.source_entity,
                "source_observation_id":self.source_observation_id,
                "source_time":self.source_time, "target_entity":self.target_entity,
                "target_observation_id":self.target_observation_id,
                "target_time":self.target_time, "target_age":self.target_age,
                "attribute":self.attribute, "status":self.status,
                "value":None if self.value is None else self.value.to_record(),
                "observed_kind":self.observed_kind, "observed_unit":self.observed_unit}


@dataclass(frozen=True, slots=True)
class RelationFrame:
    """Immutable derived features tied to one observed source and encoder contract."""
    domain: str
    episode: str
    source_observation_id: str
    source_entity: str
    source_time: int
    semantic_signature: str
    contract_digest: str
    features: Mapping[str, Value]
    feature_status: Mapping[str, str]
    evidence: tuple[RelationEvidence, ...]

    def __post_init__(self):
        if (_name(self.domain,"domain") not in DOMAINS or type(self.source_time) is not int
                or self.source_time < 0):
            raise ValueError("invalid relation frame source")
        for label in ("episode","source_observation_id","source_entity","semantic_signature","contract_digest"):
            _name(getattr(self,label),label)
        if (not isinstance(self.features,Mapping) or not isinstance(self.feature_status,Mapping)
                or set(self.features) != set(self.feature_status)):
            raise ValueError("inconsistent relation feature status")
        for name,value in self.features.items():
            _name(name,"feature name")
            if not isinstance(value,Value) or value.kind not in ("number","unknown"):
                raise ValueError("relation frame features require numeric or unknown values")
        evidence = tuple(self.evidence)
        seen = set()
        for edge in evidence:
            if (not isinstance(edge,RelationEvidence) or edge.feature not in self.features
                    or (edge.source_entity,edge.source_observation_id,edge.source_time)
                    != (self.source_entity,self.source_observation_id,self.source_time)):
                raise ValueError("relation evidence has a different source binding")
            key=(edge.feature,edge.relation_kind,edge.target_entity)
            if key in seen:
                raise ValueError("duplicate relation evidence")
            seen.add(key)
            if edge.target_time is None:
                if edge.target_observation_id is not None or edge.target_age is not None:
                    raise ValueError("unobserved targets cannot declare a time or observation")
            elif (type(edge.target_time) is not int or not 0 <= edge.target_time <= self.source_time
                  or type(edge.target_age) is not int or edge.target_age != self.source_time-edge.target_time
                  or not isinstance(edge.target_observation_id,str) or not edge.target_observation_id):
                raise ValueError("relation target is after the source time or has inconsistent age")
            if edge.status == "declared":
                if edge.attribute is not None or edge.value is not None:
                    raise ValueError("declared edge counts cannot claim attribute values")
            elif edge.status == "known":
                if not isinstance(edge.value,Value) or edge.value.kind == "unknown" or edge.target_time is None:
                    raise ValueError("known neighbor requires an observed value and time")
            elif not isinstance(edge.value,Value) or edge.value.kind != "unknown":
                raise ValueError("unavailable neighbor cannot carry an observed value")
        object.__setattr__(self, "features", MappingProxyType(dict(sorted(self.features.items()))))
        object.__setattr__(self, "feature_status", MappingProxyType(dict(sorted(self.feature_status.items()))))
        object.__setattr__(self, "evidence", evidence)

    def numeric_features(self, require_complete=False):
        """Return only known numerics; a missing feature is never imputed as 0."""
        if type(require_complete) is not bool:
            raise ValueError("require_complete must be boolean")
        available = {name:value.value for name,value in self.features.items() if value.kind=="number"}
        if require_complete and len(available) != len(self.features):
            raise ValueError("relational numeric features are incomplete")
        return MappingProxyType(available)

    def to_record(self):
        # Deliberately not World.digest(): appending future observations must
        # not change the record of this frame.
        return {"abi":RELATION_ABI, "domain":self.domain, "episode":self.episode,
                "source_observation_id":self.source_observation_id,
                "source_entity":self.source_entity, "source_time":self.source_time,
                "semantic_signature":self.semantic_signature, "contract_digest":self.contract_digest,
                "features":{name:value.to_record() for name,value in self.features.items()},
                "feature_status":dict(self.feature_status),
                "evidence":[item.to_record() for item in self.evidence]}


def _edge_evidence(spec, source, raw_kind, relation_kind, target, target_record):
    target_time = target_record.time if target_record else None
    age = source.time - target_time if target_time is not None else None
    value = None if spec.reducer=="declared_count" else Value("unknown",unit=spec.unit)
    observed_kind = observed_unit = None
    if spec.reducer == "declared_count":
        status = "declared"
    elif target_record is None:
        status = "missing_target"
    elif spec.max_age is not None and age > spec.max_age:
        status = "stale"
    else:
        # Use only the latest eligible observed row. Missing data never
        # falls back to a previous row even if that older value is known.
        observed = target_record.attributes.get(spec.attribute)
        if observed is None:
            status = "missing_attribute"
        else:
            observed_kind, observed_unit = observed.kind, observed.unit
            if observed.kind == "unknown":
                status = ("incompatible_type" if observed.unit is not None and observed.unit != spec.unit
                          else "unknown_attribute")
            elif (observed.kind, observed.unit) != (spec.kind, spec.unit):
                status = "incompatible_type"
            else:
                value, status = observed, "known"
    return RelationEvidence(
        spec.name, raw_kind, relation_kind, source.entity, source.id, source.time,
        target, target_record.id if target_record else None, target_time, age,
        spec.attribute, status, value, observed_kind, observed_unit,
    )


def _reduce(spec, members):
    """Compute only complete numerical aggregates; counts refer to declarations."""
    known = [item.value.value for item in members if item.status == "known"]
    if spec.reducer in _COUNTS:
        count = {"declared_count":len(members), "known_count":len(known),
                 "unknown_count":len(members)-len(known)}[spec.reducer]
        return Value("number", count), "declared_members_only"
    if not members:
        return Value("unknown",unit=spec.unit), "no_declared_edges"
    if len(known) != len(members):
        return Value("unknown",unit=spec.unit), "incomplete_neighbors"
    try:
        if spec.reducer == "sum":
            result = math.fsum(known)
        elif spec.reducer == "mean":
            # Retain subnormal precision where possible. Scale only if the
            # intermediate sum overflows but the mean remains finite.
            try:
                result = math.fsum(known) / len(known)
            except OverflowError:
                result = math.fsum(value / len(known) for value in known)
        elif spec.reducer == "min":
            result = min(known)
        else:
            result = max(known)
        return Value("number", result, spec.unit), "known"
    except (ArithmeticError, ValueError) as exc:
        raise ValueError(f"nonfinite aggregate: {spec.name}") from exc


@dataclass(frozen=True, slots=True)
class RelationEncoder:
    """Frozen explicit semantics for one-hop relational numeric features.

    Alias pairs are supplied by the caller; no language/ontology inference.
    Training callers must list target columns in forbidden_attributes. An
    observation time is the inclusive as-of cutoff for every target lookup.
    """

    domain: str
    specs: tuple[RelationFeatureSpec, ...]
    aliases: tuple[tuple[str,str], ...] = ()
    forbidden_attributes: tuple[str, ...] = ()

    def __post_init__(self):
        if _name(self.domain, "domain") not in DOMAINS:
            raise ValueError("unsupported relational research domain")
        specs = _sequence(self.specs,"relation feature specs")
        if not specs or any(not isinstance(spec,RelationFeatureSpec) for spec in specs):
            raise ValueError("expected nonempty typed relation feature specs")
        if len({spec.name for spec in specs}) != len(specs):
            raise ValueError("duplicate relation feature name")
        canonical = {spec.relation for spec in specs}
        alias_pairs = tuple(self.aliases.items()) if isinstance(self.aliases,Mapping) else _sequence(self.aliases,"relation aliases")
        aliases = {}
        for pair in alias_pairs:
            pair = _sequence(pair,"relation alias pair")
            if len(pair) != 2:
                raise ValueError("relation alias must bind exactly two names")
            raw, target = _name(pair[0],"raw relation kind"), _name(pair[1],"canonical relation kind")
            if raw in aliases:
                raise ValueError("duplicate relation alias")
            if target not in canonical or (raw in canonical and raw != target):
                raise ValueError("ambiguous or undeclared canonical relation")
            aliases[raw] = target
        forbidden = tuple(_name(name,"forbidden attribute")
                          for name in _sequence(self.forbidden_attributes,"forbidden attributes"))
        if len(set(forbidden)) != len(forbidden):
            raise ValueError("duplicate forbidden attribute")
        if any(spec.attribute in forbidden or spec.name in forbidden for spec in specs):
            raise ValueError("a forbidden target cannot be a relation feature")
        object.__setattr__(self,"specs",tuple(sorted(specs,key=lambda spec:spec.name)))
        object.__setattr__(self,"aliases",tuple(sorted(aliases.items())))
        object.__setattr__(self,"forbidden_attributes",tuple(sorted(forbidden)))

    def _semantic_record(self):
        return {"abi":RELATION_ABI, "domain":self.domain,
                "specs":[spec.to_record() for spec in self.specs]}

    def semantic_signature(self):
        """Contract over canonical relation meaning; independent of entity IDs."""
        return _hash(self._semantic_record())

    def to_record(self):
        return {**self._semantic_record(), "aliases":[list(pair) for pair in self.aliases],
                "forbidden_attributes":list(self.forbidden_attributes)}

    def contract_digest(self):
        """Exact reproducibility identity, including aliases and exclusions."""
        return _hash(self.to_record())

    @classmethod
    def from_record(cls, record):
        row = _object(record,{"abi","domain","specs","aliases","forbidden_attributes"})
        if type(row["abi"]) is not int or row["abi"] != RELATION_ABI:
            raise ValueError("unsupported relational ABI")
        return cls(row["domain"], tuple(RelationFeatureSpec.from_record(spec)
                                        for spec in _sequence(row["specs"],"specs")),
                   row["aliases"], row["forbidden_attributes"])

    def encode(self, world: World, observation_id: str) -> RelationFrame:
        """Use one observed source. No future data, inferred edges or other episodes."""
        if not isinstance(world, World) or world.domain != self.domain:
            raise ValueError("world and relation contract domains differ")
        try:
            source = world.get(_name(observation_id,"source observation id"))
        except KeyError as exc:
            raise ValueError("unknown source observation") from exc

        aliases = dict(self.aliases)
        kinds = {spec.relation for spec in self.specs}
        selected = {kind:[] for kind in kinds}
        seen = set()
        for edge in source.relations:
            kind = aliases.get(edge.kind,edge.kind)
            if kind not in kinds:
                continue
            key = (kind,edge.target)
            if key in seen:
                raise ValueError("duplicate declared relation after explicit alias normalization")
            seen.add(key)
            selected[kind].append((edge.target,edge.kind))
        for members in selected.values():
            members.sort()
        targets = {target for _,target in seen}

        # World.observations is canonically sorted by episode and logical time.
        # An explicit as-of lookup does not access any target attributes from a
        # future row, nor any observation or relation from another episode.
        latest = {}
        for item in world.observations:
            if (item.episode == source.episode and item.entity in targets
                    and item.time <= source.time):
                latest[item.entity] = item

        feature_values, feature_status, evidence = {}, {}, []
        for spec in self.specs:
            members = [_edge_evidence(spec,source,raw_kind,spec.relation,target,latest.get(target))
                       for target,raw_kind in selected[spec.relation]]
            feature_values[spec.name], feature_status[spec.name] = _reduce(spec,members)
            evidence.extend(members)
        return RelationFrame(
            self.domain,source.episode,source.id,source.entity,source.time,
            self.semantic_signature(),self.contract_digest(),
            feature_values,feature_status,tuple(evidence),
        )
