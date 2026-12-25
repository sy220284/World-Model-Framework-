"""Labelled table predictors sharing the immutable research-world contract.

A small supervised feature learner and a symbolic expression adapter. Neither
generates actions or pretends to be a large pretrained latent world model.
The learner fits a bounded, one-hidden-layer tanh network with a linear skip
connection. Training and evaluation splits are selected by the caller.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import random
from statistics import mean

from .structure import Capability
from .world import ABI, DOMAINS, Observation, World


MODEL_ABI = 1
MAX_ROWS = 4096
MAX_FEATURES = 32
MAX_HIDDEN = 16
MAX_EPOCHS = 1000
MAX_WORK = 5_000_000
MAX_DATA_MAGNITUDE = 1e12


def _text(value):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("expected nonempty unpadded text")
    return value


def _record(value, fields):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError("invalid model record")
    return value


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("finite real number required")
    try:
        scalar = float(value)
    except OverflowError as exc:
        raise ValueError("numeric overflow") from exc
    if not math.isfinite(scalar) or (type(value) is int and scalar != value):
        raise ValueError("nonfinite or inexact numeric scalar")
    return 0.0 if scalar == 0 else scalar


def _vector(values, length):
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError("invalid model vector shape")
    return tuple(_number(x) for x in values)


def _digest_record(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                     allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class NumericContract:
    """A prediction signature independent of the labels/data used to fit it."""

    domain: str
    features: tuple[tuple[str, str | None], ...]
    target: str
    target_unit: str | None

    def __post_init__(self):
        if _text(self.domain) not in DOMAINS:
            raise ValueError("unsupported domain")
        _text(self.target)
        if self.target_unit is not None:
            _text(self.target_unit)
        if (not isinstance(self.features, (tuple, list)) or
                not 1 <= len(self.features) <= MAX_FEATURES):
            raise ValueError("invalid feature columns")
        checked = {}
        for item in self.features:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("invalid typed feature")
            name, unit = item
            _text(name)
            if unit is not None:
                _text(unit)
            if name in checked or name == self.target:
                raise ValueError("duplicate feature or target leakage")
            checked[name] = unit
        object.__setattr__(self, "features", tuple(sorted(checked.items())))

    @classmethod
    def from_world(cls, world: World, feature_names: Sequence[str], target: str):
        if not isinstance(world, World):
            raise ValueError("expected an observed world")
        signature = world.task_signature(feature_names, target)
        result = cls(world.domain, tuple((name, world.schema[name][1]) for name in feature_names),
                     target, world.schema[target][1])
        if signature != result.signature():
            raise ValueError("semantic signature mismatch")
        return result

    @property
    def feature_names(self):
        return tuple(name for name, _ in self.features)

    def signature(self):
        return _digest_record({"abi": ABI, "domain": self.domain,
                               "features": [[name, "number", unit] for name, unit in self.features],
                               "target": [self.target, "number", self.target_unit]})

    def to_record(self):
        return {"domain": self.domain, "features": [list(x) for x in self.features],
                "target": self.target, "target_unit": self.target_unit}

    @classmethod
    def from_record(cls, raw):
        r = _record(raw, {"domain", "features", "target", "target_unit"})
        return cls(r["domain"], r["features"], r["target"], r["target_unit"])

    def vector(self, features: Mapping[str, float]):
        # This untyped interface assumes explicit use of the declared contract.
        # For external data, use the observation/world interface with units.
        if not isinstance(features, Mapping) or set(features) != set(self.feature_names):
            raise ValueError("prediction requires exactly the declared features")
        return tuple(_number(features[name]) for name in self.feature_names)

    def observed_features(self, observation: Observation):
        if not isinstance(observation, Observation) or observation.domain != self.domain:
            raise ValueError("domain mismatch")
        for name, unit in self.features:
            value = observation.attributes.get(name)
            if value is None or value.kind != "number" or value.unit != unit:
                raise ValueError(f"missing, unknown, or incompatible feature: {name}")
        return observation.numeric_features(self.feature_names)


class _ObservedBackend:
    def predict_observation(self, observation: Observation) -> float:
        return self.predict(self.contract.observed_features(observation))

    def predict_world(self, world: World) -> dict[str, float]:
        if not isinstance(world, World) or world.domain != self.contract.domain:
            raise ValueError("domain mismatch")
        return {o.id: self.predict_observation(o) for o in world.observations}


@dataclass(frozen=True, slots=True)
class SymbolicBackend(_ObservedBackend):
    """Adapt a self-contained typed expression, without re-learning its rules."""

    contract: NumericContract
    capability: Capability

    def __post_init__(self):
        if not isinstance(self.contract, NumericContract) or not isinstance(self.capability, Capability):
            raise ValueError("expected a typed contract and capability")
        if set(self.capability.params) != set(self.contract.feature_names):
            raise ValueError("capability parameters do not match the contract")
        # Dependencies must be resolved elsewhere. This adapter's serialized
        # models are self-contained and cannot execute unknown references.
        self.capability.expr.validate(allowed_vars=self.capability.params)

    def predict(self, features: Mapping[str, float]) -> float:
        vector = self.contract.vector(features)
        values = dict(zip(self.contract.feature_names, vector, strict=True))
        return _number(self.capability.evaluate(tuple(values[p] for p in self.capability.params)))

    def to_record(self):
        return {"abi": MODEL_ABI, "kind": "symbolic", "contract": self.contract.to_record(),
                "capability": self.capability.to_json()}

    @classmethod
    def from_record(cls, raw):
        r = _record(raw, {"abi", "kind", "contract", "capability"})
        if type(r["abi"]) is not int or r["abi"] != MODEL_ABI or r["kind"] != "symbolic":
            raise ValueError("incompatible symbolic model")
        return cls(NumericContract.from_record(r["contract"]), Capability.from_json(r["capability"]))


@dataclass(frozen=True, slots=True)
class LearnedBackend(_ObservedBackend):
    """Small trainable numeric feature representation for labelled tables.

    The immutable weights, normalization statistics and contract are serializable
    as plain JSON. Report real predictive error on independent observations; a
    training-loss decrease alone is not evidence of generalization.
    """

    contract: NumericContract
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    target_mean: float
    target_scale: float
    weights: tuple[tuple[float, ...], ...]
    hidden_bias: tuple[float, ...]
    readout: tuple[float, ...]
    skip: tuple[float, ...]
    bias: float
    training_digest: str

    def __post_init__(self):
        if not isinstance(self.contract, NumericContract):
            raise ValueError("invalid numeric contract")
        d = len(self.contract.feature_names)
        if not isinstance(self.weights, (tuple, list)) or not 1 <= len(self.weights) <= MAX_HIDDEN:
            raise ValueError("invalid hidden layer")
        width = len(self.weights)
        object.__setattr__(self, "weights", tuple(_vector(row, d) for row in self.weights))
        for name, length in (("feature_means", d), ("feature_scales", d), ("hidden_bias", width),
                             ("readout", width), ("skip", d)):
            object.__setattr__(self, name, _vector(getattr(self, name), length))
        for name in ("target_mean", "target_scale", "bias"):
            object.__setattr__(self, name, _number(getattr(self, name)))
        if min(self.feature_scales) <= 0 or self.target_scale <= 0:
            raise ValueError("normalization scales must be positive")
        if (not isinstance(self.training_digest, str) or len(self.training_digest) != 64
                or any(c not in "0123456789abcdef" for c in self.training_digest)):
            raise ValueError("invalid training fingerprint")

    def _normalized(self, features):
        raw = self.contract.vector(features)
        return tuple(_number((v - center) / scale) for v, center, scale
                     in zip(raw, self.feature_means, self.feature_scales, strict=True))

    def _hidden(self, x):
        return tuple(math.tanh(_number(sum(w * v for w, v in zip(row, x, strict=True)) + b))
                     for row, b in zip(self.weights, self.hidden_bias, strict=True))

    def latent_features(self, features: Mapping[str, float]):
        """Inspectable learned coordinates, separate from the linear readout."""
        return self._hidden(self._normalized(features))

    def predict(self, features: Mapping[str, float]) -> float:
        x = self._normalized(features)
        z = self._hidden(x)
        normalized = self.bias + sum(w*v for w,v in zip(self.skip,x,strict=True)) + sum(
            w*v for w,v in zip(self.readout,z,strict=True))
        return _number(self.target_mean + self.target_scale * normalized)

    @classmethod
    def fit(cls, world: World, feature_names: Sequence[str], target: str, *,
            seed: int = 0, hidden: int = 8, epochs: int = 300,
            learning_rate: float = 0.04):
        """Full-batch deterministic gradient descent on the declared label only."""
        contract = NumericContract.from_world(world, feature_names, target)
        if (type(seed) is not int or type(hidden) is not int or type(epochs) is not int
                or not 1 <= hidden <= MAX_HIDDEN or not 1 <= epochs <= MAX_EPOCHS):
            raise ValueError("invalid training configuration")
        lr = _number(learning_rate)
        if not 0 < lr <= 0.1:
            raise ValueError("learning rate outside supported interval (0, 0.1]")
        n = len(world.observations)
        d = len(contract.feature_names)
        if not 2 <= n <= MAX_ROWS or n*d*hidden*epochs > MAX_WORK:
            raise ValueError("training shape exceeds the small research budget")
        examples = world.examples(contract.feature_names, target)
        rows = [contract.vector(e.features) for e in examples]
        labels = [e.target for e in examples]
        if max(abs(v) for row in rows for v in row) > MAX_DATA_MAGNITUDE or max(
            abs(v) for v in labels
        ) > MAX_DATA_MAGNITUDE:
            raise ValueError("training values exceed supported table scale")

        def normalize(column):
            center = mean(column)
            scale = math.sqrt(mean((v-center)**2 for v in column))
            return center, scale if scale > 1e-12 else 1.0

        stats = tuple(normalize(column) for column in zip(*rows, strict=True))
        centers, scales = zip(*stats, strict=True)
        yc, ys = normalize(labels)
        xs = [tuple((v-c)/s for v,c,s in zip(row,centers,scales,strict=True)) for row in rows]
        ys_train = [(v-yc)/ys for v in labels]
        rng = random.Random(seed)
        w = [[rng.uniform(-0.5,0.5)/math.sqrt(d) for _ in range(d)] for _ in range(hidden)]
        b = [0.0] * hidden
        r = [rng.uniform(-0.1,0.1) for _ in range(hidden)]
        skip = [0.0] * d
        bias = 0.0

        for _ in range(epochs):
            dw = [[0.0]*d for _ in range(hidden)]
            db = [0.0]*hidden
            dr = [0.0]*hidden
            ds = [0.0]*d
            da = 0.0
            for x,y in zip(xs,ys_train,strict=True):
                z = [math.tanh(sum(wi*xi for wi,xi in zip(row,x,strict=True))+bi)
                     for row,bi in zip(w,b,strict=True)]
                prediction = bias+sum(a*xi for a,xi in zip(skip,x,strict=True))+sum(
                    a*h for a,h in zip(r,z,strict=True))
                error = 2.0 * (prediction-y) / n
                da += error
                for i in range(d):
                    ds[i] += error*x[i]
                for j in range(hidden):
                    dr[j] += error*z[j]
                    g = error*r[j]*(1-z[j]*z[j])
                    db[j] += g
                    for i in range(d):
                        dw[j][i] += g*x[i]
            bias -= lr*da
            for i in range(d):
                skip[i] -= lr*ds[i]
            for j in range(hidden):
                r[j] -= lr*dr[j]
                b[j] -= lr*db[j]
                for i in range(d):
                    w[j][i] -= lr*dw[j][i]
        return cls(contract, centers, scales, yc, ys, w, b, r, skip, bias, world.digest())

    def to_record(self):
        return {"abi": MODEL_ABI, "kind": "learned", "contract": self.contract.to_record(),
                "feature_means": list(self.feature_means), "feature_scales": list(self.feature_scales),
                "target_mean": self.target_mean, "target_scale": self.target_scale,
                "weights": [list(row) for row in self.weights], "hidden_bias": list(self.hidden_bias),
                "readout": list(self.readout), "skip": list(self.skip), "bias": self.bias,
                "training_digest": self.training_digest}

    @classmethod
    def from_record(cls, raw):
        fields = {"abi", "kind", "contract", "feature_means", "feature_scales", "target_mean",
                  "target_scale", "weights", "hidden_bias", "readout", "skip", "bias",
                  "training_digest"}
        r = _record(raw, fields)
        if type(r["abi"]) is not int or r["abi"] != MODEL_ABI or r["kind"] != "learned":
            raise ValueError("incompatible learned model")
        normalized = dict(r)
        del normalized["abi"], normalized["kind"]
        normalized["contract"] = NumericContract.from_record(r["contract"])
        return cls(**normalized)
