"""Conservative capability-gap hypotheses for independent scalar-data research.

Only delayed feedback paired to issued learning predictions is accepted. Episodes
are the unit of support (many samples from one episode are not many independent
votes). The caller must supply truthful episode identities, roles, and declared
feature schemas. Without an episode, each event is assumed independent. These are
heuristic, explainable hypotheses, not statistical significance or causal proofs.
Missing values must be explicit ``None``; they are never interpreted as zero.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from types import MappingProxyType


# Saturation avoids infinite ratios for extremely small tolerances. It cannot
# change which side of the tolerance a finite residual falls on.
MAX_RATIO = 1e6
GAP_KINDS = frozenset({"systematic_bias", "persistent_change", "structural_pattern"})


def _id(value):
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > 256 or "\0" in value:
        raise ValueError("expected a nonempty, bounded identifier")
    return value


def _number(value, *, optional=False):
    if optional and value is None:
        return None
    if type(value) not in (int, float):
        raise ValueError("expected a finite scalar or explicitly unknown value")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError("scalar out of range") from exc
    if not math.isfinite(out) or (isinstance(value, int) and out != value):
        raise ValueError("scalar is non-finite or not exactly representable")
    return 0.0 if out == 0 else out


def _row(value):
    if not isinstance(value, Mapping) or not 1 <= len(value) <= 32:
        raise ValueError("expected 1–32 declared features")
    for key in value:
        _id(key)
    return MappingProxyType({key: _number(value[key], optional=True) for key in sorted(value)})


def _median(values):
    # Average halves rather than summing extremes before dividing.
    xs = sorted(values)
    n = len(xs)
    if not n:
        return None
    mid = n // 2
    return xs[mid] if n % 2 else xs[mid - 1] / 2 + xs[mid] / 2


def _fraction(flags):
    return sum(flags) / len(flags) if flags else 0.0


def _sign_tail(n, successes):
    """Conservative fair-sign reference score, not a sequential p-value."""
    if not n or successes <= n/2:
        return 1.0
    if n <= 128:
        return min(1.0, 2*sum(math.comb(n, i) for i in range(successes,n+1))/(2**n))
    return min(1.0, 2*math.exp(-2*(successes-n/2)**2/n))


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[start]] == values[order[stop]]:
            stop += 1
        rank = (start + 1 + stop) / 2
        for i in order[start:stop]:
            ranks[i] = rank
        start = stop
    return ranks


def _rank_correlation(xs, ys):
    rx, ry = _ranks(xs), _ranks(ys)
    mid = (len(rx) + 1) / 2
    a, b = [x-mid for x in rx], [y-mid for y in ry]
    norm = math.hypot(*a) * math.hypot(*b)
    return math.fsum(x*y for x,y in zip(a,b,strict=True)) / norm if norm else None


@dataclass(frozen=True)
class LearningPrediction:
    """Duck-compatible with birth.Prediction; unknown values remain explicit."""
    event_id: str
    context: str
    row: Mapping
    prediction: float | None
    model_id: str | None = None


@dataclass(frozen=True)
class _Feedback:
    seq: int
    event: LearningPrediction
    episode: str
    target: float | None
    residual: float | None
    ratio: float | None
    saturated: bool = False


@dataclass
class _Stream:
    observations: list = field(default_factory=list)
    gap: str | None = None
    updates: int = 0
    # A completed recovery begins a fresh incident-detection segment; otherwise
    # old residuals in the retained window can repeatedly reopen a resolved gap.
    boundary: int = 0


class GapDetector:
    """Bounded training-feedback classifier with stable per-stream incidents.

    ``predict`` issues an event; ``register`` accepts an already-issued compatible
    birth.Prediction; ``observe`` consumes its delayed target exactly once. A None
    feedback explicitly closes the event as unknown; leave it pending if a target
    is simply delayed. Completed observations are ordered by issue sequence, not
    arrival time. Old IDs remain reserved until this bounded session ends.

    Error is normalized by abs_tol + rel_tol * max(abs(prediction), abs(target)).
    Opening requires min_samples usable pairs and min_episodes independent groups.
    Per-episode robust medians and multiple independent support conditions veto
    isolated outliers and mixed errors. A conservative fair-sign reference score
    and growing feature-search support floor reduce incidental patterns; they do not
    constitute sequentially corrected statistical tests. A feature pattern requires a signed monotone
    rank relationship with a meaningful error change across two training halves;
    it is still a research hypothesis, not a demonstrated new capability.
    """

    def __init__(self, *, abs_tol=0.1, rel_tol=0.0, min_samples=8, min_episodes=4,
                 window=32, max_events=4096, max_contexts=64, support_fraction=0.8,
                 max_unknown_fraction=0.25, recovery_episodes=4, pattern_corr=0.85,
                 support_tail=0.01):
        self.abs_tol, self.rel_tol = _number(abs_tol), _number(rel_tol)
        self.support = _number(support_fraction)
        self.max_unknown = _number(max_unknown_fraction)
        self.pattern_corr = _number(pattern_corr)
        self.support_tail = _number(support_tail)
        limits = (min_samples, min_episodes, window, max_events, max_contexts, recovery_episodes)
        if (any(type(v) is not int for v in limits) or not 2 <= min_episodes <= min_samples <= window <= 4096
                or not min_samples <= max_events <= 1_000_000 or not 1 <= max_contexts <= 4096
                or not 2 <= recovery_episodes <= window or not self.abs_tol > 0
                or not 0 <= self.rel_tol <= 1 or not .5 < self.support <= 1
                or not 0 <= self.max_unknown <= .5 or not .5 < self.pattern_corr <= 1
                or not 0 < self.support_tail <= .5):
            raise ValueError("invalid gap detection thresholds or capacity")
        self.min_samples, self.min_episodes, self.window = min_samples, min_episodes, window
        self.max_events, self.max_contexts = max_events, max_contexts
        self.recovery_episodes = recovery_episodes
        self._streams, self._seen, self._pending = {}, set(), {}

    def predict(self, event_id, context, row, prediction, *, model_id=None,
                role="learning", episode=None):
        """Issue one prediction before learning feedback arrives."""
        proposed = LearningPrediction(event_id, context, row, prediction, model_id)
        return self.register(proposed, role=role, episode=episode)

    def register(self, prediction, *, role="learning", episode=None):
        """Pair an external birth.Prediction with its identity/episode before feedback."""
        if role not in ("train", "learning"):
            raise ValueError("gap detection accepts learning feedback only")
        if not all(hasattr(prediction, key)
                   for key in ("event_id", "context", "row", "prediction", "model_id")):
            raise ValueError("expected an issued prediction record")
        model = prediction.model_id
        record = LearningPrediction(_id(prediction.event_id), _id(prediction.context),
                                    _row(prediction.row), _number(prediction.prediction, optional=True),
                                    None if model is None else _id(model))
        episode = record.event_id if episode is None else _id(episode)
        key = (record.context, record.model_id, tuple(record.row))
        if record.event_id in self._seen:
            raise ValueError("prediction event already issued")
        if len(self._seen) >= self.max_events:
            raise ValueError("session event capacity exhausted; no IDs were recycled")
        if key not in self._streams and len(self._streams) >= self.max_contexts:
            raise ValueError("context/model/schema capacity exhausted")
        self._streams.setdefault(key, _Stream())
        self._seen.add(record.event_id)
        self._pending[record.event_id] = (len(self._seen), record, episode, key)
        return record

    def observe(self, event_id, target):
        """Consume one paired label. Invalid numerical feedback leaves it pending."""
        if event_id not in self._pending:
            raise ValueError("unknown or already observed prediction event")
        seq, prediction, episode, key = self._pending[event_id]
        target = _number(target, optional=True)
        residual = ratio = None
        saturated = False
        if target is not None and prediction.prediction is not None and all(v is not None for v in prediction.row.values()):
            residual = target - prediction.prediction
            if not math.isfinite(residual):
                raise ValueError("residual overflows finite scalar representation")
            scale = max(abs(target), abs(prediction.prediction))
            tolerance = self.abs_tol + self.rel_tol * scale
            # Some finite inputs can overflow when computing the tolerance sum.
            # In that case divide each term by the commonly shared magnitude.
            if math.isfinite(tolerance):
                ratio = residual / tolerance
            else:
                ratio = (residual / scale) / (self.abs_tol / scale + self.rel_tol)
            if abs(ratio) > MAX_RATIO:
                ratio, saturated = math.copysign(MAX_RATIO, ratio), True
        del self._pending[event_id]
        feedback = _Feedback(seq, prediction, episode, target, residual, ratio, saturated)
        stream = self._streams[key]
        stream.observations.append(feedback)
        stream.observations.sort(key=lambda row: row.seq)
        del stream.observations[:-self.window]
        return self._assess(key, stream, feedback)

    def _groups(self, observations):
        grouped = {}
        for record in observations:
            grouped.setdefault(record.episode, []).append(record)
        groups = []
        for episode, records in grouped.items():
            known = [r for r in records if r.ratio is not None]
            if not known:
                # Keep fully unknown episodes in order, for recovery checks.
                groups.append({"episode": episode, "records": [], "complete": False,
                               "first": records[0].seq, "last":records[-1].seq, "clean":False})
                continue
            groups.append({"episode": episode, "records": known, "complete": len(known)==len(records),
                           "first": records[0].seq, "last": records[-1].seq,
                           "clean": len(known)==len(records) and all(abs(r.ratio)<=1 for r in known),
                           "signed": _median([r.ratio for r in known]),
                           "absolute": _median([abs(r.ratio) for r in known]),
                           "features": {k:_median([r.event.row[k] for r in known])
                                        for k in known[0].event.row}})
        # A late measurement from an older episode is still part of that episode;
        # for temporal comparisons its last issued event determines recency.
        return sorted(groups, key=lambda g:g["last"])

    def _sign(self, groups, *, reference_score=True):
        pos = sum(g["signed"] > 1 for g in groups)
        neg = sum(g["signed"] < -1 for g in groups)
        sign = 1 if pos > neg else -1
        votes = max(pos, neg)
        rate = votes/len(groups) if groups else 0.0
        tail = _sign_tail(len(groups), votes)
        enough = rate >= self.support and (not reference_score or tail <= self.support_tail)
        return (sign if enough else 0), rate, tail

    def _change(self, groups):
        if len(groups) < 2 * self.min_episodes:
            return None
        # Compare independent episode medians in an ordered past/recent split.
        # Entirely unknown/incomplete episodes cannot establish a regime change.
        # A quiet-to-error transition needs repeated independent errors after a
        # quiet history. Sign flips among already-large errors require stronger
        # evidence in both regimes to avoid treating random streaks as changes.
        def assess(older, recent, quiet_only):
            if (not all(g["complete"] for g in recent) or
                    max(g["last"] for g in older)>=min(g["first"] for g in recent)):
                return None
            new_sign, new_support, new_tail = self._sign(recent,reference_score=not quiet_only)
            before_sign, before_support, before_tail = self._sign(older)
            before_clean = _fraction([g["absolute"] <= 1 for g in older])
            if new_sign and (before_clean>=self.support if quiet_only else before_sign == -new_sign):
                return {"prior_episodes":len(older), "recent_episodes":len(recent),
                        "prior_within_rate":before_clean, "prior_sign":before_sign,
                        "prior_sign_support":before_support, "prior_sign_tail":before_tail,
                        "recent_sign":new_sign, "recent_sign_support":new_support,
                        "recent_sign_tail":new_tail}
            return None
        a = self.min_episodes
        quiet = assess(groups[:-a], groups[-a:], True)
        b = max(a,8)
        if quiet is not None or len(groups)<2*b:
            return quiet
        return assess(groups[:-b],groups[-b:],False)

    def _pattern_min(self, feature_count):
        # Searching more feature relationships requires a larger replicated
        # sample. This is a prospective guardrail, not significance correction.
        return 2 * max(self.min_episodes, 4 + math.ceil(math.log2(feature_count)))

    def _pattern(self, groups):
        if not groups or len(groups) < self._pattern_min(len(groups[0]["features"])):
            return None
        mid = len(groups)//2
        halves = (groups[:mid], groups[mid:])
        if not all(_fraction([g["absolute"] > 1 for g in half]) >= self.support for half in halves):
            return None
        best = None
        for feature in groups[0]["features"]:
            correlations, effects = [], []
            for half in halves:
                ordered = sorted(half, key=lambda g: g["features"][feature])
                xs = [g["features"][feature] for g in ordered]
                ys = [g["signed"] for g in ordered]
                corr = _rank_correlation(xs, ys)
                n = len(xs)//2
                effect = _median(ys[-n:]) - _median(ys[:n])
                if corr is None or abs(corr) < self.pattern_corr or abs(effect) < 2 or corr*effect <= 0:
                    break
                correlations.append(corr)
                effects.append(effect)
            if len(correlations) == 2 and correlations[0]*correlations[1] > 0:
                score = min(abs(c) for c in correlations)
                if best is None or score > best[0]:
                    best = score, {"feature":feature, "correlation_first":correlations[0],
                                   "correlation_second":correlations[1], "effect_first":effects[0],
                                   "effect_second":effects[1]}
        return None if best is None else best[1]

    def _assess(self, key, stream, feedback):
        observations = [r for r in stream.observations if r.seq >= stream.boundary]
        known = [r for r in observations if r.ratio is not None]
        all_groups = self._groups(observations)
        groups = [g for g in all_groups if g["records"]]
        unknown = len(observations) - len(known)
        sign, sign_support, sign_tail = self._sign(groups)
        outside = _fraction([g["absolute"] > 1 for g in groups])
        median_ratio = _median([g["signed"] for g in groups])
        evidence = {"paired":len(observations), "usable":len(known), "unknown":unknown,
                    "episodes":len(groups), "episode_outside_rate":outside,
                    "episode_sign_support":sign_support, "bias_sign":sign,
                    "sign_tail":sign_tail, "pattern_required_episodes":self._pattern_min(len(key[2])),
                    "median_signed_ratio":median_ratio,
                    "median_abs_error":_median([abs(r.residual) for r in known]),
                    "median_abs_deviation_ratio":_median([abs(g["signed"]-median_ratio) for g in groups]),
                    "saturated":sum(r.saturated for r in known),
                    "thresholds":{"absolute":self.abs_tol, "relative":self.rel_tol,
                                  "min_samples":self.min_samples, "min_episodes":self.min_episodes,
                                  "support_fraction":self.support, "max_unknown_fraction":self.max_unknown,
                                  "recovery_episodes":self.recovery_episodes, "pattern_corr":self.pattern_corr,
                                  "support_tail":self.support_tail,
                                  "window":self.window}}
        # Recovered means complete recent episodes, not the number of individual
        # low-error observations, so one repeated measurement cannot clear a gap.
        recent = all_groups[-self.recovery_episodes:]
        recovered = (len(recent)==self.recovery_episodes and all(g["clean"] for g in recent)
                     and feedback.ratio is not None and abs(feedback.ratio)<=1)
        evidence["recovery_support"] = sum(g["clean"] for g in recent)
        evidence["confidence"] = "insufficient"
        candidate_data = known
        if feedback not in observations:
            classification, reason = "unknown", "late_feedback_outside_current_detection_window"
        elif feedback.ratio is None or _fraction([r.ratio is None for r in observations]) > self.max_unknown:
            classification, reason = "unknown", "missing_feature_prediction_or_target_or_too_many_unknowns"
        elif (len(known)<self.min_samples or len(groups)<self.min_episodes) and not (stream.boundary and recovered):
            classification, reason = "insufficient", "not_enough_usable_pairs_or_independent_episodes"
        elif recovered:
            classification, reason = "within_tolerance", "recent_independent_episodes_within_tolerance"
            evidence["confidence"] = "adequate_support"
        elif (changed := self._change(groups)) is not None:
            classification, reason = "persistent_change", "recent_residual_regime_differs_from_earlier_episodes"
            evidence["change"] = changed
            selected = {g["episode"] for g in groups[-changed["recent_episodes"]:]}
            candidate_data = [r for r in known if r.episode in selected]
        elif sign:
            classification, reason = "systematic_bias", "repeated_signed_errors_across_independent_episodes"
        elif (pattern := self._pattern(groups)) is not None:
            classification, reason = "structural_pattern", "same_feature_residual_relation_in_two_training_halves"
            evidence["pattern"] = pattern
        elif sign_support >= self.support and sign_tail > self.support_tail:
            classification, reason = "insufficient", "same_sign_but_weak_independent_support"
        elif outside <= 1-self.support:
            classification, reason = "within_tolerance", "majority_of_independent_episodes_within_tolerance"
            evidence["confidence"] = "adequate_support"
        else:
            classification, reason = "unstable_noise", "mixed_or_inconsistent_residuals_no_supported_structure"
        evidence["reason"] = reason
        action = "wait"
        gap_id = stream.gap
        if classification in GAP_KINDS:
            evidence["confidence"] = "adequate_support"
            if gap_id is None:
                raw = json.dumps([key, feedback.event.event_id], ensure_ascii=False, separators=(",",":"))
                gap_id = sha256(raw.encode("utf-8")).hexdigest()
                stream.gap, stream.updates = gap_id, 0
                action = "open"
            else:
                stream.updates += 1
                action = "update"
        elif classification == "within_tolerance":
            if gap_id is None:
                action = "none"
            elif recovered:
                action = "resolve"
                stream.gap = None
                stream.updates = 0
                stream.boundary = min(g["first"] for g in recent)
            else:
                evidence["reason"] = "wait_for_complete_recovery_episodes"
        result = {"context":key[0], "model_id":key[1], "features":list(key[2]),
                  "classification":classification, "action":action, "gap_id":gap_id,
                  "updates":stream.updates, "evidence":evidence,
                  "event_ids":[], "episodes":[], "rows":[], "targets":[], "residuals":[]}
        if action in ("open", "update"):
            result.update(event_ids=[r.event.event_id for r in candidate_data],
                          episodes=[r.episode for r in candidate_data],
                          rows=[dict(r.event.row) for r in candidate_data],
                          targets=[r.target for r in candidate_data],
                          residuals=[r.residual for r in candidate_data])
        return result

    def status(self):
        return {"issued":len(self._seen), "pending":len(self._pending),
                "streams":len(self._streams), "retained":sum(len(s.observations) for s in self._streams.values()),
                "active_gaps":sum(s.gap is not None for s in self._streams.values()),
                "max_events":self.max_events, "max_contexts":self.max_contexts,
                "window_per_stream":self.window}
