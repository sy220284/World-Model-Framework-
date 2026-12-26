"""External structured observation interface for the independent predictive representation."""
from pathlib import Path
import json

from .runtime import _load_world
from .temporal import TemporalSpec, build_temporal_samples, build_temporal_contexts, validate_split_isolation
from .representation import RepresentationSpec, PredictiveRepresentation, fit_representation


def train_external(*, train_path, selection_path, source, features, targets, window, ahead,
                   epochs, latent_dim, seed, learning_rate, output, require_superiority=True):
    path = Path(output)
    if path.exists():
        raise FileExistsError("representation output already exists; choose a new path")
    train, selection = _load_world(train_path), _load_world(selection_path)
    if train.domain != selection.domain:
        raise ValueError("training and selection domains differ")
    if ({r.id for r in train.observations} & {r.id for r in selection.observations}
        or {r.episode for r in train.observations} & {r.episode for r in selection.observations}):
        raise ValueError("training and selection raw observation or episode identity overlaps")
    def columns(names):
        values=[]
        for name in names:
            if name not in train.schema or train.schema[name][0] != "number":
                raise ValueError("representation needs explicit numeric observation columns")
            values.append((name,train.schema[name][1]))
        return tuple(values)
    spec = TemporalSpec(train.domain,columns(features),columns(targets),window=window,ahead=ahead)
    def samples(world,role):
        mapping={o.episode:role for o in world.observations}
        return build_temporal_samples(world,spec,source=source,episode_roles=mapping,
                                      role=role,include_unlabelled=False)
    training=samples(train,"train")
    selecting=samples(selection,"validation")
    validate_split_isolation(training,selecting)
    fit=fit_representation(training,selecting,spec=RepresentationSpec.from_temporal(spec),
                           latent_dim=latent_dim,seed=seed,epochs=epochs,learning_rate=learning_rate,require_superiority=require_superiority)
    record={"temporal_spec":spec.to_record(),"fit":fit.to_record(),
            "data":{"source":source,"train_digest":train.digest(),"selection_digest":selection.digest(),
                    "training_observations":len(train.observations),"selection_observations":len(selection.observations)}}
    encoded=json.dumps(record,ensure_ascii=False,allow_nan=False,indent=2)
    with path.open("x",encoding="utf-8") as f:
        f.write(encoded+"\n")
    return record


def forecast_external(*, model_path, observations_path, source, at=None):
    record=json.loads(Path(model_path).read_text(encoding="utf-8"))
    spec=TemporalSpec.from_record(record["temporal_spec"])
    fit=record["fit"]
    if fit["status"] != "accepted" or fit["model"] is None:
        raise ValueError("representation was not accepted for prediction")
    model=PredictiveRepresentation.from_record(fit["model"])
    if model.spec != RepresentationSpec.from_temporal(spec):
        raise ValueError("temporal schema and representation contract differ")
    world=_load_world(observations_path)
    contexts=build_temporal_contexts(world,spec,source,at=at)
    rows=[]
    for c in contexts:
        result=model.predict_future(c.context,c.context_mask)
        rows.append({"episode":c.episode,"entity":c.entity,"anchor_time":c.anchor_time,
                     "history_ids":list(c.history_ids),"prediction":dict(zip((k for k,_ in spec.targets),result,strict=True)),
                     "latent":list(model.encode(c.context,c.context_mask))})
    return {"forecasts":rows,"ahead_observations":spec.ahead,
            "model_digest":model.semantic_digest(),
            "note":"Forecast index is relative observation count, not an inferred clock time or observed value."}
