"""Command-line entry point for the independent research core."""
import argparse
import json
import hashlib
import platform
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="python -m ywm_research",
        description="Independent world representation and capability research")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("demo", "Observe inventory data, discover a gap, validate and persist a capability"),
        ("status", "Inspect the persistent research capability ledger"),
    ):
        cmd = sub.add_parser(name, help=description)
        cmd.add_argument("--store", required=True, type=Path)
    learn = sub.add_parser("learn", help="Learn one capability from disjoint structured data")
    for arg in ("store", "train", "validation"):
        learn.add_argument("--"+arg, required=True, type=Path)
    for arg in ("source", "context", "target"):
        learn.add_argument("--"+arg, required=True)
    learn.add_argument("--features", required=True, nargs="+")
    learn.add_argument("--budget", type=int, default=100)
    learn.add_argument("--schedule", choices=("fixed", "adaptive"), default="fixed")
    predict = sub.add_parser("predict", help="Predict without training from an active release")
    predict.add_argument("--store", required=True, type=Path)
    predict.add_argument("--release", required=True)
    predict.add_argument("--observations", required=True, type=Path)
    route = sub.add_parser("route", help="Train and select a mixed prediction backend on disjoint data")
    route.add_argument("--train", required=True, type=Path)
    route.add_argument("--selection", required=True, type=Path)
    route.add_argument("--features", required=True, nargs="+")
    route.add_argument("--target", required=True)
    route.add_argument("--budget", type=int, default=100)
    route.add_argument("--max-mse", type=float, required=True)
    route.add_argument("--max-abs-error", type=float, required=True)
    route.add_argument("--expected-predictions", type=int, default=100)
    route.add_argument("--max-inference-seconds-per-row", type=float)
    route.add_argument("--strategy", choices=("eager","staged"), default="eager")
    route.add_argument("--symbolic-schedule", choices=("fixed","adaptive"), default="fixed")
    route.add_argument("--output", required=True, type=Path)
    route_predict = sub.add_parser("route-predict", help="Use a frozen routing model without retraining")
    route_predict.add_argument("--model", required=True, type=Path)
    route_predict.add_argument("--observations", required=True, type=Path)
    diagnose = sub.add_parser("diagnose", help="Classify paired learning-feedback residuals")
    diagnose.add_argument("--feedback", required=True, type=Path)
    diagnose.add_argument("--abs-tol", required=True, type=float)
    representation = sub.add_parser("train-representation", help="Learn a predictive representation from disjoint temporal observations")
    for argument in ("train","selection","output"):
        representation.add_argument("--"+argument, required=True, type=Path)
    representation.add_argument("--source",required=True)
    representation.add_argument("--features",required=True,nargs="+")
    representation.add_argument("--targets",required=True,nargs="+")
    representation.add_argument("--window",type=int,default=3)
    representation.add_argument("--ahead",type=int,default=1)
    representation.add_argument("--epochs",type=int,default=250)
    representation.add_argument("--latent-dim",type=int,default=2)
    representation.add_argument("--seed",type=int,default=0)
    representation.add_argument("--learning-rate",type=float,default=.04)
    future = sub.add_parser("predict-future", help="Forecast from a frozen representation using past observations only")
    future.add_argument("--model",required=True,type=Path)
    future.add_argument("--observations",required=True,type=Path)
    future.add_argument("--source",required=True)
    future.add_argument("--at",type=int)
    representation_demo = sub.add_parser("representation-demo", help="Compare predictive representations and last-visible forecasts on public data")
    representation_demo.add_argument("--domain", choices=("both","inventory","knowledge"), default="both")
    representation_demo.add_argument("--seed",type=int,default=17)
    representation_demo.add_argument("--epochs",type=int,default=200)
    representation_demo.add_argument("--latent-dim",type=int,default=2)
    representation_demo.add_argument("--include-world",action="store_true")
    exp = sub.add_parser("experiment", help="Run the paired independent research experiment")
    exp.add_argument("--seed", type=int, default=17)
    exp.add_argument("--generations", type=int, default=5)
    exp.add_argument("--budget", type=int, default=100)
    exp.add_argument("--repeats", type=int, default=1)
    exp.add_argument("--revision", help="optional source revision label")
    exp.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "demo":
        from .runtime import demo
        result = demo(args.store)
    elif args.command == "status":
        from .runtime import status
        result = status(args.store)
    elif args.command == "learn":
        from .runtime import learn
        result = learn(store=args.store, train_path=args.train, validation_path=args.validation,
                       features=args.features, target=args.target, source=args.source,
                       context=args.context, budget=args.budget, schedule=args.schedule)
    elif args.command == "predict":
        from .runtime import predict
        result = predict(store=args.store, release_id=args.release,
                         observations_path=args.observations)
    elif args.command == "route":
        if args.output.exists():
            raise FileExistsError("route output already exists; choose a new path")
        from .routing import fit_route, RoutingCriteria
        from .runtime import _load_world
        decision = fit_route(_load_world(args.train), _load_world(args.selection),
                             args.features, args.target, symbolic_budget=args.budget,
                             criteria=RoutingCriteria(args.max_mse,args.max_abs_error,
                                                      expected_predictions=args.expected_predictions,
                                                      max_inference_seconds_per_row=args.max_inference_seconds_per_row),
                             strategy=args.strategy, symbolic_schedule=args.symbolic_schedule)
        result = decision.to_record()
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(result, output, ensure_ascii=False, allow_nan=False, indent=2)
            output.write("\n")
    elif args.command == "route-predict":
        from .routing import Route
        from .runtime import _load_world
        decision = Route.from_record(json.loads(args.model.read_text(encoding="utf-8")))
        result = {"predictions": decision.predict_world(_load_world(args.observations))}
    elif args.command == "diagnose":
        from .runtime import diagnose_feedback
        result = diagnose_feedback(args.feedback, abs_tol=args.abs_tol)
    elif args.command == "train-representation":
        from .representation_cli import train_external
        result = train_external(train_path=args.train,selection_path=args.selection,source=args.source,
                                features=args.features,targets=args.targets,window=args.window,ahead=args.ahead,
                                epochs=args.epochs,latent_dim=args.latent_dim,seed=args.seed,
                                learning_rate=args.learning_rate,output=args.output)
    elif args.command == "predict-future":
        from .representation_cli import forecast_external
        result = forecast_external(model_path=args.model,observations_path=args.observations,
                                   source=args.source,at=args.at)
    elif args.command == "representation-demo":
        from .representation_demo import run_demo
        result = run_demo(domain=args.domain,seed=args.seed,epochs=args.epochs,
                          latent_dim=args.latent_dim,include_world=args.include_world)
    else:
        from .experiment import run_default
        result = run_default(seed=args.seed, generations=args.generations, budget=args.budget,
                             repeats=args.repeats)
        result["environment"] = {
            "python": sys.version, "platform": platform.platform(),
            "revision_label": args.revision,
            "source_sha256": hashlib.sha256(b"".join(
                p.name.encode() + b"\0" + p.read_bytes()
                for p in sorted(Path(__file__).parent.glob("*.py"))
            )).hexdigest(),
        }
    encoded = json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
    if args.command == "experiment" and args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
