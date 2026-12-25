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
    predict = sub.add_parser("predict", help="Predict without training from an active release")
    predict.add_argument("--store", required=True, type=Path)
    predict.add_argument("--release", required=True)
    predict.add_argument("--observations", required=True, type=Path)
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
                       context=args.context, budget=args.budget)
    elif args.command == "predict":
        from .runtime import predict
        result = predict(store=args.store, release_id=args.release,
                         observations_path=args.observations)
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
