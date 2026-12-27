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
        description="Independent capability learning with fixed-symbolic defaults; "
                    "mixed prediction and representation studies are opt-in research")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("demo", "Observe inventory, validate and reuse fixed-symbolic capabilities"),
        ("status", "Inspect the persistent research capability ledger"),
    ):
        cmd = sub.add_parser(name, help=description)
        cmd.add_argument("--store", required=True, type=Path)
        if name == "demo":
            cmd.add_argument("--compare-backends", action="store_true",
                             help="Opt-in research: retrain the small learned comparator; "
                                  "never changes the published symbolic model")
    learn = sub.add_parser("learn", help="Learn one capability from disjoint structured data")
    for arg in ("store", "train", "validation"):
        learn.add_argument("--"+arg, required=True, type=Path)
    for arg in ("source", "context", "target"):
        learn.add_argument("--"+arg, required=True)
    learn.add_argument("--features", required=True, nargs="+")
    learn.add_argument("--budget", type=int, default=100)
    learn.add_argument("--growth-budget",type=int,default=0,
                       help="Extra residual graph trials after deep training failure (0..512)")
    learn.add_argument("--reuse",action="store_true",help="Try explicitly compatible validated capabilities within the fixed search budget")
    learn.add_argument("--reuse-bindings",type=Path,help="JSON array of declared source/target semantic bindings; requires --reuse")
    from .birth import DEFAULT_SCHEDULE, SYMBOLIC_SCHEDULES
    from .runtime import LEARN_SCHEDULES
    from .world import SixStage
    learn.add_argument("--stage", choices=tuple(stage.value for stage in SixStage),
                       help="Explicit semantic stage for the independently validated numeric release")
    learn.add_argument("--schedule", choices=LEARN_SCHEDULES, default=DEFAULT_SCHEDULE,
                       help="Default: %(default)s. Other schedules are opt-in research.")
    predict = sub.add_parser("predict", help="Predict without training from an active release")
    predict.add_argument("--store", required=True, type=Path)
    predict.add_argument("--release", required=True)
    predict.add_argument("--observations", required=True, type=Path)
    stage_run = sub.add_parser("stage-run", help="Execute an explicitly ordered offline numeric stage plan")
    for name in ("store","plan","observations"):
        stage_run.add_argument("--"+name,required=True,type=Path)
    stage_run.add_argument("--output",type=Path)
    feedback = sub.add_parser("stage-feedback", help="Bind observed learning outcomes to a completed stage run and prepare retraining")
    for name in ("store","plan","observations","receipt","outcomes"):
        feedback.add_argument("--"+name,required=True,type=Path)
    feedback.add_argument("--source",required=True)
    feedback.add_argument("--context",required=True)
    feedback.add_argument("--stage",choices=tuple(stage.value for stage in SixStage),required=True)
    feedback.add_argument("--role",choices=("learning","train"),required=True,help="Declare newly observed learning data, never validation or blind data")
    feedback.add_argument("--abs-tol",type=float,default=.1)
    feedback.add_argument("--train-output",type=Path)
    task_learn=sub.add_parser("stage-task-learn",help="Learn a versioned offline task from independent fact/outcome worlds and exact producer receipts")
    for name in ("store","step","train-query","train-outcomes","validation-query","validation-outcomes"):
        task_learn.add_argument("--"+name,required=True,type=Path)
    for name in ("producer-plan","train-receipt","validation-receipt"):
        task_learn.add_argument("--"+name,type=Path)
    task_learn.add_argument("--source",required=True)
    task_learn.add_argument("--budget",type=int,default=100)
    task_suggest=sub.add_parser("stage-suggest",help="Read-only shortest structurally compatible verified task plan; no prediction")
    for name in ("store","goal","observations"):
        task_suggest.add_argument("--"+name,required=True,type=Path)
    task_suggest.add_argument("--output",type=Path,help="Write a release-pinned stage plan for stage-run without overwriting")
    route = sub.add_parser("route", help="Opt-in research: train and compare mixed prediction backends on disjoint data",
                           description="Experimental model comparison, not the default capability learning path.")
    route.add_argument("--train", required=True, type=Path)
    route.add_argument("--selection", required=True, type=Path)
    route.add_argument("--features", required=True, nargs="+")
    route.add_argument("--target", required=True)
    route.add_argument("--budget", type=int, default=100)
    route.add_argument("--max-mse", type=float, required=True)
    route.add_argument("--max-abs-error", type=float, required=True)
    route.add_argument("--expected-predictions", type=int, default=100)
    route.add_argument("--max-inference-seconds-per-row", type=float)
    route.add_argument("--strategy", choices=("eager","staged"), default="eager",
                       help="Research comparison: eager trains both; staged may skip the learned backend")
    route.add_argument("--symbolic-schedule", choices=SYMBOLIC_SCHEDULES, default=DEFAULT_SCHEDULE,
                       help="Fixed symbolic search unless explicitly studying adaptive scheduling")
    route.add_argument("--output", required=True, type=Path)
    route_predict = sub.add_parser("route-predict", help="Use an existing frozen experimental routing model; no retraining")
    route_predict.add_argument("--model", required=True, type=Path)
    route_predict.add_argument("--observations", required=True, type=Path)
    diagnose = sub.add_parser("diagnose", help="Classify paired learning-feedback residuals")
    diagnose.add_argument("--feedback", required=True, type=Path)
    diagnose.add_argument("--abs-tol", required=True, type=float)
    representation = sub.add_parser("train-representation", help="Opt-in research: train a predictive representation on disjoint temporal observations",
                                    description="Experimental learned representation; independent net benefit is not established.")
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
    future = sub.add_parser("predict-future", help="Use an existing frozen representation for past-only forecasting; no retraining")
    future.add_argument("--model",required=True,type=Path)
    future.add_argument("--observations",required=True,type=Path)
    future.add_argument("--source",required=True)
    future.add_argument("--at",type=int)
    representation_demo = sub.add_parser("representation-demo", help="Opt-in research: compare temporal representations and last-visible forecasts on public data",
                                         description="Public development comparison, not a default predictor.")
    representation_demo.add_argument("--domain", choices=("both","inventory","knowledge"), default="both")
    representation_demo.add_argument("--seed",type=int,default=17)
    representation_demo.add_argument("--epochs",type=int,default=200)
    representation_demo.add_argument("--latent-dim",type=int,default=2)
    representation_demo.add_argument("--include-world",action="store_true")
    paired = sub.add_parser("discover-interventions", help="Study paired offline simulator responses")
    for split in ("train","validation","final"):
        paired.add_argument("--"+split,type=Path,required=True)
    paired.add_argument("--grow",action="store_true",help="Try up to two nonlinear response terms")
    paired.add_argument("--single-only",action="store_true")
    relations = sub.add_parser("discover-relations", help="Find next-step fields and equal-unit contrasts")
    for split in ("train","validation","final"):
        relations.add_argument("--"+split,type=Path,required=True)
    for command in (paired, relations):
        command.add_argument("--max-horizon",type=int,choices=range(1,9),default=1)
    relations.add_argument("--budget",type=int,default=96,help="Candidate limit per relation")
    growth = sub.add_parser("growth-demo", help="Public bounded capability abstraction and reuse experiment")
    growth.add_argument("--seed",type=int,default=17)
    growth.add_argument("--budget",type=int,default=128)
    growth.add_argument("--growth-budget",type=int,default=128)
    growth.add_argument("--max-generations",type=int,default=3)
    active = sub.add_parser("active-demo", help="Opt-in public research: compare bounded active selection with random learning")
    active.add_argument("--seeds",nargs="+",type=int,default=[17,18])
    active.add_argument("--budget",type=int,default=64)
    active.add_argument("--fit-budget",type=int,default=64)
    active.add_argument("--output",type=Path)
    exp = sub.add_parser("experiment", help="Opt-in research: reproduce the paired independent experiment",
                         description="Explicit reproducibility entry point; not a default production or prediction path.")
    exp.add_argument("--seed", type=int, default=17)
    exp.add_argument("--generations", type=int, default=5)
    exp.add_argument("--budget", type=int, default=100)
    exp.add_argument("--repeats", type=int, default=1)
    exp.add_argument("--revision", help="optional source revision label")
    exp.add_argument("--output", type=Path)
    representation.add_argument("--allow-weak-baseline", dest="require_superiority",
                                action="store_false", help="Historical experiments only: compare with the mean for admission")
    offline=sub.add_parser("publish-offline",help="Replay a relation or paired discovery and require independent new evidence")
    for arg in ("store","train","validation","final","fresh"):
        offline.add_argument("--"+arg,type=Path,required=True)
    offline.add_argument("--source",required=True)
    offline.add_argument("--context",required=True)
    offline.add_argument("--fields",nargs="+",required=True)
    offline.add_argument("--changed")
    offline.add_argument("--grow",action="store_true")
    offline.add_argument("--budget",type=int,default=96)
    recursive=sub.add_parser("recursive-advance",help="Replay and extend a pinned research generation")
    recursive.add_argument("--store",type=Path,required=True)
    recursive.add_argument("--request",type=Path,required=True)
    migrate=sub.add_parser("stage-migrate",help="Revalidate a blocked task against explicit producer replacements")
    for arg in ("store","train-query","train-outcomes","validation-query","validation-outcomes","replacements"):
        migrate.add_argument("--"+arg,type=Path,required=True)
    migrate.add_argument("--release",required=True)
    migrate.add_argument("--budget",type=int,default=100)
    args = parser.parse_args()
    if args.command == "demo":
        from .runtime import demo
        result = demo(args.store, compare_backends=args.compare_backends)
    elif args.command == "status":
        from .runtime import status
        result = status(args.store)
    elif args.command == "learn":
        from .runtime import learn
        bindings=json.loads(args.reuse_bindings.read_text(encoding="utf-8")) if args.reuse_bindings else []
        if not isinstance(bindings,list) or (args.reuse_bindings and not args.reuse):
            raise ValueError("reuse bindings require --reuse and a JSON array")
        result = learn(store=args.store, train_path=args.train, validation_path=args.validation,
                       features=args.features, target=args.target, source=args.source,
                       context=args.context, budget=args.budget, schedule=args.schedule, stage=args.stage,
                       reuse=args.reuse,reuse_bindings=bindings,growth_budget=args.growth_budget)
    elif args.command == "predict":
        from .runtime import predict
        result = predict(store=args.store, release_id=args.release,
                         observations_path=args.observations)
    elif args.command in ("stage-run","stage-feedback"):
        from .memory import Memory
        from .runtime import _load_world
        from .stage_runtime import StageStep, run_stages
        if not args.store.is_file():
            raise ValueError("research ledger does not exist")
        raw=json.loads(args.plan.read_text(encoding="utf-8"))
        world=_load_world(args.observations)
        if args.command == "stage-run":
            if args.output and args.output.exists():
                raise FileExistsError("choose a new receipt path")
            with Memory(args.store) as memory:
                result=run_stages(memory,raw,world)
            if args.output:
                with args.output.open("x",encoding="utf-8") as f:
                    json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
                    f.write("\n")
        else:
            from .stage_feedback import review_stage_feedback
            if not isinstance(raw,list):
                raise ValueError("legacy stage feedback requires an explicit JSON step array")
            steps=tuple(StageStep.from_record(item) for item in raw)
            if args.train_output and args.train_output.exists():
                raise FileExistsError("choose a new training output path")
            receipt=json.loads(args.receipt.read_text(encoding="utf-8"))
            with Memory(args.store) as memory:
                result=review_stage_feedback(memory,steps,world,receipt,_load_world(args.outcomes),
                    source=args.source,context=args.context,stage=args.stage,abs_tol=args.abs_tol,role=args.role)
            if args.train_output and result["training_count"]:
                with args.train_output.open("x",encoding="utf-8") as f:
                    f.write(result["training_jsonl"])
    elif args.command == "recursive-advance":
        from .recursive_store import advance
        result=advance(args.store,**json.loads(args.request.read_text(encoding="utf-8")))
    elif args.command == "publish-offline":
        from .runtime import _load_world
        from .offline_tasks import publish_offline
        from .memory import Memory
        with Memory(args.store) as memory:
            result=publish_offline(memory,*map(_load_world,(args.train,args.validation,args.final,args.fresh)),
                source=args.source,context=args.context,fields=args.fields,changed=args.changed,
                budget=args.budget,grow=args.grow)
    elif args.command == "stage-migrate":
        from .runtime import _load_world
        from .stage_tasks import revalidate_downstream
        from .memory import Memory
        with Memory(args.store) as memory:
            result=revalidate_downstream(memory,args.release,json.loads(args.replacements.read_text(encoding="utf-8")),
                *map(_load_world,(args.train_query,args.train_outcomes,args.validation_query,args.validation_outcomes)),
                budget=args.budget)
    elif args.command == "stage-task-learn":
        from .memory import Memory
        from .runtime import _load_world
        from .stage_runtime import StageStep
        from .stage_tasks import learn_stage_task
        def read_json(path):
            return json.loads(path.read_text(encoding="utf-8"))
        step=StageStep.from_record(read_json(args.step))
        supplied=(args.producer_plan,args.train_receipt,args.validation_receipt)
        if any(supplied) and not all(supplied):
            raise ValueError("derived task learning requires producer plan and both independent receipts")
        kwargs={}
        if all(supplied):
            kwargs={"producer_steps":read_json(args.producer_plan),
                    "train_receipt":read_json(args.train_receipt),
                    "validation_receipt":read_json(args.validation_receipt)}
        with Memory(args.store) as memory:
            result=learn_stage_task(memory,step,_load_world(args.train_query),_load_world(args.train_outcomes),
                _load_world(args.validation_query),_load_world(args.validation_outcomes),
                source=args.source,budget=args.budget,**kwargs)
    elif args.command == "stage-suggest":
        from .memory import Memory
        from .runtime import _load_world
        from .stage_tasks import TaskGoal,suggest_plan
        if not args.store.is_file():
            raise ValueError("research ledger does not exist")
        if args.output and args.output.exists():
            raise FileExistsError("choose a new plan path")
        goal=TaskGoal.from_record(json.loads(args.goal.read_text(encoding="utf-8")))
        with Memory(args.store) as memory:
            result=suggest_plan(memory,_load_world(args.observations),goal)
        if args.output and result["status"]=="ready":
            with args.output.open("x",encoding="utf-8") as f:
                json.dump(result["plan"],f,ensure_ascii=False,indent=2)
                f.write("\n")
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
                                learning_rate=args.learning_rate,output=args.output,require_superiority=args.require_superiority)
    elif args.command == "predict-future":
        from .representation_cli import forecast_external
        result = forecast_external(model_path=args.model,observations_path=args.observations,
                                   source=args.source,at=args.at)
    elif args.command == "representation-demo":
        from .representation_demo import run_demo
        result = run_demo(domain=args.domain,seed=args.seed,epochs=args.epochs,
                          latent_dim=args.latent_dim,include_world=args.include_world)
    elif args.command == "discover-interventions":
        from .interventions import discover_interventions
        from .runtime import _load_world
        result=discover_interventions(_load_world(args.train),_load_world(args.validation),
                                      _load_world(args.final),contrasts=not args.single_only,grow=args.grow,max_horizon=args.max_horizon)
    elif args.command == "discover-relations":
        from .relation_discovery import discover_relations
        from .runtime import _load_world
        result=discover_relations(_load_world(args.train),_load_world(args.validation),
                                  _load_world(args.final),budget=args.budget,max_horizon=args.max_horizon)
    elif args.command == "growth-demo":
        from .growth_demo import run_growth_demo
        result=run_growth_demo(seed=args.seed,budget=args.budget,growth_budget=args.growth_budget,
                               max_generations=args.max_generations)
    elif args.command == "active-demo":
        from .active_demo import run_active_demo
        if args.output and args.output.exists():
            raise FileExistsError("choose a new research report path")
        result=run_active_demo(seeds=tuple(args.seeds),budget=args.budget,fit_budget=args.fit_budget)
        if args.output:
            with args.output.open("x",encoding="utf-8") as f:
                json.dump(result,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
                f.write("\n")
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
