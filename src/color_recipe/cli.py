"""Command line interface for demo generation, training, and inference."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .artifact import (
    LoadedArtifact,
    build_dimensions,
    fingerprint_file,
    load_artifact,
    save_artifact,
)
from .config import AppConfig
from .data import TorchRecipeDataset, load_table, split_indices
from .demo import generate_demo
from .evaluate import evaluate_artifact
from .inference import iter_predictions
from .model import EndToEndRecipeTransformer
from .preprocessing import Preprocessor
from .trainer import train_model


def _json_dump(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _command_demo(args: argparse.Namespace) -> int:
    config_path, data_path = generate_demo(
        args.output, rows=args.rows, seed=args.seed
    )
    print(
        json.dumps(
            {"config": str(config_path), "data": str(data_path)},
            ensure_ascii=False,
        )
    )
    return 0


def _command_train(args: argparse.Namespace) -> int:
    config = AppConfig.load(args.config)
    training_overrides = {
        key: value
        for key, value in {
            "device": args.device,
            "epochs": args.epochs,
            "forward_pretrain_epochs": args.forward_pretrain_epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "num_workers": args.num_workers,
        }.items()
        if value is not None
    }
    if training_overrides:
        config = replace(
            config,
            training=replace(config.training, **training_overrides),
        )
    raw = load_table(
        args.data, config.data, require_recipes=True, require_split=True
    )
    train_indices = split_indices(raw, config.data.train_split)
    validation_indices = split_indices(raw, config.data.validation_split)
    preprocessor = Preprocessor.fit(raw, config.data, train_indices)
    prepared = preprocessor.transform(raw)
    train_dataset = TorchRecipeDataset(prepared.take(train_indices))
    validation_dataset = TorchRecipeDataset(prepared.take(validation_indices))

    dimensions = build_dimensions(config, preprocessor)
    model = EndToEndRecipeTransformer(dimensions, config.model)
    result = train_model(
        model,
        train_dataset,
        validation_dataset,
        config.training,
    )

    evaluation: dict[str, Any] | None = None
    if prepared.splits is not None and np.any(
        prepared.splits == config.data.test_split
    ):
        test_indices = split_indices(prepared, config.data.test_split)
        temporary = LoadedArtifact(
            model=model,
            config=config,
            preprocessor=preprocessor,
            metadata={},
            path=Path(args.output),
        )
        evaluation = evaluate_artifact(
            temporary,
            prepared.take(test_indices),
            batch_size=args.evaluation_batch_size or config.training.batch_size,
            include_colour_metrics=args.colour_metrics,
        )

    artifact_path = save_artifact(
        args.output,
        model=model,
        config=config,
        preprocessor=preprocessor,
        result=result,
        data_fingerprint=fingerprint_file(args.data),
        evaluation=evaluation,
    )
    summary = {
        "artifact": str(artifact_path),
        "best_epoch": result.best_epoch,
        "best_validation_metrics": result.best_validation_metrics,
        "test_metrics": evaluation,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _command_predict(args: argparse.Namespace) -> int:
    artifact = load_artifact(args.artifact, device=args.device)
    raw = load_table(
        args.input,
        artifact.config.data,
        require_recipes=False,
        require_split=False,
    )
    prepared = artifact.preprocessor.transform(raw)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for prediction in iter_predictions(
            artifact,
            prepared,
            batch_size=args.batch_size,
            top_k=args.top_k,
            presence_threshold=args.presence_threshold,
            batch_mass_kg=args.batch_mass_kg,
            include_colour_metrics=args.colour_metrics,
        ):
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            count += 1
    print(json.dumps({"output": str(output_path), "samples": count}))
    return 0


def _command_evaluate(args: argparse.Namespace) -> int:
    artifact = load_artifact(args.artifact, device=args.device)
    raw = load_table(
        args.data,
        artifact.config.data,
        require_recipes=True,
        require_split=True,
    )
    prepared = artifact.preprocessor.transform(raw)
    indices = split_indices(prepared, args.split)
    metrics = evaluate_artifact(
        artifact,
        prepared.take(indices),
        batch_size=args.batch_size,
        presence_threshold=args.presence_threshold,
        include_colour_metrics=args.colour_metrics,
    )
    if args.output:
        _json_dump(args.output, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


def _command_inspect(args: argparse.Namespace) -> int:
    artifact = load_artifact(
        args.artifact, device="cpu", verify_hashes=not args.skip_hash_check
    )
    summary = {
        "metadata": artifact.metadata,
        "wavelength_count": len(artifact.config.data.wavelengths_nm),
        "wavelength_range_nm": [
            artifact.config.data.wavelengths_nm[0],
            artifact.config.data.wavelengths_nm[-1],
        ],
        "recipe_channels": list(artifact.preprocessor.recipe_names),
        "recipe_unit": artifact.config.data.recipe_unit,
        "numeric_context": list(
            artifact.config.data.numeric_context_columns
        ),
        "categorical_context": list(
            artifact.config.data.categorical_context_columns
        ),
        "num_candidates": artifact.config.model.num_candidates,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="color-recipe",
        description="End-to-end spectral Transformer for colour recipes.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Generate synthetic data and config.")
    demo.add_argument("--output", required=True)
    demo.add_argument("--rows", type=int, default=5000)
    demo.add_argument("--seed", type=int, default=42)
    demo.set_defaults(handler=_command_demo)

    train = subparsers.add_parser("train", help="Train and save a model artifact.")
    train.add_argument("--config", required=True)
    train.add_argument("--data", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    train.add_argument("--epochs", type=int)
    train.add_argument("--forward-pretrain-epochs", type=int)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--learning-rate", type=float)
    train.add_argument("--num-workers", type=int)
    train.add_argument("--evaluation-batch-size", type=int)
    train.add_argument("--colour-metrics", action="store_true")
    train.set_defaults(handler=_command_train)

    predict = subparsers.add_parser("predict", help="Generate ranked recipe candidates.")
    predict.add_argument("--artifact", required=True)
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--device", default="auto")
    predict.add_argument("--batch-size", type=int, default=256)
    predict.add_argument("--top-k", type=int)
    predict.add_argument("--presence-threshold", type=float, default=0.5)
    predict.add_argument("--batch-mass-kg", type=float)
    predict.add_argument("--colour-metrics", action="store_true")
    predict.set_defaults(handler=_command_predict)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a labelled split.")
    evaluate.add_argument("--artifact", required=True)
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--split", default="test")
    evaluate.add_argument("--output")
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--batch-size", type=int, default=256)
    evaluate.add_argument("--presence-threshold", type=float, default=0.5)
    evaluate.add_argument("--colour-metrics", action="store_true")
    evaluate.set_defaults(handler=_command_evaluate)

    inspect = subparsers.add_parser("inspect", help="Inspect artifact metadata.")
    inspect.add_argument("--artifact", required=True)
    inspect.add_argument("--skip-hash-check", action="store_true")
    inspect.set_defaults(handler=_command_inspect)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
