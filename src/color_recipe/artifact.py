"""Versioned model artifacts using JSON metadata and a weights-only state dict."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import __version__
from .config import AppConfig
from .model import EndToEndRecipeTransformer, ModelDimensions
from .preprocessing import Preprocessor
from .trainer import TrainResult, choose_device


SCHEMA_VERSION = 1


@dataclass(frozen=True)
class LoadedArtifact:
    model: EndToEndRecipeTransformer
    config: AppConfig
    preprocessor: Preprocessor
    metadata: dict[str, Any]
    path: Path


def _file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_dimensions(config: AppConfig, preprocessor: Preprocessor) -> ModelDimensions:
    if tuple(channel.name for channel in config.data.recipe_channels) != preprocessor.recipe_names:
        raise ValueError("Recipe channel order differs between config and preprocessor.")
    configured_max = np.asarray(
        [channel.max_amount for channel in config.data.recipe_channels], dtype=np.float32
    )
    if not np.allclose(configured_max, preprocessor.recipe_max):
        raise ValueError("Recipe maxima differ between config and preprocessor.")
    return ModelDimensions(
        wavelengths_nm=config.data.wavelengths_nm,
        num_recipe_channels=len(config.data.recipe_channels),
        num_numeric_context=len(config.data.numeric_context_columns),
        categorical_cardinalities=preprocessor.categorical_cardinalities,
    )


def save_artifact(
    directory: str | Path,
    *,
    model: EndToEndRecipeTransformer,
    config: AppConfig,
    preprocessor: Preprocessor,
    result: TrainResult,
    data_fingerprint: str | None = None,
    evaluation: dict[str, Any] | None = None,
) -> Path:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    config_path = target / "config.json"
    preprocessor_path = target / "preprocessor.json"
    weights_path = target / "model.pt"
    training_path = target / "training.json"
    evaluation_path = target / "evaluation.json"

    config.save(config_path)
    preprocessor.save(preprocessor_path)
    torch.save(model.state_dict(), weights_path)
    with training_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "best_epoch": result.best_epoch,
                "best_validation_metrics": result.best_validation_metrics,
                "training_device": result.device,
                "history": list(result.history),
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
        handle.write("\n")
    if evaluation is not None:
        with evaluation_path.open("w", encoding="utf-8") as handle:
            json.dump(evaluation, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    files = {
        "config.json": _file_hash(config_path),
        "preprocessor.json": _file_hash(preprocessor_path),
        "model.pt": _file_hash(weights_path),
        "training.json": _file_hash(training_path),
    }
    if evaluation is not None:
        files["evaluation.json"] = _file_hash(evaluation_path)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "package_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "data_fingerprint": data_fingerprint,
        "files": files,
    }
    with (target / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return target


def load_artifact(
    directory: str | Path,
    *,
    device: str = "auto",
    verify_hashes: bool = True,
) -> LoadedArtifact:
    source = Path(directory)
    with (source / "metadata.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported artifact schema: {metadata.get('schema_version')!r}"
        )
    if verify_hashes:
        for filename, expected in metadata.get("files", {}).items():
            actual = _file_hash(source / filename)
            if actual != expected:
                raise ValueError(f"Artifact checksum failed for {filename}.")

    config = AppConfig.load(source / "config.json")
    preprocessor = Preprocessor.load(source / "preprocessor.json")
    dimensions = build_dimensions(config, preprocessor)
    model = EndToEndRecipeTransformer(dimensions, config.model)
    selected_device = choose_device(device)
    state = torch.load(
        source / "model.pt", map_location=selected_device, weights_only=True
    )
    model.load_state_dict(state)
    model.to(selected_device)
    model.eval()
    return LoadedArtifact(
        model=model,
        config=config,
        preprocessor=preprocessor,
        metadata=metadata,
        path=source,
    )


def fingerprint_file(path: str | Path) -> str:
    return _file_hash(Path(path))
