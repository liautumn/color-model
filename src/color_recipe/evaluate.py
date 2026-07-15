"""Holdout evaluation in physical recipe units and spectral space."""

from __future__ import annotations

from typing import Any

import numpy as np

from .artifact import LoadedArtifact
from .data import PreparedTable
from .inference import iter_predictions


def _f1(predicted: np.ndarray, target: np.ndarray) -> float:
    true_positive = float(np.sum(predicted & target))
    false_positive = float(np.sum(predicted & ~target))
    false_negative = float(np.sum(~predicted & target))
    precision = true_positive / (true_positive + false_positive + 1e-12)
    recall = true_positive / (true_positive + false_negative + 1e-12)
    return 2.0 * precision * recall / (precision + recall + 1e-12)


def evaluate_artifact(
    artifact: LoadedArtifact,
    table: PreparedTable,
    *,
    batch_size: int = 256,
    presence_threshold: float = 0.5,
    include_colour_metrics: bool = False,
) -> dict[str, Any]:
    if table.recipes_normalized is None:
        raise ValueError("Evaluation data needs recipe targets.")
    true_amounts = artifact.preprocessor.recipe_to_amounts(
        table.recipes_normalized
    )
    selected_errors: list[float] = []
    oracle_errors: list[float] = []
    spectral_errors: list[float] = []
    presence_f1: list[float] = []
    channel_absolute_errors: list[np.ndarray] = []
    delta_e00: dict[str, list[float]] = {
        illuminant: []
        for illuminant in artifact.config.data.evaluation_illuminants
    }

    for index, prediction in enumerate(
        iter_predictions(
            artifact,
            table,
            batch_size=batch_size,
            top_k=artifact.config.model.num_candidates,
            presence_threshold=presence_threshold,
            include_colour_metrics=include_colour_metrics,
        )
    ):
        target = true_amounts[index]
        candidate_arrays = np.asarray(
            [
                [candidate["amounts"][name] for name in artifact.preprocessor.recipe_names]
                for candidate in prediction["candidates"]
            ],
            dtype=float,
        )
        if candidate_arrays.size == 0:
            raise RuntimeError("The model returned no candidates.")
        selected = candidate_arrays[0]
        absolute = np.abs(selected - target)
        channel_absolute_errors.append(absolute)
        selected_errors.append(float(np.mean(absolute)))
        oracle_errors.append(
            float(np.min(np.mean(np.abs(candidate_arrays - target), axis=1)))
        )
        spectral_errors.append(
            float(prediction["candidates"][0]["reconstructed_spectral_rmse"])
        )
        minimum_active = np.maximum(
            artifact.preprocessor.dose_steps * 0.5,
            artifact.preprocessor.recipe_max * artifact.config.training.presence_threshold,
        )
        presence_f1.append(_f1(selected >= minimum_active, target >= minimum_active))
        if include_colour_metrics:
            for illuminant, value in prediction["candidates"][0][
                "delta_e00"
            ].items():
                delta_e00[illuminant].append(float(value))

    selected_array = np.asarray(selected_errors, dtype=float)
    oracle_array = np.asarray(oracle_errors, dtype=float)
    spectral_array = np.asarray(spectral_errors, dtype=float)
    channel_array = np.asarray(channel_absolute_errors, dtype=float)
    result = {
        "sample_count": int(len(table)),
        "recipe_unit": artifact.config.data.recipe_unit,
        "selected_recipe_mae": float(np.mean(selected_array)),
        "oracle_candidate_recipe_mae": float(np.mean(oracle_array)),
        "selected_recipe_mae_p90": float(np.quantile(selected_array, 0.90)),
        "spectral_rmse_mean": float(np.mean(spectral_array)),
        "spectral_rmse_p50": float(np.quantile(spectral_array, 0.50)),
        "spectral_rmse_p90": float(np.quantile(spectral_array, 0.90)),
        "spectral_rmse_p95": float(np.quantile(spectral_array, 0.95)),
        "presence_f1": float(np.mean(presence_f1)),
        "per_recipe_channel_mae": {
            name: float(value)
            for name, value in zip(
                artifact.preprocessor.recipe_names,
                np.mean(channel_array, axis=0),
                strict=True,
            )
        },
    }
    if include_colour_metrics:
        result["delta_e00"] = {
            illuminant: {
                "mean": float(np.mean(values)),
                "p50": float(np.quantile(values, 0.50)),
                "p90": float(np.quantile(values, 0.90)),
                "p95": float(np.quantile(values, 0.95)),
            }
            for illuminant, values in delta_e00.items()
        }
    return result
