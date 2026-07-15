"""Batched end-to-end inference and production-dose quantisation."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import torch

from .artifact import LoadedArtifact
from .colour_metrics import ColourEvaluator
from .data import PreparedTable


def _model_device(artifact: LoadedArtifact) -> torch.device:
    return next(artifact.model.parameters()).device


@torch.inference_mode()
def iter_predictions(
    artifact: LoadedArtifact,
    table: PreparedTable,
    *,
    batch_size: int = 256,
    top_k: int | None = None,
    presence_threshold: float = 0.5,
    batch_mass_kg: float | None = None,
    include_colour_metrics: bool = False,
) -> Iterator[dict[str, Any]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if batch_mass_kg is not None and batch_mass_kg <= 0:
        raise ValueError("batch_mass_kg must be positive.")
    model = artifact.model
    model.eval()
    device = _model_device(artifact)
    preprocessor = artifact.preprocessor
    config = artifact.config
    candidate_limit = top_k or config.model.num_candidates
    candidate_limit = min(max(candidate_limit, 1), config.model.num_candidates)
    colour_evaluator = (
        ColourEvaluator(
            config.data.wavelengths_nm,
            observer=config.data.observer,
            illuminants=config.data.evaluation_illuminants,
        )
        if include_colour_metrics
        else None
    )

    for start in range(0, len(table), batch_size):
        stop = min(start + batch_size, len(table))
        spectrum_normalized = torch.from_numpy(
            table.spectra_normalized[start:stop]
        ).to(device)
        numeric = torch.from_numpy(table.numeric_context[start:stop]).to(device)
        categorical = torch.from_numpy(table.categorical_context[start:stop]).to(device)
        generated = model.generate_recipes(spectrum_normalized, numeric, categorical)

        candidate_normalized = generated["candidate_recipe_normalized"].cpu().numpy()
        presence = generated["candidate_presence_probability"].cpu().numpy()
        confidence = torch.softmax(
            generated["candidate_confidence_logits"], dim=1
        ).cpu().numpy()
        amounts = preprocessor.recipe_to_amounts(candidate_normalized)
        amounts = preprocessor.quantize_amounts(
            amounts,
            presence,
            presence_threshold=presence_threshold,
        )
        quantized_normalized = amounts / preprocessor.recipe_max

        local_batch, candidate_count, recipe_width = quantized_normalized.shape
        flat_recipes = torch.from_numpy(
            quantized_normalized.reshape(local_batch * candidate_count, recipe_width)
        ).to(device)
        numeric_repeated = numeric.repeat_interleave(candidate_count, dim=0)
        categorical_repeated = categorical.repeat_interleave(candidate_count, dim=0)
        reconstructed = model.predict_spectrum(
            flat_recipes, numeric_repeated, categorical_repeated
        ).reshape(local_batch, candidate_count, -1)
        reconstructed_numpy = reconstructed.cpu().numpy()
        targets = table.spectra_raw[start:stop, None, :]
        spectral_rmse = np.sqrt(
            np.mean(np.square(reconstructed_numpy - targets), axis=-1)
        )
        delta_e00: dict[str, np.ndarray] = {}
        if colour_evaluator is not None:
            repeated_targets = np.repeat(targets, candidate_count, axis=1)
            for illuminant in config.data.evaluation_illuminants:
                delta_e00[illuminant] = colour_evaluator.delta_e00(
                    repeated_targets, reconstructed_numpy, illuminant
                )

        for local_index in range(local_batch):
            ranked_indices = sorted(
                range(candidate_count),
                key=lambda index: (
                    float(spectral_rmse[local_index, index]),
                    -float(confidence[local_index, index]),
                ),
            )
            candidates: list[dict[str, Any]] = []
            seen: set[tuple[float, ...]] = set()
            for candidate_index in ranked_indices:
                recipe_amounts = amounts[local_index, candidate_index]
                signature = tuple(float(value) for value in recipe_amounts)
                if signature in seen:
                    continue
                seen.add(signature)
                total = float(np.sum(recipe_amounts))
                amount_mapping = {
                    name: float(value)
                    for name, value in zip(
                        preprocessor.recipe_names, recipe_amounts, strict=True
                    )
                }
                proportions = {
                    name: (float(value) / total if total > 0 else 0.0)
                    for name, value in amount_mapping.items()
                }
                record: dict[str, Any] = {
                    "rank": len(candidates) + 1,
                    "amounts": amount_mapping,
                    "proportions": proportions,
                    "amount_unit": config.data.recipe_unit,
                    "presence_probability": {
                        name: float(value)
                        for name, value in zip(
                            preprocessor.recipe_names,
                            presence[local_index, candidate_index],
                            strict=True,
                        )
                    },
                    "model_confidence": float(
                        confidence[local_index, candidate_index]
                    ),
                    "reconstructed_spectral_rmse": float(
                        spectral_rmse[local_index, candidate_index]
                    ),
                    "predicted_reflectance": reconstructed_numpy[
                        local_index, candidate_index
                    ].astype(float).tolist(),
                }
                if batch_mass_kg is not None and "%" in config.data.recipe_unit:
                    record["weighing_grams"] = {
                        name: value / 100.0 * batch_mass_kg * 1000.0
                        for name, value in amount_mapping.items()
                    }
                    record["batch_mass_kg"] = batch_mass_kg
                if delta_e00:
                    record["delta_e00"] = {
                        illuminant: float(values[local_index, candidate_index])
                        for illuminant, values in delta_e00.items()
                    }
                candidates.append(record)
                if len(candidates) >= candidate_limit:
                    break
            yield {
                "sample_id": str(table.sample_ids[start + local_index]),
                "wavelengths_nm": list(config.data.wavelengths_nm),
                "target_reflectance": table.spectra_raw[
                    start + local_index
                ].astype(float).tolist(),
                "candidates": candidates,
            }
