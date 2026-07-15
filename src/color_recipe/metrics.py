"""Batch metrics for candidate coverage and spectral reconstruction."""

from __future__ import annotations

import torch
from torch import Tensor


def inverse_batch_metrics(
    output: dict[str, Tensor],
    target_recipe: Tensor,
    target_spectrum: Tensor,
    *,
    presence_threshold: float = 1e-4,
) -> dict[str, Tensor]:
    candidates = output["candidate_recipe_normalized"]
    candidate_spectra = output["candidate_spectra"]
    cycle_rmse = torch.sqrt(
        torch.mean(
            torch.square(candidate_spectra - target_spectrum.unsqueeze(1)), dim=-1
        )
        + 1e-12
    )
    ranking = cycle_rmse - 1e-5 * torch.softmax(
        output["candidate_confidence_logits"], dim=1
    )
    selected_index = torch.argmin(ranking, dim=1)
    batch = torch.arange(candidates.shape[0], device=candidates.device)
    selected_recipe = candidates[batch, selected_index]
    selected_presence = output["candidate_presence_probability"][batch, selected_index]

    recipe_mae_by_candidate = torch.mean(
        torch.abs(candidates - target_recipe.unsqueeze(1)), dim=-1
    )
    oracle_recipe_mae = torch.min(recipe_mae_by_candidate, dim=1).values
    selected_recipe_mae = torch.mean(
        torch.abs(selected_recipe - target_recipe), dim=-1
    )
    selected_cycle_rmse = cycle_rmse[batch, selected_index]

    target_active = target_recipe > presence_threshold
    predicted_active = selected_presence >= 0.5
    true_positive = torch.sum(predicted_active & target_active, dim=-1).float()
    false_positive = torch.sum(predicted_active & ~target_active, dim=-1).float()
    false_negative = torch.sum(~predicted_active & target_active, dim=-1).float()
    precision = true_positive / (true_positive + false_positive + 1e-8)
    recall = true_positive / (true_positive + false_negative + 1e-8)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-8)

    return {
        "selected_recipe_mae": selected_recipe_mae.mean(),
        "oracle_recipe_mae": oracle_recipe_mae.mean(),
        "selected_cycle_rmse": selected_cycle_rmse.mean(),
        "presence_f1": f1.mean(),
    }


def forward_batch_metrics(predicted_spectrum: Tensor, target_spectrum: Tensor) -> dict[str, Tensor]:
    rmse = torch.sqrt(
        torch.mean(torch.square(predicted_spectrum - target_spectrum), dim=-1)
        + 1e-12
    )
    return {"forward_spectral_rmse": rmse.mean()}

