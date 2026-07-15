"""Losses for supervised inverse learning and learned spectral cycles."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor
import torch.nn.functional as F

from .config import TrainingSettings


def _spectrum_terms(predicted: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    mse = torch.mean(torch.square(predicted - target))
    predicted_difference = predicted[..., 1:] - predicted[..., :-1]
    target_difference = target[..., 1:] - target[..., :-1]
    derivative_mse = torch.mean(
        torch.square(predicted_difference - target_difference)
    )
    return mse, derivative_mse


def _gather_candidate(values: Tensor, indices: Tensor) -> Tensor:
    batch = torch.arange(values.shape[0], device=values.device)
    return values[batch, indices]


def _diversity_penalty(
    recipes: Tensor,
    candidate_cycle_mse: Tensor,
    margin: float,
) -> Tensor:
    candidate_count = recipes.shape[1]
    if candidate_count < 2:
        return recipes.new_zeros(())
    distances = torch.cdist(recipes, recipes, p=1) / recipes.shape[-1]
    quality = torch.exp(-25.0 * torch.sqrt(candidate_cycle_mse.detach() + 1e-12))
    pair_quality = torch.sqrt(quality.unsqueeze(2) * quality.unsqueeze(1))
    upper = torch.triu(
        torch.ones(
            (candidate_count, candidate_count),
            dtype=torch.bool,
            device=recipes.device,
        ),
        diagonal=1,
    )
    penalties = F.relu(margin - distances) * pair_quality
    return penalties[:, upper].mean()


def compute_losses(
    output: dict[str, Tensor],
    target_recipe: Tensor,
    target_spectrum: Tensor,
    settings: TrainingSettings,
    *,
    phase: Literal["forward", "inverse", "joint"],
) -> dict[str, Tensor]:
    """Compute phase-aware losses and diagnostics.

    The forward model is normally pretrained first and frozen during inverse
    training.  Gradients still flow through the frozen forward operations to
    candidate recipes, which makes cycle consistency useful without allowing
    the forward branch to collude with the inverse branch.
    """

    zero = target_spectrum.new_zeros(())
    losses: dict[str, Tensor] = {
        "recipe_amount": zero,
        "recipe_presence": zero,
        "forward_spectrum": zero,
        "cycle_spectrum": zero,
        "spectral_derivative": zero,
        "candidate_confidence": zero,
        "diversity": zero,
    }

    if "true_recipe_spectrum" in output:
        forward_mse, forward_derivative = _spectrum_terms(
            output["true_recipe_spectrum"], target_spectrum
        )
        losses["forward_spectrum"] = forward_mse
        losses["spectral_derivative"] = forward_derivative

    if phase in {"inverse", "joint"}:
        candidates = output["candidate_recipe_normalized"]
        candidate_count = candidates.shape[1]
        target_expanded = target_recipe.unsqueeze(1).expand(-1, candidate_count, -1)
        active = (target_expanded > settings.presence_threshold).to(candidates.dtype)
        element_weights = 1.0 + 2.0 * active
        amount_elements = F.smooth_l1_loss(
            candidates, target_expanded, reduction="none", beta=0.02
        )
        amount_by_candidate = torch.mean(amount_elements * element_weights, dim=-1)

        cycle_spectra = output["candidate_spectra"]
        target_cycle = target_spectrum.unsqueeze(1).expand_as(cycle_spectra)
        cycle_error = torch.square(cycle_spectra - target_cycle)
        cycle_by_candidate = torch.mean(cycle_error, dim=-1)
        cycle_derivative = torch.mean(
            torch.square(
                (cycle_spectra[..., 1:] - cycle_spectra[..., :-1])
                - (target_cycle[..., 1:] - target_cycle[..., :-1])
            )
        )

        selection_score = amount_by_candidate + 0.25 * cycle_by_candidate.detach()
        best_indices = torch.argmin(selection_score, dim=1)
        losses["recipe_amount"] = _gather_candidate(
            amount_by_candidate, best_indices
        ).mean()

        best_presence_logits = _gather_candidate(
            output["candidate_presence_logits"], best_indices
        )
        target_presence = (target_recipe > settings.presence_threshold).to(
            target_recipe.dtype
        )
        positive_weight = torch.full(
            (target_recipe.shape[-1],),
            settings.presence_positive_weight,
            dtype=target_recipe.dtype,
            device=target_recipe.device,
        )
        losses["recipe_presence"] = F.binary_cross_entropy_with_logits(
            best_presence_logits, target_presence, pos_weight=positive_weight
        )
        losses["cycle_spectrum"] = cycle_by_candidate.mean()
        losses["spectral_derivative"] = (
            losses["spectral_derivative"] + cycle_derivative
        )
        losses["candidate_confidence"] = F.cross_entropy(
            output["candidate_confidence_logits"], best_indices
        )
        losses["diversity"] = _diversity_penalty(
            candidates, cycle_by_candidate, settings.diversity_margin
        )
        losses["best_candidate_recipe_mae"] = torch.mean(
            torch.abs(_gather_candidate(candidates, best_indices) - target_recipe)
        )
        losses["best_candidate_cycle_rmse"] = torch.mean(
            torch.sqrt(_gather_candidate(cycle_by_candidate, best_indices) + 1e-12)
        )

    weights = settings.losses
    total = (
        weights.recipe_amount * losses["recipe_amount"]
        + weights.recipe_presence * losses["recipe_presence"]
        + weights.forward_spectrum * losses["forward_spectrum"]
        + weights.cycle_spectrum * losses["cycle_spectrum"]
        + weights.spectral_derivative * losses["spectral_derivative"]
        + weights.candidate_confidence * losses["candidate_confidence"]
        + weights.diversity * losses["diversity"]
    )
    losses["total"] = total
    return losses

