"""Two-phase training for a stable end-to-end inverse model."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
import random
from typing import Callable, Literal

import numpy as np
import torch
from torch import Tensor
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from .config import TrainingSettings
from .losses import compute_losses
from .metrics import forward_batch_metrics, inverse_batch_metrics
from .model import EndToEndRecipeTransformer


@dataclass(frozen=True)
class TrainResult:
    history: tuple[dict[str, float | int | str], ...]
    best_epoch: int
    best_validation_metrics: dict[str, float]
    device: str


def choose_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available.")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _loader(
    dataset: Dataset[dict[str, Tensor]],
    settings: TrainingSettings,
    *,
    shuffle: bool,
    device: torch.device,
) -> DataLoader[dict[str, Tensor]]:
    generator = torch.Generator()
    generator.manual_seed(settings.seed)
    return DataLoader(
        dataset,
        batch_size=settings.batch_size,
        shuffle=shuffle,
        num_workers=settings.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=settings.num_workers > 0,
        generator=generator,
    )


def _scheduler(
    optimizer: Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    minimum_ratio: float,
) -> LambdaLR:
    warmup_steps = min(max(warmup_steps, 0), max(total_steps - 1, 0))

    def multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1e-3)
        denominator = max(total_steps - warmup_steps, 1)
        progress = min(max((step - warmup_steps) / denominator, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return LambdaLR(optimizer, multiplier)


def _move_batch(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        for key, value in batch.items()
    }


def _run_epoch(
    *,
    model: EndToEndRecipeTransformer,
    loader: DataLoader[dict[str, Tensor]],
    settings: TrainingSettings,
    phase: Literal["forward", "inverse"],
    device: torch.device,
    optimizer: Optimizer | None,
    scheduler: LambdaLR | None,
    scaler: torch.amp.GradScaler | None,
) -> dict[str, float]:
    training = optimizer is not None
    if training:
        model.train()
        if phase == "inverse":
            model.forward_model.eval()
    else:
        model.eval()

    totals: defaultdict[str, float] = defaultdict(float)
    sample_count = 0
    amp_enabled = settings.amp and device.type == "cuda"

    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        target_recipe = batch["recipe_normalized"]
        target_spectrum = batch["spectrum_raw"]
        batch_size = target_spectrum.shape[0]
        if training:
            optimizer.zero_grad(set_to_none=True)

        context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if amp_enabled
            else torch.autocast(device_type=device.type, enabled=False)
        )
        with torch.set_grad_enabled(training), context:
            if phase == "forward":
                predicted = model.predict_spectrum(
                    target_recipe,
                    batch["numeric_context"],
                    batch["categorical_context"],
                )
                output = {"true_recipe_spectrum": predicted}
            else:
                output = model(
                    batch["spectrum_normalized"],
                    batch["numeric_context"],
                    batch["categorical_context"],
                    include_cycle=True,
                )
            losses = compute_losses(
                output,
                target_recipe,
                target_spectrum,
                settings,
                phase=phase,
            )

        if training:
            if scaler is not None and amp_enabled:
                scaler.scale(losses["total"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    (parameter for group in optimizer.param_groups for parameter in group["params"]),
                    settings.gradient_clip,
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(
                    (parameter for group in optimizer.param_groups for parameter in group["params"]),
                    settings.gradient_clip,
                )
                optimizer.step()
            if scheduler is not None:
                scheduler.step()

        with torch.no_grad():
            diagnostics = (
                forward_batch_metrics(output["true_recipe_spectrum"], target_spectrum)
                if phase == "forward"
                else inverse_batch_metrics(
                    output,
                    target_recipe,
                    target_spectrum,
                    presence_threshold=settings.presence_threshold,
                )
            )
            for name, value in {**losses, **diagnostics}.items():
                if value.ndim == 0:
                    totals[name] += float(value.detach().cpu()) * batch_size
        sample_count += batch_size

    if sample_count == 0:
        raise ValueError("A training or validation dataset is empty.")
    return {name: value / sample_count for name, value in totals.items()}


def _trainable_parameters(model: EndToEndRecipeTransformer) -> list[Tensor]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


def train_model(
    model: EndToEndRecipeTransformer,
    train_dataset: Dataset[dict[str, Tensor]],
    validation_dataset: Dataset[dict[str, Tensor]],
    settings: TrainingSettings,
    *,
    log: Callable[[str], None] = print,
) -> TrainResult:
    seed_everything(settings.seed)
    device = choose_device(settings.device)
    model.to(device)
    train_loader = _loader(
        train_dataset, settings, shuffle=True, device=device
    )
    validation_loader = _loader(
        validation_dataset, settings, shuffle=False, device=device
    )
    history: list[dict[str, float | int | str]] = []
    scaler = torch.amp.GradScaler("cuda", enabled=settings.amp and device.type == "cuda")

    model.set_training_phase("forward")
    forward_optimizer = AdamW(
        _trainable_parameters(model),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    forward_steps = max(len(train_loader) * settings.forward_pretrain_epochs, 1)
    forward_scheduler = _scheduler(
        forward_optimizer,
        total_steps=forward_steps,
        warmup_steps=min(settings.warmup_steps, forward_steps // 3),
        minimum_ratio=settings.min_learning_rate_ratio,
    )
    best_forward_metric = float("inf")
    best_forward_state: dict[str, Tensor] | None = None

    for epoch in range(settings.forward_pretrain_epochs):
        train_metrics = _run_epoch(
            model=model,
            loader=train_loader,
            settings=settings,
            phase="forward",
            device=device,
            optimizer=forward_optimizer,
            scheduler=forward_scheduler,
            scaler=scaler,
        )
        validation_metrics = _run_epoch(
            model=model,
            loader=validation_loader,
            settings=settings,
            phase="forward",
            device=device,
            optimizer=None,
            scheduler=None,
            scaler=None,
        )
        metric = validation_metrics["forward_spectral_rmse"]
        if metric < best_forward_metric:
            best_forward_metric = metric
            best_forward_state = _cpu_state_dict(model.forward_model)
        record: dict[str, float | int | str] = {
            "epoch": epoch + 1,
            "phase": "forward",
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
        }
        history.append(record)
        log(json.dumps(record, ensure_ascii=False, sort_keys=True))

    if best_forward_state is not None:
        model.forward_model.load_state_dict(best_forward_state)

    model.set_training_phase("inverse")
    inverse_optimizer = AdamW(
        _trainable_parameters(model),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    inverse_epochs = settings.epochs - settings.forward_pretrain_epochs
    inverse_steps = max(len(train_loader) * inverse_epochs, 1)
    inverse_scheduler = _scheduler(
        inverse_optimizer,
        total_steps=inverse_steps,
        warmup_steps=min(settings.warmup_steps, inverse_steps // 3),
        minimum_ratio=settings.min_learning_rate_ratio,
    )
    best_metric = float("inf")
    best_epoch = settings.forward_pretrain_epochs
    best_metrics: dict[str, float] = {}
    best_state: dict[str, Tensor] | None = None
    epochs_without_improvement = 0

    for phase_epoch in range(inverse_epochs):
        epoch = settings.forward_pretrain_epochs + phase_epoch + 1
        train_metrics = _run_epoch(
            model=model,
            loader=train_loader,
            settings=settings,
            phase="inverse",
            device=device,
            optimizer=inverse_optimizer,
            scheduler=inverse_scheduler,
            scaler=scaler,
        )
        validation_metrics = _run_epoch(
            model=model,
            loader=validation_loader,
            settings=settings,
            phase="inverse",
            device=device,
            optimizer=None,
            scheduler=None,
            scaler=None,
        )
        metric = (
            validation_metrics["selected_recipe_mae"]
            + validation_metrics["selected_cycle_rmse"]
        )
        improved = metric < best_metric - settings.early_stopping_min_delta
        if improved:
            best_metric = metric
            best_epoch = epoch
            best_metrics = dict(validation_metrics)
            best_state = _cpu_state_dict(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        record = {
            "epoch": epoch,
            "phase": "inverse",
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
        }
        history.append(record)
        log(json.dumps(record, ensure_ascii=False, sort_keys=True))
        if epochs_without_improvement >= settings.early_stopping_patience:
            break

    if best_state is None:
        raise RuntimeError("Inverse training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.set_training_phase("joint")
    model.to("cpu")
    return TrainResult(
        history=tuple(history),
        best_epoch=best_epoch,
        best_validation_metrics=best_metrics,
        device=str(device),
    )
