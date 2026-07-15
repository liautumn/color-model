"""Generate a deterministic synthetic dataset for an end-to-end smoke test."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .config import (
    AppConfig,
    DataSettings,
    LossWeights,
    ModelSettings,
    RecipeChannel,
    TrainingSettings,
)


def demo_config() -> AppConfig:
    wavelengths = tuple(float(value) for value in range(400, 701, 10))
    return AppConfig(
        data=DataSettings(
            wavelengths_nm=wavelengths,
            spectrum_columns=tuple(f"R_{int(value)}" for value in wavelengths),
            recipe_channels=(
                RecipeChannel("RED_01", "recipe_red", 1.0, 0.001),
                RecipeChannel("YELLOW_01", "recipe_yellow", 0.8, 0.001),
                RecipeChannel("BLUE_01", "recipe_blue", 0.8, 0.001),
                RecipeChannel("BLACK_01", "recipe_black", 0.5, 0.001),
            ),
            numeric_context_columns=("temperature_c", "ph"),
            categorical_context_columns=("fabric_id", "machine_id"),
            categorical_min_frequency=1,
            evaluation_illuminants=("D65", "A", "FL11"),
        ),
        model=ModelSettings(
            d_model=64,
            nhead=4,
            spectrum_encoder_layers=2,
            recipe_decoder_layers=2,
            forward_recipe_layers=2,
            forward_spectrum_layers=2,
            dim_feedforward=192,
            dropout=0.08,
            num_candidates=4,
        ),
        training=TrainingSettings(
            epochs=24,
            forward_pretrain_epochs=5,
            batch_size=128,
            learning_rate=4e-4,
            warmup_steps=200,
            early_stopping_patience=6,
            losses=LossWeights(),
        ),
    )


def _gaussian(wavelengths: np.ndarray, centre: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * np.square((wavelengths - centre) / width))


def _synthetic_spectrum(
    recipe: np.ndarray,
    wavelengths: np.ndarray,
    *,
    temperature: float,
    ph: float,
    fabric_id: str,
    machine_id: str,
    rng: np.random.Generator,
) -> np.ndarray:
    base = 0.925 + 0.018 * np.cos((wavelengths - 520.0) / 105.0)
    if fabric_id == "COTTON_B":
        base -= 0.018 + 0.008 * _gaussian(wavelengths, 440.0, 70.0)
    if machine_id == "MACHINE_2":
        base += 0.004 * np.sin(wavelengths / 43.0)

    profiles = np.stack(
        (
            1.45 * _gaussian(wavelengths, 500.0, 62.0)
            + 0.35 * _gaussian(wavelengths, 420.0, 38.0),
            1.70 * _gaussian(wavelengths, 430.0, 38.0),
            1.40 * _gaussian(wavelengths, 625.0, 70.0)
            + 0.30 * _gaussian(wavelengths, 555.0, 45.0),
            0.72 + 0.22 * _gaussian(wavelengths, 540.0, 135.0),
        )
    )
    uptake = 1.0 + 0.006 * (temperature - 80.0) + 0.035 * (ph - 7.0)
    nonlinear_recipe = np.power(np.maximum(recipe, 0.0), 0.82)
    absorption = uptake * (nonlinear_recipe[:, None] * profiles).sum(axis=0)
    absorption += (
        0.24
        * recipe[0]
        * recipe[2]
        * _gaussian(wavelengths, 555.0, 95.0)
    )
    absorption += (
        0.18
        * recipe[1]
        * recipe[2]
        * _gaussian(wavelengths, 520.0, 75.0)
    )
    reflectance = base * np.exp(-absorption)
    noise = rng.normal(0.0, 0.0018, size=wavelengths.shape)
    return np.clip(reflectance + noise, 0.015, 0.99)


def generate_demo(directory: str | Path, *, rows: int = 5000, seed: int = 42) -> tuple[Path, Path]:
    if rows < 100:
        raise ValueError("Demo generation needs at least 100 rows.")
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    config = demo_config()
    config_path = target / "config.json"
    data_path = target / "data.csv"
    config.save(config_path)

    rng = np.random.default_rng(seed)
    wavelengths = np.asarray(config.data.wavelengths_nm, dtype=float)
    fieldnames = [
        config.data.id_column,
        config.data.split_column,
        *config.data.spectrum_columns,
        *(channel.column for channel in config.data.recipe_channels),
        *config.data.numeric_context_columns,
        *config.data.categorical_context_columns,
    ]
    maxima = np.asarray(
        [channel.max_amount for channel in config.data.recipe_channels], dtype=float
    )
    with data_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(rows):
            fraction = index / rows
            split = "train" if fraction < 0.8 else "validation" if fraction < 0.9 else "test"
            active_count = int(rng.choice([1, 2, 3, 4], p=[0.28, 0.42, 0.24, 0.06]))
            active = rng.choice(4, size=active_count, replace=False)
            recipe = np.zeros(4, dtype=float)
            recipe[active] = maxima[active] * rng.beta(1.2, 3.5, size=active_count)
            temperature = float(rng.normal(80.0, 3.5))
            ph = float(rng.normal(7.0, 0.45))
            fabric_id = "COTTON_A" if rng.random() < 0.72 else "COTTON_B"
            machine_id = "MACHINE_1" if rng.random() < 0.67 else "MACHINE_2"
            spectrum = _synthetic_spectrum(
                recipe,
                wavelengths,
                temperature=temperature,
                ph=ph,
                fabric_id=fabric_id,
                machine_id=machine_id,
                rng=rng,
            )
            row: dict[str, str | float] = {
                config.data.id_column: f"S{index:07d}",
                config.data.split_column: split,
                "temperature_c": temperature,
                "ph": ph,
                "fabric_id": fabric_id,
                "machine_id": machine_id,
            }
            row.update(
                {
                    column: float(value)
                    for column, value in zip(
                        config.data.spectrum_columns, spectrum, strict=True
                    )
                }
            )
            row.update(
                {
                    channel.column: float(value)
                    for channel, value in zip(
                        config.data.recipe_channels, recipe, strict=True
                    )
                }
            )
            writer.writerow(row)
    return config_path, data_path
