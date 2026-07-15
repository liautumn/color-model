"""Training-only fitted normalisation and categorical vocabularies."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .config import DataSettings
from .data import PreparedTable, RawTable


@dataclass(frozen=True)
class Preprocessor:
    spectrum_mean: NDArray[np.float32]
    spectrum_std: NDArray[np.float32]
    numeric_median: NDArray[np.float32]
    numeric_mean: NDArray[np.float32]
    numeric_std: NDArray[np.float32]
    categorical_vocabs: tuple[dict[str, int], ...]
    recipe_max: NDArray[np.float32]
    dose_steps: NDArray[np.float32]
    recipe_names: tuple[str, ...]

    @classmethod
    def fit(
        cls,
        table: RawTable,
        settings: DataSettings,
        train_indices: NDArray[np.integer[Any]],
    ) -> "Preprocessor":
        train_spectra = table.spectra[train_indices].astype(np.float64)
        spectrum_mean = np.mean(train_spectra, axis=0)
        spectrum_std = np.std(train_spectra, axis=0)
        spectrum_std = np.where(spectrum_std < 1e-6, 1.0, spectrum_std)

        train_numeric = table.numeric_context[train_indices].astype(np.float64)
        if train_numeric.shape[1]:
            with np.errstate(all="ignore"):
                numeric_median = np.nanmedian(train_numeric, axis=0)
            numeric_median = np.where(np.isfinite(numeric_median), numeric_median, 0.0)
            imputed = np.where(np.isnan(train_numeric), numeric_median, train_numeric)
            numeric_mean = np.mean(imputed, axis=0)
            numeric_std = np.std(imputed, axis=0)
            numeric_std = np.where(numeric_std < 1e-8, 1.0, numeric_std)
        else:
            numeric_median = np.empty((0,), dtype=float)
            numeric_mean = np.empty((0,), dtype=float)
            numeric_std = np.empty((0,), dtype=float)

        categorical_vocabs: list[dict[str, int]] = []
        train_categorical = table.categorical_context[train_indices]
        for column_index in range(train_categorical.shape[1]):
            counter = Counter(str(value) for value in train_categorical[:, column_index])
            vocab = {"<UNK>": 0, "<MISSING>": 1}
            values = sorted(
                (
                    (value, count)
                    for value, count in counter.items()
                    if value not in vocab
                    and count >= settings.categorical_min_frequency
                ),
                key=lambda item: (-item[1], item[0]),
            )
            for value, _ in values:
                vocab[value] = len(vocab)
            categorical_vocabs.append(vocab)

        recipe_max = np.asarray(
            [channel.max_amount for channel in settings.recipe_channels], dtype=float
        )
        if table.recipes is None:
            raise ValueError("Training data has no recipe targets.")
        maximum_observed = np.max(table.recipes[train_indices], axis=0)
        too_large = maximum_observed > recipe_max + 1e-7
        if np.any(too_large):
            names = [
                settings.recipe_channels[index].name
                for index in np.flatnonzero(too_large)
            ]
            raise ValueError(
                "Training recipe exceeds configured maximum for: " + ", ".join(names)
            )

        return cls(
            spectrum_mean=spectrum_mean.astype(np.float32),
            spectrum_std=spectrum_std.astype(np.float32),
            numeric_median=np.asarray(numeric_median, dtype=np.float32),
            numeric_mean=np.asarray(numeric_mean, dtype=np.float32),
            numeric_std=np.asarray(numeric_std, dtype=np.float32),
            categorical_vocabs=tuple(categorical_vocabs),
            recipe_max=recipe_max.astype(np.float32),
            dose_steps=np.asarray(
                [channel.dose_step for channel in settings.recipe_channels],
                dtype=np.float32,
            ),
            recipe_names=tuple(channel.name for channel in settings.recipe_channels),
        )

    @property
    def categorical_cardinalities(self) -> tuple[int, ...]:
        return tuple(len(vocab) for vocab in self.categorical_vocabs)

    def transform(self, table: RawTable) -> PreparedTable:
        if table.spectra.shape[1] != self.spectrum_mean.size:
            raise ValueError("Spectrum width differs from the fitted preprocessor.")
        spectra_normalized = (
            table.spectra.astype(np.float32) - self.spectrum_mean
        ) / self.spectrum_std

        numeric = table.numeric_context.astype(np.float32)
        if numeric.shape[1] != self.numeric_mean.size:
            raise ValueError("Numeric context width differs from training.")
        numeric = np.where(np.isnan(numeric), self.numeric_median, numeric)
        numeric = (numeric - self.numeric_mean) / self.numeric_std

        categorical = np.empty(table.categorical_context.shape, dtype=np.int64)
        if table.categorical_context.shape[1] != len(self.categorical_vocabs):
            raise ValueError("Categorical context width differs from training.")
        for column_index, vocab in enumerate(self.categorical_vocabs):
            categorical[:, column_index] = [
                vocab.get(str(value), 0)
                for value in table.categorical_context[:, column_index]
            ]

        recipes_normalized: NDArray[np.float32] | None = None
        if table.recipes is not None:
            if table.recipes.shape[1] != self.recipe_max.size:
                raise ValueError("Recipe width differs from training.")
            if np.any(table.recipes < 0):
                raise ValueError("Recipe amounts cannot be negative.")
            if np.any(table.recipes > self.recipe_max + 1e-7):
                raise ValueError("Recipe amount exceeds the configured maximum.")
            recipes_normalized = np.clip(
                table.recipes / self.recipe_max, 0.0, 1.0
            ).astype(np.float32)

        return PreparedTable(
            sample_ids=table.sample_ids,
            spectra_normalized=np.ascontiguousarray(
                spectra_normalized, dtype=np.float32
            ),
            spectra_raw=np.ascontiguousarray(table.spectra, dtype=np.float32),
            recipes_normalized=recipes_normalized,
            numeric_context=np.ascontiguousarray(numeric, dtype=np.float32),
            categorical_context=np.ascontiguousarray(categorical, dtype=np.int64),
            splits=table.splits,
        )

    def recipe_to_amounts(self, normalized: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
        values = np.asarray(normalized, dtype=np.float32)
        if values.shape[-1] != self.recipe_max.size:
            raise ValueError("Recipe width differs from training.")
        return np.clip(values, 0.0, 1.0) * self.recipe_max

    def quantize_amounts(
        self,
        amounts: NDArray[np.floating[Any]],
        presence_probability: NDArray[np.floating[Any]] | None = None,
        *,
        presence_threshold: float = 0.5,
    ) -> NDArray[np.float32]:
        values = np.asarray(amounts, dtype=np.float32)
        if values.shape[-1] != self.recipe_max.size:
            raise ValueError("Recipe width differs from training.")
        if presence_probability is not None:
            probability = np.asarray(presence_probability, dtype=np.float32)
            if probability.shape != values.shape:
                raise ValueError("Presence probability and amount shapes differ.")
            values = np.where(probability >= presence_threshold, values, 0.0)
        values = np.round(values / self.dose_steps) * self.dose_steps
        return np.clip(values, 0.0, self.recipe_max).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spectrum_mean": self.spectrum_mean.tolist(),
            "spectrum_std": self.spectrum_std.tolist(),
            "numeric_median": self.numeric_median.tolist(),
            "numeric_mean": self.numeric_mean.tolist(),
            "numeric_std": self.numeric_std.tolist(),
            "categorical_vocabs": list(self.categorical_vocabs),
            "recipe_max": self.recipe_max.tolist(),
            "dose_steps": self.dose_steps.tolist(),
            "recipe_names": list(self.recipe_names),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Preprocessor":
        return cls(
            spectrum_mean=np.asarray(data["spectrum_mean"], dtype=np.float32),
            spectrum_std=np.asarray(data["spectrum_std"], dtype=np.float32),
            numeric_median=np.asarray(data["numeric_median"], dtype=np.float32),
            numeric_mean=np.asarray(data["numeric_mean"], dtype=np.float32),
            numeric_std=np.asarray(data["numeric_std"], dtype=np.float32),
            categorical_vocabs=tuple(
                {str(key): int(value) for key, value in vocab.items()}
                for vocab in data["categorical_vocabs"]
            ),
            recipe_max=np.asarray(data["recipe_max"], dtype=np.float32),
            dose_steps=np.asarray(data["dose_steps"], dtype=np.float32),
            recipe_names=tuple(data["recipe_names"]),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    @classmethod
    def load(cls, path: str | Path) -> "Preprocessor":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

