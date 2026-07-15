"""Tabular spectral data loading for 100k-scale datasets."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from numpy.typing import NDArray
import torch
from torch.utils.data import Dataset

from .config import DataSettings


@dataclass(frozen=True)
class RawTable:
    sample_ids: NDArray[np.str_]
    spectra: NDArray[np.float32]
    recipes: NDArray[np.float32] | None
    numeric_context: NDArray[np.float32]
    categorical_context: NDArray[np.str_]
    splits: NDArray[np.str_] | None

    def __len__(self) -> int:
        return int(self.spectra.shape[0])

    def take(self, indices: NDArray[np.integer[Any]]) -> "RawTable":
        return RawTable(
            sample_ids=self.sample_ids[indices],
            spectra=self.spectra[indices],
            recipes=None if self.recipes is None else self.recipes[indices],
            numeric_context=self.numeric_context[indices],
            categorical_context=self.categorical_context[indices],
            splits=None if self.splits is None else self.splits[indices],
        )


@dataclass(frozen=True)
class PreparedTable:
    sample_ids: NDArray[np.str_]
    spectra_normalized: NDArray[np.float32]
    spectra_raw: NDArray[np.float32]
    recipes_normalized: NDArray[np.float32] | None
    numeric_context: NDArray[np.float32]
    categorical_context: NDArray[np.int64]
    splits: NDArray[np.str_] | None

    def __len__(self) -> int:
        return int(self.spectra_raw.shape[0])

    def take(self, indices: NDArray[np.integer[Any]]) -> "PreparedTable":
        return PreparedTable(
            sample_ids=self.sample_ids[indices],
            spectra_normalized=self.spectra_normalized[indices],
            spectra_raw=self.spectra_raw[indices],
            recipes_normalized=(
                None
                if self.recipes_normalized is None
                else self.recipes_normalized[indices]
            ),
            numeric_context=self.numeric_context[indices],
            categorical_context=self.categorical_context[indices],
            splits=None if self.splits is None else self.splits[indices],
        )


class TorchRecipeDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, table: PreparedTable) -> None:
        self.sample_ids = table.sample_ids
        self.spectra_normalized = torch.from_numpy(table.spectra_normalized)
        self.spectra_raw = torch.from_numpy(table.spectra_raw)
        self.recipes_normalized = (
            None
            if table.recipes_normalized is None
            else torch.from_numpy(table.recipes_normalized)
        )
        self.numeric_context = torch.from_numpy(table.numeric_context)
        self.categorical_context = torch.from_numpy(table.categorical_context)

    def __len__(self) -> int:
        return int(self.spectra_raw.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            "spectrum_normalized": self.spectra_normalized[index],
            "spectrum_raw": self.spectra_raw[index],
            "numeric_context": self.numeric_context[index],
            "categorical_context": self.categorical_context[index],
        }
        if self.recipes_normalized is not None:
            item["recipe_normalized"] = self.recipes_normalized[index]
        return item


def _required_columns(
    settings: DataSettings, *, require_recipes: bool, require_split: bool
) -> list[str]:
    columns = [settings.id_column, *settings.spectrum_columns]
    columns.extend(settings.numeric_context_columns)
    columns.extend(settings.categorical_context_columns)
    if require_recipes:
        columns.extend(channel.column for channel in settings.recipe_channels)
    if require_split:
        columns.append(settings.split_column)
    return columns


def _parse_float(value: Any, *, column: str, allow_missing: bool = False) -> float:
    if value is None or str(value).strip() == "":
        if allow_missing:
            return float("nan")
        raise ValueError(f"Missing numeric value in column {column!r}.")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value in column {column!r}: {value!r}") from exc
    if not np.isfinite(result) and not (allow_missing and np.isnan(result)):
        raise ValueError(f"Non-finite value in column {column!r}: {value!r}")
    return result


def _rows_to_table(
    rows: Iterable[dict[str, Any]],
    settings: DataSettings,
    *,
    require_recipes: bool,
    require_split: bool,
) -> RawTable:
    iterator = iter(rows)
    first = next(iterator, None)
    if first is None:
        raise ValueError("The dataset contains no rows.")
    required = _required_columns(
        settings, require_recipes=require_recipes, require_split=require_split
    )
    missing = [column for column in required if column not in first]
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(missing)}")

    sample_ids: list[str] = []
    spectra: list[list[float]] = []
    recipes: list[list[float]] = []
    numeric: list[list[float]] = []
    categorical: list[list[str]] = []
    splits: list[str] = []
    seen_ids: set[str] = set()

    for row_number, row in enumerate(chain((first,), iterator), start=2):
        sample_id = str(row.get(settings.id_column, "")).strip()
        if not sample_id:
            raise ValueError(f"Empty sample id at row {row_number}.")
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample id: {sample_id}")
        seen_ids.add(sample_id)
        sample_ids.append(sample_id)

        spectrum = [
            _parse_float(row.get(column), column=column)
            for column in settings.spectrum_columns
        ]
        if settings.reflectance_unit == "percent":
            spectrum = [value / 100.0 for value in spectrum]
        if any(value < 0.0 or value > 1.0 for value in spectrum):
            raise ValueError(f"Reflectance outside [0, 1] for sample {sample_id}.")
        spectra.append(spectrum)

        if require_recipes:
            recipe = [
                _parse_float(row.get(channel.column), column=channel.column)
                for channel in settings.recipe_channels
            ]
            if any(value < 0.0 for value in recipe):
                raise ValueError(f"Negative recipe amount for sample {sample_id}.")
            recipes.append(recipe)

        numeric.append(
            [
                _parse_float(row.get(column), column=column, allow_missing=True)
                for column in settings.numeric_context_columns
            ]
        )
        categorical.append(
            [
                str(row.get(column, "")).strip() or "<MISSING>"
                for column in settings.categorical_context_columns
            ]
        )
        if require_split:
            split = str(row.get(settings.split_column, "")).strip()
            if not split:
                raise ValueError(f"Missing split for sample {sample_id}.")
            splits.append(split)

    row_count = len(sample_ids)
    numeric_array = np.asarray(numeric, dtype=np.float32).reshape(
        row_count, len(settings.numeric_context_columns)
    )
    categorical_array = np.asarray(categorical, dtype=str).reshape(
        row_count, len(settings.categorical_context_columns)
    )
    return RawTable(
        sample_ids=np.asarray(sample_ids, dtype=str),
        spectra=np.asarray(spectra, dtype=np.float32),
        recipes=np.asarray(recipes, dtype=np.float32) if require_recipes else None,
        numeric_context=numeric_array,
        categorical_context=categorical_array,
        splits=np.asarray(splits, dtype=str) if require_split else None,
    )


def _load_csv(
    path: Path,
    settings: DataSettings,
    *,
    require_recipes: bool,
    require_split: bool,
) -> RawTable:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return _rows_to_table(
            csv.DictReader(handle),
            settings,
            require_recipes=require_recipes,
            require_split=require_split,
        )


def _load_parquet(
    path: Path,
    settings: DataSettings,
    *,
    require_recipes: bool,
    require_split: bool,
) -> RawTable:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "Parquet input needs the 'parquet' extra: "
            "pip install 'color-recipe-model[parquet]'"
        ) from exc
    columns = _required_columns(
        settings, require_recipes=require_recipes, require_split=require_split
    )
    frame = pd.read_parquet(path, columns=columns)
    rows = (
        dict(zip(columns, values, strict=True))
        for values in frame.itertuples(index=False, name=None)
    )
    return _rows_to_table(
        rows,
        settings,
        require_recipes=require_recipes,
        require_split=require_split,
    )


def load_table(
    path: str | Path,
    settings: DataSettings,
    *,
    require_recipes: bool = True,
    require_split: bool = True,
) -> RawTable:
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        return _load_csv(
            source,
            settings,
            require_recipes=require_recipes,
            require_split=require_split,
        )
    if suffix in {".parquet", ".pq"}:
        return _load_parquet(
            source,
            settings,
            require_recipes=require_recipes,
            require_split=require_split,
        )
    raise ValueError("Data must be CSV or Parquet.")


def split_indices(table: RawTable | PreparedTable, split_name: str) -> NDArray[np.int64]:
    if table.splits is None:
        raise ValueError("This table has no split column.")
    indices = np.flatnonzero(table.splits == split_name).astype(np.int64)
    if indices.size == 0:
        raise ValueError(f"No rows found for split {split_name!r}.")
    return indices
