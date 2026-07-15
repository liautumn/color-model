"""Configuration for data preparation, the Transformer, and training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RecipeChannel:
    name: str
    column: str
    max_amount: float
    dose_step: float = 0.001

    def __post_init__(self) -> None:
        if not self.name or not self.column:
            raise ValueError("Recipe channel name and column cannot be empty.")
        if self.max_amount <= 0:
            raise ValueError(f"max_amount must be positive for {self.name}.")
        if self.dose_step <= 0:
            raise ValueError(f"dose_step must be positive for {self.name}.")


@dataclass(frozen=True)
class DataSettings:
    wavelengths_nm: tuple[float, ...]
    spectrum_columns: tuple[str, ...]
    recipe_channels: tuple[RecipeChannel, ...]
    id_column: str = "sample_id"
    split_column: str = "split"
    numeric_context_columns: tuple[str, ...] = ()
    categorical_context_columns: tuple[str, ...] = ()
    categorical_min_frequency: int = 2
    reflectance_unit: str = "fraction"
    recipe_unit: str = "% owf"
    observer: str = "CIE 1931 2 Degree Standard Observer"
    evaluation_illuminants: tuple[str, ...] = ("D65", "A", "FL11")
    train_split: str = "train"
    validation_split: str = "validation"
    test_split: str = "test"

    def __post_init__(self) -> None:
        if len(self.wavelengths_nm) < 3:
            raise ValueError("At least three wavelength points are required.")
        if len(self.wavelengths_nm) != len(self.spectrum_columns):
            raise ValueError("wavelengths_nm and spectrum_columns lengths differ.")
        if any(
            right <= left
            for left, right in zip(
                self.wavelengths_nm, self.wavelengths_nm[1:], strict=False
            )
        ):
            raise ValueError("wavelengths_nm must be strictly increasing.")
        if len(set(self.spectrum_columns)) != len(self.spectrum_columns):
            raise ValueError("spectrum_columns contains duplicates.")
        if not self.recipe_channels:
            raise ValueError("At least one recipe channel is required.")
        names = [channel.name for channel in self.recipe_channels]
        columns = [channel.column for channel in self.recipe_channels]
        if len(set(names)) != len(names) or len(set(columns)) != len(columns):
            raise ValueError("Recipe names and columns must be unique.")
        if self.reflectance_unit not in {"fraction", "percent"}:
            raise ValueError("reflectance_unit must be 'fraction' or 'percent'.")
        if self.categorical_min_frequency < 1:
            raise ValueError("categorical_min_frequency must be at least one.")
        if not self.evaluation_illuminants:
            raise ValueError("At least one evaluation illuminant is required.")
        all_columns = (
            list(self.spectrum_columns)
            + columns
            + list(self.numeric_context_columns)
            + list(self.categorical_context_columns)
        )
        if len(set(all_columns)) != len(all_columns):
            raise ValueError("A data column is assigned to more than one feature.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DataSettings":
        required = ("wavelengths_nm", "spectrum_columns", "recipe_channels")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"Missing data settings: {', '.join(missing)}")
        return cls(
            wavelengths_nm=tuple(float(value) for value in data["wavelengths_nm"]),
            spectrum_columns=tuple(str(value) for value in data["spectrum_columns"]),
            recipe_channels=tuple(
                RecipeChannel(**channel) for channel in data["recipe_channels"]
            ),
            id_column=str(data.get("id_column", "sample_id")),
            split_column=str(data.get("split_column", "split")),
            numeric_context_columns=tuple(data.get("numeric_context_columns", [])),
            categorical_context_columns=tuple(
                data.get("categorical_context_columns", [])
            ),
            categorical_min_frequency=int(data.get("categorical_min_frequency", 2)),
            reflectance_unit=str(data.get("reflectance_unit", "fraction")),
            recipe_unit=str(data.get("recipe_unit", "% owf")),
            observer=str(
                data.get("observer", "CIE 1931 2 Degree Standard Observer")
            ),
            evaluation_illuminants=tuple(
                data.get("evaluation_illuminants", ["D65", "A", "FL11"])
            ),
            train_split=str(data.get("train_split", "train")),
            validation_split=str(data.get("validation_split", "validation")),
            test_split=str(data.get("test_split", "test")),
        )


@dataclass(frozen=True)
class ModelSettings:
    d_model: int = 128
    nhead: int = 8
    spectrum_encoder_layers: int = 4
    recipe_decoder_layers: int = 3
    forward_recipe_layers: int = 3
    forward_spectrum_layers: int = 2
    dim_feedforward: int = 512
    dropout: float = 0.1
    num_candidates: int = 5
    activation: str = "gelu"

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.d_model % self.nhead != 0:
            raise ValueError("d_model must be positive and divisible by nhead.")
        if self.num_candidates < 1:
            raise ValueError("num_candidates must be at least one.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        for name in (
            "spectrum_encoder_layers",
            "recipe_decoder_layers",
            "forward_recipe_layers",
            "forward_spectrum_layers",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least one.")


@dataclass(frozen=True)
class LossWeights:
    recipe_amount: float = 1.0
    recipe_presence: float = 0.35
    forward_spectrum: float = 1.0
    cycle_spectrum: float = 0.8
    spectral_derivative: float = 0.15
    candidate_confidence: float = 0.1
    diversity: float = 0.03


@dataclass(frozen=True)
class TrainingSettings:
    epochs: int = 80
    forward_pretrain_epochs: int = 15
    batch_size: int = 256
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 1500
    min_learning_rate_ratio: float = 0.05
    gradient_clip: float = 1.0
    early_stopping_patience: int = 12
    early_stopping_min_delta: float = 1e-5
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    amp: bool = True
    presence_threshold: float = 1e-4
    presence_positive_weight: float = 3.0
    diversity_margin: float = 0.08
    losses: LossWeights = field(default_factory=LossWeights)

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be at least one.")
        if not 1 <= self.forward_pretrain_epochs < self.epochs:
            raise ValueError("forward_pretrain_epochs must be in [1, epochs).")
        if self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("batch_size and learning_rate must be positive.")
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be at least one.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingSettings":
        values = dict(data)
        values["losses"] = LossWeights(**values.get("losses", {}))
        return cls(**values)


@dataclass(frozen=True)
class AppConfig:
    data: DataSettings
    model: ModelSettings = field(default_factory=ModelSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        if "data" not in data:
            raise ValueError("Configuration needs a 'data' section.")
        return cls(
            data=DataSettings.from_dict(data["data"]),
            model=ModelSettings(**data.get("model", {})),
            training=TrainingSettings.from_dict(data.get("training", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
