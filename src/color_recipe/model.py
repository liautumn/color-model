"""Joint inverse/forward Transformer for end-to-end recipe generation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor, nn

from .config import ModelSettings


@dataclass(frozen=True)
class ModelDimensions:
    wavelengths_nm: tuple[float, ...]
    num_recipe_channels: int
    num_numeric_context: int
    categorical_cardinalities: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if len(self.wavelengths_nm) < 3:
            raise ValueError("At least three wavelengths are required.")
        if self.num_recipe_channels < 1:
            raise ValueError("At least one recipe channel is required.")
        if self.num_numeric_context < 0:
            raise ValueError("num_numeric_context cannot be negative.")
        if any(cardinality < 2 for cardinality in self.categorical_cardinalities):
            raise ValueError("Categorical vocabularies need UNK and MISSING tokens.")


def _wavelength_encoding(wavelengths: tuple[float, ...], d_model: int) -> Tensor:
    values = torch.tensor(wavelengths, dtype=torch.float32)
    span = torch.clamp(values[-1] - values[0], min=1.0)
    positions = (values - values[0]) / span * 1000.0
    half = (d_model + 1) // 2
    denominator = max(half - 1, 1)
    frequencies = torch.exp(
        torch.arange(half, dtype=torch.float32)
        * (-math.log(10000.0) / denominator)
    )
    angles = positions[:, None] * frequencies[None, :]
    encoding = torch.zeros((len(wavelengths), d_model), dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(angles[:, : encoding[:, 0::2].shape[1]])
    encoding[:, 1::2] = torch.cos(angles[:, : encoding[:, 1::2].shape[1]])
    return encoding


class ContextTokenEncoder(nn.Module):
    """Convert numeric and categorical process fields into Transformer tokens."""

    def __init__(
        self,
        *,
        num_numeric: int,
        categorical_cardinalities: tuple[int, ...],
        d_model: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_numeric = num_numeric
        self.num_categorical = len(categorical_cardinalities)
        self.numeric_projection = (
            nn.Sequential(
                nn.Linear(num_numeric, d_model),
                nn.GELU(),
                nn.LayerNorm(d_model),
            )
            if num_numeric
            else None
        )
        self.categorical_embeddings = nn.ModuleList(
            nn.Embedding(cardinality, d_model)
            for cardinality in categorical_cardinalities
        )
        token_count = (1 if num_numeric else 0) + self.num_categorical
        self.feature_embeddings = nn.Parameter(torch.empty(token_count, d_model))
        nn.init.normal_(self.feature_embeddings, std=0.02)
        self.dropout = nn.Dropout(dropout)

    @property
    def token_count(self) -> int:
        return (1 if self.num_numeric else 0) + self.num_categorical

    def forward(self, numeric_context: Tensor, categorical_context: Tensor) -> Tensor:
        batch_size = numeric_context.shape[0]
        tokens: list[Tensor] = []
        if self.numeric_projection is not None:
            tokens.append(self.numeric_projection(numeric_context).unsqueeze(1))
        for index, embedding in enumerate(self.categorical_embeddings):
            tokens.append(embedding(categorical_context[:, index]).unsqueeze(1))
        if not tokens:
            return numeric_context.new_empty((batch_size, 0, self.feature_embeddings.shape[1]))
        result = torch.cat(tokens, dim=1)
        result = result + self.feature_embeddings.unsqueeze(0)
        return self.dropout(result)


def _encoder_layer(settings: ModelSettings) -> nn.TransformerEncoderLayer:
    return nn.TransformerEncoderLayer(
        d_model=settings.d_model,
        nhead=settings.nhead,
        dim_feedforward=settings.dim_feedforward,
        dropout=settings.dropout,
        activation=settings.activation,
        batch_first=True,
        norm_first=True,
    )


def _decoder_layer(settings: ModelSettings) -> nn.TransformerDecoderLayer:
    return nn.TransformerDecoderLayer(
        d_model=settings.d_model,
        nhead=settings.nhead,
        dim_feedforward=settings.dim_feedforward,
        dropout=settings.dropout,
        activation=settings.activation,
        batch_first=True,
        norm_first=True,
    )


class SpectrumEncoder(nn.Module):
    def __init__(self, dimensions: ModelDimensions, settings: ModelSettings) -> None:
        super().__init__()
        self.reflectance_projection = nn.Linear(1, settings.d_model)
        self.wavelength_embedding = nn.Parameter(
            _wavelength_encoding(dimensions.wavelengths_nm, settings.d_model)
        )
        self.context = ContextTokenEncoder(
            num_numeric=dimensions.num_numeric_context,
            categorical_cardinalities=dimensions.categorical_cardinalities,
            d_model=settings.d_model,
            dropout=settings.dropout,
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, settings.d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        self.encoder = nn.TransformerEncoder(
            _encoder_layer(settings),
            num_layers=settings.spectrum_encoder_layers,
            norm=nn.LayerNorm(settings.d_model),
            enable_nested_tensor=False,
        )
        self.dropout = nn.Dropout(settings.dropout)

    def forward(
        self,
        spectrum_normalized: Tensor,
        numeric_context: Tensor,
        categorical_context: Tensor,
    ) -> Tensor:
        batch_size, wavelength_count = spectrum_normalized.shape
        if wavelength_count != self.wavelength_embedding.shape[0]:
            raise ValueError("Input spectrum width differs from the model.")
        spectrum_tokens = self.reflectance_projection(
            spectrum_normalized.unsqueeze(-1)
        )
        spectrum_tokens = spectrum_tokens + self.wavelength_embedding.unsqueeze(0)
        context_tokens = self.context(numeric_context, categorical_context)
        cls = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat((cls, context_tokens, spectrum_tokens), dim=1)
        return self.encoder(self.dropout(tokens))


class MultiCandidateRecipeDecoder(nn.Module):
    def __init__(
        self,
        dimensions: ModelDimensions,
        settings: ModelSettings,
    ) -> None:
        super().__init__()
        self.num_candidates = settings.num_candidates
        self.num_recipe_channels = dimensions.num_recipe_channels
        self.candidate_queries = nn.Parameter(
            torch.empty(settings.num_candidates, settings.d_model)
        )
        nn.init.normal_(self.candidate_queries, std=0.02)
        self.decoder = nn.TransformerDecoder(
            _decoder_layer(settings),
            num_layers=settings.recipe_decoder_layers,
            norm=nn.LayerNorm(settings.d_model),
        )
        self.amount_head = nn.Linear(settings.d_model, dimensions.num_recipe_channels)
        self.presence_head = nn.Linear(
            settings.d_model, dimensions.num_recipe_channels
        )
        self.confidence_head = nn.Linear(settings.d_model, 1)

    def forward(self, memory: Tensor) -> dict[str, Tensor]:
        batch_size = memory.shape[0]
        queries = self.candidate_queries.unsqueeze(0).expand(batch_size, -1, -1)
        decoded = self.decoder(queries, memory)
        amount_fraction = torch.sigmoid(self.amount_head(decoded))
        presence_logits = self.presence_head(decoded)
        presence_probability = torch.sigmoid(presence_logits)
        recipe = amount_fraction * presence_probability
        return {
            "candidate_recipe_normalized": recipe,
            "candidate_amount_fraction": amount_fraction,
            "candidate_presence_logits": presence_logits,
            "candidate_presence_probability": presence_probability,
            "candidate_confidence_logits": self.confidence_head(decoded).squeeze(-1),
        }


class RecipeToSpectrumTransformer(nn.Module):
    """Learned forward branch used for cycle consistency and candidate ranking."""

    def __init__(self, dimensions: ModelDimensions, settings: ModelSettings) -> None:
        super().__init__()
        self.num_recipe_channels = dimensions.num_recipe_channels
        self.recipe_embeddings = nn.Parameter(
            torch.empty(dimensions.num_recipe_channels, settings.d_model)
        )
        nn.init.normal_(self.recipe_embeddings, std=0.02)
        self.amount_projection = nn.Sequential(
            nn.Linear(1, settings.d_model),
            nn.GELU(),
            nn.Linear(settings.d_model, settings.d_model),
        )
        self.context = ContextTokenEncoder(
            num_numeric=dimensions.num_numeric_context,
            categorical_cardinalities=dimensions.categorical_cardinalities,
            d_model=settings.d_model,
            dropout=settings.dropout,
        )
        self.recipe_encoder = nn.TransformerEncoder(
            _encoder_layer(settings),
            num_layers=settings.forward_recipe_layers,
            norm=nn.LayerNorm(settings.d_model),
            enable_nested_tensor=False,
        )
        self.wavelength_queries = nn.Parameter(
            _wavelength_encoding(dimensions.wavelengths_nm, settings.d_model)
        )
        self.spectrum_decoder = nn.TransformerDecoder(
            _decoder_layer(settings),
            num_layers=settings.forward_spectrum_layers,
            norm=nn.LayerNorm(settings.d_model),
        )
        self.reflectance_head = nn.Linear(settings.d_model, 1)

    def forward(
        self,
        recipe_normalized: Tensor,
        numeric_context: Tensor,
        categorical_context: Tensor,
    ) -> Tensor:
        batch_size, recipe_width = recipe_normalized.shape
        if recipe_width != self.num_recipe_channels:
            raise ValueError("Recipe width differs from the model.")
        recipe_tokens = self.amount_projection(recipe_normalized.unsqueeze(-1))
        recipe_tokens = recipe_tokens + self.recipe_embeddings.unsqueeze(0)
        context_tokens = self.context(numeric_context, categorical_context)
        memory = self.recipe_encoder(torch.cat((context_tokens, recipe_tokens), dim=1))
        queries = self.wavelength_queries.unsqueeze(0).expand(batch_size, -1, -1)
        decoded = self.spectrum_decoder(queries, memory)
        return torch.sigmoid(self.reflectance_head(decoded).squeeze(-1))


class EndToEndRecipeTransformer(nn.Module):
    """Generate several recipes and reconstruct their expected spectra."""

    def __init__(self, dimensions: ModelDimensions, settings: ModelSettings) -> None:
        super().__init__()
        self.dimensions = dimensions
        self.settings = settings
        self.spectrum_encoder = SpectrumEncoder(dimensions, settings)
        self.recipe_decoder = MultiCandidateRecipeDecoder(dimensions, settings)
        self.forward_model = RecipeToSpectrumTransformer(dimensions, settings)

    def generate_recipes(
        self,
        spectrum_normalized: Tensor,
        numeric_context: Tensor,
        categorical_context: Tensor,
    ) -> dict[str, Tensor]:
        memory = self.spectrum_encoder(
            spectrum_normalized, numeric_context, categorical_context
        )
        return self.recipe_decoder(memory)

    def predict_spectrum(
        self,
        recipe_normalized: Tensor,
        numeric_context: Tensor,
        categorical_context: Tensor,
    ) -> Tensor:
        return self.forward_model(
            recipe_normalized, numeric_context, categorical_context
        )

    def forward(
        self,
        spectrum_normalized: Tensor,
        numeric_context: Tensor,
        categorical_context: Tensor,
        *,
        true_recipe_normalized: Tensor | None = None,
        include_cycle: bool = True,
    ) -> dict[str, Tensor]:
        output = self.generate_recipes(
            spectrum_normalized, numeric_context, categorical_context
        )
        batch_size, candidate_count, recipe_width = output[
            "candidate_recipe_normalized"
        ].shape
        if include_cycle:
            flattened_recipes = output["candidate_recipe_normalized"].reshape(
                batch_size * candidate_count, recipe_width
            )
            numeric_repeated = numeric_context.repeat_interleave(candidate_count, dim=0)
            categorical_repeated = categorical_context.repeat_interleave(
                candidate_count, dim=0
            )
            cycle = self.predict_spectrum(
                flattened_recipes, numeric_repeated, categorical_repeated
            )
            output["candidate_spectra"] = cycle.reshape(
                batch_size, candidate_count, -1
            )
        if true_recipe_normalized is not None:
            output["true_recipe_spectrum"] = self.predict_spectrum(
                true_recipe_normalized, numeric_context, categorical_context
            )
        return output

    def set_training_phase(
        self, phase: Literal["forward", "inverse", "joint"]
    ) -> None:
        if phase not in {"forward", "inverse", "joint"}:
            raise ValueError(f"Unknown training phase: {phase}")
        inverse_enabled = phase in {"inverse", "joint"}
        forward_enabled = phase in {"forward", "joint"}
        for parameter in self.spectrum_encoder.parameters():
            parameter.requires_grad_(inverse_enabled)
        for parameter in self.recipe_decoder.parameters():
            parameter.requires_grad_(inverse_enabled)
        for parameter in self.forward_model.parameters():
            parameter.requires_grad_(forward_enabled)
