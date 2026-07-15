from __future__ import annotations

import unittest

import torch

from color_recipe.config import ModelSettings, TrainingSettings
from color_recipe.losses import compute_losses
from color_recipe.model import EndToEndRecipeTransformer, ModelDimensions


def tiny_model() -> EndToEndRecipeTransformer:
    dimensions = ModelDimensions(
        wavelengths_nm=tuple(float(value) for value in range(400, 701, 10)),
        num_recipe_channels=4,
        num_numeric_context=2,
        categorical_cardinalities=(4, 5),
    )
    settings = ModelSettings(
        d_model=16,
        nhead=4,
        spectrum_encoder_layers=1,
        recipe_decoder_layers=1,
        forward_recipe_layers=1,
        forward_spectrum_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        num_candidates=3,
    )
    return EndToEndRecipeTransformer(dimensions, settings)


class ModelTest(unittest.TestCase):
    def test_shapes_bounds_and_backward(self) -> None:
        torch.manual_seed(1)
        model = tiny_model()
        spectrum = torch.rand(3, 31)
        recipe = torch.rand(3, 4)
        numeric = torch.rand(3, 2)
        categorical = torch.zeros(3, 2, dtype=torch.long)
        output = model(
            spectrum,
            numeric,
            categorical,
            true_recipe_normalized=recipe,
        )
        self.assertEqual(output["candidate_recipe_normalized"].shape, (3, 3, 4))
        self.assertEqual(output["candidate_spectra"].shape, (3, 3, 31))
        self.assertEqual(output["true_recipe_spectrum"].shape, (3, 31))
        self.assertTrue(
            torch.all(output["candidate_recipe_normalized"] >= 0).item()
        )
        self.assertTrue(
            torch.all(output["candidate_recipe_normalized"] <= 1).item()
        )

        settings = TrainingSettings(
            epochs=2,
            forward_pretrain_epochs=1,
            batch_size=3,
            amp=False,
        )
        losses = compute_losses(
            output, recipe, spectrum, settings, phase="joint"
        )
        losses["total"].backward()
        self.assertIsNotNone(model.recipe_decoder.amount_head.weight.grad)
        self.assertIsNotNone(model.forward_model.reflectance_head.weight.grad)

    def test_inverse_phase_freezes_forward_parameters(self) -> None:
        model = tiny_model()
        model.set_training_phase("inverse")
        self.assertTrue(
            all(not parameter.requires_grad for parameter in model.forward_model.parameters())
        )
        self.assertTrue(
            all(parameter.requires_grad for parameter in model.recipe_decoder.parameters())
        )


if __name__ == "__main__":
    unittest.main()

