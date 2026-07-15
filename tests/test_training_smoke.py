from __future__ import annotations

from dataclasses import replace
import tempfile
import unittest

from color_recipe.artifact import build_dimensions
from color_recipe.config import AppConfig, ModelSettings, TrainingSettings
from color_recipe.data import TorchRecipeDataset, load_table, split_indices
from color_recipe.demo import generate_demo
from color_recipe.model import EndToEndRecipeTransformer
from color_recipe.preprocessing import Preprocessor
from color_recipe.trainer import train_model


class TrainingSmokeTest(unittest.TestCase):
    def test_two_phase_training_completes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path, data_path = generate_demo(directory, rows=100, seed=8)
            config = AppConfig.load(config_path)
            config = replace(
                config,
                model=ModelSettings(
                    d_model=16,
                    nhead=4,
                    spectrum_encoder_layers=1,
                    recipe_decoder_layers=1,
                    forward_recipe_layers=1,
                    forward_spectrum_layers=1,
                    dim_feedforward=32,
                    dropout=0.0,
                    num_candidates=2,
                ),
                training=TrainingSettings(
                    epochs=2,
                    forward_pretrain_epochs=1,
                    batch_size=20,
                    learning_rate=1e-3,
                    warmup_steps=1,
                    early_stopping_patience=2,
                    device="cpu",
                    amp=False,
                ),
            )
            raw = load_table(data_path, config.data)
            train_indices = split_indices(raw, "train")
            validation_indices = split_indices(raw, "validation")
            preprocessor = Preprocessor.fit(raw, config.data, train_indices)
            prepared = preprocessor.transform(raw)
            model = EndToEndRecipeTransformer(
                build_dimensions(config, preprocessor), config.model
            )
            result = train_model(
                model,
                TorchRecipeDataset(prepared.take(train_indices)),
                TorchRecipeDataset(prepared.take(validation_indices)),
                config.training,
                log=lambda _: None,
            )
            self.assertEqual(result.best_epoch, 2)
            self.assertIn("selected_recipe_mae", result.best_validation_metrics)


if __name__ == "__main__":
    unittest.main()

