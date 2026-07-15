from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from color_recipe.artifact import (
    build_dimensions,
    load_artifact,
    save_artifact,
)
from color_recipe.config import AppConfig, ModelSettings, TrainingSettings
from color_recipe.data import load_table, split_indices
from color_recipe.demo import generate_demo
from color_recipe.inference import iter_predictions
from color_recipe.model import EndToEndRecipeTransformer
from color_recipe.preprocessing import Preprocessor
from color_recipe.trainer import TrainResult


class ArtifactInferenceTest(unittest.TestCase):
    def test_round_trip_and_quantized_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path, data_path = generate_demo(root / "data", rows=100, seed=4)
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
                    batch_size=16,
                    amp=False,
                ),
            )
            raw = load_table(data_path, config.data)
            preprocessor = Preprocessor.fit(
                raw, config.data, split_indices(raw, "train")
            )
            prepared = preprocessor.transform(raw)
            model = EndToEndRecipeTransformer(
                build_dimensions(config, preprocessor), config.model
            )
            result = TrainResult(
                history=(),
                best_epoch=0,
                best_validation_metrics={},
                device="cpu",
            )
            artifact_path = save_artifact(
                root / "artifact",
                model=model,
                config=config,
                preprocessor=preprocessor,
                result=result,
            )
            loaded = load_artifact(artifact_path, device="cpu")
            predictions = list(
                iter_predictions(
                    loaded,
                    prepared.take(np.asarray([0, 1], dtype=np.int64)),
                    batch_size=2,
                    top_k=2,
                )
            )
            self.assertEqual(len(predictions), 2)
            self.assertGreaterEqual(len(predictions[0]["candidates"]), 1)
            for amount in predictions[0]["candidates"][0]["amounts"].values():
                self.assertGreaterEqual(amount, 0.0)


if __name__ == "__main__":
    unittest.main()

