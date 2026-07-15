from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from color_recipe.config import AppConfig
from color_recipe.data import load_table, split_indices
from color_recipe.demo import generate_demo
from color_recipe.preprocessing import Preprocessor


class DataPreprocessingTest(unittest.TestCase):
    def test_demo_load_split_and_transform(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path, data_path = generate_demo(directory, rows=120, seed=3)
            config = AppConfig.load(config_path)
            raw = load_table(data_path, config.data)
            train_indices = split_indices(raw, "train")
            validation_indices = split_indices(raw, "validation")
            test_indices = split_indices(raw, "test")
            self.assertEqual(len(raw), 120)
            self.assertGreater(train_indices.size, validation_indices.size)
            self.assertEqual(validation_indices.size, test_indices.size)

            preprocessor = Preprocessor.fit(raw, config.data, train_indices)
            prepared = preprocessor.transform(raw)
            self.assertEqual(prepared.spectra_raw.shape, (120, 31))
            self.assertEqual(prepared.recipes_normalized.shape, (120, 4))
            self.assertTrue(np.all(prepared.recipes_normalized >= 0))
            self.assertTrue(np.all(prepared.recipes_normalized <= 1))
            self.assertEqual(prepared.numeric_context.shape, (120, 2))
            self.assertEqual(prepared.categorical_context.shape, (120, 2))

            target = Path(directory) / "preprocessor.json"
            preprocessor.save(target)
            restored = Preprocessor.load(target)
            np.testing.assert_allclose(restored.recipe_max, preprocessor.recipe_max)
            self.assertEqual(
                restored.categorical_cardinalities,
                preprocessor.categorical_cardinalities,
            )


if __name__ == "__main__":
    unittest.main()

