import tempfile
import unittest
from pathlib import Path

import numpy as np
from skimage.io import imsave

from tools.train_game_dataset import edge_weights, export_hlsl, forward, global_gradient_clip, load_dataset, make_samples


class GameDatasetTrainerTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        y, x = np.mgrid[0:96, 0:96]
        self.image = np.stack(
            [((x * 3 + y) % 256), ((y * 5 + 20) % 256), (((x // 4 + y // 7) % 2) * 255)],
            axis=-1,
        ).astype(np.uint8)

    def test_patch_shapes_and_finite_values(self):
        gray = self.image[..., 0] * 0.299 / 255.0 + self.image[..., 1] * 0.587 / 255.0 + self.image[..., 2] * 0.114 / 255.0
        features, targets = make_samples(gray.astype(np.float32), 64, self.rng)
        self.assertEqual(features.shape, (64, 9, 9))
        self.assertEqual(targets.shape, (64, 4))
        self.assertTrue(np.isfinite(features).all())
        self.assertTrue(np.isfinite(targets).all())

    def test_file_level_validation_split(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for index in range(5):
                imsave(folder / f"scene_{index}.png", self.image)
            x_train, t_train, x_val, t_val, train_files, val_files = load_dataset(
                folder, 24, self.rng
            )
            self.assertEqual(len(train_files) + len(val_files), 5)
            self.assertFalse(set(train_files) & set(val_files))
            self.assertEqual(x_train.shape, (len(train_files) * 24, 9, 9))
            self.assertEqual(t_train.shape, (len(train_files) * 24, 4))
            self.assertEqual(x_val.shape, (len(val_files) * 24, 9, 9))
            self.assertEqual(t_val.shape, (len(val_files) * 24, 4))

    def test_capture_folders_are_kept_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for group in ("capture_a", "capture_b", "capture_c", "capture_d", "capture_e"):
                (folder / group).mkdir()
                for frame in range(3):
                    imsave(folder / group / f"frame_{frame:04d}.png", self.image)
            *_, train_files, val_files = load_dataset(folder, 8, self.rng)
            train_groups = {Path(name).parent.name for name in train_files}
            validation_groups = {Path(name).parent.name for name in val_files}
            self.assertFalse(train_groups & validation_groups)
            self.assertTrue(train_groups)
            self.assertTrue(validation_groups)

    def test_edge_weights_prioritize_structured_patches(self):
        flat = np.zeros((2, 9, 9), dtype=np.float32)
        edge = flat.copy()
        edge[:, 4, 5] = 1.0
        weights = edge_weights(np.concatenate([flat[:1], edge[:1]], axis=0))
        self.assertEqual(weights.shape, (2, 1))
        self.assertGreater(float(weights[1, 0]), float(weights[0, 0]))
        self.assertTrue(np.isfinite(weights).all())

    def test_global_gradient_clipping(self):
        gradients = [np.full((4,), 3.0, dtype=np.float32), np.full((2,), 4.0, dtype=np.float32)]
        clipped, original_norm = global_gradient_clip(gradients, max_norm=1.0)
        clipped_norm = np.sqrt(sum(float(np.sum(g * g)) for g in clipped))
        self.assertGreater(original_norm, 1.0)
        self.assertAlmostEqual(float(clipped_norm), 1.0, places=5)

    def test_forward_and_hlsl_export_shapes(self):
        params = [
            np.zeros((9, 8), np.float32), np.zeros(8, np.float32),
            np.zeros((72, 8), np.float32), np.zeros(8, np.float32),
            np.zeros((8, 4), np.float32), np.zeros(4, np.float32),
        ]
        prediction = forward(np.zeros((7, 9, 9), np.float32), params)[0]
        self.assertEqual(prediction.shape, (7, 4))
        hlsl = export_hlsl(params)
        self.assertIn("static const float4 W1[18]", hlsl)
        self.assertIn("static const float4x4 W2[36]", hlsl)
        self.assertIn("static const float4x4 W3a", hlsl)
        self.assertIn("static const float4x4 W3b", hlsl)


if __name__ == "__main__":
    unittest.main()
