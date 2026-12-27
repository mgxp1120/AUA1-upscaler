import importlib.util
import tempfile
import unittest
from pathlib import Path

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("PIL") is None:
    class AdvancedTrainerTests(unittest.TestCase):
        @unittest.skip("treinador avançado opcional requer torch e Pillow")
        def test_optional_training_dependencies(self):
            pass
else:
    import numpy as np
    import torch

    from tools import train_advanced as trainer

    class AdvancedTrainerTests(unittest.TestCase):
        def _round_trip(self, model, exporter, loader):
            model.eval()
            sample = torch.linspace(0.05, 0.95, 9 * 9).reshape(1, 1, 9, 9)
            with torch.no_grad():
                expected = model(sample).cpu().numpy()
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "weights.hlsli"
                path.write_text(exporter(model), encoding="utf-8")
                loaded = loader(path).eval()
            with torch.no_grad():
                actual = loaded(sample).cpu().numpy()
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)

        def test_leve_hlsl_round_trip(self):
            model = trainer._load_leve(trainer.ROOT / "src" / "weights.hlsli")
            self._round_trip(model, trainer.export_leve, trainer._load_leve)

        def test_alta_hlsl_round_trip(self):
            model = trainer._load_alta(trainer.ROOT / "src" / "weights_hq.hlsli")
            self._round_trip(model, trainer.export_alta, trainer._load_alta)


        def test_alta_input_normalization_matches_shader(self):
            model = trainer._load_alta(trainer.ROOT / "src" / "weights_hq.hlsli").eval()
            sample = torch.linspace(0.1, 0.9, 49).reshape(1, 1, 7, 7)
            with torch.no_grad():
                expected = model.conv1((sample - 0.5) * 2.0)
                expected = model.act(expected)
                expected = model.act(model.conv2(expected))
                expected = model.act(model.conv3(expected))
                expected = model.conv4(expected)
                expected = expected[:, :, 3, 3]
                actual = model(sample)
            np.testing.assert_allclose(actual.cpu().numpy(), expected.cpu().numpy(), rtol=1e-6, atol=1e-7)

        def test_center_reticle_is_included_in_hud_supervision(self):
            rng = np.random.default_rng(17)
            image = np.full((180, 240, 3), 0.35, dtype=np.float32)
            with_hud, mask = trainer.add_synthetic_hud(image, rng)
            self.assertEqual(with_hud.shape, image.shape)
            # The reticle is centered (with only a tiny random offset); this
            # window isolates the central aim marker from corner HUD panels.
            self.assertGreater(float(mask[55:125, 85:155].sum()), 0.0)

        def test_builtin_reference_set_is_expanded(self):
            names = {name for name, _ in trainer.builtin_images()}
            self.assertIn("skimage:brick", names)
            self.assertIn("skimage:retina", names)
            self.assertIn("skimage:checkerboard", names)
            self.assertGreaterEqual(len(names), 15)

        def test_hud_mask_and_patch_shapes(self):
            rng = np.random.default_rng(42)
            image = rng.random((160, 192, 3), dtype=np.float32)
            with_hud, mask = trainer.add_synthetic_hud(image, rng)
            self.assertEqual(with_hud.shape, image.shape)
            self.assertEqual(mask.shape, image.shape[:2])
            self.assertGreater(float(mask.sum()), 0)
            hr, lr, hr_mask = trainer.make_degraded_pair(with_hud, mask, rng)
            x, target, weights = trainer.sample_patches(hr, lr, hr_mask, 64, rng, 5)
            self.assertEqual(x.shape, (64, 1, 5, 5))
            self.assertEqual(target.shape, (64, 4))
            self.assertEqual(weights.shape, (64, 4))
            self.assertTrue(np.isfinite(x).all() and np.isfinite(target).all() and np.isfinite(weights).all())
            self.assertGreater(float(weights.max()), 1.5)


if __name__ == "__main__":
    unittest.main()
