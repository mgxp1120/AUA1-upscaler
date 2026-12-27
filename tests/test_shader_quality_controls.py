import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ShaderQualityControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shader = (ROOT / "src" / "shaders.hlsl").read_text(encoding="utf-8")

    def test_online_hud_protection_reaches_neural_residual(self):
        self.assertIn("float hudKeep = saturate(hudProtect) * hudStructure;", self.shader)
        self.assertIn("residual *= lerp(1.0, .58, hudKeep);", self.shader)

    def test_hud_protection_uses_local_structure_without_a_new_pass(self):
        self.assertIn("lineCoherence", self.shader)
        self.assertIn("centerPrior", self.shader)
        self.assertIn("borderPrior", self.shader)
        self.assertIn("void cs_temporal", self.shader)


if __name__ == "__main__":
    unittest.main()
