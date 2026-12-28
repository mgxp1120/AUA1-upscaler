import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ShaderQualityControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shader = (ROOT / "src" / "shaders.hlsl").read_text(encoding="utf-8")

    def test_history_output_skips_all_neighbour_reads_when_sharpness_is_zero(self):
        path = self.shader.split("int2 p = int2(i.pos.xy - off)", 1)[1].split("float3 n =", 1)[0]
        self.assertIn("float3 c = H(p);", path)
        self.assertIn("if (sharp <= 0.001) return float4(c, 1);", path)
        self.assertNotIn("H(p + int2(0, -1))", path)
        self.assertNotIn("H(p + int2(0, 1))", path)
        self.assertNotIn("H(p + int2(-1, 0))", path)
        self.assertNotIn("H(p + int2(1, 0))", path)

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
