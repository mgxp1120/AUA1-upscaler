import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class OnlineLearningIntegrationTests(unittest.TestCase):
    def test_shader_and_cmake_include_online_sampler(self):
        shader = (ROOT / "src" / "shaders.hlsl").read_text(encoding="utf-8")
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("void cs_learn", shader)
        self.assertIn("OutLearn[id.xy]", shader)
        self.assertIn("cs_learn", cmake)

    def test_render_path_uses_bounded_nonblocking_readback(self):
        main = (ROOT / "src" / "main.cpp").read_text(encoding="utf-8")
        self.assertIn("kLearnIntervalFrames = 120", main)
        self.assertIn("D3D11_ASYNC_GETDATA_DONOTFLUSH", main)
        self.assertIn("D3D11_MAP_FLAG_DO_NOT_WAIT", main)
        self.assertIn("learningReadbacks.size()", main)
        self.assertIn("catch (winrt::hresult_error const&)", main)
        self.assertIn("if (!learnShader)", main)

    def test_online_model_is_optional_and_persisted_per_game(self):
        main = (ROOT / "src" / "main.cpp").read_text(encoding="utf-8")
        learner = (ROOT / "src" / "online_learning.h").read_text(encoding="utf-8")
        self.assertIn('L"OnlineLearning"', main)
        self.assertIn("learningProfilePath(game)", main)
        self.assertIn("learningRate = 0.012f", learner)
        self.assertIn("saveModel()", learner)
        self.assertIn("WritePrivateProfileStringW", learner)

    def test_learned_parameters_reach_compositor(self):
        shader = (ROOT / "src" / "shaders.hlsl").read_text(encoding="utf-8")
        main = (ROOT / "src" / "main.cpp").read_text(encoding="utf-8")
        for name in ("neuralGain", "hudProtect", "temporalTrust", "residualLimit"):
            self.assertIn(name, shader)
            self.assertIn(name, main)


if __name__ == "__main__":
    unittest.main()


class OverlayPacingTests(unittest.TestCase):
    def test_overlay_does_not_impose_a_second_vsync_clock(self):
        main = (ROOT / "src" / "main.cpp").read_text(encoding="utf-8")
        self.assertIn("chain->Present(0, DXGI_PRESENT_DO_NOT_WAIT)", main)
        self.assertNotIn("Present(syncEnabled() ? 1 : 0", main)
        self.assertIn("DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT", main)
        self.assertIn("SetMaximumFrameLatency(1)", main)
        self.assertIn("gpuFrameGate.tryBegin(ctx.get())", main)
        self.assertIn("D3D11_ASYNC_GETDATA_DONOTFLUSH", main)
        self.assertIn("GetFrameLatencyWaitableObject", main)
        self.assertNotIn("Present(syncToVBlank", main)
        self.assertIn("VSync do monitor", main)
        self.assertIn("Sincroniza o overlay ao monitor; não limita o FPS do jogo.", main)
