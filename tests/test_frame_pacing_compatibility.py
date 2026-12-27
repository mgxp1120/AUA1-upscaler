import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class FramePacingCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = (ROOT / "src" / "main.cpp").read_text(encoding="utf-8")
        cls.readme = (ROOT / "README.md").read_text(encoding="utf-8")

    def test_gpu_work_submission_is_bounded_and_nonblocking(self):
        self.assertIn("std::array<Slot, 1> slots_", self.main)
        self.assertIn("context->GetData(slot.complete.get()", self.main)
        self.assertIn("D3D11_ASYNC_GETDATA_DONOTFLUSH", self.main)
        self.assertIn("gpuFrameGate.tryBegin(ctx.get())", self.main)
        self.assertIn("if (pendingFrame) ++gpuBusyDrops", self.main)
        self.assertIn("WaitForSingleObjectEx(latencyHandle, 0, FALSE)", self.main)

    def test_overlay_presentation_is_nonblocking_and_latency_limited(self):
        self.assertIn("DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT", self.main)
        self.assertIn("SetMaximumFrameLatency(1)", self.main)
        self.assertIn("chain->Present(0, DXGI_PRESENT_DO_NOT_WAIT)", self.main)
        self.assertNotIn("Present(syncEnabled() ? 1 : 0", self.main)
        self.assertIn("Ritmo adaptativo", self.main)
        self.assertIn("GetFrameLatencyWaitableObject", self.main)
        self.assertIn("DXGI_ERROR_WAS_STILL_DRAWING", self.main)
        self.assertIn("slotHeld = false;\n        slotWaitSince = 0;", self.main)

    def test_free_threaded_capture_callback_only_signals_the_render_thread(self):
        self.assertIn("pool.FrameArrived([](auto&&, auto&&) { SetEvent(frameEvent); });", self.main)
        self.assertNotIn("ID3D11Multithread", self.main)
        self.assertNotIn("SetMultithreadProtected(TRUE)", self.main)
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("WINVER=0x0A00", cmake)
        self.assertIn("_WIN32_WINNT=0x0A00", cmake)

    def test_profiler_samples_one_in_eight_frames_and_resets_skipped_frame_state(self):
        self.assertIn("frameCounter_++ & 7u", self.main)
        self.assertIn("amostra 1/8", self.main)
        self.assertIn("if (!active_) { frameAttempted_ = false; return; }", self.main)


    def test_overlay_does_not_raise_gpu_or_cpu_scheduling_priority(self):
        self.assertNotIn("D3DKMTSetProcessSchedulingPriorityClass", self.main)
        self.assertNotIn("SetGPUThreadPriority", self.main)
        self.assertNotIn("SetPriorityClass(GetCurrentProcess()", self.main)
        self.assertNotIn("timeBeginPeriod(1)", self.main)

    def test_message_loop_waits_for_capture_event_without_four_ms_spin(self):
        self.assertIn("MsgWaitForMultipleObjects(needSlot ? 2 : 1, waitHandles, FALSE", self.main)
        self.assertNotIn("WaitForSingleObject(frameEvent, 4)", self.main)
        self.assertIn("work && !needSlot ? 8 : 50", self.main)

    def test_capture_coalescing_drops_are_counted_separately(self):
        self.assertIn("if (pendingFrame) ++captureStaleDrops", self.main)
        self.assertIn("descartes captura %d / GPU %d / Present %d", self.main)

    def test_capture_timing_uses_wgc_compositor_timestamp(self):
        self.assertIn("frame.SystemRelativeTime().count()", self.main)
        self.assertIn("captureAgeMs", self.main)
        self.assertIn("captureIntervalMs", self.main)

    def test_owned_game_windows_keep_overlay_active(self):
        self.assertIn("GetAncestor(foreground, GA_ROOTOWNER) == game", self.main)
        self.assertIn("gamePid == foregroundPid", self.main)

    def test_capture_crop_matches_actual_frame_bounds(self):
        self.assertIn("textureIsClient", self.main)
        self.assertIn("matchesTexture(dwmBounds)", self.main)
        self.assertIn("matchesTexture(windowBounds)", self.main)

    def test_capture_compatibility_limits_are_documented(self):
        self.assertIn("tela cheia exclusiva", self.readme.lower())
        self.assertIn("anti-cheat", self.readme.lower())


if __name__ == "__main__":
    unittest.main()
