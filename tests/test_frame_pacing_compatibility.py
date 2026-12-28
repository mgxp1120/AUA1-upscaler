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
        self.assertIn("if (pendingFrame) ++gpuBusyDeferrals", self.main)
        self.assertIn("WaitForSingleObjectEx(latencyHandle, 0, FALSE)", self.main)

    def test_overlay_presentation_is_nonblocking_and_latency_limited(self):
        self.assertIn("DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT", self.main)
        self.assertIn("SetMaximumFrameLatency(1)", self.main)
        self.assertIn("syncEnabled()\n        ? chain->Present(1, 0)\n        : chain->Present(0, DXGI_PRESENT_DO_NOT_WAIT)", self.main)
        self.assertIn("VSync do monitor", self.main)
        self.assertIn("DXGI_PRESENT_DO_NOT_WAIT", self.main)
        self.assertIn("GetFrameLatencyWaitableObject", self.main)
        self.assertIn("DXGI_ERROR_WAS_STILL_DRAWING", self.main)
        self.assertIn("slotHeld = false;\n        slotWaitSince = 0;", self.main)

    def test_free_threaded_capture_callback_only_signals_the_render_thread(self):
        self.assertIn("pool.FrameArrived([](auto&&, auto&&) {", self.main)
        self.assertIn("frameArrivalCallbacks.fetch_add(1, std::memory_order_relaxed)", self.main)
        self.assertIn("SetEvent(frameEvent);", self.main)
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
        self.assertIn("MsgWaitForMultipleObjects(handleCount, waitHandles, FALSE", self.main)
        self.assertIn("gpuFrameGate.completionEvent()", self.main)
        self.assertIn("timeoutMs = 2", self.main)
        self.assertIn("work && !needSlot && !needGpu) timeoutMs = 8", self.main)
        self.assertNotIn("WaitForSingleObject(frameEvent, 4)", self.main)

    def test_capture_coalescing_drops_are_counted_separately(self):
        self.assertIn("if (pendingFrame) ++captureStaleDrops", self.main)
        self.assertIn("substit %d / adiamentos GPU %d / recusas %d", self.main)

    def test_wgc_source_cadence_samples_every_drained_frame_before_coalescing(self):
        drain = self.main.split("while (auto f = pool.TryGetNextFrame()) {", 1)[1].split("\n    }", 1)[0]
        self.assertIn("updateCaptureTiming(f);", drain)
        self.assertIn("pendingFrame = f;", drain)
        self.assertNotIn("updateCaptureTiming(frame)", self.main)

    def test_capture_timing_uses_wgc_compositor_timestamp(self):
        self.assertIn("frame.SystemRelativeTime().count()", self.main)
        self.assertIn("captureAgeMs", self.main)
        self.assertIn("captureIntervalMs", self.main)

    def test_capture_age_is_updated_while_waiting_between_frames(self):
        self.assertIn("LONGLONG lastCaptureQpc{}", self.main)
        self.assertIn("void updateCaptureAge();", self.main)
        self.assertIn("void updateCaptureAge() {", self.main)
        self.assertIn("updateCaptureAge();", self.main)
        self.assertIn("pollGpuFrameGate();\n    applyPendingOutputScale();\n    updateCaptureAge();", self.main)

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

    def test_single_slot_pending_count_never_reads_past_the_array(self):
        gate = self.main.split("class GpuFrameGate {", 1)[1].split("\n\nHWND ui", 1)[0]
        self.assertIn("std::array<Slot, 1> slots_", self.main)
        self.assertIn("for (auto const& slot : slots_) count += slot.pending ? 1u : 0u;", gate)
        self.assertNotIn("slots_[1]", gate)

    def test_gpu_fence_completion_is_event_driven_with_query_fallback(self):
        self.assertIn("#include <d3d11_4.h>", self.main)
        self.assertIn("CreateFence(0, D3D11_FENCE_FLAG_NONE", self.main)
        self.assertIn("SetEventOnCompletion(value, completionEvent_)", self.main)
        self.assertIn("context4_->Signal(fence_.get(), value)", self.main)
        self.assertIn("D3D11_QUERY_EVENT", self.main)
        self.assertIn("D3D11_ASYNC_GETDATA_DONOTFLUSH", self.main)

    def test_capture_diagnostics_separate_arrivals_pool_drain_and_fresh_frames(self):
        self.assertIn("frameArrivalCallbacks.fetch_add(1, std::memory_order_relaxed)", self.main)
        self.assertIn("const double callbackFps =", self.main)
        self.assertIn("const double poolFramesFps =", self.main)
        self.assertIn("const double timestampFps = captureIntervalMs > 0.0 ? 1000.0 / captureIntervalMs : 0.0;", self.main)
        self.assertIn("WGC %.0f/s | pool %.0f/s | novos ~%.1f/s", self.main)
        self.assertNotIn("Captura %.0f (intervalo", self.main)

    def test_gpu_completion_event_is_polled_even_when_no_capture_is_pending(self):
        self.assertIn("gpuFrameGate.poll(ctx.get());", self.main)
        self.assertIn("const bool needGpu = gpuFrameGate.pendingCount() > 0;", self.main)
        self.assertNotIn("const bool needGpu = work && gpuFrameGate.pendingCount() > 0;", self.main)

    def test_automatic_sharpness_bypass_responds_to_sustained_gpu_pressure(self):
        self.assertIn("const float effectiveSharpness = adaptiveSharpnessBypass ? 0.0f : requestedSharpness;", self.main)
        self.assertIn("drawGpuMs >= 6.0 || gpuBusyDeferrals >= 4 || captureAgeMs >= 55.0", self.main)
        self.assertIn("sharpnessStableWindows >= 6", self.main)
        self.assertIn("drawGpuMs <= 3.5", self.main)
        self.assertIn("nitidez %ls", self.main)
        self.assertIn('adaptiveSharpnessBypass ? L"reduzida" : L"normal"', self.main)
        self.assertIn("UINT(ai > 0)", self.main)

    def test_adaptive_dxgi_back_buffer_scale_is_bounded_and_hysteretic(self):
        self.assertIn("constexpr float kAdaptiveOutputScales[]{1.0f, 0.85f, 0.70f};", self.main)
        self.assertIn("chain->ResizeBuffers(0, width, height", self.main)
        self.assertIn("DXGI_FORMAT_UNKNOWN, swapChainFlags", self.main)
        self.assertIn("DXGI_SCALING_STRETCH", self.main)
        self.assertIn("drawGpuMs >= 8.0", self.main)
        self.assertIn("gpuBusyDeferrals >= 8 || captureAgeMs >= 60.0", self.main)
        self.assertIn("drawGpuMs <= 5.5", self.main)
        self.assertIn("outputStableWindows >= 8", self.main)
        self.assertIn("applyPendingOutputScale();", self.main)
        self.assertIn("WaitForSingleObjectEx(latencyHandle, 0, FALSE)", self.main)
        self.assertIn("saida %u%%", self.main)
        self.assertIn("float drawScale[2], reserved[2];", self.main)

    def test_output_viewports_scale_with_the_dxgi_back_buffer(self):
        self.assertIn("float(DW) * outputScaleX, float(DH) * outputScaleY", self.main)
        self.assertIn("w * outputScaleX, h * outputScaleY", self.main)
        self.assertIn("{outputScaleX, outputScaleY}, {0.0f, 0.0f}", self.main)
        self.assertIn("static_assert(sizeof(CB) == 64", self.main)

    def test_gpu_gate_try_begin_does_not_consume_completion_outside_telemetry(self):
        gate = self.main.split("class GpuFrameGate {", 1)[1].split("\n\nHWND ui", 1)[0]
        try_begin = gate.split("bool tryBegin(", 1)[1].split("void submit(", 1)[0]
        self.assertIn("Completion is polled by the instrumented render loop", try_begin)
        self.assertNotIn("poll(context);", try_begin)
        self.assertIn("void pollGpuFrameGate()", self.main)
        self.assertIn("gpuCompletionLastMs = elapsed;", self.main)

    def test_dxgi_slot_wait_and_gpu_completion_latency_are_measured_separately(self):
        self.assertIn("void beginSwapSlotWait()", self.main)
        self.assertIn("if (needSlot) beginSwapSlotWait();", self.main)
        self.assertIn("swapWaitStartQpc", self.main)
        self.assertIn("swapWaitMisses", self.main)
        self.assertIn("swapWaitTimeouts", self.main)
        self.assertIn("void pollGpuFrameGate()", self.main)
        self.assertIn("gpuCompletionLastMs", self.main)
        self.assertIn("gpuCompletionPeakMs", self.main)
        self.assertIn("gpuFrameGate.submit(ctx.get());\n    LARGE_INTEGER submitQpc{}", self.main)
        self.assertIn("wake F%u L%u G%u T%u", self.main)

    def test_present_cpu_time_and_per_process_local_memory_budget_are_measured(self):
        self.assertIn("presentCpuMs = double(presentEnd.QuadPart - presentStart.QuadPart)", self.main)
        self.assertIn("com_ptr<IDXGIAdapter3> memoryAdapter", self.main)
        self.assertIn("QueryVideoMemoryInfo(", self.main)
        self.assertIn("DXGI_MEMORY_SEGMENT_GROUP_LOCAL", self.main)
        self.assertIn("VRAM %ls", self.main)

if __name__ == "__main__":
    unittest.main()
