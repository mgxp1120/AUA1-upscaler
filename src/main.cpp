// AUA1 - AI Upscaling Anywhere 1 (optimized prototype)
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3d11_4.h>
#include <dxgi1_5.h>
#include <dwmapi.h>
#include <magnification.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <algorithm>
#include <cmath>
#include <array>
#include <chrono>
#include <cstddef>
#include <cwchar>
#include <initializer_list>
#include <utility>
#include <vector>
#include <string>
#include <atomic>
#include <mutex>
#include <thread>
#include <cstring>
#include <cstdint>
#include "cs_motion.h"
#include "cs_conv1.h"
#include "cs_conv2.h"
#include "cs_temporal.h"
#include "cs_learn.h"
#include "online_learning.h"
#include "cs_h1.h"
#include "cs_h2.h"
#include "cs_h3.h"
#include "vs_main.h"
#include "ps_sharp.h"
#include "ps_cursor.h"
// Notebooks hibridos: usar a mesma GPU dedicada do jogo (evita copia entre GPUs).
extern "C" { __declspec(dllexport) DWORD NvOptimusEnablement = 1;
             __declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1; }
using winrt::com_ptr;
using winrt::check_hresult;
namespace cap = winrt::Windows::Graphics::Capture;
namespace wdx = winrt::Windows::Graphics::DirectX;
constexpr auto FMT = wdx::DirectXPixelFormat::B8G8R8A8UIntNormalized;

struct Tex { com_ptr<ID3D11Texture2D> t; com_ptr<ID3D11ShaderResourceView> s; com_ptr<ID3D11UnorderedAccessView> u; };
struct CB {
    UINT src[2], dst[2]; float sharp; UINT flags; float off[2];
    float neuralGain, hudProtect, temporalTrust, residualLimit;
    float drawScale[2], reserved[2];
};
static_assert(sizeof(CB) == 64, "HLSL constant-buffer layout must stay 16-byte aligned");

enum class GpuStage : size_t { Capture, Motion, Neural, Composite, Presentation, Count };

class GpuProfiler {
    struct Slot {
        com_ptr<ID3D11Query> disjoint;
        std::array<com_ptr<ID3D11Query>, 10> timestamps;
        std::array<bool, 5> used{};
        bool pending{};
    };
    std::array<Slot, 4> slots_{};
    std::array<double, 5> milliseconds_{};
    size_t next_{};
    uint64_t frameCounter_{};
    bool frameAttempted_{};
    Slot* active_{};
public:
    void initialize(ID3D11Device* device) {
        D3D11_QUERY_DESC disjointDesc{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        D3D11_QUERY_DESC timestampDesc{D3D11_QUERY_TIMESTAMP, 0};
        for (auto& slot : slots_) {
            check_hresult(device->CreateQuery(&disjointDesc, slot.disjoint.put()));
            for (auto& query : slot.timestamps)
                check_hresult(device->CreateQuery(&timestampDesc, query.put()));
        }
    }

    bool active() const { return active_ != nullptr; }

    void beginFrame(ID3D11DeviceContext* context) {
        poll(context);
        // A call sequence may enter here once during capture and again during
        // overlay-only redraw. Treat both as one frame for the sampling cadence.
        if (frameAttempted_) return;
        frameAttempted_ = true;
        // Timestamp/disjoint queries are diagnostic only. Sample one frame in eight
        // to keep the profiler itself from adding avoidable driver overhead.
        if (active_ || slots_[next_].pending || ((frameCounter_++ & 7u) != 0u)) return;
        auto& slot = slots_[next_];
        slot.used.fill(false);
        context->Begin(slot.disjoint.get());
        active_ = &slot;
    }

    void beginStage(ID3D11DeviceContext* context, GpuStage stage) {
        if (!active_) return;
        const size_t index = static_cast<size_t>(stage);
        context->End(active_->timestamps[index * 2].get());
    }

    void endStage(ID3D11DeviceContext* context, GpuStage stage) {
        if (!active_) return;
        const size_t index = static_cast<size_t>(stage);
        context->End(active_->timestamps[index * 2 + 1].get());
        active_->used[index] = true;
    }

    void endFrame(ID3D11DeviceContext* context) {
        if (!active_) { frameAttempted_ = false; return; }
        context->End(active_->disjoint.get());
        active_->pending = true;
        active_ = nullptr;
        frameAttempted_ = false;
        next_ = (next_ + 1) % slots_.size();
    }

    void poll(ID3D11DeviceContext* context) {
        if (!context) return;
        for (auto& slot : slots_) {
            if (!slot.pending) continue;
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disjoint{};
            HRESULT result = context->GetData(slot.disjoint.get(), &disjoint, sizeof disjoint,
                D3D11_ASYNC_GETDATA_DONOTFLUSH);
            if (result == S_FALSE) continue;
            if (FAILED(result) || disjoint.Disjoint || !disjoint.Frequency) {
                milliseconds_.fill(0.0);
                slot.pending = false;
                continue;
            }
            std::array<UINT64, 10> values{};
            bool ready = true;
            bool failed = false;
            for (size_t stage = 0; stage < slot.used.size(); ++stage) {
                if (!slot.used[stage]) continue;
                for (size_t edge = 0; edge < 2; ++edge) {
                    const size_t queryIndex = stage * 2 + edge;
                    result = context->GetData(slot.timestamps[queryIndex].get(), &values[queryIndex],
                        sizeof(UINT64), D3D11_ASYNC_GETDATA_DONOTFLUSH);
                    if (result == S_FALSE) ready = false;
                    else if (FAILED(result)) { ready = false; failed = true; }
                }
            }
            if (!ready && !failed) continue;
            for (size_t stage = 0; stage < slot.used.size(); ++stage) {
                if (!slot.used[stage] || failed) {
                    milliseconds_[stage] = 0.0;
                    continue;
                }
                const UINT64 start = values[stage * 2];
                const UINT64 end = values[stage * 2 + 1];
                milliseconds_[stage] = end >= start
                    ? (double(end - start) * 1000.0 / double(disjoint.Frequency)) : 0.0;
            }
            slot.pending = false;
        }
    }

    double milliseconds(GpuStage stage) const {
        return milliseconds_[static_cast<size_t>(stage)];
    }

    void abandon(ID3D11DeviceContext* context) {
        if (active_ && context) endFrame(context);
        else { active_ = nullptr; frameAttempted_ = false; }
    }
};

// Bounds the number of AUA1 frames submitted to the GPU. WGC frames are drained
// to the newest available frame. Completion uses a D3D11.4 fence event when
// available, with a non-blocking event-query fallback on older drivers.
class GpuFrameGate {
    struct Slot {
        com_ptr<ID3D11Query> complete;
        bool pending{};
        bool usesFence{};
        UINT64 fenceValue{};
    };
    std::array<Slot, 1> slots_{};
    com_ptr<ID3D11Fence> fence_;
    com_ptr<ID3D11DeviceContext4> context4_;
    HANDLE completionEvent_{};
    UINT64 nextFenceValue_{};
    int active_{-1};
    size_t next_{};
public:
    ~GpuFrameGate() {
        if (completionEvent_) CloseHandle(completionEvent_);
    }

    void release() {
        if (completionEvent_) CloseHandle(completionEvent_);
        completionEvent_ = nullptr;
        fence_ = nullptr;
        context4_ = nullptr;
        for (auto& slot : slots_) {
            slot.complete = nullptr;
            slot.pending = false;
            slot.usesFence = false;
            slot.fenceValue = 0;
        }
        nextFenceValue_ = 0;
        active_ = -1;
        next_ = 0;
    }

    void initialize(ID3D11Device* device, ID3D11DeviceContext* context) {
        release();
        D3D11_QUERY_DESC desc{D3D11_QUERY_EVENT, 0};
        for (auto& slot : slots_)
            check_hresult(device->CreateQuery(&desc, slot.complete.put()));

        // D3D11.4 fences provide an event-driven completion signal. Keep the
        // classic event-query path as a fallback for older drivers/devices.
        com_ptr<ID3D11Device5> device5;
        com_ptr<ID3D11DeviceContext4> context4;
        if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(device5.put()))) &&
            SUCCEEDED(context->QueryInterface(IID_PPV_ARGS(context4.put())))) {
            com_ptr<ID3D11Fence> fence;
            if (SUCCEEDED(device5->CreateFence(0, D3D11_FENCE_FLAG_NONE,
                                               IID_PPV_ARGS(fence.put())))) {
                HANDLE eventHandle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
                if (eventHandle) {
                    fence_ = std::move(fence);
                    context4_ = std::move(context4);
                    completionEvent_ = eventHandle;
                }
            }
        }
    }

    void poll(ID3D11DeviceContext* context) {
        if (!context) return;
        for (auto& slot : slots_) {
            if (!slot.pending) continue;
            if (slot.usesFence && fence_) {
                const UINT64 completed = fence_->GetCompletedValue();
                if (completed >= slot.fenceValue || completed == UINT64_MAX)
                    slot.pending = false;
                continue;
            }
            BOOL complete = FALSE;
            const HRESULT hr = context->GetData(slot.complete.get(), &complete, sizeof complete,
                D3D11_ASYNC_GETDATA_DONOTFLUSH);
            if (SUCCEEDED(hr) && complete) slot.pending = false;
            else if (FAILED(hr)) slot.pending = false;
        }
    }

    bool ready(ID3D11DeviceContext* context) {
        poll(context);
        for (auto const& slot : slots_) if (!slot.pending) return true;
        return false;
    }

    bool tryBegin(ID3D11DeviceContext* context) {
        if (active_ >= 0) return false;
        // Completion is polled by the instrumented render loop before this call.
        // Avoid consuming a fence/query result here, where its wait latency would
        // escape the gate-completion diagnostics.
        (void)context;
        for (size_t n = 0; n < slots_.size(); ++n) {
            const size_t i = (next_ + n) % slots_.size();
            if (!slots_[i].pending) {
                active_ = static_cast<int>(i);
                next_ = (i + 1) % slots_.size();
                return true;
            }
        }
        return false;
    }

    void submit(ID3D11DeviceContext* context) {
        if (active_ < 0 || !context) return;
        auto& slot = slots_[static_cast<size_t>(active_)];
        slot.usesFence = false;
        slot.fenceValue = 0;

        if (fence_ && context4_ && completionEvent_) {
            const UINT64 value = ++nextFenceValue_;
            const HRESULT armed = fence_->SetEventOnCompletion(value, completionEvent_);
            const HRESULT signaled = SUCCEEDED(armed) ? context4_->Signal(fence_.get(), value) : armed;
            if (SUCCEEDED(armed) && SUCCEEDED(signaled)) {
                slot.fenceValue = value;
                slot.usesFence = true;
                slot.pending = true;
                active_ = -1;
                return;
            }
            // An unsupported/failed fence signal falls back to the event query.
        }

        context->End(slot.complete.get());
        slot.pending = true;
        active_ = -1;
    }

    HANDLE completionEvent() const {
        for (auto const& slot : slots_)
            if (slot.pending && slot.usesFence) return completionEvent_;
        return nullptr;
    }

    void cancel() { active_ = -1; }

    unsigned pendingCount() const {
        unsigned count = 0;
        for (auto const& slot : slots_) count += slot.pending ? 1u : 0u;
        return count;
    }
};

HWND ui, list, sharpBox, aiBox, tmpBox, startBtn, status, game, overlay;
std::vector<HWND> windows;
HWND resBox, fpsBox, themeBox, learnBox, learnStatus;
com_ptr<ID3D11ComputeShader> h1, h2, h3, learnShader;
RECT orig;
bool resized, dirty;
int captures, processedFrames, shown, hudW, hudH;
HANDLE frameEvent;
HBRUSH uiBrush;
bool darkTheme = true;
std::wstring settingsFile;
GpuProfiler gpuProfiler;
GpuFrameGate gpuFrameGate;
aua1::OnlineLearner onlineLearner;
LARGE_INTEGER qpcFrequency{};
double captureAgeMs{}, captureIntervalMs{}, cpuSubmitMs{}, presentCpuMs{};
double gpuCompletionLastMs{}, gpuCompletionPeakMs{}, swapWaitLastMs{}, swapWaitPeakMs{};
LONGLONG gpuSubmitQpc{}, swapWaitStartQpc{};
unsigned gpuCompletionSamples{}, swapWaitMisses{}, swapWaitTimeouts{};
unsigned loopTicks{}, frameWakeCount{}, latencyWakeCount{}, gpuWakeCount{}, timeoutWakeCount{};
int captureStaleDrops{}, gpuBusyDeferrals{}, presentBusyRefusals{};
std::atomic<uint64_t> frameArrivalCallbacks{0};
bool captureMinIntervalSet{};
com_ptr<IDXGIAdapter3> memoryAdapter;
double processLocalVramMb{}, processLocalBudgetMb{};
bool processLocalVramValid{};
bool adaptiveSharpnessBypass{};
unsigned sharpnessStableWindows{};
int64_t lastCaptureTime100ns{};
LONGLONG lastCaptureQpc{};
constexpr UINT kLearnIntervalFrames = 120;
struct LearningReadbackSlot {
    com_ptr<ID3D11Texture2D> staging;
    com_ptr<ID3D11Query> ready;
    bool pending = false;
};
std::array<LearningReadbackSlot, 3> learningReadbacks{};
Tex learningTexture;
UINT learningFrameCounter = 0;
size_t nextLearningReadback = 0;
com_ptr<ID3D11Device> dev;
com_ptr<ID3D11DeviceContext> ctx;
com_ptr<IDXGISwapChain1> chain;
com_ptr<ID3D11RenderTargetView> rtv;
com_ptr<ID3D11ComputeShader> motion, conv1, conv2, temporal;
com_ptr<ID3D11VertexShader> vs;
com_ptr<ID3D11PixelShader> psSharp, psCursor;
com_ptr<ID3D11Buffer> cbuf;
com_ptr<ID3D11BlendState> blend;
com_ptr<ID3D11SamplerState> sampler;
wdx::Direct3D11::IDirect3DDevice rtDev{nullptr};
cap::Direct3D11CaptureFramePool pool{nullptr};
cap::GraphicsCaptureSession session{nullptr};
cap::Direct3D11CaptureFrame pendingFrame{nullptr}; // quadro mais novo aguardando a GPU
bool gotFrame;
ULONGLONG startTick;
// Sincronia: um quadro por atualizacao do monitor, sempre o mais novo, sem bloquear a thread.
HANDLE latencyHandle;
bool slotHeld, cursorHidden;
ULONGLONG slotWaitSince;
LONGLONG lastShownQpc;
double worstShownMs;
RECT mon;
UINT swapBufferWidth{}, swapBufferHeight{}, swapChainFlags{};
float outputScaleX{1.0f}, outputScaleY{1.0f};
unsigned adaptiveOutputLevel{}, outputStableWindows{};
int pendingOutputLevel{-1};
bool outputScaleResizeFailed{};
constexpr float kAdaptiveOutputScales[]{1.0f, 0.85f, 0.70f};
constexpr unsigned kAdaptiveOutputPercent[]{100u, 85u, 70u};

void beginSwapSlotWait() {
    if (slotWaitSince) return;
    slotWaitSince = GetTickCount64();
    LARGE_INTEGER waitStart{};
    QueryPerformanceCounter(&waitStart);
    swapWaitStartQpc = waitStart.QuadPart;
    ++swapWaitMisses;
}

void recordSwapSlotAcquired() {
    slotHeld = true;
    if (swapWaitStartQpc && qpcFrequency.QuadPart > 0) {
        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);
        const double elapsed = double(std::max<LONGLONG>(0, now.QuadPart - swapWaitStartQpc)) *
            1000.0 / double(qpcFrequency.QuadPart);
        swapWaitLastMs = elapsed;
        swapWaitPeakMs = std::max(swapWaitPeakMs, elapsed);
        swapWaitStartQpc = 0;
    }
    slotWaitSince = 0;
}

void pollGpuFrameGate() {
    const unsigned before = gpuFrameGate.pendingCount();
    gpuFrameGate.poll(ctx.get());
    const unsigned after = gpuFrameGate.pendingCount();
    if (gpuSubmitQpc && before > 0 && after == 0 && qpcFrequency.QuadPart > 0) {
        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);
        const double elapsed = double(std::max<LONGLONG>(0, now.QuadPart - gpuSubmitQpc)) *
            1000.0 / double(qpcFrequency.QuadPart);
        gpuCompletionLastMs = elapsed;
        gpuCompletionPeakMs = std::max(gpuCompletionPeakMs, elapsed);
        ++gpuCompletionSamples;
        gpuSubmitQpc = 0;
    }
}

double currentSwapWaitMs() {
    if (!swapWaitStartQpc || qpcFrequency.QuadPart <= 0) return 0.0;
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    return double(std::max<LONGLONG>(0, now.QuadPart - swapWaitStartQpc)) *
        1000.0 / double(qpcFrequency.QuadPart);
}

bool syncEnabled() { return IsDlgButtonChecked(ui, 8) == BST_CHECKED; }

bool swapSlotReady() {
    if (!latencyHandle || !syncEnabled() || slotHeld) return true;
    if (WaitForSingleObjectEx(latencyHandle, 0, FALSE) == WAIT_OBJECT_0) recordSwapSlotAcquired();
    else {
        beginSwapSlotWait();
        if (GetTickCount64() - slotWaitSince > 250) {
            ++swapWaitTimeouts;
            recordSwapSlotAcquired();
            // Fail open once if a driver exposes a waitable object that never signals.
            // Closing this handle disables only queue-depth pacing; Present still
            // follows the selected monitor-VSync or immediate mode.
            CloseHandle(latencyHandle);
            latencyHandle = nullptr;
        }
    }
    return slotHeld;
}

bool rebuildSwapChainRtv() {
    if (!chain || !dev) return false;
    com_ptr<ID3D11Texture2D> back;
    if (FAILED(chain->GetBuffer(0, IID_PPV_ARGS(back.put())))) return false;
    com_ptr<ID3D11RenderTargetView> view;
    if (FAILED(dev->CreateRenderTargetView(back.get(), nullptr, view.put()))) return false;
    rtv = std::move(view);
    return true;
}

bool resizeSwapChainBuffer(UINT width, UINT height) {
    if (!chain || !ctx || !dev || width < 2 || height < 2) return false;
    const UINT oldWidth = swapBufferWidth;
    const UINT oldHeight = swapBufferHeight;

    ctx->OMSetRenderTargets(0, nullptr, nullptr);
    rtv = nullptr;
    ctx->Flush();

    const HRESULT hr = chain->ResizeBuffers(0, width, height,
        DXGI_FORMAT_UNKNOWN, swapChainFlags);
    if (FAILED(hr)) {
        (void)rebuildSwapChainRtv();
        return false;
    }
    if (!rebuildSwapChainRtv()) {
        // If the new RTV cannot be created, restore the previous known-good
        // back-buffer dimensions before returning control to the render loop.
        rtv = nullptr;
        const HRESULT rollback = chain->ResizeBuffers(0, oldWidth, oldHeight,
            DXGI_FORMAT_UNKNOWN, swapChainFlags);
        if (SUCCEEDED(rollback)) (void)rebuildSwapChainRtv();
        return false;
    }

    swapBufferWidth = width;
    swapBufferHeight = height;
    const float targetW = float(std::max<LONG>(1L, mon.right - mon.left));
    const float targetH = float(std::max<LONG>(1L, mon.bottom - mon.top));
    outputScaleX = float(width) / targetW;
    outputScaleY = float(height) / targetH;
    return true;
}

void applyPendingOutputScale() {
    if (pendingOutputLevel < 0 || pendingOutputLevel > 2 ||
        outputScaleResizeFailed || !chain) return;

    pollGpuFrameGate();
    if (gpuFrameGate.pendingCount() != 0) return;

    // Resize only when DXGI has room for another frame, so a back buffer
    // still owned by the presentation queue is not invalidated.
    if (latencyHandle && !slotHeld) {
        const DWORD ready = WaitForSingleObjectEx(latencyHandle, 0, FALSE);
        if (ready != WAIT_OBJECT_0) {
            beginSwapSlotWait();
            return;
        }
        recordSwapSlotAcquired();
    }

    const int level = pendingOutputLevel;
    const float scale = kAdaptiveOutputScales[level];
    const UINT monitorW = UINT(std::max<LONG>(2L, mon.right - mon.left));
    const UINT monitorH = UINT(std::max<LONG>(2L, mon.bottom - mon.top));
    const UINT newW = std::max(2u, UINT(std::lround(float(monitorW) * scale)) & ~1u);
    const UINT newH = std::max(2u, UINT(std::lround(float(monitorH) * scale)) & ~1u);

    if (newW == swapBufferWidth && newH == swapBufferHeight) {
        adaptiveOutputLevel = unsigned(level);
        pendingOutputLevel = -1;
        return;
    }
    if (resizeSwapChainBuffer(newW, newH)) {
        adaptiveOutputLevel = unsigned(level);
        outputStableWindows = 0;
    } else {
        // Retain the current valid buffer if a driver rejects a non-client-sized
        // flip buffer; do not repeatedly attempt a resize that this driver rejects.
        outputScaleResizeFailed = true;
    }
    pendingOutputLevel = -1;
}

void showSystemCursor(bool show) {
    if (show != cursorHidden) return;
    MagShowSystemCursor(show);
    cursorHidden = !show;
}

winrt::Windows::Graphics::SizeInt32 poolSize;
Tex cur, prev, mv, f0, f1, res, hist[2], icon, fa, fb, hud;
int W, H, DW, DH, VX, VY, hi;
bool captureHistoryReady, historyValid, hidden, outputInvalid{true};
RECT client;
HCURSOR lastCursor;
POINT lastPos, hot;
ULONGLONG tick0;

void run(ID3D11ComputeShader* cs, std::initializer_list<ID3D11ShaderResourceView*> in,
         ID3D11UnorderedAccessView* o0, ID3D11UnorderedAccessView* o1, int w, int h);

void updateProcessVideoMemory() {
    if (!memoryAdapter) { processLocalVramValid = false; return; }
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (SUCCEEDED(memoryAdapter->QueryVideoMemoryInfo(
        0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)) && info.Budget > 0) {
        constexpr double bytesPerMiB = 1024.0 * 1024.0;
        processLocalVramMb = double(info.CurrentUsage) / bytesPerMiB;
        processLocalBudgetMb = double(info.Budget) / bytesPerMiB;
        processLocalVramValid = true;
    } else {
        processLocalVramValid = false;
    }
}

void updateCaptureAge();

void updateCaptureTiming(cap::Direct3D11CaptureFrame const& frame) {
    const int64_t timestamp100ns = frame.SystemRelativeTime().count();
    if (timestamp100ns <= 0 || qpcFrequency.QuadPart <= 0) return;

    if (lastCaptureTime100ns > 0 && timestamp100ns > lastCaptureTime100ns) {
        const double interval = double(timestamp100ns - lastCaptureTime100ns) * 0.0001;
        // Ignore discontinuities caused by resize, suspend, or device changes.
        if (interval >= 0.1 && interval <= 1000.0)
            captureIntervalMs = captureIntervalMs > 0.0
                ? captureIntervalMs * 0.85 + interval * 0.15 : interval;
    }
    lastCaptureTime100ns = timestamp100ns;

    // WinRT TimeSpan uses 100 ns units; SystemRelativeTime is the compositor's QPC time.
    const long double frameQpc = static_cast<long double>(timestamp100ns) *
        static_cast<long double>(qpcFrequency.QuadPart) / 10000000.0L;
    lastCaptureQpc = static_cast<LONGLONG>(frameQpc);
    updateCaptureAge();
}

void updateCaptureAge() {
    if (!lastCaptureQpc || qpcFrequency.QuadPart <= 0) return;
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    const LONGLONG delta = std::max<LONGLONG>(0, now.QuadPart - lastCaptureQpc);
    captureAgeMs = std::clamp(double(delta) * 1000.0 / double(qpcFrequency.QuadPart), 0.0, 10000.0);
}

bool isSelectedGameForeground() {
    const HWND foreground = GetForegroundWindow();
    if (!foreground || !IsWindow(game) || IsIconic(game)) return false;
    if (foreground == game || GetAncestor(foreground, GA_ROOTOWNER) == game) return true;

    // Games often create owned popups/launcher-owned UI windows. Treat another
    // top-level window from the same game process as part of the selected app.
    DWORD gamePid = 0, foregroundPid = 0;
    GetWindowThreadProcessId(game, &gamePid);
    GetWindowThreadProcessId(foreground, &foregroundPid);
    return gamePid != 0 && gamePid == foregroundPid;
}

Tex make(int w, int h, DXGI_FORMAT f, bool uav = true, const void* init = nullptr, int slices = 1) {
    Tex r;
    D3D11_TEXTURE2D_DESC d{UINT(w), UINT(h), 1, UINT(slices), f, {1, 0}, D3D11_USAGE_DEFAULT,
        UINT(D3D11_BIND_SHADER_RESOURCE | (uav ? D3D11_BIND_UNORDERED_ACCESS : 0)), 0, 0};
    D3D11_SUBRESOURCE_DATA sd{init, UINT(w * 4), 0};
    check_hresult(dev->CreateTexture2D(&d, init ? &sd : nullptr, r.t.put()));
    check_hresult(dev->CreateShaderResourceView(r.t.get(), nullptr, r.s.put()));
    if (uav) check_hresult(dev->CreateUnorderedAccessView(r.t.get(), nullptr, r.u.put()));
    return r;
}

std::wstring learningProfilePath(HWND target) {
    wchar_t local[MAX_PATH]{};
    const DWORD localLen = GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
    if (!localLen || localLen >= MAX_PATH) return {};
    std::wstring folder = local;
    folder += L"\\AUA1\\profiles";
    CreateDirectoryW((std::wstring(local) + L"\\AUA1").c_str(), nullptr);
    CreateDirectoryW(folder.c_str(), nullptr);

    DWORD pid = 0;
    GetWindowThreadProcessId(target, &pid);
    HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    wchar_t imagePath[MAX_PATH]{};
    DWORD pathLen = MAX_PATH;
    if (!process || !QueryFullProcessImageNameW(process, 0, imagePath, &pathLen)) {
        if (process) CloseHandle(process);
        return folder + L"\\default-game.ini";
    }
    CloseHandle(process);
    std::wstring base(imagePath, pathLen);
    const size_t slash = base.find_last_of(L"\\/");
    if (slash != std::wstring::npos) base.erase(0, slash + 1);
    for (auto& ch : base) {
        if (ch == L'<' || ch == L'>' || ch == L':' || ch == L'"' || ch == L'/' ||
            ch == L'\\' || ch == L'|' || ch == L'?' || ch == L'*') ch = L'_';
    }
    if (base.empty()) base = L"default-game.exe";
    return folder + L"\\" + base + L".ini";
}

void ensureLearningTargets() {
    if (!dev) return;
    if (!learnShader) check_hresult(dev->CreateComputeShader(g_cs_learn, sizeof g_cs_learn, nullptr, learnShader.put()));
    if (learningTexture.t) return;
    learningTexture = make(aua1::kLearnWidth, aua1::kLearnHeight, DXGI_FORMAT_R8G8B8A8_UNORM, true);
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = aua1::kLearnWidth;
    desc.Height = aua1::kLearnHeight;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc = {1, 0};
    desc.Usage = D3D11_USAGE_STAGING;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    D3D11_QUERY_DESC queryDesc{D3D11_QUERY_EVENT, 0};
    for (auto& slot : learningReadbacks) {
        check_hresult(dev->CreateTexture2D(&desc, nullptr, slot.staging.put()));
        check_hresult(dev->CreateQuery(&queryDesc, slot.ready.put()));
        slot.pending = false;
    }
}

void releaseLearningTargets() {
    learningTexture = Tex{};
    for (auto& slot : learningReadbacks) {
        slot.staging = nullptr;
        slot.ready = nullptr;
        slot.pending = false;
    }
    nextLearningReadback = 0;
    learningFrameCounter = 0;
}

void pollLearningReadbacks() {
    if (!onlineLearner.running() || !ctx) return;
    for (auto& slot : learningReadbacks) {
        if (!slot.pending) continue;
        BOOL complete = FALSE;
        const HRESULT queryResult = ctx->GetData(slot.ready.get(), &complete, sizeof complete,
            D3D11_ASYNC_GETDATA_DONOTFLUSH);
        if (queryResult == S_FALSE || (SUCCEEDED(queryResult) && !complete)) continue;
        if (FAILED(queryResult)) { slot.pending = false; continue; }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const HRESULT mapResult = ctx->Map(slot.staging.get(), 0, D3D11_MAP_READ,
            D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
        if (SUCCEEDED(mapResult)) {
            aua1::LearningFrame sample{};
            const auto* source = static_cast<const uint8_t*>(mapped.pData);
            for (int y = 0; y < aua1::kLearnHeight; ++y)
                std::memcpy(sample.data() + size_t(y) * aua1::kLearnWidth * 4,
                    source + size_t(y) * mapped.RowPitch, aua1::kLearnWidth * 4);
            ctx->Unmap(slot.staging.get(), 0);
            onlineLearner.submit(sample);
        }
        slot.pending = false;
    }
}

void captureLearningObservation() {
    if (!onlineLearner.running() || !ctx || !learningTexture.t) return;
    if (++learningFrameCounter < kLearnIntervalFrames) return;
    learningFrameCounter = 0;
    size_t selected = learningReadbacks.size();
    for (size_t n = 0; n < learningReadbacks.size(); ++n) {
        const size_t i = (nextLearningReadback + n) % learningReadbacks.size();
        if (!learningReadbacks[i].pending) { selected = i; break; }
    }
    if (selected == learningReadbacks.size()) return; // never block rendering for training
    auto& slot = learningReadbacks[selected];
    run(learnShader.get(), {cur.s.get()}, learningTexture.u.get(), nullptr,
        aua1::kLearnWidth, aua1::kLearnHeight);
    ctx->CopyResource(slot.staging.get(), learningTexture.t.get());
    ctx->End(slot.ready.get());
    slot.pending = true;
    nextLearningReadback = (selected + 1) % learningReadbacks.size();
}

void resize(int w, int h) {
    W = w; H = h;
    const int mw = mon.right - mon.left, mh = mon.bottom - mon.top;
    const float k = std::min(float(mw) / w, float(mh) / h);
    DW = int(w * k); DH = int(h * k); VX = (mw - DW) / 2; VY = (mh - DH) / 2;

    // Only the two capture textures are mandatory. Neural/temporal render targets
    // are allocated lazily when their feature is actually enabled.
    cur = make(w, h, DXGI_FORMAT_B8G8R8A8_UNORM, false);
    prev = Tex{};
    mv = Tex{}; f0 = Tex{}; f1 = Tex{}; res = Tex{};
    fa = Tex{}; fb = Tex{}; hist[0] = Tex{}; hist[1] = Tex{};
    captureHistoryReady = false;
    historyValid = false;
}

void ensureTargets(int ai, bool needMotion, bool needComposite) {
    // Release feature-specific allocations as soon as that feature is not selected.
    if (ai != 1) { f0 = Tex{}; f1 = Tex{}; }
    if (ai != 2) { fa = Tex{}; fb = Tex{}; }
    if (ai == 0) res = Tex{};
    if (!needMotion) mv = Tex{};
    if (!needComposite) { hist[0] = Tex{}; hist[1] = Tex{}; }
    if (!needComposite) return;
    if (!hist[0].t) hist[0] = make(DW, DH, DXGI_FORMAT_R8G8B8A8_UNORM);
    if (!hist[1].t) hist[1] = make(DW, DH, DXGI_FORMAT_R8G8B8A8_UNORM);
    if (ai > 0 && !res.t) res = make(W * 2, H * 2, DXGI_FORMAT_R16_FLOAT);
    if (ai == 1) {
        if (!f0.t) f0 = make(W, H, DXGI_FORMAT_R16G16B16A16_FLOAT);
        if (!f1.t) f1 = make(W, H, DXGI_FORMAT_R16G16B16A16_FLOAT);
    }
    if (ai == 2) {
        if (!fa.t) fa = make(W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, true, nullptr, 4);
        if (!fb.t) fb = make(W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, true, nullptr, 4);
    }
    if (needMotion && !mv.t)
        mv = make((W + 7) / 8, (H + 7) / 8, DXGI_FORMAT_R16G16_FLOAT);
}

void run(ID3D11ComputeShader* cs, std::initializer_list<ID3D11ShaderResourceView*> in,
         ID3D11UnorderedAccessView* o0, ID3D11UnorderedAccessView* o1, int w, int h) {
    ID3D11ShaderResourceView* s[7]{}, *ns[7]{};
    ID3D11UnorderedAccessView* u[2]{o0, o1}, *nu[2]{};
    std::copy(in.begin(), in.end(), s);
    ctx->CSSetShaderResources(0, 7, s);
    ctx->CSSetUnorderedAccessViews(0, 2, u, nullptr);
    ctx->CSSetShader(cs, nullptr, 0);
    ctx->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
    ctx->CSSetShaderResources(0, 7, ns);
    ctx->CSSetUnorderedAccessViews(0, 2, nu, nullptr);
}

int sel(HWND c) { return int(SendMessageW(c, CB_GETCURSEL, 0, 0)); }

void initSettingsPath() {
    wchar_t local[MAX_PATH]{};
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
    if (!n || n >= MAX_PATH) return;
    std::wstring folder = local;
    folder += L"\\AUA1";
    CreateDirectoryW(folder.c_str(), nullptr);
    settingsFile = folder + L"\\settings.ini";
}

void saveSettings() {
    if (settingsFile.empty() || !sharpBox) return;
    auto write = [&](PCWSTR key, int value) {
        wchar_t v[16];
        swprintf_s(v, L"%d", value);
        WritePrivateProfileStringW(L"Settings", key, v, settingsFile.c_str());
    };
    write(L"Sharpness", std::max(0, sel(sharpBox)));
    write(L"Resolution", std::max(0, sel(resBox)));
    write(L"AI", std::max(0, sel(aiBox)));
    write(L"FPS", std::max(0, sel(fpsBox)));
    write(L"Temporal", IsDlgButtonChecked(ui, 4) == BST_CHECKED);
    write(L"Sync", syncEnabled());
    write(L"DarkTheme", darkTheme ? 1 : 0);
    write(L"OnlineLearning", IsDlgButtonChecked(ui, 7) == BST_CHECKED);
}

void loadSettings() {
    if (settingsFile.empty()) return;
    // The saved Sync option enables VSync for the overlay swap chain.
    auto pick = [&](HWND control, PCWSTR key, int fallback, int count) {
        int value = GetPrivateProfileIntW(L"Settings", key, fallback, settingsFile.c_str());
        if (value < 0 || value >= count) value = fallback;
        SendMessageW(control, CB_SETCURSEL, value, 0);
    };
    pick(sharpBox, L"Sharpness", 2, 5);
    pick(resBox, L"Resolution", 1, 4);
    pick(aiBox, L"AI", 1, 3);
    pick(fpsBox, L"FPS", 1, 3);
    CheckDlgButton(ui, 4, GetPrivateProfileIntW(L"Settings", L"Temporal", 0, settingsFile.c_str()) ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(ui, 8, GetPrivateProfileIntW(L"Settings", L"Sync", 1, settingsFile.c_str()) ? BST_CHECKED : BST_UNCHECKED);
    darkTheme = GetPrivateProfileIntW(L"Settings", L"DarkTheme", 1, settingsFile.c_str()) != 0;
    CheckDlgButton(ui, 7, GetPrivateProfileIntW(L"Settings", L"OnlineLearning", 0, settingsFile.c_str())
        ? BST_CHECKED : BST_UNCHECKED);
    SendMessageW(themeBox, CB_SETCURSEL, darkTheme ? 0 : 1, 0);
}

void applyTheme() {
    if (uiBrush) DeleteObject(uiBrush);
    const COLORREF bg = darkTheme ? RGB(25, 28, 34) : RGB(245, 246, 248);
    uiBrush = CreateSolidBrush(bg);
    if (ui) {
        SetClassLongPtrW(ui, GCLP_HBRBACKGROUND, reinterpret_cast<LONG_PTR>(uiBrush));
        BOOL dark = darkTheme ? TRUE : FALSE;
        constexpr DWORD DWMWA_USE_IMMERSIVE_DARK_MODE_VALUE = 20;
        if (FAILED(DwmSetWindowAttribute(ui, DWMWA_USE_IMMERSIVE_DARK_MODE_VALUE, &dark, sizeof dark))) {
            constexpr DWORD DWMWA_USE_IMMERSIVE_DARK_MODE_OLD_VALUE = 19;
            DwmSetWindowAttribute(ui, DWMWA_USE_IMMERSIVE_DARK_MODE_OLD_VALUE, &dark, sizeof dark);
        }
        InvalidateRect(ui, nullptr, TRUE);
        EnumChildWindows(ui, [](HWND child, LPARAM) -> BOOL {
            InvalidateRect(child, nullptr, TRUE);
            return TRUE;
        }, 0);
    }
}

void fitGame(int mode) {
    if (mode <= 0) return;
    const float K[]{0, 1 / 1.5f, .6f, .5f};
    RECT wr, cr;
    GetWindowRect(game, &wr); GetClientRect(game, &cr);
    const int mw = mon.right - mon.left, mh = mon.bottom - mon.top;
    const int tw = int(mw * K[mode] + .5f) & ~1, th = int(mh * K[mode] + .5f) & ~1;
    const int ww = tw + (wr.right - wr.left) - cr.right;
    const int wh = th + (wr.bottom - wr.top) - cr.bottom;
    orig = wr;
    resized = SetWindowPos(game, nullptr, mon.left + (mw - ww) / 2, mon.top + (mh - wh) / 2, ww, wh,
        SWP_NOZORDER | SWP_NOACTIVATE) != 0;
}

void stop() {
    gpuFrameGate.cancel();
    onlineLearner.stop();
    releaseLearningTargets();
    if (resized && IsWindow(game))
        SetWindowPos(game, nullptr, orig.left, orig.top, orig.right - orig.left, orig.bottom - orig.top, SWP_NOZORDER | SWP_NOACTIVATE);
    resized = false;
    hud = Tex{};
    if (session) session.Close();
    if (pool) pool.Close();
    session = nullptr; pool = nullptr;
    pendingFrame = nullptr; icon = Tex{}; lastCursor = nullptr; dirty = false;
    if (latencyHandle) { CloseHandle(latencyHandle); latencyHandle = nullptr; }
    slotHeld = false; slotWaitSince = 0; lastShownQpc = 0; worstShownMs = 0.0;
    swapBufferWidth = swapBufferHeight = swapChainFlags = 0;
    outputScaleX = outputScaleY = 1.0f;
    adaptiveOutputLevel = outputStableWindows = 0;
    pendingOutputLevel = -1;
    outputScaleResizeFailed = false;
    gpuSubmitQpc = swapWaitStartQpc = 0;
    gpuCompletionLastMs = gpuCompletionPeakMs = swapWaitLastMs = swapWaitPeakMs = 0.0;
    gpuCompletionSamples = swapWaitMisses = swapWaitTimeouts = 0;
    loopTicks = frameWakeCount = latencyWakeCount = gpuWakeCount = timeoutWakeCount = 0;
    ClipCursor(nullptr);
    showSystemCursor(true);
    if (overlay) DestroyWindow(overlay);
    overlay = nullptr; rtv = nullptr; chain = nullptr;
    if (ctx) {
        gpuProfiler.abandon(ctx.get());
        ctx->ClearState(); ctx->Flush();
    }
    SetWindowTextW(startBtn, L"Iniciar");
}

// Placa reiniciada (driver caiu/atualizou): descarta tudo para recriar no proximo Iniciar.
void resetIfDeviceLost() {
    if (!dev || SUCCEEDED(dev->GetDeviceRemovedReason())) return;
    gpuProfiler = GpuProfiler{}; gpuFrameGate.release();
    motion = nullptr; conv1 = nullptr; conv2 = nullptr; temporal = nullptr; learnShader = nullptr;
    h1 = nullptr; h2 = nullptr; h3 = nullptr; vs = nullptr; psSharp = nullptr; psCursor = nullptr;
    cbuf = nullptr; blend = nullptr; sampler = nullptr; rtDev = nullptr;
    ctx = nullptr; dev = nullptr;
}

void start() {
    const int i = int(SendMessageW(list, CB_GETCURSEL, 0, 0));
    if (i < 0 || i >= int(windows.size()) || !IsWindow(windows[i])) return;
    game = windows[i];
    if (IsDlgButtonChecked(ui, 7) == BST_CHECKED) {
        if (!onlineLearner.start(learningProfilePath(game)))
            SetWindowTextW(learnStatus, L"Aprendizado: não foi possível iniciar a thread.");
    } else {
        onlineLearner.stop();
    }
    if (!dev) {
        D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
        check_hresult(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            &fl, 1, D3D11_SDK_VERSION, dev.put(), nullptr, ctx.put()));
        // The FreeThreaded WGC callback only signals frameEvent. All immediate-context
        // D3D11 work (copy, dispatch, queries and draw) stays on this render/UI thread;
        // do not add a per-call multithread critical section to this single-thread path.
        check_hresult(dev->CreateComputeShader(g_cs_motion, sizeof g_cs_motion, nullptr, motion.put()));
        check_hresult(dev->CreateComputeShader(g_cs_conv1, sizeof g_cs_conv1, nullptr, conv1.put()));
        check_hresult(dev->CreateComputeShader(g_cs_conv2, sizeof g_cs_conv2, nullptr, conv2.put()));
        check_hresult(dev->CreateComputeShader(g_cs_temporal, sizeof g_cs_temporal, nullptr, temporal.put()));
        check_hresult(dev->CreateComputeShader(g_cs_h1, sizeof g_cs_h1, nullptr, h1.put()));
        check_hresult(dev->CreateComputeShader(g_cs_h2, sizeof g_cs_h2, nullptr, h2.put()));
        check_hresult(dev->CreateComputeShader(g_cs_h3, sizeof g_cs_h3, nullptr, h3.put()));
        check_hresult(dev->CreateVertexShader(g_vs_main, sizeof g_vs_main, nullptr, vs.put()));
        check_hresult(dev->CreatePixelShader(g_ps_sharp, sizeof g_ps_sharp, nullptr, psSharp.put()));
        check_hresult(dev->CreatePixelShader(g_ps_cursor, sizeof g_ps_cursor, nullptr, psCursor.put()));

        D3D11_BUFFER_DESC bd{sizeof(CB), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER};
        check_hresult(dev->CreateBuffer(&bd, nullptr, cbuf.put()));
        D3D11_BLEND_DESC b{};
        b.RenderTarget[0] = {TRUE, D3D11_BLEND_ONE, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_OP_ADD,
            D3D11_BLEND_ONE, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_OP_ADD, D3D11_COLOR_WRITE_ENABLE_ALL};
        check_hresult(dev->CreateBlendState(&b, blend.put()));

        // Bind an explicit linear/clamp sampler. The original project sampled with
        // an unbound sampler slot, leaving filtering behavior driver-dependent.
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
        sd.MinLOD = 0.0f; sd.MaxLOD = 3.402823466e+38F;
        check_hresult(dev->CreateSamplerState(&sd, sampler.put()));
        gpuProfiler.initialize(dev.get());
        gpuFrameGate.initialize(dev.get(), ctx.get());

        com_ptr<::IInspectable> insp;
        check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dev.as<IDXGIDevice>().get(), insp.put()));
        rtDev = insp.as<wdx::Direct3D11::IDirect3DDevice>();
    }
    ShowWindow(game, SW_RESTORE);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof mi;
    GetMonitorInfoW(MonitorFromWindow(game, MONITOR_DEFAULTTONEAREST), reinterpret_cast<MONITORINFO*>(&mi));
    mon = mi.rcMonitor;
    fitGame(sel(resBox));
    const int mw = mon.right - mon.left, mh = mon.bottom - mon.top;
    overlay = CreateWindowExW(WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
        L"AUA1O", L"", WS_POPUP, mon.left, mon.top, mw, mh, nullptr, nullptr, nullptr, nullptr);
    SetLayeredWindowAttributes(overlay, 0, 255, LWA_ALPHA);

    com_ptr<IDXGIAdapter> ad;
    check_hresult(dev.as<IDXGIDevice>()->GetAdapter(ad.put()));
    memoryAdapter = nullptr;
    (void)ad->QueryInterface(IID_PPV_ARGS(memoryAdapter.put()));
    com_ptr<IDXGIFactory2> fac;
    check_hresult(ad->GetParent(IID_PPV_ARGS(fac.put())));
    // Use a waitable flip-model chain to cap queue depth when supported. Actual
    // monitor VSync is selected at Present time; the waitable object is not a clock.
    DXGI_SWAP_CHAIN_DESC1 sc{UINT(mw), UINT(mh), DXGI_FORMAT_B8G8R8A8_UNORM, FALSE, {1, 0},
        DXGI_USAGE_RENDER_TARGET_OUTPUT, 2, DXGI_SCALING_STRETCH, DXGI_SWAP_EFFECT_FLIP_DISCARD,
        DXGI_ALPHA_MODE_IGNORE, DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT};
    com_ptr<IDXGISwapChain1> s1;
    HRESULT swapHr = fac->CreateSwapChainForHwnd(dev.get(), overlay, &sc, nullptr, nullptr, s1.put());
    const bool waitableSwapChain = SUCCEEDED(swapHr);
    if (FAILED(swapHr)) {
        sc.Flags = 0;
        check_hresult(fac->CreateSwapChainForHwnd(dev.get(), overlay, &sc, nullptr, nullptr, s1.put()));
    }
    chain = s1;
    swapChainFlags = sc.Flags;
    swapBufferWidth = UINT(mw);
    swapBufferHeight = UINT(mh);
    outputScaleX = outputScaleY = 1.0f;
    adaptiveOutputLevel = outputStableWindows = 0;
    pendingOutputLevel = -1;
    outputScaleResizeFailed = false;
    if (waitableSwapChain) {
        auto chain2 = chain.as<IDXGISwapChain2>();
        if (chain2) {
            // The handle is only polled / waited on by the message loop, never blocking.
            chain2->SetMaximumFrameLatency(1);
            latencyHandle = chain2->GetFrameLatencyWaitableObject();
        }
    }
    com_ptr<ID3D11Texture2D> back;
    check_hresult(chain->GetBuffer(0, IID_PPV_ARGS(back.put())));
    check_hresult(dev->CreateRenderTargetView(back.get(), nullptr, rtv.put()));

    cap::GraphicsCaptureItem item{nullptr};
    auto interop = winrt::get_activation_factory<cap::GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
    check_hresult(interop->CreateForWindow(game, winrt::guid_of<cap::GraphicsCaptureItem>(), winrt::put_abi(item)));
    poolSize = item.Size();
    pool = cap::Direct3D11CaptureFramePool::CreateFreeThreaded(rtDev, FMT, 3, poolSize);
    pool.FrameArrived([](auto&&, auto&&) {
        frameArrivalCallbacks.fetch_add(1, std::memory_order_relaxed);
        SetEvent(frameEvent);
    });
    session = pool.CreateCaptureSession(item);
    session.IsCursorCaptureEnabled(false);
    try { session.IsBorderRequired(false); } catch (...) {}
    // Windows 11 24H2+ limita a captura a ~60 FPS por padrao; libera monitores de 72 Hz ou mais.
    captureMinIntervalSet = false;
    try {
        captureMinIntervalSet = [](auto& s) {
            if constexpr (requires { s.MinUpdateInterval(std::chrono::milliseconds(1)); }) {
                s.MinUpdateInterval(std::chrono::milliseconds(1));
                return true;
            } else {
                return false;
            }
        }(session);
    } catch (...) { captureMinIntervalSet = false; }
    session.StartCapture();
    gotFrame = false; startTick = GetTickCount64();
    W = H = captures = processedFrames = shown = 0;
    captureStaleDrops = gpuBusyDeferrals = presentBusyRefusals = 0;
    frameArrivalCallbacks.store(0, std::memory_order_relaxed);
    adaptiveSharpnessBypass = false;
    sharpnessStableWindows = 0;
    gpuSubmitQpc = swapWaitStartQpc = 0;
    gpuCompletionLastMs = gpuCompletionPeakMs = swapWaitLastMs = swapWaitPeakMs = 0.0;
    gpuCompletionSamples = swapWaitMisses = swapWaitTimeouts = 0;
    loopTicks = frameWakeCount = latencyWakeCount = gpuWakeCount = timeoutWakeCount = 0;
    captureAgeMs = captureIntervalMs = cpuSubmitMs = presentCpuMs = 0.0;
    lastCaptureTime100ns = 0;
    lastCaptureQpc = 0;
    outputInvalid = true;
    hidden = false;
    captureHistoryReady = historyValid = false;
    lastCursor = nullptr; tick0 = GetTickCount64();
    SetWindowTextW(startBtn, L"Parar (Ctrl+Alt+S)");
    SetForegroundWindow(game);
}

void loadCursor(HCURSOR c) {
    constexpr int N = 128;
    BITMAPINFO bi{{sizeof(BITMAPINFOHEADER), N, -N, 1, 32, BI_RGB}};
    DWORD* bits; std::vector<DWORD> black(N * N);
    HDC dc = CreateCompatibleDC(nullptr);
    HBITMAP bm = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, (void**)&bits, nullptr, 0);
    auto old = SelectObject(dc, bm);
    for (int pass = 0; pass < 2; pass++) {
        std::fill(bits, bits + N * N, pass ? 0x00FFFFFF : 0);
        DrawIconEx(dc, 0, 0, c, 0, 0, 0, nullptr, DI_NORMAL);
        GdiFlush();
        for (int i = 0; i < N * N; i++)
            if (!pass) black[i] = bits[i] & 0xFFFFFF;
            else {
                const int a = 255 - std::clamp(int(bits[i] & 255) - int(black[i] & 255), 0, 255);
                black[i] |= DWORD(a) << 24;
            }
    }
    icon = make(N, N, DXGI_FORMAT_B8G8R8A8_UNORM, false, black.data());
    ICONINFO ii{};
    if (GetIconInfo(c, &ii)) {
        hot = {LONG(ii.xHotspot), LONG(ii.yHotspot)};
        DeleteObject(ii.hbmMask);
        if (ii.hbmColor) DeleteObject(ii.hbmColor);
    }
    SelectObject(dc, old); DeleteObject(bm); DeleteDC(dc);
}

bool process(cap::Direct3D11CaptureFrame const& frame) {
    const auto size = frame.ContentSize();
    if (size.Width != poolSize.Width || size.Height != poolSize.Height) {
        poolSize = size;
        pool.Recreate(rtDev, FMT, 3, size);
        return false;
    }
    com_ptr<ID3D11Texture2D> tex;
    auto access = frame.Surface().as<::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>();
    check_hresult(access->GetInterface(IID_PPV_ARGS(tex.put())));
    D3D11_TEXTURE2D_DESC d; tex->GetDesc(&d);
    RECT dwmBounds{}, windowBounds{};
    const bool haveDwmBounds = SUCCEEDED(DwmGetWindowAttribute(
        game, DWMWA_EXTENDED_FRAME_BOUNDS, &dwmBounds, sizeof dwmBounds));
    const bool haveWindowBounds = GetWindowRect(game, &windowBounds) != FALSE;
    const int clientWidth = client.right - client.left;
    const int clientHeight = client.bottom - client.top;

    // WGC normally returns the full window surface, but some window styles and
    // capture paths expose only the client area. Choose the origin whose dimensions
    // match the actual D3D texture instead of blindly assuming DWM frame bounds.
    int x = 0, y = 0;
    const bool textureIsClient = int(d.Width) == clientWidth && int(d.Height) == clientHeight;
    if (!textureIsClient) {
        auto matchesTexture = [&](RECT const& bounds) {
            return bounds.right > bounds.left && bounds.bottom > bounds.top &&
                bounds.right - bounds.left == LONG(d.Width) &&
                bounds.bottom - bounds.top == LONG(d.Height);
        };
        RECT const* sourceBounds = nullptr;
        if (haveDwmBounds && matchesTexture(dwmBounds)) sourceBounds = &dwmBounds;
        else if (haveWindowBounds && matchesTexture(windowBounds)) sourceBounds = &windowBounds;
        else if (haveDwmBounds) sourceBounds = &dwmBounds;
        else if (haveWindowBounds) sourceBounds = &windowBounds;
        if (!sourceBounds) {
            outputInvalid = true;
            return false;
        }
        x = std::max(0L, client.left - sourceBounds->left);
        y = std::max(0L, client.top - sourceBounds->top);
    }
    const int w = std::min<int>(clientWidth, int(d.Width) - x);
    const int h = std::min<int>(clientHeight, int(d.Height) - y);
    if (w < 16 || h < 16) {
        outputInvalid = true;
        return false;
    }
    if (w != W || h != H) resize(w, h);
    outputInvalid = false;

    const int ai = sel(aiBox);
    const bool temporalEnabled = IsDlgButtonChecked(ui, 4) == BST_CHECKED;
    if (temporalEnabled && !prev.t)
        prev = make(W, H, DXGI_FORMAT_B8G8R8A8_UNORM, false);
    if (!temporalEnabled) {
        prev = Tex{};
        captureHistoryReady = false;
    }
    const bool useHistory = temporalEnabled && captureHistoryReady && historyValid;
    if (useHistory) std::swap(cur, prev);
    gpuProfiler.beginFrame(ctx.get());
    D3D11_BOX box{UINT(x), UINT(y), 0, UINT(x + w), UINT(y + h), 1};
    gpuProfiler.beginStage(ctx.get(), GpuStage::Capture);
    ctx->CopySubresourceRegion(cur.t.get(), 0, 0, 0, 0, tex.get(), 0, &box);
    gpuProfiler.endStage(ctx.get(), GpuStage::Capture);

    const bool needComposite = ai > 0 || temporalEnabled;
    ensureTargets(ai, useHistory, needComposite);

    const aua1::AdaptiveControls learned = onlineLearner.running()
        ? onlineLearner.controls() : aua1::AdaptiveControls{};
    const float requestedSharpness = float(SendMessageW(sharpBox, CB_GETCURSEL, 0, 0)) / 4.f;
    const float effectiveSharpness = adaptiveSharpnessBypass ? 0.0f : requestedSharpness;
    CB cb{{UINT(W), UINT(H)}, {UINT(DW), UINT(DH)},
        effectiveSharpness,
        UINT(ai > 0) | (useHistory ? 2u : 0u) | (!needComposite ? 4u : 0u),
        {float(VX), float(VY)}, learned.neuralGain, learned.hudProtection,
        learned.temporalTrust, learned.residualLimit,
        {outputScaleX, outputScaleY}, {0.0f, 0.0f}};
    ctx->UpdateSubresource(cbuf.get(), 0, nullptr, &cb, 0, 0);
    ID3D11Buffer* b = cbuf.get();
    ctx->CSSetConstantBuffers(0, 1, &b);
    ID3D11SamplerState* ss = sampler.get();
    ctx->CSSetSamplers(0, 1, &ss);

    if (onlineLearner.running()) {
        try {
            ensureLearningTargets();
            captureLearningObservation();
        } catch (winrt::hresult_error const&) {
            // The optional learner must never take down the upscaler if a staging
            // texture, UAV or optional shader cannot be created on this device.
            onlineLearner.stop();
            releaseLearningTargets();
            CheckDlgButton(ui, 7, BST_UNCHECKED);
            saveSettings();
            SetWindowTextW(learnStatus, L"ML online indisponível nesta GPU; reconstrução principal mantida.");
        }
    }

    if (useHistory) {
        gpuProfiler.beginStage(ctx.get(), GpuStage::Motion);
        run(motion.get(), {cur.s.get(), prev.s.get()}, mv.u.get(), nullptr, (W + 7) / 8, (H + 7) / 8);
        gpuProfiler.endStage(ctx.get(), GpuStage::Motion);
    }
    if (ai > 0) gpuProfiler.beginStage(ctx.get(), GpuStage::Neural);
    if (ai == 2) {
        run(h1.get(), {cur.s.get()}, fa.u.get(), nullptr, W, H);
        run(h2.get(), {nullptr, nullptr, fa.s.get()}, fb.u.get(), nullptr, W, H);
        run(h3.get(), {nullptr, nullptr, fb.s.get()}, res.u.get(), nullptr, W, H);
    } else if (ai == 1) {
        run(conv1.get(), {cur.s.get()}, f0.u.get(), f1.u.get(), W, H);
        run(conv2.get(), {nullptr, nullptr, f0.s.get(), f1.s.get()}, res.u.get(), nullptr, W, H);
    }
    if (ai > 0) gpuProfiler.endStage(ctx.get(), GpuStage::Neural);

    // Critical fast path: no neural or temporal compute pass when both are off.
    // The final pixel shader samples the captured image directly at display size.
    if (needComposite) {
        gpuProfiler.beginStage(ctx.get(), GpuStage::Composite);
        hi ^= 1;
        run(temporal.get(), {cur.s.get(), nullptr, nullptr, nullptr, res.s.get(), mv.s.get(), hist[hi ^ 1].s.get()},
            hist[hi].u.get(), nullptr, DW, DH);
        gpuProfiler.endStage(ctx.get(), GpuStage::Composite);
        historyValid = true;
    } else {
        historyValid = false;
    }
    captureHistoryReady = temporalEnabled;
    processedFrames++;
    return true;
}

bool present(bool cursorOn) {
    if (!gpuProfiler.active()) gpuProfiler.beginFrame(ctx.get());
    gpuProfiler.beginStage(ctx.get(), GpuStage::Presentation);
    const float black[4]{0, 0, 0, 1};
    ID3D11RenderTargetView* r = rtv.get();
    ID3D11Buffer* b = cbuf.get();
    ID3D11SamplerState* ss = sampler.get();
    ctx->OMSetRenderTargets(1, &r, nullptr);
    // Sem barras pretas o desenho cobre a tela toda: limpar seria trabalho perdido.
    if (VX > 0 || VY > 0) ctx->ClearRenderTargetView(rtv.get(), black);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(vs.get(), nullptr, 0);
    ctx->PSSetShader(psSharp.get(), nullptr, 0);
    ctx->PSSetConstantBuffers(0, 1, &b);
    ctx->PSSetSamplers(0, 1, &ss);

    ID3D11ShaderResourceView* srcView = cur.s.get();
    ID3D11ShaderResourceView* histView = hist[hi].s.get();
    ID3D11ShaderResourceView* none = nullptr;
    ctx->PSSetShaderResources(0, 1, &srcView);
    ctx->PSSetShaderResources(6, 1, &histView);
    D3D11_VIEWPORT v{float(VX) * outputScaleX, float(VY) * outputScaleY,
        float(DW) * outputScaleX, float(DH) * outputScaleY, 0, 1};
    ctx->RSSetViewports(1, &v);
    ctx->Draw(3, 0);
    ctx->PSSetShaderResources(0, 1, &none);
    ctx->PSSetShaderResources(6, 1, &none);

    ctx->OMSetBlendState(blend.get(), nullptr, ~0u);
    ctx->PSSetShader(psCursor.get(), nullptr, 0);
    auto quad = [&](Tex const& t, float x, float y, float w, float h) {
        D3D11_VIEWPORT q{x * outputScaleX, y * outputScaleY,
            w * outputScaleX, h * outputScaleY, 0, 1};
        ID3D11ShaderResourceView* view = t.s.get();
        ctx->RSSetViewports(1, &q);
        ctx->PSSetShaderResources(7, 1, &view);
        ctx->Draw(3, 0);
    };
    if (cursorOn && icon.s) {
        const float k = float(DW) / W;
        quad(icon, VX + (lastPos.x - client.left - hot.x) * k,
            VY + (lastPos.y - client.top - hot.y) * k, 128 * k, 128 * k);
    }
    if (hud.s && sel(fpsBox) > 0) quad(hud, VX + 10.f, VY + 10.f, float(hudW), float(hudH));
    ctx->PSSetShaderResources(7, 1, &none);
    ctx->OMSetBlendState(nullptr, nullptr, ~0u);
    ctx->OMSetRenderTargets(0, nullptr, nullptr);
    gpuProfiler.endStage(ctx.get(), GpuStage::Presentation);
    // With sync enabled, align overlay presentation to the monitor's next VBlank.
    // The waitable object limits queued frames; it is not itself a VBlank clock.
    // Immediate non-blocking mode remains available when monitor sync is disabled.
    LARGE_INTEGER presentStart{}, presentEnd{};
    QueryPerformanceCounter(&presentStart);
    const HRESULT presentHr = syncEnabled()
        ? chain->Present(1, 0)
        : chain->Present(0, DXGI_PRESENT_DO_NOT_WAIT);
    QueryPerformanceCounter(&presentEnd);
    if (qpcFrequency.QuadPart > 0)
        presentCpuMs = double(presentEnd.QuadPart - presentStart.QuadPart) *
            1000.0 / double(qpcFrequency.QuadPart);
    gpuFrameGate.submit(ctx.get());
    LARGE_INTEGER submitQpc{};
    QueryPerformanceCounter(&submitQpc);
    gpuSubmitQpc = submitQpc.QuadPart;
    gpuProfiler.endFrame(ctx.get());
    if (presentHr == DXGI_ERROR_WAS_STILL_DRAWING) {
        ++presentBusyRefusals;
        // This rejection is expected only in immediate mode. Clear any stale
        // local queue token so the next attempt checks capacity again.
        slotHeld = false;
        slotWaitSince = 0;
        return false;
    }
    check_hresult(presentHr);
    slotHeld = false; slotWaitSince = 0;
    LARGE_INTEGER shownAt{};
    QueryPerformanceCounter(&shownAt);
    if (lastShownQpc && qpcFrequency.QuadPart > 0)
        worstShownMs = std::max(worstShownMs, double(shownAt.QuadPart - lastShownQpc) * 1000.0 / double(qpcFrequency.QuadPart));
    lastShownQpc = shownAt.QuadPart;
    ++shown;
    return true;
}

void drawHud(const wchar_t* text) {
    HDC dc = CreateCompatibleDC(nullptr);
    HFONT font = CreateFontW(-18, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, ANTIALIASED_QUALITY, 0, L"Consolas");
    auto oldFont = SelectObject(dc, font);
    RECT r{};
    DrawTextW(dc, text, -1, &r, DT_CALCRECT);
    hudW = r.right + 12; hudH = r.bottom + 8;
    BITMAPINFO bi{{sizeof(BITMAPINFOHEADER), hudW, -hudH, 1, 32, BI_RGB}};
    DWORD* bits = nullptr;
    HBITMAP bm = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, (void**)&bits, nullptr, 0);
    auto old = SelectObject(dc, bm);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, RGB(0, 255, 0));
    OffsetRect(&r, 6, 4);
    DrawTextW(dc, text, -1, &r, 0);
    GdiFlush();
    for (int i = 0; i < hudW * hudH; i++) {
        const DWORD g = (bits[i] >> 8) & 255;
        const DWORD a = g > 170 ? g : 170;
        bits[i] = (a << 24) | (g << 8);
    }
    hud = make(hudW, hudH, DXGI_FORMAT_B8G8R8A8_UNORM, false, bits);
    SelectObject(dc, old); SelectObject(dc, oldFont);
    DeleteObject(bm); DeleteObject(font); DeleteDC(dc);
}

void tick() {
    gpuProfiler.poll(ctx.get());
    pollGpuFrameGate();
    applyPendingOutputScale();
    updateCaptureAge();
    pollLearningReadbacks();
    if (!IsWindow(game)) return stop();
    if (!isSelectedGameForeground()) {
        if (!hidden) {
            ShowWindow(overlay, SW_HIDE);
            ClipCursor(nullptr);
            showSystemCursor(true);
            hidden = true;
            captureHistoryReady = false;
            historyValid = false;
            outputInvalid = true;
        }
        pendingFrame = nullptr;
        while (pool.TryGetNextFrame()) {}
        return; // outer loop's 50 ms timeout checks for focus returning
    }
    // A sobreposicao so aparece depois do 1o quadro: captura bloqueada nao vira tela preta.
    if (gotFrame && (hidden || !IsWindowVisible(overlay))) { ShowWindow(overlay, SW_SHOWNA); dirty = true; }
    hidden = false;
    if (!gotFrame && GetTickCount64() - startTick > 8000) {
        stop();
        MessageBoxW(ui, L"Nenhum quadro capturado. Use modo janela ou sem bordas; o jogo pode bloquear a captura.", L"AUA1", MB_ICONWARNING);
        return;
    }
    GetClientRect(game, &client);
    MapWindowPoints(game, nullptr, (POINT*)&client, 2);
    if (W && (client.right - client.left != W || client.bottom - client.top != H))
        outputInvalid = true;
    // The outer message loop wakes on the WGC frame event (or a 50 ms focus
    // watchdog). Drain to the newest frame and count intentionally superseded ones.
    while (auto f = pool.TryGetNextFrame()) {
        // Timestamp every frame drained from WGC, including frames that will be
        // superseded before processing. This measures source cadence, not only
        // the slower cadence at which AUA1 manages to process frames.
        updateCaptureTiming(f);
        if (pendingFrame) ++captureStaleDrops;
        pendingFrame = f;
        ++captures;
    }

    CURSORINFO ci{sizeof ci};
    GetCursorInfo(&ci);
    const bool on = ci.flags & CURSOR_SHOWING;
    const bool cursorChanged = (on ? ci.hCursor : nullptr) != lastCursor;
    // Mouse de camera (cursor oculto) nao gera redesenho extra disputando quadros novos.
    const bool moved = cursorChanged || (on && (ci.ptScreenPos.x != lastPos.x || ci.ptScreenPos.y != lastPos.y));
    // Nao sobrescreve o travamento de mouse que o proprio jogo ja faz dentro da janela.
    RECT clip{};
    if (!GetClipCursor(&clip) || clip.left < client.left || clip.top < client.top ||
        clip.right > client.right || clip.bottom > client.bottom)
        ClipCursor(&client);
    showSystemCursor(false);

    if (pendingFrame || (W && (moved || dirty))) {
        // If the previous AUA1 GPU frame is still in flight, keep only the
        // newest pending WGC capture and wait for completion before submitting it.
        if (!swapSlotReady()) {
            if (moved) dirty = true; // o laco acorda quando o monitor liberar
        } else if (gpuFrameGate.tryBegin(ctx.get())) {
            const auto frame = std::exchange(pendingFrame, nullptr);
            LARGE_INTEGER submitStart{}, submitEnd{};
            QueryPerformanceCounter(&submitStart);
            const bool hasNewCapture = static_cast<bool>(frame);
            if (on && cursorChanged) loadCursor(ci.hCursor);

            const bool outputReady = hasNewCapture ? process(frame) : true;
            if (W && outputReady && !outputInvalid) {
                if (hasNewCapture) gotFrame = true;
                if (present(on)) {
                    lastCursor = on ? ci.hCursor : nullptr;
                    lastPos = ci.ptScreenPos;
                    dirty = false;
                } else {
                    // Immediate-mode Present can be refused while DXGI is busy.
                    // Retry the current latest image/cursor on the next loop.
                    dirty = true;
                }
            } else {
                gpuFrameGate.cancel();
            }
            QueryPerformanceCounter(&submitEnd);
            if (qpcFrequency.QuadPart > 0)
                cpuSubmitMs = double(submitEnd.QuadPart - submitStart.QuadPart) *
                    1000.0 / double(qpcFrequency.QuadPart);
        } else {
            if (pendingFrame) ++gpuBusyDeferrals; // captura pendente permanece guardada
            // Keep cursor/dirty state pending until a GPU slot becomes available.
            if (moved || dirty) dirty = true;
        }
    }

    const ULONGLONG ms = GetTickCount64() - tick0;
    if (ms >= 500) {
        const double callbackFps = double(frameArrivalCallbacks.exchange(0, std::memory_order_relaxed)) * 1000.0 / ms;
        const double poolFramesFps = captures * 1000.0 / ms;
        const double timestampFps = captureIntervalMs > 0.0 ? 1000.0 / captureIntervalMs : 0.0;
        const double processFps = processedFrames * 1000.0 / ms;
        const double displayFps = shown * 1000.0 / ms;
        const wchar_t* names[]{L"Desligada", L"Leve", L"Alta"};

        // Under sustained GPU pressure, bypass only the optional post-upscale
        // sharpening taps. The neural reconstruction and its residual stay active.
        const double drawGpuMs = gpuProfiler.milliseconds(GpuStage::Presentation);
        const bool sharpeningRequested = sel(sharpBox) > 0;
        const bool gpuPressure = sharpeningRequested &&
            (drawGpuMs >= 6.0 || gpuBusyDeferrals >= 4 || captureAgeMs >= 55.0);
        if (!sharpeningRequested) {
            adaptiveSharpnessBypass = false;
            sharpnessStableWindows = 0;
        } else if (gpuPressure) {
            adaptiveSharpnessBypass = true;
            sharpnessStableWindows = 0;
        } else if (adaptiveSharpnessBypass) {
            const bool stable = drawGpuMs > 0.0 && drawGpuMs <= 3.5 &&
                gpuBusyDeferrals <= 1 && captureAgeMs <= 45.0;
            sharpnessStableWindows = stable ? sharpnessStableWindows + 1 : 0;
            if (sharpnessStableWindows >= 6) {
                adaptiveSharpnessBypass = false;
                sharpnessStableWindows = 0;
            }
        }

        // Adapt the overlay back-buffer resolution independently from neural
        // reconstruction. DXGI stretches the smaller flip buffer to the full HWND.
        const bool outputPressure = drawGpuMs >= 8.0 ||
            gpuBusyDeferrals >= 8 || captureAgeMs >= 60.0;
        if (!outputScaleResizeFailed) {
            if (outputPressure) {
                outputStableWindows = 0;
                if (adaptiveOutputLevel < 2)
                    pendingOutputLevel = int(adaptiveOutputLevel + 1);
            } else if (adaptiveOutputLevel > 0) {
                const bool outputStable = drawGpuMs > 0.0 && drawGpuMs <= 5.5 &&
                    gpuBusyDeferrals <= 1 && captureAgeMs <= 40.0;
                outputStableWindows = outputStable ? outputStableWindows + 1 : 0;
                if (outputStableWindows >= 8) {
                    pendingOutputLevel = int(adaptiveOutputLevel - 1);
                    outputStableWindows = 0;
                }
            } else {
                outputStableWindows = 0;
            }
        }

        updateProcessVideoMemory();
        pollGpuFrameGate();
        const unsigned gpuPending = gpuFrameGate.pendingCount();
        const double activeSwapWaitMs = currentSwapWaitMs();
        wchar_t t[768];
        swprintf_s(t, 768,
            L"WGC %.0f/s | pool %.0f/s | novos ~%.1f/s (%.1fms idade %.1fms) | IA %.0f | Present %.0f/s\n%dx%d -> %dx%d | IA %ls | MinUpdate %ls | saida %u%% | nitidez %ls | fila %u/1 | substit %d / adiamentos GPU %d / recusas %d\nGPU ms (amostra 1/8): cap %.2f mov %.2f IA %.2f comp %.2f desenho %.2f | CPU %.2f Present %.2f | gate %.1fms (p%.1f n%u) | slot %.1f+%.1fms x%u timeout%u | wake F%u L%u G%u T%u | VRAM %ls | pior %.0fms",
            callbackFps, poolFramesFps, timestampFps, captureIntervalMs, captureAgeMs, processFps, displayFps,
            W, H, DW, DH, names[sel(aiBox)], captureMinIntervalSet ? L"1ms" : L"padrao",
            kAdaptiveOutputPercent[adaptiveOutputLevel],
            adaptiveSharpnessBypass ? L"reduzida" : L"normal",
            gpuPending, captureStaleDrops, gpuBusyDeferrals, presentBusyRefusals,
            gpuProfiler.milliseconds(GpuStage::Capture), gpuProfiler.milliseconds(GpuStage::Motion),
            gpuProfiler.milliseconds(GpuStage::Neural), gpuProfiler.milliseconds(GpuStage::Composite),
            gpuProfiler.milliseconds(GpuStage::Presentation), cpuSubmitMs, presentCpuMs,
            gpuCompletionLastMs, gpuCompletionPeakMs, gpuCompletionSamples,
            swapWaitLastMs, activeSwapWaitMs, swapWaitMisses, swapWaitTimeouts,
            frameWakeCount, latencyWakeCount, gpuWakeCount, timeoutWakeCount,
            processLocalVramValid ? L"consultavel" : L"n/d", worstShownMs);
        if (processLocalVramValid) {
            wchar_t suffix[96]{};
            swprintf_s(suffix, L" (%.0f/%.0fMB)", processLocalVramMb, processLocalBudgetMb);
            wcscat_s(t, suffix);
        }
        SetWindowTextW(status, t);
        if (onlineLearner.running()) {
            wchar_t learnerText[192]{};
            swprintf_s(learnerText, L"ML online: %llu amostras | textura %.0f%% | HUD-like %.0f%% | movimento %.0f%%",
                static_cast<unsigned long long>(onlineLearner.samples()), onlineLearner.texture() * 100.0f,
                onlineLearner.hudLike() * 100.0f, onlineLearner.motion() * 100.0f);
            SetWindowTextW(learnStatus, learnerText);
        } else {
            SetWindowTextW(learnStatus, L"ML online: desligado (aprendizado opcional)");
        }
        if (sel(fpsBox) == 1)
            swprintf_s(t, 768, L"WGC novos ~%.1f/s | IA proc. %.0f/s | Present %.0f/s",
                timestampFps, processFps, displayFps);
        if (sel(fpsBox) > 0) {
            drawHud(t);
            dirty = true; // refresh the optional FPS overlay only when enabled
        }
        captures = processedFrames = shown = 0;
        captureStaleDrops = gpuBusyDeferrals = presentBusyRefusals = 0;
        gpuCompletionPeakMs = swapWaitPeakMs = 0.0;
        gpuCompletionSamples = swapWaitMisses = swapWaitTimeouts = 0;
        loopTicks = frameWakeCount = latencyWakeCount = gpuWakeCount = timeoutWakeCount = 0;
        worstShownMs = 0.0;
        tick0 = GetTickCount64();
    }
}

void refresh() {
    windows.clear();
    SendMessageW(list, CB_RESETCONTENT, 0, 0);
    EnumWindows([](HWND h, LPARAM) -> BOOL {
        wchar_t t[200];
        DWORD cloaked = 0;
        DwmGetWindowAttribute(h, DWMWA_CLOAKED, &cloaked, sizeof cloaked);
        if (h != ui && IsWindowVisible(h) && !cloaked && GetWindowTextW(h, t, 200)) {
            windows.push_back(h);
            SendMessageW(list, CB_ADDSTRING, 0, LPARAM(t));
        }
        return TRUE;
    }, 0);
    SendMessageW(list, CB_SETCURSEL, 0, 0);
}

void toggle() {
    try { if (overlay) stop(); else start(); }
    catch (winrt::hresult_error const& e) { stop(); resetIfDeviceLost(); MessageBoxW(ui, e.message().c_str(), L"AUA1", MB_ICONERROR); }
}

LRESULT CALLBACK proc(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_DESTROY) { saveSettings(); stop(); PostQuitMessage(0); }
    if (m == WM_COMMAND && LOWORD(w) == 1) refresh();
    if (m == WM_COMMAND && LOWORD(w) == 2) { saveSettings(); toggle(); }
    if (m == WM_COMMAND && HIWORD(w) == CBN_SELCHANGE && LOWORD(w) == 6) {
        darkTheme = sel(themeBox) == 0;
        applyTheme();
        saveSettings();
    }
    if (m == WM_COMMAND && (LOWORD(w) == 4 || LOWORD(w) == 5 || LOWORD(w) == 8) && HIWORD(w) == BN_CLICKED)
        saveSettings();
    if (m == WM_COMMAND && LOWORD(w) == 7 && HIWORD(w) == BN_CLICKED) {
        saveSettings();
        if (overlay) {
            if (IsDlgButtonChecked(ui, 7) == BST_CHECKED) {
                if (!onlineLearner.start(learningProfilePath(game)))
                    SetWindowTextW(learnStatus, L"Aprendizado: falha ao iniciar.");
            } else {
                onlineLearner.stop();
                releaseLearningTargets();
                SetWindowTextW(learnStatus, L"ML online: desligado");
            }
        }
    }
    if (m == WM_HOTKEY && w == 1 && overlay) stop();
    if (m == WM_HOTKEY && w == 2) SendMessageW(aiBox, CB_SETCURSEL, (sel(aiBox) + 1) % 3, 0);
    if (m == WM_CTLCOLORSTATIC || m == WM_CTLCOLORBTN || m == WM_CTLCOLORLISTBOX || m == WM_CTLCOLOREDIT) {
        HDC dc = reinterpret_cast<HDC>(w);
        const COLORREF bg = darkTheme ? RGB(25, 28, 34) : RGB(245, 246, 248);
        const COLORREF fg = darkTheme ? RGB(232, 235, 240) : RGB(32, 36, 42);
        SetTextColor(dc, fg);
        SetBkColor(dc, bg);
        SetBkMode(dc, OPAQUE);
        return reinterpret_cast<LRESULT>(uiBrush);
    }
    return DefWindowProcW(h, m, w, l);
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int show) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    winrt::init_apartment(winrt::apartment_type::single_threaded);
    MagInitialize();
    QueryPerformanceFrequency(&qpcFrequency);
    frameEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!frameEvent) {
        MessageBoxW(nullptr, L"Não foi possível criar o evento de captura do AUA1.", L"AUA1", MB_ICONERROR);
        return 1;
    }
    initSettingsPath();
    uiBrush = CreateSolidBrush(RGB(25, 28, 34));
    WNDCLASSW wc{};
    wc.lpfnWndProc = proc; wc.hInstance = inst; wc.lpszClassName = L"AUA1";
    wc.hbrBackground = uiBrush; wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    RegisterClassW(&wc);
    wc.lpfnWndProc = DefWindowProcW; wc.lpszClassName = L"AUA1O";
    RegisterClassW(&wc);
    const int dpi = GetDpiForSystem();
    auto S = [&](int v) { return MulDiv(v, dpi, 96); };
    ui = CreateWindowExW(0, L"AUA1", L"AUA1 - AI Upscaling Anywhere 1", WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        CW_USEDEFAULT, CW_USEDEFAULT, S(440), S(480), nullptr, nullptr, inst, nullptr);
    HFONT font = CreateFontW(-S(14), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, L"Segoe UI");
    auto ctl = [&](PCWSTR cls, PCWSTR text, DWORD style, int x, int y, int w, int h, int id) {
        HWND c = CreateWindowExW(0, cls, text, WS_CHILD | WS_VISIBLE | style, S(x), S(y), S(w), S(h), ui, HMENU(INT_PTR(id)), inst, nullptr);
        SendMessageW(c, WM_SETFONT, WPARAM(font), TRUE);
        return c;
    };
    list = ctl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL, 12, 12, 280, 300, 0);
    ctl(L"BUTTON", L"Atualizar", 0, 300, 11, 90, 28, 1);
    ctl(L"STATIC", L"Nitidez:", 0, 12, 55, 60, 22, 0);
    sharpBox = ctl(L"COMBOBOX", L"", CBS_DROPDOWNLIST, 80, 51, 100, 200, 0);
    for (auto s : {L"0%", L"25%", L"50%", L"75%", L"100%"}) SendMessageW(sharpBox, CB_ADDSTRING, 0, LPARAM(s));
    SendMessageW(sharpBox, CB_SETCURSEL, 2, 0);
    auto combo = [&](PCWSTR label, int y, std::initializer_list<PCWSTR> items, int initial) {
        ctl(L"STATIC", label, 0, 12, y + 4, 90, 22, 0);
        HWND c = ctl(L"COMBOBOX", L"", CBS_DROPDOWNLIST, 105, y, 285, 200, 0);
        for (auto item : items) SendMessageW(c, CB_ADDSTRING, 0, LPARAM(item));
        SendMessageW(c, CB_SETCURSEL, initial, 0);
        return c;
    };
    resBox = combo(L"Resolução:", 85, {L"Não alterar o jogo", L"Qualidade (67% da tela)", L"Balanceado (60%)", L"Desempenho (50%)"}, 1);
    aiBox = combo(L"IA (Ctrl+Alt+A):", 118, {L"Desligada", L"Leve", L"Alta (mais pesada)"}, 1);
    fpsBox = combo(L"Contador:", 151, {L"Desligado", L"Só FPS", L"Detalhado"}, 1);
    tmpBox = ctl(L"BUTTON", L"Temporal (custa GPU)", BS_AUTOCHECKBOX, 105, 186, 145, 24, 4);
    ctl(L"BUTTON", L"VSync do monitor", BS_AUTOCHECKBOX, 260, 186, 140, 24, 8);
    CheckDlgButton(ui, 8, BST_CHECKED);
    ctl(L"STATIC", L"Sincroniza o overlay ao monitor; não limita o FPS do jogo.", 0, 12, 210, 398, 22, 0);
    CheckDlgButton(ui, 4, BST_UNCHECKED); // opt-in: avoids motion + temporal passes by default
    ctl(L"STATIC", L"Tema:", 0, 12, 238, 55, 22, 0);
    themeBox = ctl(L"COMBOBOX", L"", CBS_DROPDOWNLIST, 105, 234, 285, 120, 6);
    SendMessageW(themeBox, CB_ADDSTRING, 0, LPARAM(L"Escuro"));
    SendMessageW(themeBox, CB_ADDSTRING, 0, LPARAM(L"Claro"));
    SendMessageW(themeBox, CB_SETCURSEL, 0, 0);
    learnBox = ctl(L"BUTTON", L"Machine Learning online (beta)", BS_AUTOCHECKBOX, 105, 265, 250, 24, 7);
    learnStatus = ctl(L"STATIC", L"ML online: desligado (aprendizado opcional)", 0, 12, 291, 398, 22, 0);
    startBtn = ctl(L"BUTTON", L"Iniciar", 0, 12, 320, 398, 36, 2);
    status = ctl(L"STATIC", L"Use janela ou sem bordas. Tela cheia exclusiva, anticheat e captura protegida podem bloquear a captura. Clique em Iniciar.", 0, 12, 365, 398, 72, 0);
    loadSettings();
    applyTheme();
    RegisterHotKey(ui, 1, MOD_CONTROL | MOD_ALT, 'S');
    RegisterHotKey(ui, 2, MOD_CONTROL | MOD_ALT, 'A');
    refresh();
    ShowWindow(ui, show);

    for (MSG msg{};;) {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                MagUninitialize();
                if (frameEvent) CloseHandle(frameEvent);
                if (uiBrush) DeleteObject(uiBrush);
                return 0;
            }
            TranslateMessage(&msg); DispatchMessageW(&msg);
        }
        if (!overlay) { WaitMessage(); continue; }
        const bool work = pendingFrame || dirty;
        const bool needSlot = work && latencyHandle && !slotHeld && syncEnabled();
        if (needSlot) beginSwapSlotWait();
        const bool needGpu = gpuFrameGate.pendingCount() > 0;
        const HANDLE gpuEvent = needGpu ? gpuFrameGate.completionEvent() : nullptr;
        HANDLE waitHandles[3]{frameEvent, nullptr, nullptr};
        DWORD handleCount = 1;
        DWORD latencyIndex = MAXDWORD;
        if (needSlot) {
            latencyIndex = handleCount;
            waitHandles[handleCount++] = latencyHandle;
        }
        if (gpuEvent) waitHandles[handleCount++] = gpuEvent;

        // A D3D11.4 fence wakes this loop as soon as the submitted GPU work
        // completes. Older drivers fall back to a short query-poll interval.
        DWORD timeoutMs = 50;
        if (work && needGpu && !gpuEvent) timeoutMs = 2;
        else if (work && !needSlot && !needGpu) timeoutMs = 8;
        const DWORD woke = MsgWaitForMultipleObjects(handleCount, waitHandles, FALSE,
            timeoutMs, QS_ALLINPUT);
        ++loopTicks;
        if (woke == WAIT_OBJECT_0) ++frameWakeCount;
        else if (latencyIndex != MAXDWORD && woke == WAIT_OBJECT_0 + latencyIndex) {
            ++latencyWakeCount;
            recordSwapSlotAcquired();
        } else if (gpuEvent && woke == WAIT_OBJECT_0 + handleCount - 1) {
            ++gpuWakeCount;
        } else if (woke == WAIT_TIMEOUT) {
            ++timeoutWakeCount;
        }
        try { tick(); }
        catch (winrt::hresult_error const& e) { stop(); resetIfDeviceLost(); MessageBoxW(ui, e.message().c_str(), L"AUA1", MB_ICONERROR); }
    }
}
