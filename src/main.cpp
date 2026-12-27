// AUA1 - AI Upscaling Anywhere 1 (optimized prototype)
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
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
#include <array>
#include <chrono>
#include <cstddef>
#include <cwchar>
#include <initializer_list>
#include <utility>
#include <vector>
#include <string>
#include "cs_motion.h"
#include "cs_conv1.h"
#include "cs_conv2.h"
#include "cs_temporal.h"
#include "cs_h1.h"
#include "cs_h2.h"
#include "cs_h3.h"
#include "vs_main.h"
#include "ps_sharp.h"
#include "ps_cursor.h"
using winrt::com_ptr;
using winrt::check_hresult;
namespace cap = winrt::Windows::Graphics::Capture;
namespace wdx = winrt::Windows::Graphics::DirectX;
constexpr auto FMT = wdx::DirectXPixelFormat::B8G8R8A8UIntNormalized;

struct Tex { com_ptr<ID3D11Texture2D> t; com_ptr<ID3D11ShaderResourceView> s; com_ptr<ID3D11UnorderedAccessView> u; };
struct CB { UINT src[2], dst[2]; float sharp; UINT flags; float off[2]; };
static_assert(sizeof(CB) == 32, "HLSL constant-buffer layout must remain 32 bytes");

enum class GpuStage : size_t { Capture, Motion, Neural, Composite, OverlayDraw, Count };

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
        if (active_ || slots_[next_].pending) return;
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
        if (!active_) return;
        context->End(active_->disjoint.get());
        active_->pending = true;
        active_ = nullptr;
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
        else active_ = nullptr;
    }
};

HWND ui, list, sharpBox, aiBox, tmpBox, startBtn, status, game, overlay;
std::vector<HWND> windows;
HWND resBox, fpsBox, vsBox, themeBox;
com_ptr<ID3D11ComputeShader> h1, h2, h3;
RECT orig;
bool resized, dirty, tearingSupported;
double monitorRefreshHz;
int captures, processedFrames, shown, droppedFrames, hudW, hudH;
HANDLE frameEvent, vsync;
HBRUSH uiBrush;
bool darkTheme = true;
std::wstring settingsFile;
GpuProfiler gpuProfiler;
com_ptr<ID3D11Device> dev;
com_ptr<ID3D11DeviceContext> ctx;
com_ptr<IDXGISwapChain2> chain;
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
cap::Direct3D11CaptureFrame pendingFrame{nullptr};
winrt::Windows::Graphics::SizeInt32 poolSize;
Tex cur, prev, mv, f0, f1, res, hist[2], icon, fa, fb, hud;
int W, H, DW, DH, VX, VY, hi;
bool captureHistoryReady, historyValid, hidden, outputInvalid{true};
RECT mon, client;
HCURSOR lastCursor;
POINT lastPos, hot;
LARGE_INTEGER tick0{}, qpcFrequency{};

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
    if (!hist[0].t) hist[0] = make(DW, DH, DXGI_FORMAT_R16G16B16A16_FLOAT);
    if (!hist[1].t) hist[1] = make(DW, DH, DXGI_FORMAT_R16G16B16A16_FLOAT);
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
        mv = make((W + 7) / 8, (H + 7) / 8, DXGI_FORMAT_R16G16B16A16_FLOAT);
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

// Motion operates on one vector per 8x8 source block, not per source pixel.
// Dispatching it with the generic pixel-sized dimensions launched roughly 64x
// more threads than the shader could use. This path sizes the grid in blocks.
void runMotion(int width, int height) {
    const UINT blocksX = UINT((width + 7) / 8);
    const UINT blocksY = UINT((height + 7) / 8);
    ID3D11ShaderResourceView* resources[7]{cur.s.get(), prev.s.get()};
    ID3D11ShaderResourceView* noResources[7]{};
    ID3D11UnorderedAccessView* outputs[2]{mv.u.get(), nullptr};
    ID3D11UnorderedAccessView* noOutputs[2]{};
    ctx->CSSetShaderResources(0, 7, resources);
    ctx->CSSetUnorderedAccessViews(0, 2, outputs, nullptr);
    ctx->CSSetShader(motion.get(), nullptr, 0);
    ctx->Dispatch((blocksX + 7) / 8, (blocksY + 7) / 8, 1);
    ctx->CSSetShaderResources(0, 7, noResources);
    ctx->CSSetUnorderedAccessViews(0, 2, noOutputs, nullptr);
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
    write(L"VSync", IsDlgButtonChecked(ui, 5) == BST_CHECKED);
    write(L"DarkTheme", darkTheme ? 1 : 0);
}

void loadSettings() {
    if (settingsFile.empty()) return;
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
    CheckDlgButton(ui, 5, GetPrivateProfileIntW(L"Settings", L"VSync", 1, settingsFile.c_str()) ? BST_CHECKED : BST_UNCHECKED);
    darkTheme = GetPrivateProfileIntW(L"Settings", L"DarkTheme", 1, settingsFile.c_str()) != 0;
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

double queryMonitorRefreshRate(PCWSTR gdiDeviceName) {
    UINT32 pathCount = 0, modeCount = 0;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &pathCount, &modeCount) != ERROR_SUCCESS)
        return 0.0;
    std::vector<DISPLAYCONFIG_PATH_INFO> paths(pathCount);
    std::vector<DISPLAYCONFIG_MODE_INFO> modes(modeCount);
    if (QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &pathCount, paths.data(),
            &modeCount, modes.data(), nullptr) != ERROR_SUCCESS)
        return 0.0;

    for (UINT32 i = 0; i < pathCount; ++i) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME source{};
        source.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        source.header.size = sizeof(source);
        source.header.adapterId = paths[i].sourceInfo.adapterId;
        source.header.id = paths[i].sourceInfo.id;
        if (DisplayConfigGetDeviceInfo(&source.header) != ERROR_SUCCESS)
            continue;
        if (_wcsicmp(source.viewGdiDeviceName, gdiDeviceName) != 0)
            continue;
        const auto rate = paths[i].targetInfo.refreshRate;
        if (rate.Numerator && rate.Denominator)
            return double(rate.Numerator) / double(rate.Denominator);
    }
    return 0.0;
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
    if (resized && IsWindow(game))
        SetWindowPos(game, nullptr, orig.left, orig.top, orig.right - orig.left, orig.bottom - orig.top, SWP_NOZORDER | SWP_NOACTIVATE);
    resized = false;
    hud = Tex{};
    if (session) session.Close();
    if (pool) pool.Close();
    session = nullptr; pool = nullptr;
    pendingFrame = nullptr;
    ClipCursor(nullptr);
    MagShowSystemCursor(TRUE);
    if (overlay) DestroyWindow(overlay);
    overlay = nullptr; rtv = nullptr; chain = nullptr;
    if (vsync) CloseHandle(vsync);
    vsync = nullptr;
    if (ctx) {
        gpuProfiler.abandon(ctx.get());
        ctx->ClearState(); ctx->Flush();
    }
    SetWindowTextW(startBtn, L"Iniciar");
}

void start() {
    const int i = int(SendMessageW(list, CB_GETCURSEL, 0, 0));
    if (i < 0 || i >= int(windows.size()) || !IsWindow(windows[i])) return;
    game = windows[i];
    if (!dev) {
        D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
        check_hresult(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            &fl, 1, D3D11_SDK_VERSION, dev.put(), nullptr, ctx.put()));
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

        com_ptr<::IInspectable> insp;
        check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dev.as<IDXGIDevice>().get(), insp.put()));
        rtDev = insp.as<wdx::Direct3D11::IDirect3DDevice>();
    }
    ShowWindow(game, SW_RESTORE);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof mi;
    GetMonitorInfoW(MonitorFromWindow(game, MONITOR_DEFAULTTONEAREST), reinterpret_cast<MONITORINFO*>(&mi));
    mon = mi.rcMonitor;
    DEVMODEW displayMode{};
    displayMode.dmSize = sizeof displayMode;
    const double legacyRefresh = EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &displayMode)
        ? double(displayMode.dmDisplayFrequency) : 0.0;
    monitorRefreshHz = queryMonitorRefreshRate(mi.szDevice);
    if (monitorRefreshHz <= 0.0) monitorRefreshHz = legacyRefresh;
    fitGame(sel(resBox));
    const int mw = mon.right - mon.left, mh = mon.bottom - mon.top;
    overlay = CreateWindowExW(WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
        L"AUA1O", L"", WS_POPUP, mon.left, mon.top, mw, mh, nullptr, nullptr, nullptr, nullptr);
    // Keep the HWND transparent while its first captured frame is being prepared.
    // This prevents an uninitialized swap-chain buffer from covering the game.
    SetLayeredWindowAttributes(overlay, 0, 0, LWA_ALPHA);

    com_ptr<IDXGIAdapter> ad;
    check_hresult(dev.as<IDXGIDevice>()->GetAdapter(ad.put()));
    com_ptr<IDXGIFactory2> fac;
    check_hresult(ad->GetParent(IID_PPV_ARGS(fac.put())));
    tearingSupported = false;
    com_ptr<IDXGIFactory5> fac5;
    if (SUCCEEDED(fac->QueryInterface(IID_PPV_ARGS(fac5.put())))) {
        BOOL allowTearing = FALSE;
        if (SUCCEEDED(fac5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                &allowTearing, sizeof allowTearing)))
            tearingSupported = allowTearing == TRUE;
    }
    UINT swapFlags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
    if (tearingSupported) swapFlags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    DXGI_SWAP_CHAIN_DESC1 sc{UINT(mw), UINT(mh), DXGI_FORMAT_B8G8R8A8_UNORM, FALSE, {1, 0},
        DXGI_USAGE_RENDER_TARGET_OUTPUT, 2, DXGI_SCALING_STRETCH, DXGI_SWAP_EFFECT_FLIP_DISCARD,
        DXGI_ALPHA_MODE_IGNORE, swapFlags};
    com_ptr<IDXGISwapChain1> s1;
    check_hresult(fac->CreateSwapChainForHwnd(dev.get(), overlay, &sc, nullptr, nullptr, s1.put()));
    chain = s1.as<IDXGISwapChain2>();
    check_hresult(chain->SetMaximumFrameLatency(1));
    vsync = chain->GetFrameLatencyWaitableObject();
    if (!vsync) check_hresult(E_FAIL);
    com_ptr<ID3D11Texture2D> back;
    check_hresult(chain->GetBuffer(0, IID_PPV_ARGS(back.put())));
    check_hresult(dev->CreateRenderTargetView(back.get(), nullptr, rtv.put()));

    cap::GraphicsCaptureItem item{nullptr};
    auto interop = winrt::get_activation_factory<cap::GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
    check_hresult(interop->CreateForWindow(game, winrt::guid_of<cap::GraphicsCaptureItem>(), winrt::put_abi(item)));
    poolSize = item.Size();
    pool = cap::Direct3D11CaptureFramePool::CreateFreeThreaded(rtDev, FMT, 2, poolSize);
    pool.FrameArrived([](auto&&, auto&&) { SetEvent(frameEvent); });
    session = pool.CreateCaptureSession(item);
    session.IsCursorCaptureEnabled(false);
    try { session.IsBorderRequired(false); } catch (...) {}
    try { session.MinUpdateInterval(std::chrono::milliseconds(1)); } catch (...) {}
    pendingFrame = nullptr;
    session.StartCapture();
    ShowWindow(overlay, SW_SHOWNA); // transparent until the first successful Present
    W = H = captures = processedFrames = shown = droppedFrames = 0;
    outputInvalid = true;
    hidden = false;
    captureHistoryReady = historyValid = false;
    lastCursor = nullptr; QueryPerformanceCounter(&tick0);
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
        outputInvalid = true;
        captureHistoryReady = false;
        historyValid = false;
        pool.Recreate(rtDev, FMT, 2, size);
        return false;
    }
    com_ptr<ID3D11Texture2D> tex;
    auto access = frame.Surface().as<::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>();
    check_hresult(access->GetInterface(IID_PPV_ARGS(tex.put())));
    D3D11_TEXTURE2D_DESC d; tex->GetDesc(&d);
    RECT wr{}; DwmGetWindowAttribute(game, DWMWA_EXTENDED_FRAME_BOUNDS, &wr, sizeof wr);
    const int x = std::max(0L, client.left - wr.left), y = std::max(0L, client.top - wr.top);
    const int w = std::min<int>(client.right - client.left, int(d.Width) - x);
    const int h = std::min<int>(client.bottom - client.top, int(d.Height) - y);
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

    CB cb{{UINT(W), UINT(H)}, {UINT(DW), UINT(DH)},
        float(SendMessageW(sharpBox, CB_GETCURSEL, 0, 0)) / 4.f,
        UINT(ai > 0) | (useHistory ? 2u : 0u) | (!needComposite ? 4u : 0u),
        {float(VX), float(VY)}};
    ctx->UpdateSubresource(cbuf.get(), 0, nullptr, &cb, 0, 0);
    ID3D11Buffer* b = cbuf.get();
    ctx->CSSetConstantBuffers(0, 1, &b);
    ID3D11SamplerState* ss = sampler.get();
    ctx->CSSetSamplers(0, 1, &ss);

    if (useHistory) {
        gpuProfiler.beginStage(ctx.get(), GpuStage::Motion);
        runMotion(W, H);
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
    gpuProfiler.beginStage(ctx.get(), GpuStage::OverlayDraw);
    const float black[4]{0, 0, 0, 1};
    ID3D11RenderTargetView* r = rtv.get();
    ID3D11Buffer* b = cbuf.get();
    ID3D11SamplerState* ss = sampler.get();
    ctx->OMSetRenderTargets(1, &r, nullptr);
    ctx->ClearRenderTargetView(rtv.get(), black);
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
    D3D11_VIEWPORT v{float(VX), float(VY), float(DW), float(DH), 0, 1};
    ctx->RSSetViewports(1, &v);
    ctx->Draw(3, 0);
    ctx->PSSetShaderResources(0, 1, &none);
    ctx->PSSetShaderResources(6, 1, &none);

    ctx->OMSetBlendState(blend.get(), nullptr, ~0u);
    ctx->PSSetShader(psCursor.get(), nullptr, 0);
    auto quad = [&](Tex const& t, float x, float y, float w, float h) {
        D3D11_VIEWPORT q{x, y, w, h, 0, 1};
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
    gpuProfiler.endStage(ctx.get(), GpuStage::OverlayDraw);
    const bool syncToVBlank = IsDlgButtonChecked(ui, 5) == BST_CHECKED;
    const UINT presentFlags = (!syncToVBlank && tearingSupported)
        ? DXGI_PRESENT_ALLOW_TEARING : 0;
    const HRESULT presentResult = chain->Present(syncToVBlank ? 1 : 0, presentFlags);
    gpuProfiler.endFrame(ctx.get());
    if (presentResult == DXGI_STATUS_OCCLUDED) return false;
    check_hresult(presentResult);
    shown++;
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

void collectNewestFrame(cap::Direct3D11CaptureFrame& newest) {
    while (auto frame = pool.TryGetNextFrame()) {
        if (newest) ++droppedFrames; // Keep latency low: older queued frames are superseded.
        newest = frame;
        ++captures;
    }
}

void tick() {
    gpuProfiler.poll(ctx.get());
    if (!IsWindow(game)) return stop();
    if (GetForegroundWindow() != game || IsIconic(game)) {
        if (!hidden) {
            ShowWindow(overlay, SW_HIDE);
            ClipCursor(nullptr);
            MagShowSystemCursor(TRUE);
            hidden = true;
            captureHistoryReady = false;
            historyValid = false;
            outputInvalid = true;
            pendingFrame = nullptr; // never replay a frame captured before focus loss
        }
        while (pool.TryGetNextFrame()) {} // Drain hidden-window frames without polluting active FPS statistics.
        MsgWaitForMultipleObjects(0, nullptr, FALSE, 50, QS_ALLINPUT);
        return;
    }
    // Keep the overlay hidden until a valid captured frame has been rendered and
    // successfully presented. Showing an uninitialized flip-model backbuffer can
    // cover the game with undefined (often white) contents.
    if (hidden) {
        hidden = false;
        outputInvalid = true;
        captureHistoryReady = false;
        historyValid = false;
        }
    GetClientRect(game, &client);
    MapWindowPoints(game, nullptr, (POINT*)&client, 2);
    if (W && (client.right - client.left != W || client.bottom - client.top != H))
        outputInvalid = true;
    // First wait for capture readiness and collect the newest WGC frame. The DXGI
    // latency handle is then waited before any GPU copy/compute/draw work begins.
    if (!pendingFrame) WaitForSingleObject(frameEvent, 4);
    cap::Direct3D11CaptureFrame frame = pendingFrame;
    pendingFrame = nullptr;
    collectNewestFrame(frame);

    CURSORINFO ci{sizeof ci};
    GetCursorInfo(&ci);
    const bool on = ci.flags & CURSOR_SHOWING;
    const bool cursorChanged = (on ? ci.hCursor : nullptr) != lastCursor;
    const bool moved = ci.ptScreenPos.x != lastPos.x || ci.ptScreenPos.y != lastPos.y || cursorChanged;
    ClipCursor(&client);
    MagShowSystemCursor(FALSE);

    if (frame || (W && (moved || dirty))) {
        const bool syncToVBlank = IsDlgButtonChecked(ui, 5) == BST_CHECKED;
        if (syncToVBlank && vsync) {
            // DXGI recommends waiting before starting rendering for this frame.
            // Capture is already ready, so this avoids both a premature vblank wait
            // and a second frame-latency wait at Present.
            // Use a short, message-pump-friendly wait slice. The outer loop pumps
            // Win32 messages between slices; queued input can therefore never
            // masquerade as a signaled frame-latency handle or starve presentation.
            const DWORD waitResult = WaitForSingleObject(vsync, 2);
            if (waitResult == WAIT_TIMEOUT) {
                pendingFrame = frame;
                dirty = true;
                return;
            }
            if (waitResult == WAIT_FAILED) {
                DWORD error = GetLastError();
                if (!error) error = ERROR_GEN_FAILURE;
                check_hresult(HRESULT_FROM_WIN32(error));
            }
        }
        // A newer capture may have arrived while the swap chain was back-pressured.
        collectNewestFrame(frame);
        if (on && cursorChanged) loadCursor(ci.hCursor);
        lastCursor = on ? ci.hCursor : nullptr;
        lastPos = ci.ptScreenPos;
        const bool outputReady = frame ? process(frame) : true;
        if (frame && !outputReady) ++droppedFrames;
        if (W && outputReady && !outputInvalid) {
            if (present(on)) {
                dirty = false;
                // The swap-chain now contains a valid image; reveal it atomically.
                SetLayeredWindowAttributes(overlay, 0, 255, LWA_ALPHA);
                if (!IsWindowVisible(overlay)) ShowWindow(overlay, SW_SHOWNA);
            }
        }
    }

    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    const double elapsedMs = qpcFrequency.QuadPart > 0
        ? double(now.QuadPart - tick0.QuadPart) * 1000.0 / double(qpcFrequency.QuadPart) : 0.0;
    if (elapsedMs >= 500.0) {
        const double captureFps = captures * 1000.0 / elapsedMs;
        const double processFps = processedFrames * 1000.0 / elapsedMs;
        const double displayFps = shown * 1000.0 / elapsedMs;
        const wchar_t* names[]{L"Desligada", L"Leve", L"Alta"};
        wchar_t t[384];
        swprintf_s(t, 384,
            L"Captura %.0f | IA %.0f | Present %.0f FPS | descartados %d | Monitor %.2f Hz\n%dx%d -> %dx%d | IA %ls | VSync %ls%s\nGPU ms: cópia %.2f | fluxo %.2f | IA %.2f | temporal %.2f | desenho %.2f",
            captureFps, processFps, displayFps, droppedFrames, monitorRefreshHz, W, H, DW, DH, names[sel(aiBox)],
            IsDlgButtonChecked(ui, 5) ? L"ligado" : L"desligado",
            (!IsDlgButtonChecked(ui, 5) && tearingSupported) ? L" | tearing" : L"",
            gpuProfiler.milliseconds(GpuStage::Capture), gpuProfiler.milliseconds(GpuStage::Motion),
            gpuProfiler.milliseconds(GpuStage::Neural), gpuProfiler.milliseconds(GpuStage::Composite),
            gpuProfiler.milliseconds(GpuStage::OverlayDraw));
        SetWindowTextW(status, t);
        if (sel(fpsBox) == 1)
            swprintf_s(t, 384, L"Captura %.0f | IA %.0f | Present %.0f FPS", captureFps, processFps, displayFps);
        if (sel(fpsBox) > 0) {
            drawHud(t);
            dirty = true; // refresh the optional FPS overlay only when enabled
        }
        captures = processedFrames = shown = droppedFrames = 0;
        tick0 = now;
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
    catch (winrt::hresult_error const& e) { stop(); MessageBoxW(ui, e.message().c_str(), L"AUA1", MB_ICONERROR); }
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
    if (m == WM_COMMAND && (LOWORD(w) == 4 || LOWORD(w) == 5) && HIWORD(w) == BN_CLICKED)
        saveSettings();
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
    QueryPerformanceFrequency(&qpcFrequency);
    MagInitialize();
    frameEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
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
        CW_USEDEFAULT, CW_USEDEFAULT, S(440), S(420), nullptr, nullptr, inst, nullptr);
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
    vsBox = ctl(L"BUTTON", L"VSync", BS_AUTOCHECKBOX, 265, 186, 100, 24, 5);
    CheckDlgButton(ui, 4, BST_UNCHECKED); // opt-in: avoids motion + temporal passes by default
    CheckDlgButton(ui, 5, BST_CHECKED);
    ctl(L"STATIC", L"Tema:", 0, 12, 222, 55, 22, 0);
    themeBox = ctl(L"COMBOBOX", L"", CBS_DROPDOWNLIST, 105, 218, 285, 120, 6);
    SendMessageW(themeBox, CB_ADDSTRING, 0, LPARAM(L"Escuro"));
    SendMessageW(themeBox, CB_ADDSTRING, 0, LPARAM(L"Claro"));
    SendMessageW(themeBox, CB_SETCURSEL, 0, 0);
    startBtn = ctl(L"BUTTON", L"Iniciar", 0, 12, 255, 398, 36, 2);
    status = ctl(L"STATIC", L"Deixe o jogo em modo janela e clique em Iniciar.", 0, 12, 300, 398, 68, 0);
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
                if (frameEvent) { CloseHandle(frameEvent); frameEvent = nullptr; }
                if (uiBrush) DeleteObject(uiBrush);
                return 0;
            }
            TranslateMessage(&msg); DispatchMessageW(&msg);
        }
        if (!overlay) { WaitMessage(); continue; }
        try { tick(); }
        catch (winrt::hresult_error const& e) { stop(); MessageBoxW(ui, e.message().c_str(), L"AUA1", MB_ICONERROR); }
    }
}
