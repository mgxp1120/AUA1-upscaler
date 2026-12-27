// AUA1 - AI Upscaling Anywhere 1 (optimized prototype)
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_3.h>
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
#include <chrono>
#include <cwchar>
#include <initializer_list>
#include <utility>
#include <vector>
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
// Mirrors the 3-register HLSL cbuffer layout (48 bytes, 16-byte aligned).
struct CB {
    UINT src[2], dst[2];
    float sharp, aiStrength;
    UINT flags;
    float pad0;
    float off[2], pad1[2];
};
static_assert(sizeof(CB) == 48, "CB must match the 3-register HLSL constant buffer");

HWND ui, list, sharpBox, aiBox, tmpBox, startBtn, status, game, overlay;
std::vector<HWND> windows;
HWND resBox, fpsBox, vsBox, aiStrengthBox, hudProtectBox;
com_ptr<ID3D11ComputeShader> h1, h2, h3;
RECT orig;
bool resized, dirty;
int shown, hudW, hudH;
HANDLE frameEvent, vsync;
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
winrt::Windows::Graphics::SizeInt32 poolSize;
Tex cur, prev, mv, f0, f1, res, hist[2], icon, fa, fb, hud;
int W, H, DW, DH, VX, VY, frames, hi;
bool captureHistoryReady, historyValid, ready, hidden;
RECT mon, client;
HCURSOR lastCursor;
POINT lastPos, hot;
ULONGLONG tick0;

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
    ClipCursor(nullptr);
    MagShowSystemCursor(TRUE);
    if (overlay) DestroyWindow(overlay);
    overlay = nullptr; rtv = nullptr; chain = nullptr;
    if (vsync) CloseHandle(vsync);
    vsync = nullptr;
    if (ctx) { ctx->ClearState(); ctx->Flush(); }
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

        com_ptr<::IInspectable> insp;
        check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dev.as<IDXGIDevice>().get(), insp.put()));
        rtDev = insp.as<wdx::Direct3D11::IDirect3DDevice>();
    }
    ShowWindow(game, SW_RESTORE);
    MONITORINFO mi{sizeof mi};
    GetMonitorInfoW(MonitorFromWindow(game, MONITOR_DEFAULTTONEAREST), &mi);
    mon = mi.rcMonitor;
    fitGame(sel(resBox));
    const int mw = mon.right - mon.left, mh = mon.bottom - mon.top;
    overlay = CreateWindowExW(WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
        L"AUA1O", L"", WS_POPUP, mon.left, mon.top, mw, mh, nullptr, nullptr, nullptr, nullptr);
    SetLayeredWindowAttributes(overlay, 0, 255, LWA_ALPHA);

    com_ptr<IDXGIAdapter> ad;
    check_hresult(dev.as<IDXGIDevice>()->GetAdapter(ad.put()));
    com_ptr<IDXGIFactory2> fac;
    check_hresult(ad->GetParent(IID_PPV_ARGS(fac.put())));
    DXGI_SWAP_CHAIN_DESC1 sc{UINT(mw), UINT(mh), DXGI_FORMAT_B8G8R8A8_UNORM, FALSE, {1, 0},
        DXGI_USAGE_RENDER_TARGET_OUTPUT, 2, DXGI_SCALING_STRETCH, DXGI_SWAP_EFFECT_FLIP_DISCARD,
        DXGI_ALPHA_MODE_IGNORE, DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT};
    com_ptr<IDXGISwapChain1> s1;
    check_hresult(fac->CreateSwapChainForHwnd(dev.get(), overlay, &sc, nullptr, nullptr, s1.put()));
    chain = s1.as<IDXGISwapChain2>();
    chain->SetMaximumFrameLatency(1);
    vsync = chain->GetFrameLatencyWaitableObject();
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
    session.StartCapture();
    W = H = frames = shown = 0; ready = hidden = false;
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

void process(cap::Direct3D11CaptureFrame const& frame) {
    const auto size = frame.ContentSize();
    if (size.Width != poolSize.Width || size.Height != poolSize.Height) {
        poolSize = size;
        pool.Recreate(rtDev, FMT, 2, size);
        return;
    }
    com_ptr<ID3D11Texture2D> tex;
    auto access = frame.Surface().as<::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>();
    check_hresult(access->GetInterface(IID_PPV_ARGS(tex.put())));
    D3D11_TEXTURE2D_DESC d; tex->GetDesc(&d);
    RECT wr{}; DwmGetWindowAttribute(game, DWMWA_EXTENDED_FRAME_BOUNDS, &wr, sizeof wr);
    const int x = std::max(0L, client.left - wr.left), y = std::max(0L, client.top - wr.top);
    const int w = std::min<int>(client.right - client.left, int(d.Width) - x);
    const int h = std::min<int>(client.bottom - client.top, int(d.Height) - y);
    if (w < 16 || h < 16) return;
    if (w != W || h != H) resize(w, h);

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
    D3D11_BOX box{UINT(x), UINT(y), 0, UINT(x + w), UINT(y + h), 1};
    ctx->CopySubresourceRegion(cur.t.get(), 0, 0, 0, 0, tex.get(), 0, &box);

    const bool needComposite = ai > 0 || temporalEnabled;
    ensureTargets(ai, useHistory, needComposite);

    constexpr float strengths[]{0.65f, 0.85f, 1.0f};
    const int strengthIndex = std::clamp(sel(aiStrengthBox), 0, 2);
    const float aiStrength = strengths[strengthIndex];
    const bool protectHud = IsDlgButtonChecked(ui, 6) == BST_CHECKED;
    const UINT shaderFlags = UINT(ai > 0) | (useHistory ? 2u : 0u) |
        (!needComposite ? 4u : 0u) | (protectHud ? 8u : 0u);
    CB cb{{UINT(W), UINT(H)}, {UINT(DW), UINT(DH)},
        float(SendMessageW(sharpBox, CB_GETCURSEL, 0, 0)) / 4.f,
        aiStrength, shaderFlags, 0.f,
        {float(VX), float(VY)}, {0.f, 0.f}};
    ctx->UpdateSubresource(cbuf.get(), 0, nullptr, &cb, 0, 0);
    ID3D11Buffer* b = cbuf.get();
    ctx->CSSetConstantBuffers(0, 1, &b);
    ID3D11SamplerState* ss = sampler.get();
    ctx->CSSetSamplers(0, 1, &ss);

    if (useHistory)
        run(motion.get(), {cur.s.get(), prev.s.get()}, mv.u.get(), nullptr, (W + 7) / 8, (H + 7) / 8);
    if (ai == 2) {
        run(h1.get(), {cur.s.get()}, fa.u.get(), nullptr, W, H);
        run(h2.get(), {nullptr, nullptr, fa.s.get()}, fb.u.get(), nullptr, W, H);
        run(h3.get(), {nullptr, nullptr, fb.s.get()}, res.u.get(), nullptr, W, H);
    } else if (ai == 1) {
        run(conv1.get(), {cur.s.get()}, f0.u.get(), f1.u.get(), W, H);
        run(conv2.get(), {nullptr, nullptr, f0.s.get(), f1.s.get()}, res.u.get(), nullptr, W, H);
    }

    // Critical fast path: no neural or temporal compute pass when both are off.
    // The final pixel shader samples the captured image directly at display size.
    if (needComposite) {
        hi ^= 1;
        run(temporal.get(), {cur.s.get(), useHistory ? prev.s.get() : nullptr, nullptr, nullptr,
            res.s.get(), mv.s.get(), hist[hi ^ 1].s.get()},
            hist[hi].u.get(), nullptr, DW, DH);
        historyValid = true;
    } else {
        historyValid = false;
    }
    captureHistoryReady = temporalEnabled;
    frames++;
}

void present(bool cursorOn) {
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
    check_hresult(chain->Present(IsDlgButtonChecked(ui, 5) ? 1 : 0, 0));
    shown++;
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
    if (!IsWindow(game)) return stop();
    if (GetForegroundWindow() != game || IsIconic(game)) {
        if (!hidden) { ShowWindow(overlay, SW_HIDE); ClipCursor(nullptr); MagShowSystemCursor(TRUE); hidden = true; captureHistoryReady = false; historyValid = false; }
        while (pool.TryGetNextFrame()) {}
        MsgWaitForMultipleObjects(0, nullptr, FALSE, 50, QS_ALLINPUT);
        return;
    }
    if (hidden || !IsWindowVisible(overlay)) { ShowWindow(overlay, SW_SHOWNA); hidden = false; }
    GetClientRect(game, &client);
    MapWindowPoints(game, nullptr, (POINT*)&client, 2);
    if (!ready) ready = WaitForSingleObject(vsync, 100) == WAIT_OBJECT_0;
    if (!ready) return;
    WaitForSingleObject(frameEvent, 4);
    cap::Direct3D11CaptureFrame frame{nullptr};
    while (auto f = pool.TryGetNextFrame()) frame = f;

    CURSORINFO ci{sizeof ci};
    GetCursorInfo(&ci);
    const bool on = ci.flags & CURSOR_SHOWING;
    const bool moved = ci.ptScreenPos.x != lastPos.x || ci.ptScreenPos.y != lastPos.y || (on ? ci.hCursor : nullptr) != lastCursor;
    ClipCursor(&client);
    MagShowSystemCursor(FALSE);
    lastPos = ci.ptScreenPos;
    if (on && ci.hCursor != lastCursor) loadCursor(ci.hCursor);
    lastCursor = on ? ci.hCursor : nullptr;
    if (frame) process(frame);
    if (W && (frame || moved || dirty)) { present(on); ready = dirty = false; }

    const ULONGLONG ms = GetTickCount64() - tick0;
    if (ms >= 500) {
        const double game_fps = frames * 1000.0 / ms, screen_fps = shown * 1000.0 / ms;
        const wchar_t* names[]{L"Desligada", L"Leve", L"Alta"};
        wchar_t t[256];
        swprintf_s(t, 256, L"Jogo %.0f FPS | Tela %.0f FPS | %.1f ms\n%dx%d -> %dx%d | IA %ls | VSync %ls",
            game_fps, screen_fps, game_fps > 0 ? 1000 / game_fps : 0.0, W, H, DW, DH, names[sel(aiBox)],
            IsDlgButtonChecked(ui, 5) ? L"ligado" : L"desligado");
        SetWindowTextW(status, t);
        if (sel(fpsBox) == 1) swprintf_s(t, 256, L"%.0f FPS", game_fps);
        if (sel(fpsBox) > 0) drawHud(t);
        dirty = true;
        frames = shown = 0; tick0 = GetTickCount64();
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
    if (m == WM_DESTROY) { stop(); PostQuitMessage(0); }
    if (m == WM_COMMAND && LOWORD(w) == 1) refresh();
    if (m == WM_COMMAND && LOWORD(w) == 2) toggle();
    if (m == WM_HOTKEY && w == 1 && overlay) stop();
    if (m == WM_HOTKEY && w == 2) SendMessageW(aiBox, CB_SETCURSEL, (sel(aiBox) + 1) % 3, 0);
    return DefWindowProcW(h, m, w, l);
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int show) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    winrt::init_apartment(winrt::apartment_type::single_threaded);
    MagInitialize();
    frameEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    WNDCLASSW wc{};
    wc.lpfnWndProc = proc; wc.hInstance = inst; wc.lpszClassName = L"AUA1";
    wc.hbrBackground = HBRUSH(COLOR_BTNFACE + 1); wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    RegisterClassW(&wc);
    wc.lpfnWndProc = DefWindowProcW; wc.lpszClassName = L"AUA1O";
    RegisterClassW(&wc);
    const int dpi = GetDpiForSystem();
    auto S = [&](int v) { return MulDiv(v, dpi, 96); };
    ui = CreateWindowExW(0, L"AUA1", L"AUA1 - AI Upscaling Anywhere 1", WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        CW_USEDEFAULT, CW_USEDEFAULT, S(420), S(390), nullptr, nullptr, inst, nullptr);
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
    ctl(L"STATIC", L"Detalhe IA:", 0, 12, 220, 88, 22, 0);
    aiStrengthBox = ctl(L"COMBOBOX", L"", CBS_DROPDOWNLIST, 105, 216, 125, 200, 0);
    for (auto item : {L"Conservadora (65%)", L"Equilibrada (85%)", L"Intensa (100%)"})
        SendMessageW(aiStrengthBox, CB_ADDSTRING, 0, LPARAM(item));
    SendMessageW(aiStrengthBox, CB_SETCURSEL, 1, 0);
    hudProtectBox = ctl(L"BUTTON", L"Proteger HUD/texto", BS_AUTOCHECKBOX, 242, 218, 148, 24, 6);
    CheckDlgButton(ui, 4, BST_UNCHECKED); // opt-in: avoids motion + temporal passes by default
    CheckDlgButton(ui, 5, BST_CHECKED);
    CheckDlgButton(ui, 6, BST_CHECKED);
    startBtn = ctl(L"BUTTON", L"Iniciar", 0, 12, 250, 378, 36, 2);
    status = ctl(L"STATIC", L"Deixe o jogo em modo janela e clique em Iniciar.", 0, 12, 294, 378, 40, 0);
    RegisterHotKey(ui, 1, MOD_CONTROL | MOD_ALT, 'S');
    RegisterHotKey(ui, 2, MOD_CONTROL | MOD_ALT, 'A');
    refresh();
    ShowWindow(ui, show);

    for (MSG msg{};;) {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) { MagUninitialize(); return 0; }
            TranslateMessage(&msg); DispatchMessageW(&msg);
        }
        if (!overlay) { WaitMessage(); continue; }
        try { tick(); }
        catch (winrt::hresult_error const& e) { stop(); MessageBoxW(ui, e.message().c_str(), L"AUA1", MB_ICONERROR); }
    }
}
