// AUA1: capture -> edge-aware neural residual -> optional temporal blend -> final upscale
#include "weights.hlsli"
#include "weights_hq.hlsli"
cbuffer C : register(b0) {
    uint2 src; uint2 outSize; float sharp; uint flags; float2 off;
    float neuralGain; float hudProtect; float temporalTrust; float residualLimit;
};
Texture2D<float4> Cur : register(t0);
Texture2D<float4> Prev : register(t1);
Texture2D<float4> F0 : register(t2);
Texture2D<float4> F1 : register(t3);
Texture2D<float> Res : register(t4);
Texture2D<float2> Mv : register(t5);
Texture2D<float4> Hist : register(t6);
Texture2D<float4> Icon : register(t7);
SamplerState Lin : register(s0);
RWTexture2D<float2> OutMv : register(u0);
RWTexture2D<float4> O0 : register(u0);
RWTexture2D<float4> O1 : register(u1);
RWTexture2D<float> OutRes : register(u0);
RWTexture2D<unorm float4> OutH : register(u0);
RWTexture2D<unorm float4> OutLearn : register(u0);

// Extremely small scene sampler used only by the optional background learner.
// One dispatch creates a 32x32 RGBA observation; no full-resolution readback.
[numthreads(8, 8, 1)] void cs_learn(uint3 id : SV_DispatchThreadID) {
    if (id.x >= 32 || id.y >= 32) return;
    float2 uv = (float2(id.xy) + 0.5) / 32.0;
    float4 sum = 0;
    [unroll] for (int y = 0; y < 4; ++y) {
        [unroll] for (int x = 0; x < 4; ++x) {
            float2 grid = (float2(x, y) + 0.5) / 4.0 - 0.5;
            float2 sampleUv = saturate(uv + grid * (1.0 / 32.0) * 0.90);
            sum += Cur.SampleLevel(Lin, sampleUv, 0);
        }
    }
    OutLearn[id.xy] = sum * (1.0 / 16.0);
}

int2 inSrc(int2 p) { return clamp(p, int2(0, 0), int2(src) - 1); }
float Y(Texture2D<float4> t, int2 p) { return dot(t[inSrc(p)].rgb, float3(.299, .587, .114)); }

// Eight spatially distributed samples per block (rather than a 4x4 grid).
float sad(int2 o, int2 v) {
    float s = 0;
    [unroll] for (int i = 0; i < 8; i++) {
        int2 p = o + int2((i * 5) & 7, (i * 3) & 7);
        s += abs(Y(Cur, p) - Y(Prev, p + v));
    }
    return s;
}

// Coarse-to-fine cross search: 12 candidates x 8 samples instead of
// 24 candidates x 16 samples. Temporal is opt-in because this pass costs GPU time.
[numthreads(8, 8, 1)] void cs_motion(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (src.x + 7) / 8 || id.y >= (src.y + 7) / 8) return;
    int2 o = id.xy * 8, best = 0;
    float bs = sad(o, best);
    [unroll] for (int step = 0; step < 3; step++) {
        int radius = 4 >> step;
        int2 c = best;
        [unroll] for (int k = 0; k < 4; k++) {
            int2 d = (k == 0) ? int2(-1, 0) : (k == 1) ? int2(1, 0) :
                     (k == 2) ? int2(0, -1) : int2(0, 1);
            int2 v = c + d * radius;
            float s = sad(o, v);
            if (s < bs) { bs = s; best = v; }
        }
    }
    OutMv[id.xy] = best;
}

[numthreads(8, 8, 1)] void cs_conv1(uint3 id : SV_DispatchThreadID) {
    if (id.x >= src.x || id.y >= src.y) return;
    float4 a = B1a, b = B1b;
    [unroll] for (int t = 0; t < 9; t++) {
        float x = Y(Cur, int2(id.xy) + int2(t % 3, t / 3) - 1);
        a += W1[t * 2] * x;
        b += W1[t * 2 + 1] * x;
    }
    O0[id.xy] = max(a, 0);
    O1[id.xy] = max(b, 0);
}

[numthreads(8, 8, 1)] void cs_conv2(uint3 id : SV_DispatchThreadID) {
    if (id.x >= src.x || id.y >= src.y) return;
    float4 a = B2a, b = B2b;
    [unroll] for (int t = 0; t < 9; t++) {
        int2 p = inSrc(int2(id.xy) + int2(t % 3, t / 3) - 1);
        float4 x = F0[p], y = F1[p];
        a += mul(x, W2[t * 4]) + mul(y, W2[t * 4 + 1]);
        b += mul(x, W2[t * 4 + 2]) + mul(y, W2[t * 4 + 3]);
    }
    float4 r = mul(max(a, 0), W3a) + mul(max(b, 0), W3b) + B3;
    [unroll] for (uint k = 0; k < 4; k++) OutRes[id.xy * 2 + uint2(k & 1, k >> 1)] = r[k];
}

// Edge-aware composition: protect thin HUD glyphs and high-contrast edges from
// neural overshoot and temporal ghosting. The learned residual remains strongest
// in low/medium-contrast regions where missing detail is most ambiguous.
[numthreads(8, 8, 1)] void cs_temporal(uint3 id : SV_DispatchThreadID) {
    if (id.x >= outSize.x || id.y >= outSize.y) return;
    float2 uv = (id.xy + .5) / outSize;
    float3 c = Cur.SampleLevel(Lin, uv, 0).rgb;
    int2 p = inSrc(int2(uv * src));
    float y0 = Y(Cur, p);
    float edge = 0;
    float3 n = Cur[inSrc(p + int2(0, -1))].rgb;
    float3 s = Cur[inSrc(p + int2(0,  1))].rgb;
    float3 w = Cur[inSrc(p + int2(-1, 0))].rgb;
    float3 e = Cur[inSrc(p + int2( 1, 0))].rgb;
    edge = max(max(abs(dot(n, float3(.299,.587,.114)) - y0), abs(dot(s, float3(.299,.587,.114)) - y0)),
               max(abs(dot(w, float3(.299,.587,.114)) - y0), abs(dot(e, float3(.299,.587,.114)) - y0)));
    float edgeGuard = 1 - smoothstep(.06, .22, edge);

    // Thin, strongly oriented contours are common in text, HUD borders and
    // small interface glyphs. Give these structures a higher reconstruction
    // floor while retaining a conservative cap against ringing/overshoot.
    float yN = dot(n, float3(.299,.587,.114));
    float yS = dot(s, float3(.299,.587,.114));
    float yW = dot(w, float3(.299,.587,.114));
    float yE = dot(e, float3(.299,.587,.114));
    float edgeX = max(abs(yE - y0), abs(yW - y0));
    float edgeY = max(abs(yN - y0), abs(yS - y0));
    float dominantEdge = max(edgeX, edgeY);
    float secondaryEdge = min(edgeX, edgeY);
    float lineConfidence = saturate((dominantEdge - 1.4 * secondaryEdge) / max(dominantEdge, .001));
    float hudLike = smoothstep(.035, .12, dominantEdge) * lineConfidence;

    if (flags & 1) {
        float residual = Res.SampleLevel(Lin, uv, 0);
        float neuralWeight = max(lerp(.42, 1.0, edgeGuard), hudProtect * hudLike) * neuralGain;
        float residualCap = lerp(.06, .24, saturate(edge * 4.0)) * residualLimit;
        residual = clamp(residual, -residualCap, residualCap);
        c = saturate(c + residual * neuralWeight);
    }
    if (flags & 2) {
        float2 huv = uv + Mv[p / 8] / float2(src);
        if (all(huv >= 0) && all(huv <= 1)) {
            float3 lo = min(c, min(min(n, s), min(w, e)));
            float3 hi = max(c, max(max(n, s), max(w, e)));
            float3 h = Hist.SampleLevel(Lin, huv, 0).rgb;
            float3 clipped = clamp(h, lo, hi);
            float temporalWeight = .6 * temporalTrust * edgeGuard * saturate(1 - 6 * length(h - c));
            c = lerp(c, clipped, temporalWeight);
        }
    }
    OutH[id.xy] = float4(c, 1);
}

// High-quality mode: 16 channels, 3 convolution layers. Weights are kept intact.
Texture2DArray<float4> FA : register(t2);
RWTexture2DArray<float4> OA : register(u0);
float4 leaky(float4 a) { return max(a, .1 * a); }

[numthreads(8, 8, 1)] void cs_h1(uint3 id : SV_DispatchThreadID) {
    if (id.x >= src.x || id.y >= src.y) return;
    float4 a[4] = { C1[0], C1[1], C1[2], C1[3] };
    [unroll] for (int t = 0; t < 9; t++) {
        float x = (Y(Cur, int2(id.xy) + int2(t % 3, t / 3) - 1) - .5) * 2;
        [unroll] for (int g = 0; g < 4; g++) a[g] += Q1[t * 4 + g] * x;
    }
    [unroll] for (int k = 0; k < 4; k++) OA[uint3(id.xy, k)] = leaky(a[k]);
}
#define CONV(Q, C) float4 a[4] = { C[0], C[1], C[2], C[3] }; \
    [unroll] for (int t = 0; t < 9; t++) { \
        int2 p = inSrc(int2(id.xy) + int2(t % 3, t / 3) - 1); \
        [unroll] for (int h = 0; h < 4; h++) { \
            float4 x = FA[int3(p, h)]; \
            [unroll] for (int g = 0; g < 4; g++) a[g] += mul(x, Q[(t * 4 + g) * 4 + h]); } }

[numthreads(8, 8, 1)] void cs_h2(uint3 id : SV_DispatchThreadID) {
    if (id.x >= src.x || id.y >= src.y) return;
    CONV(Q2, C2)
    [unroll] for (int k = 0; k < 4; k++) OA[uint3(id.xy, k)] = leaky(a[k]);
}
[numthreads(8, 8, 1)] void cs_h3(uint3 id : SV_DispatchThreadID) {
    if (id.x >= src.x || id.y >= src.y) return;
    CONV(Q3, C3)
    float4 r = C4;
    [unroll] for (int m = 0; m < 4; m++) r += mul(leaky(a[m]), Q4[m]);
    [unroll] for (uint k = 0; k < 4; k++) OutRes[id.xy * 2 + uint2(k & 1, k >> 1)] = r[k];
}

struct V { float4 pos : SV_Position; float2 uv : TEXCOORD; };
V vs_main(uint i : SV_VertexID) {
    V o;
    o.uv = float2((i << 1) & 2, i & 2);
    o.pos = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float3 H(int2 p) { return Hist[clamp(p, int2(0, 0), int2(outSize) - 1)].rgb; }

float4 ps_sharp(V i) : SV_Target {
    // Fast path: bypass the full-resolution compute intermediate entirely.
    // With 0% sharpening, this is one linear sample per displayed pixel.
    if (flags & 4) {
        float3 c = Cur.SampleLevel(Lin, i.uv, 0).rgb;
        if (sharp > 0.001) {
            int2 p = inSrc(int2(i.uv * src));
            float3 n = Cur.Load(int3(inSrc(p + int2(0, -1)), 0)).rgb;
            float3 s = Cur.Load(int3(inSrc(p + int2(0,  1)), 0)).rgb;
            float3 w = Cur.Load(int3(inSrc(p + int2(-1, 0)), 0)).rgb;
            float3 e = Cur.Load(int3(inSrc(p + int2( 1, 0)), 0)).rgb;
            float3 mn = min(c, min(min(n, s), min(w, e)));
            float3 mx = max(c, max(max(n, s), max(w, e)));
            // Slightly narrower source-space kernel keeps thin UI strokes intact.
            float3 k = -.12 * sharp * sqrt(saturate(min(mn, 1 - mx) / max(mx, 1e-4)));
            c = saturate((c + (n + s + w + e) * k) / (1 + 4 * k));
        }
        return float4(c, 1);
    }

    int2 p = int2(i.pos.xy - off);
    float3 c = H(p), n = H(p + int2(0, -1)), s = H(p + int2(0, 1));
    float3 w = H(p + int2(-1, 0)), e = H(p + int2(1, 0));
    float3 mn = min(c, min(min(n, s), min(w, e))), mx = max(c, max(max(n, s), max(w, e)));
    float3 k = -.2 * sharp * sqrt(saturate(min(mn, 1 - mx) / max(mx, 1e-4)));
    return float4(saturate((c + (n + s + w + e) * k) / (1 + 4 * k)), 1);
}
float4 ps_cursor(V i) : SV_Target { return Icon.Sample(Lin, i.uv); }
