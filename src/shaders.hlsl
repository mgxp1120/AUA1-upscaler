// AUA1: capture -> edge-aware neural residual -> optional temporal blend -> final upscale
#include "weights.hlsli"
#include "weights_hq.hlsli"
cbuffer C : register(b0) { uint2 src; uint2 outSize; float sharp; uint flags; float2 off; };
Texture2D<float4> Cur : register(t0);
Texture2D<float4> Prev : register(t1);
Texture2D<float4> F0 : register(t2);
Texture2D<float4> F1 : register(t3);
Texture2D<float> Res : register(t4);
Texture2D<float4> Mv : register(t5);
Texture2D<float4> Hist : register(t6);
Texture2D<float4> Icon : register(t7);
SamplerState Lin : register(s0);
RWTexture2D<float4> OutMv : register(u0);
RWTexture2D<float4> O0 : register(u0);
RWTexture2D<float4> O1 : register(u1);
RWTexture2D<float> OutRes : register(u0);
RWTexture2D<float4> OutH : register(u0);

int2 inSrc(int2 p) { return clamp(p, int2(0, 0), int2(src) - 1); }
float Y(Texture2D<float4> t, int2 p) { return dot(t[inSrc(p)].rgb, float3(.299, .587, .114)); }

// Eight spatially distributed samples per 8x8 block. The score is normalized
// to [0,1] so the confidence thresholds remain independent of sample count.
float sad(int2 o, int2 v) {
    float sum = 0;
    [unroll] for (int i = 0; i < 8; i++) {
        int2 p = o + int2((i * 5) & 7, (i * 3) & 7);
        sum += abs(Y(Cur, p) - Y(Prev, p + v));
    }
    return sum * 0.125;
}

float blockDetail(int2 o) {
    float values[8];
    float mean = 0;
    [unroll] for (int i = 0; i < 8; i++) {
        int2 p = o + int2((i * 5) & 7, (i * 3) & 7);
        values[i] = Y(Cur, p);
        mean += values[i];
    }
    mean *= 0.125;
    float variation = 0;
    [unroll] for (int j = 0; j < 8; j++) variation += abs(values[j] - mean);
    return variation * 0.125;
}

// A compact block matcher inspired by temporal upscalers: motion is accompanied
// by photometric confidence and matching error. It is optical-flow estimation,
// not access to the game's actual object/camera motion vectors.
[numthreads(8, 8, 1)] void cs_motion(uint3 id : SV_DispatchThreadID) {
    if (id.x >= (src.x + 7) / 8 || id.y >= (src.y + 7) / 8) return;
    int2 o = int2(id.xy) * 8;
    int2 best = 0;
    float zeroMotionScore = sad(o, best);
    float bestScore = zeroMotionScore;

    // Coarse-to-fine cross search: 12 candidates x 8 samples.
    [unroll] for (int step = 0; step < 3; step++) {
        int radius = 4 >> step;
        int2 center = best;
        [unroll] for (int k = 0; k < 4; k++) {
            int2 direction = (k == 0) ? int2(-1, 0) : (k == 1) ? int2(1, 0) :
                             (k == 2) ? int2(0, -1) : int2(0, 1);
            int2 candidate = center + direction * radius;
            float candidateScore = sad(o, candidate);
            if (candidateScore < bestScore) {
                bestScore = candidateScore;
                best = candidate;
            }
        }
    }

    // Motion evidence compares the winning match with the zero-motion baseline.
    // Texture confidence suppresses ambiguous flow in flat/repetitive regions
    // without adding another expensive bank of SAD texture samples.
    float fitConfidence = 1.0 - smoothstep(0.018, 0.12, bestScore);
    float motionEvidence = saturate((zeroMotionScore - bestScore) / max(zeroMotionScore, 0.01));
    float uniqueness = (best.x == 0 && best.y == 0) ? 0.8 : motionEvidence;
    float textureConfidence = lerp(0.35, 1.0, smoothstep(0.006, 0.055, blockDetail(o)));
    float confidence = fitConfidence * textureConfidence * lerp(0.55, 1.0, uniqueness);
    OutMv[id.xy] = float4(float2(best), saturate(confidence), bestScore);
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

// YCoCg makes temporal clipping less likely to create hue shifts than independent
// RGB clamping. This is a low-cost approximation to the history validation used by
// modern temporal upscalers; no depth or authoritative game motion data is available.
float3 toYCoCg(float3 c) {
    return float3(dot(c, float3(.25, .5, .25)), .5 * (c.r - c.b),
                  -.25 * c.r + .5 * c.g - .25 * c.b);
}
float3 fromYCoCg(float3 c) {
    return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// Edge-aware reconstruction protects fine UI strokes while retaining more history
// in stable regions. Reprojected history is clipped in YCoCg and weighted by the
// block match confidence to reduce disocclusion trails and flickering.
[numthreads(8, 8, 1)] void cs_temporal(uint3 id : SV_DispatchThreadID) {
    if (id.x >= outSize.x || id.y >= outSize.y) return;
    float2 uv = (id.xy + .5) / outSize;
    float3 c = Cur.SampleLevel(Lin, uv, 0).rgb;
    int2 p = inSrc(int2(uv * src));
    float y0 = Y(Cur, p);
    float3 n = Cur[inSrc(p + int2(0, -1))].rgb;
    float3 s = Cur[inSrc(p + int2(0,  1))].rgb;
    float3 w = Cur[inSrc(p + int2(-1, 0))].rgb;
    float3 e = Cur[inSrc(p + int2( 1, 0))].rgb;
    float edge = max(max(abs(dot(n, float3(.299,.587,.114)) - y0), abs(dot(s, float3(.299,.587,.114)) - y0)),
                     max(abs(dot(w, float3(.299,.587,.114)) - y0), abs(dot(e, float3(.299,.587,.114)) - y0)));
    float edgeGuard = 1.0 - smoothstep(.06, .22, edge);

    if (flags & 1) {
        float residual = Res.SampleLevel(Lin, uv, 0);
        float neuralWeight = lerp(.30, 1.0, edgeGuard);
        float3 neuralY = toYCoCg(c);
        neuralY.x += residual * neuralWeight;
        c = saturate(fromYCoCg(neuralY));
    }

    if (flags & 2) {
        float4 flow = Mv[p / 8];
        float2 huv = uv + flow.xy / float2(src);
        if (flow.z > .01 && all(huv >= 0) && all(huv <= 1)) {
            float3 yc = toYCoCg(c);
            float3 yn = toYCoCg(n), ys = toYCoCg(s);
            float3 yw = toYCoCg(w), ye = toYCoCg(e);
            float3 lo = min(yc, min(min(yn, ys), min(yw, ye)));
            float3 hi = max(yc, max(max(yn, ys), max(yw, ye)));
            float3 margin = (hi - lo) * .12 + float3(.002, .001, .001);
            float3 history = Hist.SampleLevel(Lin, huv, 0).rgb;
            float3 rawHistoryY = toYCoCg(history);
            float3 historyY = clamp(rawHistoryY, lo - margin, hi + margin);
            float3 clippedHistory = saturate(fromYCoCg(historyY));
            // Reject based on the unclipped discrepancy; otherwise clipping could
            // make a very old/disoccluded sample appear deceptively trustworthy.
            float3 delta = abs(rawHistoryY - yc);
            float disagreement = delta.x + .45 * length(delta.yz);
            float agreement = 1.0 - smoothstep(.035, .16, disagreement);
            float temporalWeight = .86 * flow.z * agreement * lerp(.25, 1.0, edgeGuard);
            c = lerp(c, clippedHistory, saturate(temporalWeight));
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
