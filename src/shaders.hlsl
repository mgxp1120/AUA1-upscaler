// AUA1: movimento -> rede neural -> acúmulo temporal -> nitidez
#include "weights.hlsli"
#include "weights_hq.hlsli"
cbuffer C : register(b0) { uint2 src; uint2 outSize; float sharp; uint flags; float2 off; };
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

int2 inSrc(int2 p) { return clamp(p, int2(0, 0), int2(src) - 1); }
float Y(Texture2D<float4> t, int2 p) { return dot(t[inSrc(p)].rgb, float3(.299, .587, .114)); }

// Busca de movimento em 3 passos por bloco 8x8 (cur(p) ~= prev(p + v))
float sad(int2 o, int2 v) {
    float s = 0;
    [loop] for (int i = 0; i < 16; i++) {
        int2 p = o + int2(i % 4, i / 4) * 2 + 1;
        s += abs(Y(Cur, p) - Y(Prev, p + v));
    }
    return s;
}
[numthreads(8, 8, 1)] void cs_motion(uint3 id : SV_DispatchThreadID) {
    int2 o = id.xy * 8, best = 0;
    float bs = sad(o, int2(0, 0)) - .03; // favorece parado (HUD)
    [loop] for (int radius = 4; radius > 0; radius /= 2) {
        int2 c = best;
        [loop] for (int k = 0; k < 9; k++) {
            if (k == 4) continue;
            int2 v = c + (int2(k % 3, k / 3) - 1) * radius;
            float s = sad(o, v);
            if (s < bs) { bs = s; best = v; }
        }
    }
    OutMv[id.xy] = best;
}

[numthreads(8, 8, 1)] void cs_conv1(uint3 id : SV_DispatchThreadID) {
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

[numthreads(8, 8, 1)] void cs_temporal(uint3 id : SV_DispatchThreadID) {
    float2 uv = (id.xy + .5) / outSize;
    float3 c = Cur.SampleLevel(Lin, uv, 0).rgb;
    if (flags & 1) c = saturate(c + Res.SampleLevel(Lin, uv, 0));
    if (flags & 2) {
        int2 p = int2(uv * src);
        float3 lo = c, hi = c;
        [unroll] for (int k = 0; k < 9; k++) {
            float3 n = Cur[inSrc(p + int2(k % 3, k / 3) - 1)].rgb;
            lo = min(lo, n); hi = max(hi, n);
        }
        float2 huv = uv + Mv[p / 8] / src;
        if (all(huv == saturate(huv))) {
            float3 h = Hist.SampleLevel(Lin, huv, 0).rgb, k = clamp(h, lo, hi);
            c = lerp(c, k, .6 * saturate(1 - 6 * length(h - c))); // muda muito = descarta histórico
        }
    }
    OutH[id.xy] = float4(c, 1);
}

// Modo IA Alta: 16 canais, 3 camadas
Texture2DArray<float4> FA : register(t2);
RWTexture2DArray<float4> OA : register(u0);
float4 leaky(float4 a) { return max(a, .1 * a); }

[numthreads(8, 8, 1)] void cs_h1(uint3 id : SV_DispatchThreadID) {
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
    CONV(Q2, C2)
    [unroll] for (int k = 0; k < 4; k++) OA[uint3(id.xy, k)] = leaky(a[k]);
}
[numthreads(8, 8, 1)] void cs_h3(uint3 id : SV_DispatchThreadID) {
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
float4 ps_sharp(V i) : SV_Target { // nitidez adaptativa ao contraste (estilo CAS)
    int2 p = int2(i.pos.xy - off);
    float3 c = H(p), n = H(p + int2(0, -1)), s = H(p + int2(0, 1)), w = H(p + int2(-1, 0)), e = H(p + int2(1, 0));
    float3 mn = min(c, min(min(n, s), min(w, e))), mx = max(c, max(max(n, s), max(w, e)));
    float3 k = -.2 * sharp * sqrt(saturate(min(mn, 1 - mx) / max(mx, 1e-4)));
    return float4(saturate((c + (n + s + w + e) * k) / (1 + 4 * k)), 1);
}
float4 ps_cursor(V i) : SV_Target { return Icon.Sample(Lin, i.uv); }
