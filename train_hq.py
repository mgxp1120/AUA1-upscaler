# Rede "Alta": 3 camadas 3x3 de 16 canais + 1x1 (~4900 pesos). Gera src/weights_hq.hlsli
import os
from pathlib import Path

import numpy as np
from skimage import data, draw
from PIL import Image

rng = np.random.default_rng(2)
gray = lambda a: ((a[..., :3] / 255) @ [.299, .587, .114]) if a.ndim == 3 else a / 255

def synthetic():
    a = np.full((512, 512), .5)
    for _ in range(400):
        r, c = rng.integers(0, 512, 3), rng.integers(0, 512, 3)
        a[draw.polygon(r, c, a.shape)] = rng.random()
    for _ in range(500):
        p = rng.integers(0, 512, 4)
        a[draw.line(*p)] = rng.random()
    return a

def samples(img, n, soft=False):  # soft=True: LR borrado (opcional)
    h, w = (s // 2 * 2 for s in img.shape)
    hr = img[:h, :w]
    lr = (hr[::2, ::2] + hr[1::2, ::2] + hr[::2, 1::2] + hr[1::2, 1::2]) / 4
    if soft:
        for ax in (0, 1): lr = (np.roll(lr, 1, ax) + 6*lr + np.roll(lr, -1, ax)) / 8
    p = np.pad(lr, 3, "edge")
    y, x = rng.integers(0, h//2, n), rng.integers(0, w//2, n)
    X = np.stack([p[y+i, x+j] for i in range(7) for j in range(7)], 1).reshape(n, 7, 7, 1)
    T = []
    for k in range(4):
        i, j = k & 1, k >> 1
        sx, sy, yy, xx = (1 if i else -1), (1 if j else -1), y+3, x+3
        bil = (9*p[yy, xx] + 3*p[yy, xx+sx] + 3*p[yy+sy, xx] + p[yy+sy, xx+sx]) / 16
        T.append(hr[2*y+j, 2*x+i] - bil)
    return X.astype(np.float32), np.stack(T, 1).astype(np.float32)

names = "astronaut chelsea coffee camera coins page text moon rocket".split()
parts = [samples(gray(getattr(data, n)()), 25000, s) for n in names for s in (False, False, False)]
parts += [samples(synthetic(), 80000, s) for s in (False, False)]

# Optional, user-provided high-resolution game screenshots. Add PNG/JPG images
# to training_data/hr (or set AUA1_TRAINING_DATA to another folder). They are
# treated as HR targets and synthetically downsampled by the same pipeline.
data_dir = Path(os.environ.get("AUA1_TRAINING_DATA", "training_data/hr"))
custom_count = 0
if data_dir.exists():
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
            continue
        try:
            image = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
            if min(image.shape[:2]) < 64:
                print(f"Ignorando imagem pequena: {path}")
                continue
            # Both clean and mildly softened LR inputs improve robustness to
            # different game AA/upscaling pipelines without changing the model.
            parts.append(samples(gray(image), 25000, False))
            parts.append(samples(gray(image), 25000, True))
            custom_count += 1
            print(f"Dataset adicional: {path}")
        except Exception as exc:
            print(f"Falha ao carregar {path}: {exc}")
print(f"Imagens de jogo adicionais carregadas: {custom_count}")
X, T = (np.concatenate(v) for v in zip(*parts))

def patches(x):  # janelas 3x3, sem borda
    h, w = x.shape[1:3]
    return np.concatenate([x[:, i:h-2+i, j:w-2+j] for i in range(3) for j in range(3)], -1)
def forward(x, P):
    cache = []
    for l in range(3):
        q = patches((x-.5)*2 if l == 0 else x); z = q @ P[2*l] + P[2*l+1]; cache.append((q, z)); x = np.maximum(z, .1*z)
    h = x[:, 0, 0]
    return h @ P[6] + P[7], h, cache

sizes = [(9, 16), (144, 16), (144, 16)]
P = []
for i, o in sizes: P += [rng.normal(0, np.sqrt(1.4/i), (i, o)), np.full(o, .02)]
P = [p.astype(np.float32) for p in P + [np.zeros((16, 4)), np.zeros(4)]]
M, V = [0*p for p in P], [0*p for p in P]
STEPS, B = 26000, 128
for s in range(1, STEPS + 1):
    ix = rng.integers(0, len(X), B)
    y, h, cache = forward(X[ix], P)
    e = y - T[ix]
    d = e / np.sqrt(e*e + 1e-5) / e.size
    G = [None]*8
    G[6], G[7] = h.T @ d, d.sum(0)
    dx = (d @ P[6].T)[:, None, None]
    for l in (2, 1, 0):
        q, z = cache[l]
        dz = dx * np.where(z > 0, 1, .1).astype(np.float32)
        n = dz.shape[1]
        G[2*l] = q.reshape(-1, q.shape[-1]).T @ dz.reshape(-1, 16); G[2*l+1] = dz.sum((0, 1, 2))
        if l:
            dq = dz @ P[2*l].T
            dx = np.zeros((B, n+2, n+2, 16), np.float32)
            for t in range(9):
                i, j = divmod(t, 3)
                dx[:, i:i+n, j:j+n] += dq[..., t*16:t*16+16]
    lr = .005 * (.5 + .5*np.cos(np.pi*s/STEPS)) + 1e-5
    for k, g in enumerate(G):
        M[k] = .9*M[k] + .1*g; V[k] = .999*V[k] + .001*g*g
        P[k] -= (lr * (M[k]/(1-.9**s)) / (np.sqrt(V[k]/(1-.999**s)) + 1e-8)).astype(np.float32)

x, t = (np.concatenate(v) for v in zip(samples(gray(data.hubble_deep_field()), 30000), samples(gray(data.immunohistochemistry()), 30000)))
db = lambda e: -10*np.log10(np.mean(e*e))
print(f"PSNR bilinear {db(t):.2f} dB -> Alta {db(forward(x, P)[0]-t):.2f} dB")

num = lambda a: ",".join(f"{v:.5f}" for v in a.ravel())
def arr(t, n, items): return f"static const {t} {n}[{len(items)}] = {{\n" + ",\n".join(f"{t}({num(v)})" for v in items) + "};\n"
out = "// gerado por train_hq.py\n"
for l, cin in enumerate((1, 16, 16)):
    W, b, hg = P[2*l], P[2*l+1], max(1, cin//4)
    if l == 0:
        out += arr("float4", "Q1", [W[t, g*4:g*4+4] for t in range(9) for g in range(4)])
    else:
        out += arr("float4x4", f"Q{l+1}", [W[t*cin+h*4:t*cin+h*4+4, g*4:g*4+4] for t in range(9) for g in range(4) for h in range(hg)])
    out += arr("float4", f"C{l+1}", [b[g*4:g*4+4] for g in range(4)])
out += arr("float4x4", "Q4", [P[6][g*4:g*4+4] for g in range(4)])
out += f"static const float4 C4 = float4({num(P[7])});\n"
open("src/weights_hq.hlsli", "w").write(out)

