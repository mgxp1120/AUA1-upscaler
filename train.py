# Treina a rede AUA1 (~700 pesos, só luminância) e gera src/weights.hlsli
# pip install numpy scikit-image
import numpy as np
from skimage import data, color, draw
from numpy.lib.stride_tricks import sliding_window_view as win
rng = np.random.default_rng(1)

def gray(a):
    if a.ndim == 3: return (a[..., :3] / 255) @ [.299, .587, .114]
    return a / 255

def synthetic():  # bordas duras, parecidas com geometria de jogo
    a = np.full((512, 512), .5)
    for _ in range(500):
        r, c = rng.integers(0, 512, 3), rng.integers(0, 512, 3)
        a[draw.polygon(r, c, a.shape)] = rng.random()
    return a

def samples(img, n):
    h, w = (s // 2 * 2 for s in img.shape)
    hr = img[:h, :w]
    lr = (hr[::2, ::2] + hr[1::2, ::2] + hr[::2, 1::2] + hr[1::2, 1::2]) / 4
    p = np.pad(lr, 1, "edge")
    y, x = rng.integers(2, h//2 - 2, n), rng.integers(2, w//2 - 2, n)
    X = win(win(lr, (3, 3)), (3, 3), (0, 1))[y-2, x-2].reshape(n, 9, 9)
    T = []
    for k in range(4):  # resíduo sobre o bilinear
        i, j = k & 1, k >> 1
        sx, sy = (1 if i else -1), (1 if j else -1)
        bil = (9*p[y+1, x+1] + 3*p[y+1, x+1+sx] + 3*p[y+1+sy, x+1] + p[y+1+sy, x+1+sx]) / 16
        T.append(hr[2*y+j, 2*x+i] - bil)
    return X.astype(np.float32), np.stack(T, 1).astype(np.float32)

imgs = [data.astronaut(), data.chelsea(), data.coffee(), data.camera(), data.coins(),
        data.page(), data.text(), data.moon(), data.rocket()]
parts = [samples(gray(i), 25000) for i in imgs] + [samples(synthetic(), 60000)]
X, T = (np.concatenate(v) for v in zip(*parts))

P = [rng.normal(0, .33, (9, 8)), np.full(8, .05), rng.normal(0, .15, (72, 8)), np.full(8, .05),
     np.zeros((8, 4)), np.zeros(4)]
P = [p.astype(np.float32) for p in P]
M, V = [0*p for p in P], [0*p for p in P]
STEPS = 12000
for s in range(1, STEPS + 1):
    W1, b1, W2, b2, W3, b3 = P
    ix = rng.integers(0, len(X), 512); x, t = X[ix], T[ix]
    z1 = x @ W1 + b1; h1 = np.maximum(z1, 0).reshape(512, 72)
    z2 = h1 @ W2 + b2; h2 = np.maximum(z2, 0)
    e = h2 @ W3 + b3 - t
    d = e / np.sqrt(e*e + 1e-4) / e.size  # Charbonnier
    d2 = (d @ W3.T) * (z2 > 0)
    d1 = (d2 @ W2.T).reshape(512, 9, 8) * (z1 > 0)
    G = [np.einsum("ntc,ntf->cf", x, d1), d1.sum((0, 1)), h1.T @ d2, d2.sum(0), h2.T @ d, d.sum(0)]
    lr = .004 * (.5 + .5*np.cos(np.pi*s/STEPS)) + 1e-5
    for k, g in enumerate(G):
        M[k] = .9*M[k] + .1*g; V[k] = .999*V[k] + .001*g*g
        P[k] -= (lr * (M[k]/(1-.9**s)) / (np.sqrt(V[k]/(1-.999**s)) + 1e-8)).astype(np.float32)

# PSNR numa imagem fora do treino
x, t = samples(gray(data.hubble_deep_field()), 40000)
x2, t2 = samples(gray(data.immunohistochemistry()), 40000)
x, t = np.concatenate([x, x2]), np.concatenate([t, t2])
W1, b1, W2, b2, W3, b3 = P
y = np.maximum(np.maximum(x @ W1 + b1, 0).reshape(len(x), 72) @ W2 + b2, 0) @ W3 + b3
db = lambda e: -10*np.log10(np.mean(e*e))
print(f"PSNR bilinear {db(t):.2f} dB -> AUA1 {db(y-t):.2f} dB")

v4 = lambda a: "float4(" + ",".join(f"{v:.6f}" for v in a) + ")"
mat = lambda m: "float4x4(" + ",".join(f"{v:.6f}" for v in m.ravel()) + ")"
arr = lambda t, n, l: f"static const {t} {n}[{len(l)}] = {{\n" + ",\n".join(l) + "};\n"
out = "// gerado por train.py\n"
out += arr("float4", "W1", [v4(W1[t, g*4:g*4+4]) for t in range(9) for g in range(2)])
out += arr("float4x4", "W2", [mat(W2[t*8+h*4:t*8+h*4+4, g*4:g*4+4]) for t in range(9) for g in range(2) for h in range(2)])
for n, b in (("B1a", b1[:4]), ("B1b", b1[4:]), ("B2a", b2[:4]), ("B2b", b2[4:]), ("B3", b3)):
    out += f"static const float4 {n} = {v4(b)};\n"
out += f"static const float4x4 W3a = {mat(W3[:4])};\nstatic const float4x4 W3b = {mat(W3[4:])};\n"
open("src/weights.hlsli", "w").write(out)
