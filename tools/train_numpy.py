#!/usr/bin/env python3
"""Treino NumPy (sem PyTorch) dos modelos Leve/Alta, com mesma topologia do HLSL.
Uso: python tools/train_numpy.py --dataset PASTA_COM_CAPTURAS [--steps-leve N --steps-alta N]
Só grava src/weights*.hlsli se a validação (arquivos fora do treino) melhorar."""
import argparse, json, re
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
NUM = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")

def vals(text, name):
    m = re.search(rf"\b{name}\s*(?:\[\s*\d+\s*\])?\s*=\s*(.*?);", text, re.S)
    return np.array([float(v) for v in NUM.findall(m.group(1))], np.float32)

# Layout interno: cada camada é (entradas, saídas); entradas = toque*canais_in + canal.
def load(kind):
    t = (ROOT/"src"/("weights.hlsli" if kind == "leve" else "weights_hq.hlsli")).read_text(encoding="utf-8")
    if kind == "leve":
        w1 = vals(t, "W1").reshape(9, 8)
        w2 = vals(t, "W2").reshape(9, 2, 2, 4, 4)          # toque, saida g, entrada h, [h][g]
        a = np.zeros((9, 8, 8), np.float32)
        for g in range(2):
            for h in range(2): a[:, h*4:h*4+4, g*4:g*4+4] = w2[:, g, h]
        w3 = np.concatenate([vals(t, "W3a").reshape(4, 4), vals(t, "W3b").reshape(4, 4)])
        return [w1, a.reshape(72, 8), w3], [np.r_[vals(t, "B1a"), vals(t, "B1b")], np.r_[vals(t, "B2a"), vals(t, "B2b")], vals(t, "B3")]
    def deep(q):
        q = q.reshape(9, 4, 4, 4, 4)
        a = np.zeros((9, 16, 16), np.float32)
        for g in range(4):
            for h in range(4): a[:, h*4:h*4+4, g*4:g*4+4] = q[:, g, h]
        return a.reshape(144, 16)
    q4 = vals(t, "Q4").reshape(4, 4, 4).reshape(16, 4)
    return ([vals(t, "Q1").reshape(9, 16), deep(vals(t, "Q2")), deep(vals(t, "Q3")), q4],
            [vals(t, "C1"), vals(t, "C2"), vals(t, "C3"), vals(t, "C4")])

def v4(a): return "float4(" + ",".join(f"{x:.7f}" for x in a) + ")"
def m4(a): return "float4x4(" + ",".join(f"{x:.7f}" for x in a.reshape(-1)) + ")"
def arr(t, n, items): return f"static const {t} {n}[{len(items)}] = {{\n" + ",\n".join(items) + "};\n"

def export(kind, W, B):
    out = f"// Treinado por tools/train_numpy.py ({kind}).\n"
    if kind == "leve":
        a = W[1].reshape(9, 8, 8)
        out += arr("float4", "W1", [v4(W[0][t, g*4:g*4+4]) for t in range(9) for g in range(2)])
        out += arr("float4x4", "W2", [m4(a[t, h*4:h*4+4, g*4:g*4+4]) for t in range(9) for g in range(2) for h in range(2)])
        for n, v in zip(("B1a","B1b","B2a","B2b","B3"), (B[0][:4],B[0][4:],B[1][:4],B[1][4:],B[2])):
            out += f"static const float4 {n} = {v4(v)};\n"
        out += f"static const float4x4 W3a = {m4(W[2][:4])};\nstatic const float4x4 W3b = {m4(W[2][4:])};\n"
        return out
    out += arr("float4", "Q1", [v4(W[0][t, g*4:g*4+4]) for t in range(9) for g in range(4)])
    out += arr("float4", "C1", [v4(B[0][g*4:g*4+4]) for g in range(4)])
    for i, q, c in ((1, "Q2", "C2"), (2, "Q3", "C3")):
        a = W[i].reshape(9, 16, 16)
        out += arr("float4x4", q, [m4(a[t, h*4:h*4+4, g*4:g*4+4]) for t in range(9) for g in range(4) for h in range(4)])
        out += arr("float4", c, [v4(B[i][g*4:g*4+4]) for g in range(4)])
    out += arr("float4x4", "Q4", [m4(W[3][g*4:g*4+4]) for g in range(4)])
    return out + f"static const float4 C4 = {v4(B[3])};\n"

def windows3(x):
    """(N,H,W,C) -> (N,H-2,W-2,9*C), toques em ordem de linha."""
    s = x.shape[1] - 2
    return np.concatenate([x[:, j:j+s, i:i+s] for j in range(3) for i in range(3)], -1)

def forward(kind, W, B, x):
    a = x[..., None]
    if kind == "alta": a = (a - .5) * 2
    slope = 0.0 if kind == "leve" else 0.1
    cache = []
    for i in range(len(W) - 1):
        z = windows3(a); y = z @ W[i] + B[i]
        d = np.where(y > 0, 1.0, slope).astype(np.float32)
        cache.append((z, d, a.shape)); a = y * d
    last = a[:, 0, 0]
    return last @ W[-1] + B[-1], cache, last

def backward(W, cache, last, g):
    gw = [None]*len(W); gb = [None]*len(W)
    gw[-1] = last.T @ g; gb[-1] = g.sum(0)
    ga = (g @ W[-1].T)[:, None, None, :]
    for i in range(len(W) - 2, -1, -1):
        z, d, shape = cache[i]; ga = ga * d
        gw[i] = z.reshape(-1, z.shape[-1]).T @ ga.reshape(-1, ga.shape[-1]); gb[i] = ga.sum((0,1,2))
        if i:
            gz = ga @ W[i].T; prev = np.zeros(shape, np.float32); s = shape[1]-2; c = shape[3]
            for t in range(9):
                j, k = divmod(t, 3); prev[:, j:j+s, k:k+s] += gz[..., t*c:(t+1)*c]
            ga = prev
    return gw, gb

def add_hud(im, rng):
    """Texto, números, miras e linhas finas em escala de 1080p-4K."""
    im = im.copy(); d = ImageDraw.Draw(im); w, h = im.size
    def font(s):
        for n in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "arial.ttf"):
            try: return ImageFont.truetype(n, s)
            except OSError: pass
        return ImageFont.load_default()
    color = lambda: [(255,255,255),(240,240,240),(90,245,190),(255,205,90),(245,92,105),(20,20,24)][rng.integers(6)]
    mask = Image.new("L", im.size, 0); md = ImageDraw.Draw(mask)
    words = ["100", "AMMO 24/180", "HP 87%", "OBJETIVO", "Press E", "1.2 km", "SCORE 12840", "04:52", "Mission", "ãéçõ Ação"]
    for _ in range(int(w*h/22000)):
        s = int(rng.integers(11, 38)); p = (int(rng.integers(w-60)), int(rng.integers(h-30)))
        t = words[rng.integers(len(words))]; f = font(s); c = color()
        d.text(p, t, font=f, fill=c, stroke_width=int(rng.integers(2)), stroke_fill=(0,0,0)); md.text(p, t, font=f, fill=255, stroke_width=1)
    for _ in range(int(w*h/40000)):
        x, y = int(rng.integers(30, w-30)), int(rng.integers(30, h-30)); r = int(rng.integers(4, 22)); c = color(); th = int(rng.integers(1, 4))
        lines = [(x-r, y, x-r//3, y), (x+r//3, y, x+r, y), (x, y-r, x, y-r//3), (x, y+r//3, x, y+r)]
        for l in lines: d.line(l, fill=c, width=th); md.line(l, fill=255, width=th+2)
        if rng.random() < .5: d.ellipse((x-r, y-r, x+r, y+r), outline=c, width=th); md.ellipse((x-r, y-r, x+r, y+r), outline=255, width=th+2)
    return im, mask

def luma(im): a = np.asarray(im, np.float32)/255; return a @ np.array([.299,.587,.114], np.float32)

def samples(files, count, patch, rng, hud_frac=.4, alias_frac=.5):
    X, T, H = [], [], []; r = patch//2
    kern = [Image.Resampling.BOX, Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS]
    for f in files:
        im = Image.open(f).convert("RGB")
        im = im.crop((0, 0, im.width//2*2, im.height//2*2))
        im, mask = add_hud(im, rng)
        if rng.random() < alias_frac:   # jogo sem antisserrilhado: LR por amostragem pontual
            im = im.crop((0, 0, im.width//4*4, im.height//4*4)); mask = mask.crop((0, 0) + im.size)
            lr = luma(im)[2::4, 2::4]
            half = (im.width//2, im.height//2)
            hr = luma(im.resize(half, Image.Resampling.BOX)); mask = mask.resize(half, Image.Resampling.BOX)
        else:
            hr = luma(im); lr = luma(im.resize((im.width//2, im.height//2), kern[rng.integers(4)]))
        hm = np.asarray(mask).reshape(lr.shape[0], 2, lr.shape[1], 2).max((1,3)) > 0
        hy, hx = np.nonzero(hm[r:-r, r:-r])
        n = int(count*hud_frac); pick = rng.integers(len(hy), size=n)
        y = np.r_[hy[pick]+r, rng.integers(r, lr.shape[0]-r, count-n)]
        x = np.r_[hx[pick]+r, rng.integers(r, lr.shape[1]-r, count-n)]
        X.append(np.stack([lr[y+j, x+i] for j in range(-r, r+1) for i in range(-r, r+1)], -1).reshape(count, patch, patch))
        p = np.pad(lr, 1, mode="edge"); py, px = y+1, x+1; ts = []
        for k in range(4):
            i, j = k&1, k>>1; sx, sy = (1 if i else -1), (1 if j else -1)
            base = (9*p[py,px] + 3*p[py,px+sx] + 3*p[py+sy,px] + p[py+sy,px+sx])/16
            ts.append(hr[2*y+j, 2*x+i] - base)
        T.append(np.stack(ts, -1)); H.append(np.r_[np.ones(n, bool), np.zeros(count-n, bool)])
    return np.concatenate(X).astype(np.float32), np.concatenate(T).astype(np.float32), np.concatenate(H)

def psnr(kind, W, B, X, T):
    e = 0.0
    for s in range(0, len(X), 4096):
        e += float(((forward(kind, W, B, X[s:s+4096])[0] - T[s:s+4096])**2).sum())
    return -10*np.log10(e/T.size)

def train(kind, tr, va, steps, lr, rng):
    patch = 5 if kind == "leve" else 7
    X, T, H = samples(tr, 4000, patch, rng); Xv, Tv, Hv = samples(va, 2000, patch, np.random.default_rng(7))
    W, B = load(kind); P = W+B; M = [np.zeros_like(p) for p in P]; V = [np.zeros_like(p) for p in P]
    before = (psnr(kind,W,B,Xv,Tv), psnr(kind,W,B,Xv[Hv],Tv[Hv]))
    best = (sum(before), [p.copy() for p in P])
    for s in range(1, steps+1):
        ix = rng.integers(len(X), size=256); y, cache, last = forward(kind, W, B, X[ix])
        d = y - T[ix]; g = d/np.sqrt(d*d + 1e-5)*(1 + 1.0*H[ix][:, None])/d.size
        gw, gb = backward(W, cache, last, g.astype(np.float32))
        rate = lr*(.1 + .9*.5*(1+np.cos(np.pi*s/steps)))
        for i, (p, gr) in enumerate(zip(P, gw+gb)):
            M[i] = .9*M[i] + .1*gr; V[i] = .999*V[i] + .001*gr*gr
            p -= (rate*(M[i]/(1-.9**s))/(np.sqrt(V[i]/(1-.999**s)) + 1e-8)).astype(np.float32)
        if s % max(1, steps//10) == 0:
            score = psnr(kind,W,B,Xv,Tv) + psnr(kind,W,B,Xv[Hv],Tv[Hv])
            if score > best[0]: best = (score, [p.copy() for p in P])
            print(kind, s, round(float(score/2), 3), flush=True)
    W, B = best[1][:len(W)], best[1][len(W):]
    after = (psnr(kind,W,B,Xv,Tv), psnr(kind,W,B,Xv[Hv],Tv[Hv]))
    res = {"model": kind, "steps": steps, "train_images": len(tr), "val_images": len(va),
           "psnr_geral_antes": float(before[0]), "psnr_geral_depois": float(after[0]),
           "psnr_hud_antes": float(before[1]), "psnr_hud_depois": float(after[1]),
           "psnr_bilinear": float(-10*np.log10((Tv**2).mean())), "psnr_bilinear_hud": float(-10*np.log10((Tv[Hv]**2).mean()))}
    if after[0] > before[0] and after[1] > before[1]:
        (ROOT/"src"/("weights.hlsli" if kind == "leve" else "weights_hq.hlsli")).write_text(export(kind, W, B), encoding="utf-8")
        res["promovido"] = True
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--steps-leve", type=int, default=6000); ap.add_argument("--steps-alta", type=int, default=3000)
    a = ap.parse_args()
    files = sorted(p for p in a.dataset.rglob("*") if p.suffix.lower() in {".png",".jpg",".jpeg",".webp"}
                   and min(Image.open(p).size) >= 700 and Image.open(p).width >= 1280)
    rng = np.random.default_rng(1); files = [files[i] for i in rng.permutation(len(files))]
    n = max(3, len(files)//6); out = []
    for kind, steps, lr in (("leve", a.steps_leve, 6e-4), ("alta", a.steps_alta, 2e-4)):
        out.append(train(kind, files[n:], files[:n], steps, lr, rng)); print(out[-1], flush=True)
        (ROOT/"artifacts"/"numpy_training_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
