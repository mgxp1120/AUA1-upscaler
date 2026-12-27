#!/usr/bin/env python3
"""AUA1 advanced, reproducible fine-tuner for the embedded Leve/Alta HLSL nets.

The runtime networks remain intentionally small and D3D11-friendly. Training is
performed on HR references with randomized 2x degradations and HUD-like overlays.
Weights are exported as candidates; production files are replaced only with
--promote and only when held-out validation improves.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
RESAMPLERS = [Image.Resampling.BOX, Image.Resampling.BILINEAR,
              Image.Resampling.BICUBIC, Image.Resampling.LANCZOS]
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


class LeveNet(nn.Module):
    """Exact channel topology of cs_conv1/cs_conv2: 1 -> 8 -> 8 -> 4."""
    receptive = 5

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)
        self.conv3 = nn.Conv2d(8, 4, 1)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.conv3(x)
        c = x.shape[-1] // 2
        return x[:, :, c, c]


class AltaNet(nn.Module):
    """Exact channel topology of cs_h1/cs_h2/cs_h3: 1 -> 16x3 -> 4."""
    receptive = 7

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 16, 3, padding=1)
        self.conv3 = nn.Conv2d(16, 16, 3, padding=1)
        self.conv4 = nn.Conv2d(16, 4, 1)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x):
        # Match cs_h1 exactly: the Alta shader normalizes source luminance
        # from [0, 1] to [-1, 1] before its first convolution.
        x = (x - 0.5) * 2.0
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.act(self.conv3(x))
        x = self.conv4(x)
        c = x.shape[-1] // 2
        return x[:, :, c, c]


def _float_values(text: str, name: str) -> np.ndarray:
    match = re.search(
        rf"\b{re.escape(name)}\s*(?:\[\s*\d+\s*\])?\s*=\s*(.*?);",
        text, re.DOTALL)
    if not match:
        raise ValueError(f"Constante HLSL não encontrada: {name}")
    return np.asarray([float(v) for v in NUMBER_RE.findall(match.group(1))], dtype=np.float32)


def _load_leve(path: Path) -> LeveNet:
    text = path.read_text(encoding="utf-8")
    model = LeveNet()
    with torch.no_grad():
        w1 = _float_values(text, "W1").reshape(9, 2, 4)
        b1 = np.concatenate([_float_values(text, "B1a"), _float_values(text, "B1b")])
        w2 = _float_values(text, "W2").reshape(36, 4, 4)
        b2 = np.concatenate([_float_values(text, "B2a"), _float_values(text, "B2b")])
        w3a = _float_values(text, "W3a").reshape(4, 4)
        w3b = _float_values(text, "W3b").reshape(4, 4)
        b3 = _float_values(text, "B3")
        for t in range(9):
            ky, kx = divmod(t, 3)
            for g in range(2):
                model.conv1.weight[g*4:g*4+4, 0, ky, kx].copy_(torch.from_numpy(w1[t, g]))
        model.conv1.bias.copy_(torch.from_numpy(b1))
        for t in range(9):
            ky, kx = divmod(t, 3)
            for g in range(2):
                for h in range(2):
                    mat = w2[t*4 + g*2 + h]
                    model.conv2.weight[g*4:g*4+4, h*4:h*4+4, ky, kx].copy_(torch.from_numpy(mat.T.copy()))
        model.conv2.bias.copy_(torch.from_numpy(b2))
        model.conv3.weight[:, :, 0, 0].copy_(torch.from_numpy(np.concatenate([w3a, w3b], axis=0).T.copy()))
        model.conv3.bias.copy_(torch.from_numpy(b3))
    return model


def _load_alta(path: Path) -> AltaNet:
    text = path.read_text(encoding="utf-8")
    model = AltaNet()
    with torch.no_grad():
        q1 = _float_values(text, "Q1").reshape(9, 4, 4)
        c1 = _float_values(text, "C1").reshape(4, 4)
        q2 = _float_values(text, "Q2").reshape(144, 4, 4)
        c2 = _float_values(text, "C2").reshape(4, 4)
        q3 = _float_values(text, "Q3").reshape(144, 4, 4)
        c3 = _float_values(text, "C3").reshape(4, 4)
        q4 = _float_values(text, "Q4").reshape(4, 4, 4)
        c4 = _float_values(text, "C4")
        for t in range(9):
            ky, kx = divmod(t, 3)
            for g in range(4):
                model.conv1.weight[g*4:g*4+4, 0, ky, kx].copy_(torch.from_numpy(q1[t, g]))
        model.conv1.bias.copy_(torch.from_numpy(c1.reshape(-1)))
        for layer, weights, biases in ((model.conv2, q2, c2), (model.conv3, q3, c3)):
            for t in range(9):
                ky, kx = divmod(t, 3)
                for g in range(4):
                    for h in range(4):
                        mat = weights[t*16 + g*4 + h]
                        layer.weight[g*4:g*4+4, h*4:h*4+4, ky, kx].copy_(torch.from_numpy(mat.T.copy()))
            layer.bias.copy_(torch.from_numpy(biases.reshape(-1)))
        for g in range(4):
            model.conv4.weight[:, g*4:g*4+4, 0, 0].copy_(torch.from_numpy(q4[g].T.copy()))
        model.conv4.bias.copy_(torch.from_numpy(c4))
    return model


def _vec(values: Iterable[float]) -> str:
    return "float4(" + ",".join(f"{float(v):.7f}" for v in values) + ")"


def _mat(values: np.ndarray) -> str:
    return "float4x4(" + ",".join(f"{float(v):.7f}" for v in values.reshape(-1)) + ")"


def _array(typ: str, name: str, items: list[str]) -> str:
    return f"static const {typ} {name}[{len(items)}] = {{\n" + ",\n".join(items) + "};\n"


def export_leve(model: LeveNet) -> str:
    p = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    out = "// Candidate fine-tuned by tools/train_advanced.py (Leve); validate before promotion.\n"
    w1 = []
    for t in range(9):
        ky, kx = divmod(t, 3)
        for g in range(2):
            w1.append(_vec(p["conv1.weight"][g*4:g*4+4, 0, ky, kx]))
    out += _array("float4", "W1", w1)
    w2 = []
    for t in range(9):
        ky, kx = divmod(t, 3)
        for g in range(2):
            for h in range(2):
                w2.append(_mat(p["conv2.weight"][g*4:g*4+4, h*4:h*4+4, ky, kx].T))
    out += _array("float4x4", "W2", w2)
    for name, bias in (("B1a", p["conv1.bias"][:4]), ("B1b", p["conv1.bias"][4:]),
                       ("B2a", p["conv2.bias"][:4]), ("B2b", p["conv2.bias"][4:]),
                       ("B3", p["conv3.bias"])):
        out += f"static const float4 {name} = {_vec(bias)};\n"
    out += f"static const float4x4 W3a = {_mat(p['conv3.weight'][:, :4, 0, 0].T)};\n"
    out += f"static const float4x4 W3b = {_mat(p['conv3.weight'][:, 4:, 0, 0].T)};\n"
    return out


def export_alta(model: AltaNet) -> str:
    p = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    out = "// Candidate fine-tuned by tools/train_advanced.py (Alta); validate before promotion.\n"
    q1 = []
    for t in range(9):
        ky, kx = divmod(t, 3)
        for g in range(4):
            q1.append(_vec(p["conv1.weight"][g*4:g*4+4, 0, ky, kx]))
    out += _array("float4", "Q1", q1)
    out += _array("float4", "C1", [_vec(p["conv1.bias"][g*4:g*4+4]) for g in range(4)])
    for layer_name in ("conv2", "conv3"):
        weights, biases = p[f"{layer_name}.weight"], p[f"{layer_name}.bias"]
        qs = []
        for t in range(9):
            ky, kx = divmod(t, 3)
            for g in range(4):
                for h in range(4):
                    qs.append(_mat(weights[g*4:g*4+4, h*4:h*4+4, ky, kx].T))
        qname = "Q2" if layer_name == "conv2" else "Q3"
        cname = "C2" if layer_name == "conv2" else "C3"
        out += _array("float4x4", qname, qs)
        out += _array("float4", cname, [_vec(biases[g*4:g*4+4]) for g in range(4)])
    q4 = [_mat(p["conv4.weight"][:, g*4:g*4+4, 0, 0].T) for g in range(4)]
    out += _array("float4x4", "Q4", q4)
    out += f"static const float4 C4 = {_vec(p['conv4.bias'])};\n"
    return out


def _rgb_from_array(array: np.ndarray) -> np.ndarray:
    a = np.asarray(array)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    if a.shape[-1] > 3:
        a = a[..., :3]
    if np.issubdtype(a.dtype, np.integer):
        scale = float(np.iinfo(a.dtype).max)
        a = a.astype(np.float32) / scale
    else:
        a = a.astype(np.float32)
        peak = float(np.nanmax(a)) if a.size else 1.0
        if peak > 1.0:
            a = a / (255.0 if peak <= 255.0 else 65535.0)
    return np.nan_to_num(np.clip(a, 0, 1), nan=0.0, posinf=1.0, neginf=0.0)


def builtin_images() -> list[tuple[str, np.ndarray]]:
    """Small deterministic starter set bundled with scikit-image, not a game dataset."""
    from skimage import data
    # A wider local texture/edge set complements photographic scenes. These are
    # general image references, not captured gameplay frames.
    names = ["astronaut", "camera", "coffee", "chelsea", "coins", "rocket",
             "moon", "hubble_deep_field", "immunohistochemistry", "grass", "page",
             "brick", "gravel", "cell", "retina", "colorwheel", "clock",
             "horse", "binary_blobs", "checkerboard"]
    items: list[tuple[str, np.ndarray]] = []
    for name in names:
        fn = getattr(data, name, None)
        if fn is None:
            continue
        try:
            arr = _rgb_from_array(np.asarray(fn()))
            if arr.ndim == 3 and min(arr.shape[:2]) >= 96:
                items.append((f"skimage:{name}", arr))
        except Exception as exc:
            print(f"[skip] built-in {name}: {exc}", file=sys.stderr)
    return items


def load_external_images(folder: Path) -> list[tuple[str, np.ndarray]]:
    if not folder.exists():
        return []
    items: list[tuple[str, np.ndarray]] = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
        try:
            with Image.open(path) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            if min(arr.shape[:2]) >= 96:
                items.append((str(path), arr))
        except Exception as exc:
            print(f"[skip] {path}: {exc}", file=sys.stderr)
    return items


def _font(size: int):
    for name in ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def add_synthetic_hud(rgb: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Add generic HUD plus a centered reticle/crosshair with a precise mask.

    Reticles are original synthetic patterns, not copied from any game UI.
    They deliberately vary in radius, gaps, thickness, contrast and shape.
    """
    h, w = rgb.shape[:2]
    base = Image.fromarray(np.uint8(np.clip(rgb * 255.0, 0, 255)), "RGB").convert("RGBA")
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    margin = max(8, int(min(w, h) * 0.018))
    scale = max(1, min(w, h) // 360)
    font = _font(max(10, int(min(w, h) * rng.uniform(0.018, 0.028))))
    labels = ["ZONE 04", "SCORE 1280", "TIME 04:52", "OBJECTIVE", "STATUS 100%", "MAP"]

    def panel(x0, y0, x1, y1, label: str, style: int):
        box = (x0, y0, x1, y1)
        draw.rounded_rectangle(box, radius=4*scale, fill=(8, 12, 18, 145), outline=(220, 230, 242, 210), width=scale)
        md.rounded_rectangle(box, radius=4*scale, outline=255, width=scale)
        tx = x0 + 7*scale; ty = y0 + 4*scale
        draw.text((tx, ty), label, font=font, fill=(245, 248, 252, 245), stroke_width=0)
        md.text((tx, ty), label, font=font, fill=255, stroke_width=0)
        text_box = draw.textbbox((tx, ty), label, font=font)
        text_h = max(7*scale, text_box[3] - text_box[1])
        line_y = min(y1 - 4*scale, ty + text_h + 2*scale)
        draw.line((tx, line_y, x1-7*scale, line_y), fill=(100, 190, 235, 235), width=scale)
        md.line((tx, line_y, x1-7*scale, line_y), fill=255, width=scale)
        if style == 0 and y1 - 5*scale > line_y + 3*scale:
            bx0, by0, bx1, by1 = tx, line_y+2*scale, x1-7*scale, y1-5*scale
            draw.rectangle((bx0, by0, bx1, by1), outline=(170, 190, 210, 230), width=scale)
            md.rectangle((bx0, by0, bx1, by1), outline=255, width=scale)
            fillw = int((bx1-bx0) * rng.uniform(.35, .95))
            draw.rectangle((bx0, by0, bx0+fillw, by1), fill=(70, 185, 235, 210))
            md.rectangle((bx0, by0, bx0+fillw, by1), outline=255, width=scale)
        else:
            cx, cy = (x0+x1)//2, (line_y+y1)//2
            r = max(2*scale, min((x1-x0)//5, max(2*scale, (y1-line_y)//3)))
            draw.ellipse((cx-r, cy-r, cx+r, cy+r), outline=(130, 220, 180, 220), width=scale)
            md.ellipse((cx-r, cy-r, cx+r, cy+r), outline=255, width=scale)
            for _ in range(5):
                px = int(rng.integers(x0+4*scale, max(x0+5*scale, x1-4*scale)))
                py = int(rng.integers(line_y+4*scale, max(line_y+5*scale, y1-4*scale)))
                draw.rectangle((px, py, px+scale, py+scale), fill=(235, 195, 90, 235))
                md.rectangle((px, py, px+scale, py+scale), fill=255)

    # Corner panels mimic common game status/UI placements without copying any game UI.
    count = int(rng.integers(2, 5))
    for i in range(count):
        width = int(w * rng.uniform(.19, .30))
        height = int(h * rng.uniform(.12, .18))
        corner = int(rng.integers(0, 4))
        if corner == 0:
            x0, y0 = margin, margin
        elif corner == 1:
            x0, y0 = w-width-margin, margin
        elif corner == 2:
            x0, y0 = margin, h-height-margin
        else:
            x0, y0 = w-width-margin, h-height-margin
        panel(x0, y0, x0+width, y0+height, labels[int(rng.integers(0, len(labels)))], i % 2)

    # A small abstract minimap frame adds fine borders and thin geometry.
    if rng.random() < 0.8:
        size = int(min(w, h) * rng.uniform(.10, .16))
        x0, y0 = w-size-margin, h-size-margin
        draw.rectangle((x0, y0, x0+size, y0+size), fill=(10, 16, 22, 170), outline=(220, 230, 240, 230), width=scale)
        md.rectangle((x0, y0, x0+size, y0+size), outline=255, width=scale)
        for k in range(1, 4):
            draw.line((x0+k*size//4, y0, x0+k*size//4, y0+size), fill=(120, 150, 170, 170), width=scale)
            draw.line((x0, y0+k*size//4, x0+size, y0+k*size//4), fill=(120, 150, 170, 170), width=scale)
            md.line((x0+k*size//4, y0, x0+k*size//4, y0+size), fill=255, width=scale)
            md.line((x0, y0+k*size//4, x0+size, y0+k*size//4), fill=255, width=scale)
        for _ in range(18):
            px = int(rng.integers(x0+3*scale, x0+size-3*scale))
            py = int(rng.integers(y0+3*scale, y0+size-3*scale))
            draw.ellipse((px, py, px+2*scale, py+2*scale), fill=(100, 220, 170, 240))
            md.ellipse((px, py, px+2*scale, py+2*scale), fill=255)

    # Central aiming reticle. The patch model is spatially shared, so it learns
    # to preserve local thin circles/lines rather than memorizing screen center.
    if rng.random() < 0.92:
        cx = w // 2 + int(rng.integers(-max(1, w//100), max(2, w//100 + 1)))
        cy = h // 2 + int(rng.integers(-max(1, h//100), max(2, h//100 + 1)))
        radius = max(3, int(min(w, h) * rng.uniform(0.010, 0.022)))
        gap = max(2, int(radius * rng.uniform(0.32, 0.72)))
        arm = max(3, int(radius * rng.uniform(0.65, 1.15)))
        width_px = max(1, scale if rng.random() < 0.78 else 2 * scale)
        color = [
            (245, 248, 250, 235), (90, 245, 190, 235),
            (255, 205, 90, 235), (245, 92, 105, 235),
            (20, 24, 30, 220),
        ][int(rng.integers(0, 5))]
        style = int(rng.integers(0, 6))

        def reticle_line(points):
            draw.line(points, fill=color, width=width_px)
            md.line(points, fill=255, width=width_px)

        def reticle_ellipse(box, outline=True, fill=None):
            draw.ellipse(box, outline=color if outline else None, fill=fill, width=width_px)
            md.ellipse(box, outline=255 if outline else None, fill=255 if fill is not None else None, width=width_px)

        if style == 0:  # four separated ring arcs + four short arms
            for start in (8, 98, 188, 278):
                draw.arc((cx-radius, cy-radius, cx+radius, cy+radius), start, start+62,
                         fill=color, width=width_px)
                md.arc((cx-radius, cy-radius, cx+radius, cy+radius), start, start+62,
                       fill=255, width=width_px)
            reticle_line((cx-gap-arm, cy, cx-gap, cy))
            reticle_line((cx+gap, cy, cx+gap+arm, cy))
            reticle_line((cx, cy-gap-arm, cx, cy-gap))
            reticle_line((cx, cy+gap, cx, cy+gap+arm))
        elif style == 1:  # classic open circle and cardinal ticks
            reticle_ellipse((cx-radius, cy-radius, cx+radius, cy+radius))
            reticle_line((cx-gap-arm, cy, cx-gap, cy))
            reticle_line((cx+gap, cy, cx+gap+arm, cy))
            reticle_line((cx, cy-gap-arm, cx, cy-gap))
            reticle_line((cx, cy+gap, cx, cy+gap+arm))
        elif style == 2:  # central dot with four disconnected brackets
            dot = max(1, width_px)
            reticle_ellipse((cx-dot, cy-dot, cx+dot, cy+dot), outline=False, fill=color)
            q = radius + max(2, scale)
            b = max(3, radius // 2)
            for sx, sy in ((-1,-1), (1,-1), (-1,1), (1,1)):
                reticle_line((cx+sx*q, cy+sy*q, cx+sx*(q-b), cy+sy*q))
                reticle_line((cx+sx*q, cy+sy*q, cx+sx*q, cy+sy*(q-b)))
        elif style == 3:  # thin cross + small ring
            reticle_ellipse((cx-radius//2, cy-radius//2, cx+radius//2, cy+radius//2))
            reticle_line((cx-radius-arm, cy, cx-gap, cy))
            reticle_line((cx+gap, cy, cx+radius+arm, cy))
            reticle_line((cx, cy-radius-arm, cx, cy-gap))
            reticle_line((cx, cy+gap, cx, cy+radius+arm))
        elif style == 4:  # four corner ticks and center dot
            q = radius
            b = max(2, radius // 2)
            for sx, sy in ((-1,-1), (1,-1), (-1,1), (1,1)):
                reticle_line((cx+sx*q, cy+sy*q, cx+sx*(q-b), cy+sy*q))
                reticle_line((cx+sx*q, cy+sy*q, cx+sx*q, cy+sy*(q-b)))
            reticle_ellipse((cx-1, cy-1, cx+1, cy+1), outline=False, fill=color)
        else:  # very small ring with horizontal/vertical axis marks
            reticle_ellipse((cx-radius, cy-radius, cx+radius, cy+radius))
            reticle_line((cx-radius-arm, cy, cx-radius-2*scale, cy))
            reticle_line((cx+radius+2*scale, cy, cx+radius+arm, cy))
            reticle_line((cx, cy-radius-arm, cx, cy-radius-2*scale))
            reticle_line((cx, cy+radius+2*scale, cx, cy+radius+arm))

    merged = Image.alpha_composite(base, layer).convert("RGB")
    return np.asarray(merged, dtype=np.float32) / 255.0, np.asarray(mask, dtype=np.float32) / 255.0


def augment_hr(rgb: np.ndarray, rng: np.random.Generator, hud_probability: float,
               apply_augmentation: bool = True) -> tuple[np.ndarray, np.ndarray]:
    im = Image.fromarray(np.uint8(np.clip(rgb * 255.0, 0, 255)), "RGB")
    if apply_augmentation:
        if rng.random() < .5:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if rng.random() < .5:
            im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if rng.random() < .35:
            im = im.rotate(int(rng.choice([90, 180, 270])), expand=False)
        im = ImageEnhance.Brightness(im).enhance(float(rng.uniform(.88, 1.12)))
        im = ImageEnhance.Contrast(im).enhance(float(rng.uniform(.88, 1.14)))
    arr = np.asarray(im, dtype=np.float32) / 255.0
    mask = np.zeros(arr.shape[:2], dtype=np.float32)
    if rng.random() < hud_probability:
        arr, mask = add_synthetic_hud(arr, rng)
    return arr, mask


def make_degraded_pair(rgb: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
    h, w = rgb.shape[:2]
    h -= h % 2; w -= w % 2
    rgb = rgb[:h, :w]
    mask = mask[:h, :w]
    # Random prefilter + scaler kernels emulate different game AA, render scales,
    # capture paths, and mild post-processing without changing 2x geometry.
    hr_im = Image.fromarray(np.uint8(np.clip(rgb * 255.0, 0, 255)), "RGB")
    if rng.random() < .35:
        hr_im = hr_im.filter(ImageFilter.GaussianBlur(float(rng.uniform(.12, .55))))
    lr_im = hr_im.resize((w//2, h//2), resample=RESAMPLERS[int(rng.integers(0, len(RESAMPLERS)))])
    if rng.random() < .12:
        buffer = io.BytesIO()
        lr_im.save(buffer, format="JPEG", quality=int(rng.integers(84, 98)))
        buffer.seek(0)
        lr_im = Image.open(buffer).convert("RGB")
    lr = np.asarray(lr_im, dtype=np.float32) / 255.0
    if rng.random() < .35:
        noise = rng.normal(0, float(rng.uniform(.001, .008)), lr.shape).astype(np.float32)
        lr = np.clip(lr + noise, 0, 1)
    return _luma(rgb), _luma(lr), mask


def _luma(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(rgb[..., 0] * .299 + rgb[..., 1] * .587 + rgb[..., 2] * .114, dtype=np.float32)


def sample_patches(hr: np.ndarray, lr: np.ndarray, hud_mask: np.ndarray,
                   count: int, rng: np.random.Generator, patch_size: int,
                   hud_patch_fraction: float = 0.35):
    height = min(hr.shape[0], lr.shape[0] * 2)
    width = min(hr.shape[1], lr.shape[1] * 2)
    height -= height % 2; width -= width % 2
    hr = hr[:height, :width]
    lr = lr[:height//2, :width//2]
    hud_mask = hud_mask[:height, :width]
    radius = patch_size // 2
    if lr.shape[0] <= 2*radius+1 or lr.shape[1] <= 2*radius+1:
        raise ValueError("Imagem pequena demais para o campo receptivo selecionado.")
    # Uniform-only sampling almost never lands on a tiny center reticle.
    # Reserve a modest fraction for HUD-covered LR cells, then keep the rest
    # uniform so scenery/detail quality does not get sacrificed.
    hud_lr = hud_mask.reshape(lr.shape[0], 2, lr.shape[1], 2).max(axis=(1, 3)) > 0
    hud_y, hud_x = np.nonzero(hud_lr)
    focused_count = min(count, int(round(count * np.clip(hud_patch_fraction, 0.0, 0.8))))
    if len(hud_x) and focused_count:
        chosen = rng.integers(0, len(hud_x), focused_count)
        fy = np.clip(hud_y[chosen], radius, lr.shape[0] - radius - 1)
        fx = np.clip(hud_x[chosen], radius, lr.shape[1] - radius - 1)
    else:
        focused_count = 0
        fy = np.empty(0, dtype=np.int64)
        fx = np.empty(0, dtype=np.int64)
    random_count = count - focused_count
    y = np.concatenate([fy, rng.integers(radius, lr.shape[0]-radius, random_count)])
    x = np.concatenate([fx, rng.integers(radius, lr.shape[1]-radius, random_count)])
    order = rng.permutation(count)
    y, x = y[order], x[order]
    windows = np.lib.stride_tricks.sliding_window_view(lr, (patch_size, patch_size))
    features = windows[y-radius, x-radius].copy()
    padded = np.pad(lr, 1, mode="edge")
    py, px = y+1, x+1
    targets = []
    masks = []
    edge_weights = []
    for k in range(4):
        i, j = k & 1, k >> 1
        sx, sy = (1 if i else -1), (1 if j else -1)
        base = (9*padded[py, px] + 3*padded[py, px+sx] +
                3*padded[py+sy, px] + padded[py+sy, px+sx]) / 16.0
        yy, xx = 2*y+j, 2*x+i
        targets.append(hr[yy, xx] - base)
        masks.append(hud_mask[yy, xx])
        # Modest high-frequency emphasis: protect tiny lines, glyph strokes and texture edges.
        edge = (np.abs(hr[np.minimum(yy+1, height-1), xx] - hr[np.maximum(yy-1, 0), xx]) +
                np.abs(hr[yy, np.minimum(xx+1, width-1)] - hr[yy, np.maximum(xx-1, 0)])) * .5
        edge_weights.append(np.clip(edge * 2.0, 0, 1))
    target = np.stack(targets, axis=1).astype(np.float32)
    hud = np.stack(masks, axis=1).astype(np.float32)
    edge = np.stack(edge_weights, axis=1).astype(np.float32)
    weights = (1.0 + 7.0*hud + .45*edge).astype(np.float32)
    return features[:, None, :, :].astype(np.float32), target, weights


def create_samples(images: list[tuple[str, np.ndarray]], indices: list[int], model_name: str,
                   samples_per_image: int, rng: np.random.Generator, augment: bool,
                   hud_probability: float, hud_patch_fraction: float = 0.35):
    patch_size = 5 if model_name == "leve" else 7
    xs, ts, ws = [], [], []
    names = []
    for idx in indices:
        name, source = images[idx]
        variants = 2 if augment else 1
        each = max(1, samples_per_image // variants)
        for _ in range(variants):
            rgb, mask = augment_hr(source, rng, hud_probability, apply_augmentation=augment)
            hr, lr, mask = make_degraded_pair(rgb, mask, rng)
            x, t, w = sample_patches(hr, lr, mask, each, rng, patch_size, hud_patch_fraction)
            xs.append(x); ts.append(t); ws.append(w)
        names.append(name)
    return np.concatenate(xs), np.concatenate(ts), np.concatenate(ws), names


def _mse(model, x: np.ndarray, y: np.ndarray, device: torch.device, batch: int = 1024) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, len(x), batch):
            xb = torch.from_numpy(x[start:start+batch]).to(device)
            yb = torch.from_numpy(y[start:start+batch]).to(device)
            pred = model(xb)
            total += float(torch.sum((pred-yb)**2).item())
            count += int(yb.numel())
    return total / max(count, 1)


def _weighted_mse(model, x: np.ndarray, y: np.ndarray, weights: np.ndarray,
                  device: torch.device, batch: int = 1024) -> tuple[float, float]:
    model.eval()
    total = 0.0; norm = 0.0; hud_total = 0.0; hud_norm = 0.0
    with torch.no_grad():
        for start in range(0, len(x), batch):
            xb = torch.from_numpy(x[start:start+batch]).to(device)
            yb = torch.from_numpy(y[start:start+batch]).to(device)
            wb = torch.from_numpy(weights[start:start+batch]).to(device)
            err = (model(xb)-yb)**2
            total += float((err*wb).sum().item()); norm += float(wb.sum().item())
            hm = wb > 1.5
            if hm.any():
                hud_total += float(err[hm].sum().item()); hud_norm += float(hm.sum().item())
    return total/max(norm, 1.0), hud_total/max(hud_norm, 1.0)


def _psnr(mse_value: float) -> float:
    return -10.0 * math.log10(max(float(mse_value), 1e-12))


def train_one(model_name: str, args, images, train_indices, val_indices, device):
    if model_name == "leve":
        weight_path = ROOT / "src" / "weights.hlsli"
        model = _load_leve(weight_path).to(device)
        exporter = export_leve
        candidate_path = ROOT / "artifacts" / "weights_leve_candidate.hlsli"
    else:
        weight_path = ROOT / "src" / "weights_hq.hlsli"
        model = _load_alta(weight_path).to(device)
        exporter = export_alta
        candidate_path = ROOT / "artifacts" / "weights_alta_candidate.hlsli"

    train_rng = np.random.default_rng(args.seed + (17 if model_name == "leve" else 31))
    val_rng = np.random.default_rng(args.seed + (101 if model_name == "leve" else 211))
    x_train, y_train, w_train, train_names = create_samples(
        images, train_indices, model_name, args.samples_per_image, train_rng, True, args.hud_probability,
        args.hud_patch_fraction)
    x_val, y_val, w_val, val_names = create_samples(
        images, val_indices, model_name, max(1024, args.samples_per_image//2), val_rng, False,
        args.hud_probability, args.hud_patch_fraction)

    before = _mse(model, x_val, y_val, device)
    before_weighted, before_hud = _weighted_mse(model, x_val, y_val, w_val, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(.9, .999), eps=1e-8)
    rng = np.random.default_rng(args.seed + (311 if model_name == "leve" else 419))
    batch_size = min(args.batch_size, len(x_train))
    log_every = max(1, args.steps // 8)

    for step in range(1, args.steps + 1):
        indices = rng.integers(0, len(x_train), batch_size)
        xb = torch.from_numpy(x_train[indices]).to(device)
        yb = torch.from_numpy(y_train[indices]).to(device)
        wb = torch.from_numpy(w_train[indices]).to(device)
        pred = model(xb)
        error = pred - yb
        charbonnier = torch.sqrt(error*error + 1e-5)
        loss = (charbonnier * wb).sum() / (wb.sum() + 1e-8)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        # Cosine decay retains small updates near the end, reducing destructive fine-tuning.
        lr = args.learning_rate * (0.12 + 0.88 * .5 * (1 + math.cos(math.pi*step/args.steps)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        if step == 1 or step % log_every == 0 or step == args.steps:
            print(f"[{model_name}] step {step:>5}/{args.steps} | Charbonnier {float(loss.item()):.6f} | lr {lr:.2e}")

    after = _mse(model, x_val, y_val, device)
    after_weighted, after_hud = _weighted_mse(model, x_val, y_val, w_val, device)
    baseline_bilinear_mse = float(np.mean(y_val*y_val))
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text(exporter(model.cpu()), encoding="utf-8")
    model.to(device)

    overall_gain = _psnr(after) - _psnr(before)
    weighted_gain = _psnr(after_weighted) - _psnr(before_weighted)
    hud_gain = _psnr(after_hud) - _psnr(before_hud)
    report = {
        "model": model_name,
        "training_device": str(device),
        "training_images": train_names,
        "validation_images": val_names,
        "patch_count_train": int(len(x_train)),
        "patch_count_validation": int(len(x_val)),
        "steps": int(args.steps),
        "batch_size": int(batch_size),
        "seed": int(args.seed),
        "hud_probability": float(args.hud_probability),
        "validation": {
            "shipping_model_residual_psnr_db": _psnr(before),
            "candidate_residual_psnr_db": _psnr(after),
            "candidate_gain_db": overall_gain,
            "shipping_model_weighted_mse": before_weighted,
            "candidate_weighted_mse": after_weighted,
            "candidate_weighted_gain_db": weighted_gain,
            "shipping_model_hud_proxy_psnr_db": _psnr(before_hud),
            "candidate_hud_proxy_psnr_db": _psnr(after_hud),
            "hud_proxy_gain_db": hud_gain,
            "bilinear_residual_psnr_db": _psnr(baseline_bilinear_mse),
        },
        "candidate_weights": str(candidate_path.relative_to(ROOT)),
        "production_weights_replaced": False,
        "promotion_criteria": "unweighted residual PSNR regression <= 0.02 dB; weighted HUD/edge PSNR gain >= minimum_gain_db; HUD-proxy regression >= -0.25 dB",
        "dataset_note": "Starter mode uses scikit-image sample photographs plus synthetic HUD overlays; this is not a substitute for real, diverse gameplay captures.",
    }
    report_path = candidate_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.promote and overall_gain >= -0.02 and weighted_gain >= args.minimum_gain_db and hud_gain >= -0.25:
        backup_dir = ROOT / "artifacts" / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / f"weights_{model_name}_before_advanced.hlsli"
        shutil.copy2(weight_path, backup)
        shutil.copy2(candidate_path, weight_path)
        report["production_weights_replaced"] = True
        report["production_backup"] = str(backup.relative_to(ROOT))
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{model_name}] PROMOVIDO: ponderado {weighted_gain:+.3f} dB / global {overall_gain:+.3f} dB / HUD {hud_gain:+.3f} dB; backup em {backup.relative_to(ROOT)}")
    else:
        print(f"[{model_name}] candidato preservado: ponderado {weighted_gain:+.3f} dB / global {overall_gain:+.3f} dB / HUD {hud_gain:+.3f} dB")
    print(f"[{model_name}] validação: baseline {_psnr(before):.3f} dB -> candidato {_psnr(after):.3f} dB; HUD-proxy {_psnr(before_hud):.3f} -> {_psnr(after_hud):.3f} dB")
    print(f"[{model_name}] candidato: {candidate_path.relative_to(ROOT)}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Fine-tuning AUA1 Leve/Alta com referências HR, degradações e HUD sintético.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "training_data" / "external",
                        help="Pasta com screenshots HR reais; imagens são divididas por arquivo.")
    parser.add_argument("--include-builtin", action="store_true",
                        help="Inclui amostras fotográficas do scikit-image como regularização (não são jogos).")
    parser.add_argument("--model", choices=["leve", "alta", "both"], default="both")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--samples-per-image", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.00012)
    parser.add_argument("--hud-probability", type=float, default=0.82,
                        help="Probabilidade de HUD sintético por variação de treino/validação.")
    parser.add_argument("--hud-patch-fraction", type=float, default=0.35,
                        help="Fração dos patches amostrados em regiões HUD; limite 0.8 para preservar cenas.")
    parser.add_argument("--minimum-gain-db", type=float, default=0.03,
                        help="Ganho mínimo de PSNR ponderado (HUD/arestas); regressão global máxima é limitada a 0,02 dB.")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--promote", action="store_true", help="Promove apenas candidatos melhores no conjunto separado de validação.")
    args = parser.parse_args()
    if args.steps <= 0 or args.samples_per_image <= 0 or args.batch_size <= 0:
        parser.error("steps, samples-per-image e batch-size devem ser positivos.")
    if not (0 <= args.hud_probability <= 1):
        parser.error("hud-probability deve estar entre 0 e 1.")
    if not (0 <= args.hud_patch_fraction <= 0.8):
        parser.error("hud-patch-fraction deve estar entre 0 e 0.8.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA solicitada, mas indisponível nesta máquina.")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    images = load_external_images(args.dataset)
    if args.include_builtin or not images:
        images.extend(builtin_images())
    if len(images) < 3:
        parser.error("Use pelo menos 3 imagens de cenas distintas; com 2 arquivos, treino/validação ficariam frágeis.")
    # Deterministic file-level split prevents neighbouring patches from the same scene leaking into validation.
    split_rng = np.random.default_rng(args.seed)
    order = split_rng.permutation(len(images))
    val_count = max(1, int(round(len(images)*.2)))
    val_indices = sorted(order[:val_count].tolist())
    train_indices = sorted(order[val_count:].tolist())
    if not train_indices:
        parser.error("Não há imagens suficientes para o conjunto de treino.")
    print(f"Dataset: {len(images)} imagens | treino {len(train_indices)} | validação {len(val_indices)} | device {device}")
    print("Degradações: BOX/BILINEAR/BICUBIC/LANCZOS, blur leve, compressão JPEG ocasional e ruído controlado.")
    print("HUD: painéis/texto/minimapa + miras centrais variadas (círculos, gaps, cruz e pontos), com máscara supervisionada.")
    print(f"Amostragem focada em HUD: {args.hud_patch_fraction:.0%} dos patches; restante uniforme para preservar cenas.")

    models = ["leve", "alta"] if args.model == "both" else [args.model]
    reports = [train_one(name, args, images, train_indices, val_indices, device) for name in models]
    summary = {"reports": reports, "note": "Only run with --promote after examining held-out metrics and testing real games."}
    out = ROOT / "artifacts" / "advanced_training_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Resumo: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
