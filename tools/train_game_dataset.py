#!/usr/bin/env python3
"""Train a candidate AUA1 'Leve' residual model from native game screenshots.

The script deliberately writes a candidate HLSL include and never overwrites
shipping weights. Promotion must be a separate, reviewed repository change.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from skimage import io

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load_luminance(path: Path) -> np.ndarray:
    image = np.asarray(io.imread(path))
    if image.ndim == 3:
        image = image[..., :3]
    if np.issubdtype(image.dtype, np.integer):
        image = image.astype(np.float32) / float(np.iinfo(image.dtype).max)
    else:
        image = image.astype(np.float32)
        peak = float(np.nanmax(image)) if image.size else 0.0
        if peak > 1.0:
            image /= 255.0 if peak <= 255.0 else 65535.0
    image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    image = np.clip(image, 0.0, 1.0)
    if image.ndim == 3:
        image = image[..., 0] * 0.299 + image[..., 1] * 0.587 + image[..., 2] * 0.114
    if image.ndim != 2 or min(image.shape) < 16:
        raise ValueError(f"Imagem inválida ou pequena demais: {path} ({image.shape})")
    return image.astype(np.float32, copy=False)


def make_samples(image: np.ndarray, count: int, rng: np.random.Generator):
    """Match train.py's 2x box-downsample and four subpixel residual targets."""
    height = image.shape[0] // 2 * 2
    width = image.shape[1] // 2 * 2
    hr = image[:height, :width]
    lr = (hr[::2, ::2] + hr[1::2, ::2] + hr[::2, 1::2] + hr[1::2, 1::2]) * 0.25

    # Each sample contains the 3x3 neighbourhood of 3x3 convolution patches,
    # which is the exact 5x5 LR receptive field of the shipping Leve model.
    inner = sliding_window_view(lr, (3, 3))
    outer = sliding_window_view(inner, (3, 3), axis=(0, 1))
    y = rng.integers(2, lr.shape[0] - 2, count)
    x = rng.integers(2, lr.shape[1] - 2, count)
    features = outer[y - 2, x - 2].reshape(count, 9, 9)

    padded = np.pad(lr, 1, mode="edge")
    targets = []
    for k in range(4):
        i, j = k & 1, k >> 1
        sx = 1 if i else -1
        sy = 1 if j else -1
        base_y, base_x = y + 1, x + 1
        bilinear = (
            9 * padded[base_y, base_x]
            + 3 * padded[base_y, base_x + sx]
            + 3 * padded[base_y + sy, base_x]
            + padded[base_y + sy, base_x + sx]
        ) / 16.0
        targets.append(hr[2 * y + j, 2 * x + i] - bilinear)
    return features.astype(np.float32), np.stack(targets, axis=1).astype(np.float32)


def load_dataset(folder: Path, samples_per_image: int, rng: np.random.Generator):
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if len(files) < 2:
        raise ValueError("O dataset precisa ter pelo menos duas imagens para separar treino e validação por arquivo.")
    # If the dataset is arranged in scene/recording folders, keep each folder
    # entirely on one side of the split. This prevents adjacent frames from the
    # same capture sequence leaking into both train and validation. Flat folders
    # retain the original file-level split.
    groups: dict[str, list[Path]] = {}
    for path in files:
        relative = path.relative_to(folder)
        key = relative.parent.as_posix() if relative.parent != Path(".") else relative.as_posix()
        groups.setdefault(key, []).append(path)
    if len(groups) < 2:
        groups = {path.relative_to(folder).as_posix(): [path] for path in files}

    group_keys = sorted(groups)
    order = rng.permutation(len(group_keys))
    validation_count = max(1, min(len(group_keys) - 1, int(round(len(group_keys) * 0.2))))
    validation_groups = {group_keys[i] for i in order[:validation_count]}
    train_files = [path for key, members in groups.items() if key not in validation_groups for path in members]
    validation_files = [path for key, members in groups.items() if key in validation_groups for path in members]
    if not train_files or not validation_files:
        raise ValueError("Não há grupos suficientes para manter treino e validação separados.")

    def collect(paths):
        x_parts, t_parts, names = [], [], []
        for path in paths:
            image = load_luminance(path)
            x, t = make_samples(image, samples_per_image, rng)
            x_parts.append(x)
            t_parts.append(t)
            names.append(str(path))
        return np.concatenate(x_parts), np.concatenate(t_parts), names

    x_train, t_train, train_names = collect(train_files)
    # The validation set is smaller to keep memory use modest.
    x_val, t_val, val_names = collect(validation_files)
    return x_train, t_train, x_val, t_val, train_names, val_names


def forward(x: np.ndarray, params):
    w1, b1, w2, b2, w3, b3 = params
    z1 = x @ w1 + b1
    h1 = np.maximum(z1, 0.0).reshape(len(x), 72)
    z2 = h1 @ w2 + b2
    h2 = np.maximum(z2, 0.0)
    return h2 @ w3 + b3, z1, z2, h1, h2


def edge_weights(features: np.ndarray) -> np.ndarray:
    """Give high-frequency structure a modest priority without inventing semantics."""
    center = features[:, 4, :]
    gx = center[:, 5] - center[:, 3]
    gy = center[:, 7] - center[:, 1]
    magnitude = np.sqrt(gx * gx + gy * gy + 1e-8)
    return (1.0 + 0.75 * np.clip(magnitude / 0.15, 0.0, 1.0))[:, None]


def evaluate(x, target, params, batch_size=4096):
    residual_error = []
    for start in range(0, len(x), batch_size):
        predicted = forward(x[start:start + batch_size], params)[0]
        residual_error.append(predicted - target[start:start + batch_size])
    error = np.concatenate(residual_error)
    return float(np.mean(target * target)), float(np.mean(error * error))


def clone_params(params):
    return [value.copy() for value in params]


def global_gradient_clip(gradients, max_norm=1.0):
    norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in gradients)))
    if norm > max_norm:
        scale = max_norm / max(norm, 1e-12)
        gradients = [g * scale for g in gradients]
    return gradients, norm


def psnr_from_mse(mse: float) -> float:
    return float(-10.0 * np.log10(max(mse, 1e-12)))


def export_hlsl(params) -> str:
    w1, b1, w2, b2, w3, b3 = params
    v4 = lambda a: "float4(" + ",".join(f"{v:.7f}" for v in a) + ")"
    mat = lambda m: "float4x4(" + ",".join(f"{v:.7f}" for v in m.ravel()) + ")"
    array = lambda typ, name, items: (
        f"static const {typ} {name}[{len(items)}] = {{\n" + ",\n".join(items) + "};\n"
    )
    out = "// Candidate generated by tools/train_game_dataset.py; validate before promotion.\n"
    out += array("float4", "W1", [v4(w1[t, g * 4:g * 4 + 4]) for t in range(9) for g in range(2)])
    out += array("float4x4", "W2", [
        mat(w2[t * 8 + h * 4:t * 8 + h * 4 + 4, g * 4:g * 4 + 4])
        for t in range(9) for g in range(2) for h in range(2)
    ])
    for name, bias in (("B1a", b1[:4]), ("B1b", b1[4:]),
                       ("B2a", b2[:4]), ("B2b", b2[4:]), ("B3", b3)):
        out += f"static const float4 {name} = {v4(bias)};\n"
    out += f"static const float4x4 W3a = {mat(w3[:4])};\n"
    out += f"static const float4x4 W3b = {mat(w3[4:])};\n"
    return out


def main():
    parser = argparse.ArgumentParser(description="Treina um modelo candidato AUA1 Leve com capturas nativas de jogos.")
    parser.add_argument("--dataset", type=Path, required=True, help="Pasta com screenshots HR de jogos (.png/.jpg/.bmp/.tif/.webp).")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--samples-per-image", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--patience", type=int, default=4, help="Pontos de validação sem melhoria antes de parar (0 desativa).")
    parser.add_argument("--output", type=Path, default=Path("artifacts/weights_game_candidate.hlsli"))
    args = parser.parse_args()

    if args.steps <= 0 or args.samples_per_image <= 0 or args.batch_size <= 0 or args.patience < 0:
        parser.error("steps, samples-per-image e batch-size precisam ser positivos; patience não pode ser negativo.")
    if not args.dataset.is_dir():
        parser.error(f"Pasta de dataset não encontrada: {args.dataset}")

    rng = np.random.default_rng(args.seed)
    x_train, t_train, x_val, t_val, train_files, val_files = load_dataset(
        args.dataset, args.samples_per_image, rng
    )
    print(f"Treino: {len(train_files)} imagens / {len(x_train):,} patches")
    print(f"Validação: {len(val_files)} imagens / {len(x_val):,} patches")

    params = [
        rng.normal(0, 0.33, (9, 8)).astype(np.float32),
        np.full(8, 0.05, np.float32),
        rng.normal(0, 0.15, (72, 8)).astype(np.float32),
        np.full(8, 0.05, np.float32),
        np.zeros((8, 4), np.float32),
        np.zeros(4, np.float32),
    ]
    first_moment = [np.zeros_like(p) for p in params]
    second_moment = [np.zeros_like(p) for p in params]
    best_params = clone_params(params)
    best_val_mse = float("inf")
    best_step = 0
    stale_checks = 0
    validation_interval = max(1, args.steps // 10)

    for step in range(1, args.steps + 1):
        indices = rng.integers(0, len(x_train), args.batch_size)
        x = x_train[indices]
        target = t_train[indices]
        predicted, z1, z2, h1, h2 = forward(x, params)
        error = predicted - target
        weights = edge_weights(x)
        charbonnier = np.sqrt(error * error + 1e-4)
        grad_out = (error / charbonnier) * weights / error.size
        w1, b1, w2, b2, w3, b3 = params
        grad_z2 = (grad_out @ w3.T) * (z2 > 0)
        grad_z1 = ((grad_z2 @ w2.T).reshape(args.batch_size, 9, 8)) * (z1 > 0)
        gradients = [
            np.einsum("ntc,ntf->cf", x, grad_z1),
            grad_z1.sum((0, 1)),
            h1.T @ grad_z2,
            grad_z2.sum(0),
            h2.T @ grad_out,
            grad_out.sum(0),
        ]
        gradients, gradient_norm = global_gradient_clip(gradients)
        learning_rate = 0.004 * (0.5 + 0.5 * np.cos(np.pi * step / args.steps)) + 1e-5
        for i, grad in enumerate(gradients):
            first_moment[i] = 0.9 * first_moment[i] + 0.1 * grad
            second_moment[i] = 0.999 * second_moment[i] + 0.001 * grad * grad
            m_hat = first_moment[i] / (1.0 - 0.9 ** step)
            v_hat = second_moment[i] / (1.0 - 0.999 ** step)
            params[i] -= (learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)
        if step == 1 or step % validation_interval == 0 or step == args.steps:
            val_baseline, val_mse = evaluate(x_val, t_val, params)
            train_loss = float(np.mean(charbonnier * weights))
            print(f"Etapa {step:>6}/{args.steps} | loss ponderada {train_loss:.6f} | val MSE {val_mse:.8f} | grad norm {gradient_norm:.4f}")
            if val_mse < best_val_mse - 1e-10:
                best_val_mse = val_mse
                best_params = clone_params(params)
                best_step = step
                stale_checks = 0
            else:
                stale_checks += 1
            if args.patience and stale_checks >= args.patience:
                print(f"Early stopping: validação sem melhoria por {stale_checks} verificações.")
                break

    params = best_params
    bilinear_mse, candidate_mse = evaluate(x_val, t_val, params)
    baseline_db = psnr_from_mse(bilinear_mse)
    candidate_db = psnr_from_mse(candidate_mse)
    improvement_db = candidate_db - baseline_db
    print(
        "Validação de erro residual (não é PSNR da imagem final): "
        f"referência zero-resíduo {baseline_db:.3f} dB | candidato {candidate_db:.3f} dB | "
        f"Δ {improvement_db:+.3f} dB"
    )
    if improvement_db <= 0.0:
        print("AVISO: candidato não superou a referência residual; não promova estes pesos.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(export_hlsl(params), encoding="utf-8")
    report = {
        "model": "AUA1-Leve-compatible",
        "dataset": str(args.dataset.resolve()),
        "train_images": train_files,
        "validation_images": val_files,
        "validation_split": "capture-folder when multiple folders exist; otherwise file-level",
        "steps_requested": args.steps,
        "best_step": best_step,
        "patience": args.patience,
        "loss": "edge-weighted Charbonnier residual loss",
        "gradient_clipping_global_norm": 1.0,
        "samples_per_image": args.samples_per_image,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "validation": {
            "metric_scope": "held-out luminance residual prediction only; not full reconstructed-image PSNR",
            "zero_residual_baseline_psnr_db": baseline_db,
            "candidate_residual_prediction_psnr_db": candidate_db,
            "residual_prediction_improvement_db": improvement_db,
        },
        "candidate_weights": str(args.output.resolve()),
        "shipping_weights_replaced": False,
        "promotion_gate": "candidate must beat baseline on held-out scenes and pass visual/game validation",
        "note": "Candidate only. Compare against the shipping model in the same game and capture conditions before replacing production weights.",
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Pesos candidatos: {args.output}")
    print(f"Relatório: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
