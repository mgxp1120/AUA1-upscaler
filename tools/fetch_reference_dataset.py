#!/usr/bin/env python3
"""Download openly licensed game/simulator screenshots for AUA1 SR training.

The images are fetched from Wikimedia Commons at runtime rather than bundled,
so their individual attribution/license information stays explicit. Internet
access is required on the machine running this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover - exercised by the CLI
    raise SystemExit("Instale Pillow primeiro: python -m pip install pillow") from exc

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "training_data" / "external"
USER_AGENT = "AUA1-SR-ResearchDataset/1.0 (educational ML dataset fetcher; Wikimedia Commons source attribution)"
MAX_BYTES = 100 * 1024 * 1024

# Open-license screenshots across racing, flight, strategy and city simulation.
# The file page is authoritative for the creator, license and attribution.
SOURCES = [
    {
        "id": "supertuxkart-1080",
        "filename": "supertuxkart-0.9-1920x1031.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/a/a9/Supertuxkart-0.9-screenshot-1.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:Supertuxkart-0.9-screenshot-1.jpg",
        "title": "SuperTuxKart 0.9 screenshot",
        "creator": "SuperTuxKart development team",
        "license": "Creative Commons Attribution 3.0 (CC BY 3.0)",
        "expected_dimensions": "1920x1031",
        "resolution_class": "1080p-class",
    },
    {
        "id": "flightgear-1080",
        "filename": "flightgear-1920x1021.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/e/e4/Fgfs-screen.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:Fgfs-screen.jpg",
        "title": "FlightGear simulator screenshot",
        "creator": "BeniH (Wikimedia Commons file history attribution)",
        "license": "GNU General Public License, version 2 or later (GPL-2.0-or-later)",
        "expected_dimensions": "1920x1021",
        "resolution_class": "1080p-class",
    },
    {
        "id": "openttd-1080",
        "filename": "openttd-1.11-1920x1080.png",
        "url": "https://upload.wikimedia.org/wikipedia/commons/0/0d/OpenTTD-1.11.0-nl.png",
        "page": "https://commons.wikimedia.org/wiki/File:OpenTTD-1.11.0-nl.png",
        "title": "OpenTTD 1.11 screenshot",
        "creator": "OpenTTD/OpenGFX contributors (credits linked from file page)",
        "license": "GNU General Public License, version 2 (GPL-2.0)",
        "expected_dimensions": "1920x1080",
        "resolution_class": "1080p",
    },
    {
        "id": "0ad-1440",
        "filename": "0ad-alpha23-2560x1440.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/8/8b/0ad-alpha23.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:0ad-alpha23.jpg",
        "title": "0 A.D. Alpha 23 screenshot",
        "creator": "Wildfire Games",
        "license": "GNU GPL v2 or later and Creative Commons Attribution-ShareAlike 3.0 (see Commons page)",
        "expected_dimensions": "2560x1440",
        "resolution_class": "1440p",
    },
    {
        "id": "0ad-4k-class",
        "filename": "0ad-meadow-high-resolution-6400x4800.png",
        "url": "https://upload.wikimedia.org/wikipedia/commons/d/d7/Screenshot0003_0_A.D._15052019.png",
        "page": "https://commons.wikimedia.org/wiki/File:Screenshot0003_0_A.D._15052019.png",
        "title": "0 A.D. high-resolution meadow screenshot",
        "creator": "PantheraLeo1359531",
        "license": "GNU Free Documentation License 1.2+ and Creative Commons Attribution-ShareAlike (CC BY-SA 4.0/3.0/2.5/2.0/1.0; see file page)",
        "expected_dimensions": "6400x4800 source image (high-resolution / 4K-class reference)",
        "resolution_class": "high-resolution-4k-class",
    },
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_one(source: dict, out_dir: Path, force: bool) -> dict:
    target = out_dir / source["filename"]
    if target.exists() and not force:
        try:
            with Image.open(target) as image:
                image.verify()
            with Image.open(target) as image:
                width, height = image.size
            return {**source, "status": "already-present", "path": target.name,
                    "actual_dimensions": f"{width}x{height}", "sha256": _sha256(target)}
        except Exception:
            target.unlink(missing_ok=True)

    request = urllib.request.Request(source["url"], headers={"User-Agent": USER_AGENT})
    last_error = None
    for attempt in range(3):
        temp_name = None
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                declared = response.headers.get("Content-Length")
                if declared and int(declared) > MAX_BYTES:
                    raise ValueError(f"arquivo excede limite de {MAX_BYTES // (1024*1024)} MiB")
                with tempfile.NamedTemporaryFile(prefix=".aua1-download-", suffix=".part",
                                                 dir=out_dir, delete=False) as temp:
                    temp_name = temp.name
                    total = 0
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        total += len(block)
                        if total > MAX_BYTES:
                            raise ValueError(f"download excedeu {MAX_BYTES // (1024*1024)} MiB")
                        temp.write(block)
            temp_path = Path(temp_name)
            with Image.open(temp_path) as image:
                image.verify()
            with Image.open(temp_path) as image:
                width, height = image.size
                image_format = image.format
            if min(width, height) < 512:
                raise ValueError(f"resolução inesperadamente baixa: {width}x{height}")
            os.replace(temp_path, target)
            return {**source, "status": "downloaded", "path": target.name,
                    "actual_dimensions": f"{width}x{height}", "image_format": image_format,
                    "bytes": total, "sha256": _sha256(target)}
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = str(exc)
            if temp_name:
                Path(temp_name).unlink(missing_ok=True)
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return {**source, "status": "failed", "error": last_error}


def main() -> int:
    parser = argparse.ArgumentParser(description="Baixa referências de jogos com licenças abertas para treino do AUA1.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Pasta de destino (padrão: training_data/external).")
    parser.add_argument("--only", nargs="+", choices=[item["id"] for item in SOURCES], help="Baixa somente IDs selecionados.")
    parser.add_argument("--skip-large", action="store_true", help="Pula a imagem de alta resolução 6400x4800.")
    parser.add_argument("--force", action="store_true", help="Baixa novamente arquivos já existentes.")
    parser.add_argument("--list", action="store_true", help="Lista fontes e licenças sem baixar nada.")
    args = parser.parse_args()

    selected = [item for item in SOURCES if not args.only or item["id"] in args.only]
    if args.skip_large:
        selected = [item for item in selected if item["id"] != "0ad-4k-class"]
    if args.list:
        print(json.dumps(selected, indent=2, ensure_ascii=False))
        return 0

    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for index, source in enumerate(selected, start=1):
        print(f"[{index}/{len(selected)}] {source['title']} ...", flush=True)
        result = _download_one(source, args.output, args.force)
        results.append(result)
        if result["status"] == "failed":
            print(f"  FALHOU: {result['error']}", file=sys.stderr)
        else:
            print(f"  {result['status']}: {result['actual_dimensions']} | {result['filename']}")

    manifest = {
        "dataset": "AUA1 openly licensed game and simulator reference starter set",
        "created_by": "tools/fetch_reference_dataset.py",
        "results": results,
        "usage_note": "Check each Commons file page for current attribution and license terms before redistribution. Screenshots are downloaded by the user and are not bundled with AUA1.",
    }
    manifest_path = args.output / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    success = sum(item["status"] != "failed" for item in results)
    print(f"Concluído: {success}/{len(results)} referências disponíveis. Manifesto: {manifest_path}")
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
