# SPDX-License-Identifier: Apache-2.0
"""CLI `bnp-index`: genera embeddings CLIP (ONNX) para búsqueda semántica visual."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from fastembed import ImageEmbedding
from tqdm import tqdm

VISION_MODEL = "Qdrant/clip-ViT-B-32-vision"
TEXT_MODEL = "Qdrant/clip-ViT-B-32-text"


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera embeddings visuales CLIP (ONNX) para los recortes de `bnp-extract`."
    )
    parser.add_argument("--input", required=True, type=Path, help="Carpeta generada por `bnp-extract`.")
    parser.add_argument("--batch-size", type=int, default=16, help="Tamaño de lote para embeddings (default: 16).")
    parser.add_argument("--model", default=VISION_MODEL, help=f"Modelo de imagen fastembed (default: {VISION_MODEL}).")
    args = parser.parse_args()

    meta_path = args.input / "crops_metadata.jsonl"
    if not meta_path.exists():
        raise SystemExit(f"No se encontró {meta_path}. Ejecuta primero `bnp-extract`.")

    rows: list[dict] = []
    img_paths: list[str] = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            p = args.input / row["file_name"]
            if p.exists():
                rows.append(row)
                img_paths.append(str(p))

    if not img_paths:
        raise SystemExit("No se encontraron imágenes para indexar.")

    print(f"Cargando modelo CLIP ONNX ({args.model}) para indexar {len(img_paths)} fotografías...")
    model = ImageEmbedding(model_name=args.model)

    vectors: list[np.ndarray] = []
    for vec in tqdm(model.embed(img_paths, batch_size=args.batch_size), total=len(img_paths), desc="Indexando fotos"):
        vectors.append(np.asarray(vec, dtype=np.float32))

    mat = _l2_normalize(np.vstack(vectors).astype(np.float32))
    out_npz = args.input / "clip_embeddings.npz"
    np.savez_compressed(
        out_npz,
        embeddings=mat,
        photo_ids=np.array([r["photo_id"] for r in rows], dtype=object),
        vision_model=np.array(args.model),
        text_model=np.array(TEXT_MODEL),
    )
    print(f"Índice guardado en {out_npz} — shape: {mat.shape}")


if __name__ == "__main__":
    main()
