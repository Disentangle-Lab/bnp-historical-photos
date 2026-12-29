# SPDX-License-Identifier: Apache-2.0
"""CLI `bnp-export`: empaqueta recortes y metadatos en un Hugging Face Dataset (Parquet)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset, Features, Image as HFImage, Sequence, Value


def load_records(input_dir: Path) -> list[dict]:
    meta_path = input_dir / "crops_metadata.jsonl"
    if not meta_path.exists():
        raise SystemExit(f"No se encontró {meta_path}. Ejecuta primero `bnp-extract`.")

    records: list[dict] = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            img_path = input_dir / row["file_name"]
            if not img_path.exists():
                continue
            records.append(
                {
                    "image": {"bytes": img_path.read_bytes(), "path": img_path.name},
                    "photo_id": row["photo_id"],
                    "page_id": row["page_id"],
                    "source_file": row["source_file"],
                    "page_number": int(row["page_number"]),
                    "bbox_xyxy": [float(x) for x in row["bbox_xyxy"]],
                    "score": float(row["score"]),
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "page_width": int(row["page_width"]),
                    "page_height": int(row["page_height"]),
                    "publication": row.get("publication", ""),
                    "issue_date": row.get("issue_date", ""),
                    "issue_number": row.get("issue_number", ""),
                    "source_url": row.get("source_url", ""),
                    "institution": row.get("institution", "Biblioteca Nacional del Perú"),
                    "rights": row.get("rights", "Public Domain Mark 1.0"),
                    "detector_model": row.get("detector_model", ""),
                    "caption": row.get("caption", row.get("caption_candidate", "")),
                    "curation_label": row.get("curation_label", "keep"),
                    "layout_tags": list(row.get("layout_tags", [])),
                }
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Empaqueta los recortes de `bnp-extract` como Hugging Face Dataset en Parquet."
    )
    parser.add_argument("--input", required=True, type=Path, help="Carpeta generada por `bnp-extract`.")
    parser.add_argument("--output", required=True, type=Path, help="Carpeta destino para el dataset Parquet.")
    parser.add_argument("--push-to-hub", default=None, help="Repo ID en Hugging Face (ej. usuario/bnp-photos).")
    parser.add_argument("--private", action="store_true", help="Crear el dataset como privado al subir al Hub.")
    args = parser.parse_args()

    records = load_records(args.input)
    if not records:
        raise SystemExit("No hay fotografías válidas para exportar.")

    features = Features(
        {
            "image": HFImage(),
            "photo_id": Value("string"),
            "page_id": Value("string"),
            "source_file": Value("string"),
            "page_number": Value("int32"),
            "bbox_xyxy": Sequence(Value("float32")),
            "score": Value("float32"),
            "width": Value("int32"),
            "height": Value("int32"),
            "page_width": Value("int32"),
            "page_height": Value("int32"),
            "publication": Value("string"),
            "issue_date": Value("string"),
            "issue_number": Value("string"),
            "source_url": Value("string"),
            "institution": Value("string"),
            "rights": Value("string"),
            "detector_model": Value("string"),
            "caption": Value("string"),
            "curation_label": Value("string"),
            "layout_tags": Sequence(Value("string")),
        }
    )

    ds = Dataset.from_list(records, features=features)
    args.output.mkdir(parents=True, exist_ok=True)
    parquet_path = args.output / "train-00000-of-00001.parquet"
    ds.to_parquet(str(parquet_path))
    print(f"Dataset exportado localmente: {parquet_path} ({len(ds)} fotografías)")

    if args.push_to_hub:
        ds.push_to_hub(args.push_to_hub, private=args.private)
        print(f"Dataset subido a Hugging Face Hub: https://huggingface.co/datasets/{args.push_to_hub}")


if __name__ == "__main__":
    main()
