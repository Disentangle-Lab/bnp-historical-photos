# SPDX-License-Identifier: Apache-2.0
"""CLI `bnp-extract`: extrae fotografías desde PDFs o imágenes de prensa histórica de la BNP."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Iterator

import pypdfium2 as pdfium
from PIL import Image
from tqdm import tqdm

from bnp_photos.detector import DEFAULT_ONNX, DEFAULT_REPO, PhotoDetector, draw_detections

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_")
    return slug or "doc"


def load_manifest(manifest_path: Path | None) -> dict[str, dict[str, str]]:
    """Carga metadatos de procedencia indexados por nombre de archivo (`filename`)."""
    if manifest_path is None or not manifest_path.exists():
        return {}
    rows: dict[str, dict[str, str]] = {}
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            fname = (row.get("filename") or "").strip()
            if fname:
                rows[fname] = {k: (v or "").strip() for k, v in row.items()}
    return rows


def iter_input_pages(
    input_path: Path,
    *,
    dpi: int = 150,
    max_pages: int | None = None,
) -> Iterator[tuple[str, str, int, Image.Image, str]]:
    """Itera páginas como `(source_filename, page_id, page_number, pil_image, page_text)`."""
    files = [input_path] if input_path.is_file() else sorted(p for p in input_path.rglob("*") if p.is_file())
    scale = dpi / 72.0

    for path in files:
        suffix = path.suffix.lower()
        doc_slug = _slugify(path.stem)

        if suffix == ".pdf":
            pdf = pdfium.PdfDocument(str(path))
            try:
                total = len(pdf) if max_pages is None else min(len(pdf), max_pages)
                for idx in range(total):
                    page = pdf[idx]
                    try:
                        bitmap = page.render(scale=scale)
                        pil_img = bitmap.to_pil().convert("RGB")
                        try:
                            textpage = page.get_textpage()
                            page_text = textpage.get_text_bounded().strip()
                            textpage.close()
                        except Exception:
                            page_text = ""
                        page_num = idx + 1
                        page_id = f"{doc_slug}_p{page_num:04d}"
                        yield path.name, page_id, page_num, pil_img, page_text
                    finally:
                        page.close()
            finally:
                pdf.close()

        elif suffix in IMAGE_EXTENSIONS:
            with Image.open(path) as img:
                pil_img = img.convert("RGB")
            yield path.name, doc_slug, 1, pil_img, ""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extrae fotografías históricas de prensa BNP usando RF-DETR-Medium (ONNX)."
    )
    parser.add_argument("--input", required=True, type=Path, help="Carpeta o archivo PDF/imagen de entrada.")
    parser.add_argument("--output", required=True, type=Path, help="Carpeta de salida para recortes y metadatos.")
    parser.add_argument("--manifest", type=Path, default=None, help="CSV opcional con procedencia (BNP Digital).")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Repositorio HF del detector ONNX.")
    parser.add_argument("--onnx", default=DEFAULT_ONNX, help="Ruta local o archivo ONNX dentro de --repo.")
    parser.add_argument("--threshold", type=float, default=0.45, help="Umbral de confianza (default: 0.45).")
    parser.add_argument("--dpi", type=int, default=150, help="DPI al renderizar PDFs (default: 150).")
    parser.add_argument("--padding", type=int, default=4, help="Margen extra en píxeles al recortar (default: 4).")
    parser.add_argument("--max-pages", type=int, default=None, help="Límite de páginas por PDF (útil para piloto).")
    parser.add_argument("--save-annotated", action="store_true", help="Guarda páginas anotadas para revisión visual.")
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"No existe la ruta de entrada: {args.input}")

    crops_dir = args.output / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir = args.output / "annotated"
    if args.save_annotated:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(args.manifest)
    detector = PhotoDetector(repo_id=args.repo, onnx_path=args.onnx)

    crops_meta_path = args.output / "crops_metadata.jsonl"
    pages_ocr_path = args.output / "pages_ocr.jsonl"

    total_pages = 0
    total_photos = 0

    with (
        crops_meta_path.open("w", encoding="utf-8") as meta_f,
        pages_ocr_path.open("w", encoding="utf-8") as ocr_f,
    ):
        for source_file, page_id, page_num, pil_img, page_text in tqdm(
            iter_input_pages(args.input, dpi=args.dpi, max_pages=args.max_pages),
            desc="Procesando páginas",
            unit="pág",
        ):
            total_pages += 1
            meta = manifest.get(source_file, {})
            dets = detector.predict(pil_img, threshold=args.threshold)

            ocr_record = {
                "page_id": page_id,
                "source_file": source_file,
                "page_number": page_num,
                "page_width": pil_img.width,
                "page_height": pil_img.height,
                "num_photos": len(dets),
                "publication": meta.get("publication", ""),
                "issue_date": meta.get("issue_date", ""),
                "issue_number": meta.get("issue_number", ""),
                "source_url": meta.get("source_url", ""),
                "institution": meta.get("institution", "Biblioteca Nacional del Perú"),
                "rights": meta.get("rights", "Public Domain Mark 1.0"),
                "ocr_text": page_text,
            }
            ocr_f.write(json.dumps(ocr_record, ensure_ascii=False) + "\n")

            if args.save_annotated and dets:
                draw_detections(pil_img, dets).save(annotated_dir / f"{page_id}.jpg", quality=88)

            for idx, det in enumerate(dets, start=1):
                photo_id = f"{page_id}_photo{idx:02d}"
                crop_rel = Path("crops") / f"{photo_id}.jpg"
                crop_img = det.crop(pil_img, padding_px=args.padding)
                crop_img.save(args.output / crop_rel, quality=92)
                total_photos += 1

                crop_record = {
                    "photo_id": photo_id,
                    "page_id": page_id,
                    "file_name": crop_rel.as_posix(),
                    "source_file": source_file,
                    "page_number": page_num,
                    "bbox_xyxy": det.box_xyxy,
                    "score": round(det.score, 4),
                    "width": crop_img.width,
                    "height": crop_img.height,
                    "page_width": pil_img.width,
                    "page_height": pil_img.height,
                    "publication": meta.get("publication", ""),
                    "issue_date": meta.get("issue_date", ""),
                    "issue_number": meta.get("issue_number", ""),
                    "source_url": meta.get("source_url", ""),
                    "institution": meta.get("institution", "Biblioteca Nacional del Perú"),
                    "rights": meta.get("rights", "Public Domain Mark 1.0"),
                    "detector_model": args.repo,
                }
                meta_f.write(json.dumps(crop_record, ensure_ascii=False) + "\n")

    print(
        f"Listo: {total_pages} páginas procesadas, {total_photos} fotografías extraídas.\n"
        f"- Recortes: {crops_dir}\n"
        f"- Metadatos: {crops_meta_path}\n"
        f"- OCR/Páginas: {pages_ocr_path}"
    )


if __name__ == "__main__":
    main()
