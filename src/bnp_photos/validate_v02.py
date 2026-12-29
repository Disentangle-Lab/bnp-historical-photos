# SPDX-License-Identifier: Apache-2.0
"""Fase 1 (v0.2): Auditoría automática de duplicados, solapamientos, falsos positivos y pies de foto."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium


def _iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def _extract_caption_for_box(
    page: pdfium.PdfPage,
    bbox_xyxy: list[float],
    page_w_px: int,
    page_h_px: int,
) -> str:
    """Extrae texto ubicado inmediatamente debajo del bbox de la foto en el PDF."""
    pdf_w, pdf_h = page.get_size()
    sx = pdf_w / max(page_w_px, 1)
    sy = pdf_h / max(page_h_px, 1)

    # Convertir bbox de píxeles (origen arriba-izquierda) a coordenadas PDF (origen abajo-izquierda)
    x1_pdf = max(0.0, bbox_xyxy[0] * sx - 12.0)
    x2_pdf = min(pdf_w, bbox_xyxy[2] * sx + 12.0)
    photo_bottom_pdf = pdf_h - bbox_xyxy[3] * sy

    # Banda de 65 pt (~2.3 cm) debajo de la fotografía para capturar el pie de foto
    band_top = min(pdf_h, photo_bottom_pdf + 8.0)
    band_bottom = max(0.0, photo_bottom_pdf - 65.0)
    if band_top <= band_bottom:
        return ""

    textpage = page.get_textpage()
    try:
        raw = textpage.get_text_bounded(left=x1_pdf, bottom=band_bottom, right=x2_pdf, top=band_top)
    except Exception:
        raw = ""
    finally:
        textpage.close()

    cleaned = re.sub(r"\s+", " ", (raw or "")).strip()
    return cleaned[:400]


def main() -> None:
    parser = argparse.ArgumentParser(description="Audita el dataset actual y extrae pies de foto candidatos.")
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/full_pilot"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--dup-threshold", type=float, default=0.96, help="Similitud CLIP para casi-duplicados.")
    parser.add_argument("--low-conf", type=float, default=0.60, help="Umbral para marcar revisión prioritaria.")
    args = parser.parse_args()

    meta_path = args.data_dir / "crops_metadata.jsonl"
    emb_path = args.data_dir / "clip_embeddings.npz"

    records: list[dict] = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    npz = np.load(emb_path, allow_pickle=True)
    emb_by_id = {str(pid): np.asarray(vec, dtype=np.float32) for pid, vec in zip(npz["photo_ids"], npz["embeddings"])}

    # 1. Casi-duplicados vía similitud coseno CLIP
    ordered_ids = [r["photo_id"] for r in records if r["photo_id"] in emb_by_id]
    mat = np.vstack([emb_by_id[pid] for pid in ordered_ids])
    sim_mat = mat @ mat.T
    np.fill_diagonal(sim_mat, -1.0)

    near_dups: dict[str, list[tuple[str, float]]] = defaultdict(list)
    dup_pairs: list[dict] = []
    n = len(ordered_ids)
    for i in range(n):
        for j in range(i + 1, n):
            sc = float(sim_mat[i, j])
            if sc >= args.dup_threshold:
                a, b = ordered_ids[i], ordered_ids[j]
                near_dups[a].append((b, sc))
                near_dups[b].append((a, sc))
                dup_pairs.append({"photo_a": a, "photo_b": b, "clip_sim": round(sc, 4)})

    # 2. Cajas solapadas en la misma página (posibles recortes duplicados/cortados)
    by_page: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_page[r["page_id"]].append(r)

    overlap_flags: dict[str, list[str]] = defaultdict(list)
    for page_id, page_recs in by_page.items():
        for i in range(len(page_recs)):
            for j in range(i + 1, len(page_recs)):
                iou = _iou(page_recs[i]["bbox_xyxy"], page_recs[j]["bbox_xyxy"])
                if iou >= 0.25:
                    overlap_flags[page_recs[i]["photo_id"]].append(
                        f"overlap({page_recs[j]['photo_id']}, IoU={iou:.2f})"
                    )
                    overlap_flags[page_recs[j]["photo_id"]].append(
                        f"overlap({page_recs[i]['photo_id']}, IoU={iou:.2f})"
                    )

    # 3. Extracción geométrica de pies de foto desde los PDFs originales
    by_pdf: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_pdf[r["source_file"]].append(r)

    captions: dict[str, str] = {}
    for source_file, pdf_recs in by_pdf.items():
        pdf_path = args.raw_dir / source_file
        if not pdf_path.exists():
            continue
        pdf = pdfium.PdfDocument(str(pdf_path))
        try:
            by_pnum: dict[int, list[dict]] = defaultdict(list)
            for r in pdf_recs:
                by_pnum[int(r["page_number"])].append(r)
            for pnum, precs in by_pnum.items():
                if 1 <= pnum <= len(pdf):
                    page = pdf[pnum - 1]
                    try:
                        for r in precs:
                            captions[r["photo_id"]] = _extract_caption_for_box(
                                page, r["bbox_xyxy"], int(r["page_width"]), int(r["page_height"])
                            )
                    finally:
                        page.close()
        finally:
            pdf.close()

    # 4. Consolidar reporte de auditoría y enriquecer metadatos para revisión v0.2
    audit_rows: list[dict] = []
    counts = defaultdict(int)
    for r in records:
        pid = r["photo_id"]
        flags: list[str] = []
        if r["score"] < args.low_conf:
            flags.append(f"low_conf({r['score']:.2f})")
            counts["low_conf"] += 1
        if pid in near_dups:
            flags.append(f"near_dup({len(near_dups[pid])})")
            counts["near_dup"] += 1
        if pid in overlap_flags:
            flags.extend(overlap_flags[pid])
            counts["overlap"] += 1
        aspect = max(r["width"] / max(r["height"], 1), r["height"] / max(r["width"], 1))
        if aspect >= 4.0:
            flags.append(f"extreme_aspect({aspect:.1f})")
            counts["extreme_aspect"] += 1

        cap = captions.get(pid, "")
        if cap:
            counts["with_caption"] += 1

        enriched = dict(r)
        enriched["caption_candidate"] = cap
        enriched["audit_flags"] = flags
        enriched["review_status"] = "needs_review" if flags else "auto_ok"
        audit_rows.append(enriched)

    audit_path = args.data_dir / "v02_audit.jsonl"
    with audit_path.open("w", encoding="utf-8") as f:
        for row in audit_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "total_photos": len(audit_rows),
        "auto_ok": sum(1 for x in audit_rows if x["review_status"] == "auto_ok"),
        "needs_review": sum(1 for x in audit_rows if x["review_status"] == "needs_review"),
        "low_conf_lt_0_60": counts["low_conf"],
        "near_dup_photos": counts["near_dup"],
        "near_dup_pairs": len(dup_pairs),
        "overlap_photos": counts["overlap"],
        "extreme_aspect_photos": counts["extreme_aspect"],
        "with_caption_candidate": counts["with_caption"],
        "dup_pairs": dup_pairs[:25],
    }
    summary_path = args.data_dir / "v02_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
