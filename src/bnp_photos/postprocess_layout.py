# SPDX-License-Identifier: Apache-2.0
"""Posprocesamiento de composición editorial (Historical Document Layout Analysis).

Etapa posterior a RF-DETR y previa a embeddings multimodales:
1. Fotografías inclinadas (`rotated_photo`): detección de OBB con OpenCV (`minAreaRect`)
   y rectificación geométrica conservando siempre el recorte original y el rectificado.
2. Fotografías superpuestas/insertadas (`overlapping_photo`, `inset_photo`): registro de
   relaciones espaciales (`overlaps_with`, `contains_photo_ids`) y punto de extensión para
   segmentación por instancias con SAM 2 en GPU (Kaggle).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Ordena 4 vértices como [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_obb_and_rectify(
    image: Image.Image,
    *,
    min_angle_deg: float = 2.0,
    max_angle_deg: float = 35.0,
    min_fill_ratio: float = 0.88,
) -> tuple[Image.Image | None, dict]:
    """Detecta un Oriented Bounding Box (OBB) y rectifica si la inclinación es segura.

    Nota: `min_fill_ratio=0.88` evita rotar retratos ovalados/medallones (cuya razón de
    llenado es ~pi/4 ≈ 0.785) y exige contornos claramente rectangulares.
    Devuelve `(rectified_pil_or_None, info_dict)`. Nunca modifica la imagen original.
    """
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Estimar fondo (papel claro) usando percentiles en los bordes del recorte
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    paper_thresh = max(140, int(np.percentile(border, 40)) - 12)

    # Máscara de contenido fotográfico (píxeles más oscuros que el papel)
    mask = (gray < paper_thresh).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, {"status": "no_contour"}

    largest = max(contours, key=cv2.contourArea)
    contour_area = float(cv2.contourArea(largest))
    if contour_area < 0.15 * (w * h):
        return None, {"status": "contour_too_small", "area_frac": round(contour_area / max(w * h, 1), 3)}

    rect = cv2.minAreaRect(largest)
    (_, _), (rw, rh), raw_angle = rect
    if rw < 16 or rh < 16:
        return None, {"status": "degenerate_obb"}

    # Normalizar ángulo a [-45, 45] grados
    angle = float(raw_angle)
    if angle < -45.0:
        angle += 90.0
    elif angle > 45.0:
        angle -= 90.0

    fill_ratio = contour_area / max(float(rw * rh), 1.0)
    box_pts = cv2.boxPoints(rect).astype(np.float32)
    ordered = _order_quad_points(box_pts)

    info = {
        "angle_deg": round(angle, 2),
        "fill_ratio": round(fill_ratio, 3),
        "obb_corners": [[round(float(x), 1), round(float(y), 1)] for x, y in ordered],
    }

    if abs(angle) < min_angle_deg:
        info["status"] = "already_straight"
        return None, info
    if abs(angle) > max_angle_deg:
        info["status"] = "angle_out_of_range"
        return None, info
    if fill_ratio < min_fill_ratio:
        info["status"] = "low_rectangularity"
        return None, info

    dst_w = int(round(max(np.linalg.norm(ordered[1] - ordered[0]), np.linalg.norm(ordered[2] - ordered[3]))))
    dst_h = int(round(max(np.linalg.norm(ordered[3] - ordered[0]), np.linalg.norm(ordered[2] - ordered[1]))))
    if dst_w < 16 or dst_h < 16:
        info["status"] = "invalid_warp_size"
        return None, info

    dst = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(rgb, M, (dst_w, dst_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    info["status"] = "rectified"
    return Image.fromarray(warped), info


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Posprocesamiento OBB + OpenCV para fotografías inclinadas y relaciones de superposición."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/full_pilot"))
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="JSONL de entrada (por defecto usa crops_metadata_v02.jsonl si existe, si no v02_audit.jsonl).",
    )
    parser.add_argument(
        "--only-tagged",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rectificar solo fotos etiquetadas como `rotated_photo` (default: True; usa --no-only-tagged para todas).",
    )
    parser.add_argument("--min-angle", type=float, default=2.0)
    parser.add_argument("--max-angle", type=float, default=35.0)
    args = parser.parse_args()

    meta_path = args.metadata
    if meta_path is None:
        v02 = args.data_dir / "crops_metadata_v02.jsonl"
        meta_path = v02 if v02.exists() else (args.data_dir / "v02_audit.jsonl")

    if not meta_path.exists():
        raise SystemExit(f"No se encontró {meta_path}.")

    records: list[dict] = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    # Calcular relaciones espaciales en la misma página (overlapping_photo / inset_photo)
    by_page: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_page[r["page_id"]].append(r)

    relations: dict[str, list[dict]] = defaultdict(list)
    for _, precs in by_page.items():
        for i in range(len(precs)):
            for j in range(i + 1, len(precs)):
                iou = _iou(precs[i]["bbox_xyxy"], precs[j]["bbox_xyxy"])
                if iou >= 0.05:
                    relations[precs[i]["photo_id"]].append({"other_photo_id": precs[j]["photo_id"], "iou": round(iou, 3)})
                    relations[precs[j]["photo_id"]].append({"other_photo_id": precs[i]["photo_id"], "iou": round(iou, 3)})

    rect_dir = args.data_dir / "crops_rectified"
    rect_dir.mkdir(parents=True, exist_ok=True)

    rectified_count = 0
    processed_rows: list[dict] = []

    for r in records:
        row = dict(r)
        pid = row["photo_id"]
        tags = set(row.get("layout_tags", []))
        row["spatial_relations"] = relations.get(pid, [])
        row["rectified_file_name"] = ""
        row["rectification_info"] = {}

        should_rectify = ("rotated_photo" in tags) if args.only_tagged else True
        img_path = args.data_dir / row["file_name"]
        if should_rectify and img_path.exists():
            with Image.open(img_path) as im:
                rect_im, info = detect_obb_and_rectify(
                    im, min_angle_deg=args.min_angle, max_angle_deg=args.max_angle
                )
            row["rectification_info"] = info
            if rect_im is not None:
                rel = Path("crops_rectified") / f"{pid}_rectified.jpg"
                rect_im.save(args.data_dir / rel, quality=92)
                row["rectified_file_name"] = rel.as_posix()
                rectified_count += 1

        processed_rows.append(row)

    out_path = args.data_dir / "crops_metadata_v02_rectified.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in processed_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Posprocesamiento completo: {len(processed_rows)} fotos analizadas, "
        f"{rectified_count} rectificadas en {rect_dir}.\n"
        f"Metadatos guardados en {out_path}"
    )


if __name__ == "__main__":
    main()
