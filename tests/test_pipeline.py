# SPDX-License-Identifier: Apache-2.0
"""Pruebas unitarias para guardrails de detección, rectificación OBB e integridad del benchmark."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from bnp_photos.detector import apply_photo_guardrails
from bnp_photos.postprocess_layout import detect_obb_and_rectify

ROOT = Path(__file__).resolve().parent.parent


def test_apply_photo_guardrails_nms_and_filters():
    boxes = [
        (100.0, 100.0, 400.0, 400.0, 0.85),  # valid photo
        (105.0, 105.0, 398.0, 398.0, 0.72),  # duplicate overlapping box -> suppressed by NMS
        (10.0, 10.0, 18.0, 18.0, 0.90),      # too small -> filtered
        (500.0, 500.0, 700.0, 700.0, 0.30),  # below threshold -> filtered
    ]
    kept = apply_photo_guardrails(boxes, page_w=1000, page_h=1500, score_thresh=0.45)
    assert len(kept) == 1
    assert kept[0].score == 0.85


def test_obb_rectify_tilted_rectangle():
    canvas = np.full((300, 300, 3), 245, dtype=np.uint8)
    pts = cv2.boxPoints(((150, 150), (140, 100), 15.0)).astype(np.int32)
    cv2.fillPoly(canvas, [pts], (40, 40, 40))
    out, info = detect_obb_and_rectify(Image.fromarray(canvas))
    assert out is not None
    assert info["status"] == "rectified"
    assert 13.0 <= abs(info["angle_deg"]) <= 17.0


def test_obb_skips_upright_oval_portrait():
    canvas = np.full((320, 240, 3), 245, dtype=np.uint8)
    cv2.ellipse(canvas, (120, 160), (90, 130), 0, 0, 360, (50, 50, 50), -1)
    out, info = detect_obb_and_rectify(Image.fromarray(canvas))
    assert out is None
    assert info["status"] in ("already_straight", "low_rectangularity")


def test_benchmark_and_manifest_integrity():
    queries_path = ROOT / "benchmark" / "queries.jsonl"
    qrels_path = ROOT / "benchmark" / "qrels.jsonl"
    manifest_path = ROOT / "data" / "manifest.csv"

    queries = [json.loads(l) for l in queries_path.open("r", encoding="utf-8") if l.strip()]
    qrels = [json.loads(l) for l in qrels_path.open("r", encoding="utf-8") if l.strip()]
    qids = {q["query_id"] for q in queries}

    assert len(queries) == 100
    assert len({r["query_id"] for r in qrels}) == 88
    assert all(r["query_id"] in qids for r in qrels)
    assert all(r["relevance"] in (1, 2) for r in qrels)

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert all(r["rights"] == "Public Domain Mark 1.0" for r in rows)
