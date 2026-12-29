# SPDX-License-Identifier: Apache-2.0
"""Detector ONNX de fotografías en periódicos históricos basado en RF-DETR-Medium.

Adaptado de `small-models-for-glam/historic-newspaper-photo-detector-rfdetr`
(Daniel van Strien, licencia Apache-2.0) para mantener una única sesión ONNX
en memoria durante corridas por lotes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None

DEFAULT_REPO = "small-models-for-glam/historic-newspaper-photo-detector-rfdetr"
DEFAULT_ONNX = "onnx/rfdetr-medium.onnx"


@dataclass(frozen=True)
class Detection:
    """Una fotografía detectada sobre una página escaneada."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def box_xyxy(self) -> list[float]:
        return [round(self.x1, 1), round(self.y1, 1), round(self.x2, 1), round(self.y2, 1)]

    def crop(self, image: Image.Image, padding_px: int = 0) -> Image.Image:
        """Recorta la detección de `image` respetando los límites de la página."""
        w, h = image.size
        left = max(0, int(round(self.x1)) - padding_px)
        top = max(0, int(round(self.y1)) - padding_px)
        right = min(w, int(round(self.x2)) + padding_px)
        bottom = min(h, int(round(self.y2)) + padding_px)
        return image.crop((left, top, right, bottom))


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


def apply_photo_guardrails(
    boxes_xyxy_scores: list[tuple[float, float, float, float, float]],
    page_w: int,
    page_h: int,
    image: Image.Image | None = None,
    *,
    score_thresh: float = 0.45,
    nms_iou: float = 0.60,
    container_ioa: float = 0.85,
    min_side_px: float = 16.0,
    min_area_frac: float = 0.0004,
    max_aspect: float = 12.0,
    full_page_area_frac: float = 0.85,
    full_page_min_conf: float = 0.80,
    blank_area_frac: float = 0.65,
    blank_max_conf: float = 0.65,
    blank_white_frac: float = 0.96,
    max_dets: int = 40,
) -> list[Detection]:
    """Post-procesamiento determinista: NMS + supresión jerárquica + filtros de ruido."""
    page_area = max(float(page_w * page_h), 1.0)
    gray_arr = None
    clean: list[tuple[float, float, float, float, float]] = []

    for b in boxes_xyxy_scores:
        x1 = max(0.0, min(float(page_w), float(b[0])))
        y1 = max(0.0, min(float(page_h), float(b[1])))
        x2 = max(0.0, min(float(page_w), float(b[2])))
        y2 = max(0.0, min(float(page_h), float(b[3])))
        sc = float(b[4])
        if sc < score_thresh:
            continue
        bw, bh = x2 - x1, y2 - y1
        if bw < min_side_px or bh < min_side_px:
            continue
        area_frac = (bw * bh) / page_area
        if area_frac < min_area_frac:
            continue
        if max(bw / max(bh, 1e-3), bh / max(bw, 1e-3)) > max_aspect:
            continue
        if area_frac > full_page_area_frac and sc < full_page_min_conf:
            continue
        if image is not None and area_frac > blank_area_frac and sc < blank_max_conf:
            if gray_arr is None:
                gray_arr = np.asarray(image.convert("L"), dtype=np.uint8)
            ih, iw = gray_arr.shape
            ix1, iy1 = max(0, int(x1 * iw / page_w)), max(0, int(y1 * ih / page_h))
            ix2, iy2 = min(iw, int(x2 * iw / page_w)), min(ih, int(y2 * ih / page_h))
            patch = gray_arr[iy1:iy2, ix1:ix2]
            if patch.size > 0 and float((patch >= 230).mean()) >= blank_white_frac:
                continue
        clean.append((x1, y1, x2, y2, sc))

    if len(clean) <= 1:
        return [Detection(*b) for b in clean]

    clean.sort(key=lambda x: -x[4])
    arr = np.array([[b[0], b[1], b[2], b[3]] for b in clean], dtype=np.float32)
    kept: list[tuple[float, float, float, float, float]] = []
    sup = np.zeros(len(clean), dtype=bool)
    for i in range(len(clean)):
        if sup[i]:
            continue
        kept.append(clean[i])
        if i + 1 < len(clean):
            sup[i + 1 :] |= _iou_matrix(arr[i : i + 1], arr[i + 1 :])[0] >= nms_iou

    if len(kept) <= 1:
        return [Detection(*b) for b in kept[:max_dets]]

    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in kept]
    drop = [False] * len(kept)
    for i, bi in enumerate(kept):
        ai = areas[i]
        inner_count = 0
        for j, bj in enumerate(kept):
            if i == j or areas[j] >= ai * 0.92:
                continue
            inter = max(0.0, min(bi[2], bj[2]) - max(bi[0], bj[0])) * max(
                0.0, min(bi[3], bj[3]) - max(bi[1], bj[1])
            )
            if inter / max(areas[j], 1e-6) >= container_ioa:
                if bj[4] >= bi[4] - 0.15:
                    inner_count += 1
                if (inter / max(ai, 1e-6)) >= 0.80 and bj[4] >= bi[4] - 0.05:
                    drop[i] = True
                    break
        if inner_count >= 2:
            drop[i] = True

    return [Detection(*b) for b, d in zip(kept, drop) if not d][:max_dets]


def resolve_onnx_path(onnx_path: str, repo_id: str) -> str:
    p = Path(onnx_path)
    if p.exists():
        return str(p)
    return hf_hub_download(repo_id=repo_id, filename=onnx_path)


class PhotoDetector:
    """Wrapper reutilizable sobre ONNX Runtime para detectar fotografías en lotes."""

    def __init__(
        self,
        repo_id: str = DEFAULT_REPO,
        onnx_path: str = DEFAULT_ONNX,
        img_size: int = 896,
        normalize: bool = True,
        providers: list[str] | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.onnx_path = resolve_onnx_path(onnx_path, repo_id)
        self.img_size = img_size
        self.normalize = normalize

        if providers is None:
            available = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
            if not providers:
                providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(self.onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def predict(self, image: Image.Image, threshold: float = 0.45) -> list[Detection]:
        rgb = image.convert("RGB")
        im_r = rgb.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(im_r, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        if self.normalize:
            arr = (arr - self._mean) / self._std

        outs = self.session.run(None, {self.input_name: arr})
        if outs[0].shape[-1] == 4:
            ob, ol = outs[0], outs[1]
        else:
            ol, ob = outs[0], outs[1]

        probs = 1.0 / (1.0 + np.exp(-ol[0]))
        scores = probs.max(axis=-1) if probs.ndim == 2 else probs
        mask = scores >= max(0.05, threshold * 0.5)

        cx = ob[0][mask, 0] * rgb.width
        cy = ob[0][mask, 1] * rgb.height
        bw = ob[0][mask, 2] * rgb.width
        bh = ob[0][mask, 3] * rgb.height

        raw = [
            (float(x1), float(y1), float(x2), float(y2), float(sc))
            for x1, y1, x2, y2, sc in zip(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, scores[mask])
        ]
        return apply_photo_guardrails(raw, rgb.width, rgb.height, image=rgb, score_thresh=threshold)


def draw_detections(image: Image.Image, detections: list[Detection]) -> Image.Image:
    """Devuelve una copia anotada de la página para inspección visual."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    for det in detections:
        draw.rectangle([det.x1, det.y1, det.x2, det.y2], outline=(220, 70, 20), width=4)
        draw.text((det.x1 + 6, max(0, det.y1 - 18)), f"photo {det.score:.2f}", fill=(220, 70, 20))
    return annotated
