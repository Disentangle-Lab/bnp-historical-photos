# SPDX-License-Identifier: Apache-2.0
"""Kaggle GPU kernel: Posprocesamiento SAM 2.1 sobre fotos etiquetadas de BNP v0.2."""

import json
import subprocess
import sys
from pathlib import Path

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.53.0", "datasets", "huggingface_hub"]
)

import cv2
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import Sam2Model, Sam2Processor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASET_REPO = "makitty/bnp-historical-newspaper-photos"
SAM2_MODEL_ID = "facebook/sam2.1-hiera-small"
OUT_DIR = Path("/kaggle/working/sam2_outputs")
CMP_DIR = Path("/kaggle/working/sam2_compare")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CMP_DIR.mkdir(parents=True, exist_ok=True)

print(f"Device: {DEVICE} | Loading {DATASET_REPO}...")
ds = load_dataset(DATASET_REPO, split="train")
v02_file = hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset", filename="extras/crops_metadata_v02.jsonl")
v02_rows = [json.loads(l) for l in open(v02_file, "r", encoding="utf-8") if l.strip()]
v02_by_id = {r["photo_id"]: r for r in v02_rows}
img_by_id = {r["photo_id"]: r["image"].convert("RGB") for r in ds}

target_ids = [
    r["photo_id"]
    for r in v02_rows
    if "rotated_photo" in r.get("layout_tags", [])
]
print(f"Target rotated_photo items for SAM 2 v2: {len(target_ids)}")


def order_quad(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)
    rect[0], rect[2] = pts[np.argmin(s)], pts[np.argmax(s)]
    rect[1], rect[3] = pts[np.argmin(d)], pts[np.argmax(d)]
    return rect


def rectify_from_mask(rgb: np.ndarray, mask: np.ndarray, min_angle: float = 2.0, max_angle: float = 40.0, min_fill: float = 0.60):
    m = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, {"status": "no_contour"}
    cnt = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    area = float(cv2.contourArea(hull))
    rect = cv2.minAreaRect(hull)
    (_, _), (rw, rh), angle = rect
    if rw < 16 or rh < 16:
        return None, {"status": "degenerate_obb"}
    if angle < -45.0:
        angle += 90.0
    elif angle > 45.0:
        angle -= 90.0
    fill = area / max(float(rw * rh), 1.0)
    info = {"angle_deg": round(float(angle), 2), "fill_ratio": round(fill, 3)}
    if abs(angle) < min_angle or abs(angle) > max_angle or fill < min_fill:
        info["status"] = "skipped_guardrail"
        return None, info
    ordered = order_quad(cv2.boxPoints(rect).astype(np.float32))
    w = int(round(max(np.linalg.norm(ordered[1] - ordered[0]), np.linalg.norm(ordered[2] - ordered[3]))))
    h = int(round(max(np.linalg.norm(ordered[3] - ordered[0]), np.linalg.norm(ordered[2] - ordered[1]))))
    if w < 16 or h < 16:
        info["status"] = "invalid_size"
        return None, info
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    warped = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(ordered, dst), (w, h), flags=cv2.INTER_CUBIC)
    info["status"] = "rectified"
    return Image.fromarray(warped), info


def save_compare(orig: Image.Image, mask: np.ndarray, rect_im: Image.Image | None, out_path: Path):
    h_target = 360
    def resize_h(im: Image.Image) -> Image.Image:
        w = max(1, int(round(im.width * h_target / max(im.height, 1))))
        return im.resize((w, h_target), Image.Resampling.LANCZOS)

    orig_r = resize_h(orig)
    rgb_arr = np.asarray(orig).copy()
    m_bool = mask > 0
    overlay = rgb_arr.copy()
    overlay[m_bool] = (0.65 * rgb_arr[m_bool] + 0.35 * np.array([220, 70, 20])).astype(np.uint8)
    ov_r = resize_h(Image.fromarray(overlay))

    panels = [orig_r, ov_r]
    if rect_im is not None:
        panels.append(resize_h(rect_im))
    total_w = sum(p.width for p in panels) + 12 * (len(panels) - 1)
    canvas = Image.new("RGB", (total_w, h_target), (245, 242, 235))
    x = 0
    for p in panels:
        canvas.paste(p, (x, 0))
        x += p.width + 12
    canvas.save(out_path, quality=88)


sam_proc = Sam2Processor.from_pretrained(SAM2_MODEL_ID)
sam_model = Sam2Model.from_pretrained(SAM2_MODEL_ID).to(DEVICE).eval()

logs = []
with torch.inference_mode():
    for pid in target_ids:
        im = img_by_id.get(pid)
        if im is None:
            continue
        w, h = im.size
        box = [[[w * 0.05, h * 0.05, w * 0.95, h * 0.95]]]
        inputs = sam_proc(images=im, input_boxes=box, return_tensors="pt").to(DEVICE)
        outputs = sam_model(**inputs, multimask_output=True)
        masks = sam_proc.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0][0].numpy()
        scores = outputs.iou_scores.cpu().numpy()[0][0]
        best_idx = int(np.argmax(scores))
        rgb = np.asarray(im)

        meta = v02_by_id.get(pid, {})
        tags = sorted(meta.get("layout_tags", []))
        rect_im, info = rectify_from_mask(rgb, masks[best_idx])
        if rect_im is not None:
            rect_im.save(OUT_DIR / f"{pid}_sam2_rectified.jpg", quality=92)

        save_compare(im, masks[best_idx], rect_im, CMP_DIR / f"{pid}_compare.jpg")

        scales_saved = 0
        if set(tags) & {"overlapping_photo", "inset_photo"}:
            for k_idx, m in enumerate(masks):
                ys, xs = np.where(m > 0)
                if len(xs) > 100 and len(ys) > 100:
                    sub = im.crop((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
                    sub.save(OUT_DIR / f"{pid}_sam2_scale{k_idx}.jpg", quality=92)
                    scales_saved += 1

        logs.append(
            {
                "photo_id": pid,
                "curation_label": meta.get("curation_label", ""),
                "layout_tags": ",".join(tags),
                "sam2_best_iou": round(float(scores[best_idx]), 3),
                "scales_saved": scales_saved,
                **info,
            }
        )

df = pd.DataFrame(logs)
df.to_csv("/kaggle/working/sam2_summary.csv", index=False)
Path("/kaggle/working/sam2_summary.json").write_text(json.dumps(logs, indent=2, ensure_ascii=False), encoding="utf-8")
print("DONE! Summary:")
print(df["status"].value_counts().to_dict() if not df.empty else "empty")
print(df.head(20).to_string(index=False))
