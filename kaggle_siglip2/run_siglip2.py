# SPDX-License-Identifier: Apache-2.0
"""Disentangle Lab — Evaluación dedicada de SigLIP 2 Base (padding=max_length, max_length=64, lowercase)."""

import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.50.0", "datasets", "huggingface_hub"]
)

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModel, AutoProcessor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASET_REPO = "makitty/bnp-historical-newspaper-photos"
BENCH_DIR = next(Path("/kaggle/input").rglob("queries.jsonl")).parent
MODEL_ID = "google/siglip2-base-patch16-224"

print(f"Device: {DEVICE} | Model: {MODEL_ID}")
ds = load_dataset(DATASET_REPO, split="train")
photo_ids = [r["photo_id"] for r in ds]
images = [r["image"].convert("RGB") for r in ds]

queries = [json.loads(l) for l in (BENCH_DIR / "queries.jsonl").open("r", encoding="utf-8") if l.strip()]
qrels_raw = [json.loads(l) for l in (BENCH_DIR / "qrels.jsonl").open("r", encoding="utf-8") if l.strip()]
qrels = defaultdict(dict)
for r in qrels_raw:
    if r.get("relevance", 0) > 0:
        qrels[r["query_id"]][r["photo_id"]] = int(r["relevance"])

eval_queries = [q for q in queries if q["query_id"] in qrels and len(qrels[q["query_id"]]) > 0]


def recall_at_k(ranked_ids, rel_map, k):
    return sum(1 for pid in ranked_ids[:k] if pid in rel_map) / len(rel_map) if rel_map else 0.0


def ndcg_at_k(ranked_ids, rel_map, k):
    if not rel_map:
        return 0.0
    dcg = sum((2 ** rel_map.get(pid, 0) - 1) / math.log2(rank + 2) for rank, pid in enumerate(ranked_ids[:k]))
    ideal = sorted(rel_map.values(), reverse=True)[:k]
    idcg = sum((2 ** rel - 1) / math.log2(rank + 2) for rank, rel in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_rankings(rankings, qrels_map):
    r5, r10, ndcg10 = [], [], []
    for qid, rel_map in qrels_map.items():
        if qid not in rankings or not rel_map:
            continue
        ranked = rankings[qid]
        r5.append(recall_at_k(ranked, rel_map, 5))
        r10.append(recall_at_k(ranked, rel_map, 10))
        ndcg10.append(ndcg_at_k(ranked, rel_map, 10))
    return {
        "Recall@5": round(float(np.mean(r5)), 4),
        "Recall@10": round(float(np.mean(r10)), 4),
        "nDCG@10": round(float(np.mean(ndcg10)), 4),
        "n_queries": len(r5),
    }


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModel.from_pretrained(MODEL_ID).to(DEVICE).eval()

batch_size = 16 if DEVICE == "cpu" else 32
t0 = time.perf_counter()
vecs = []
with torch.inference_mode():
    for i in range(0, len(images), batch_size):
        inp = processor(images=images[i : i + batch_size], return_tensors="pt").to(DEVICE)
        feat = model.get_image_features(**inp)
        if not isinstance(feat, torch.Tensor):
            feat = feat.pooler_output
        vecs.append(feat.cpu().numpy())
    img_embs = l2_norm(np.vstack(vecs).astype(np.float32))
    img_sec = time.perf_counter() - t0

    rows = []
    for lang, field in [("ES", "query_es"), ("EN", "query_en")]:
        # SigLIP 2 official requirement: lowercase + padding="max_length" + max_length=64
        q_texts = [q[field].lower() for q in eval_queries]
        tq0 = time.perf_counter()
        tvecs = []
        for i in range(0, len(q_texts), batch_size):
            inp = processor(
                text=q_texts[i : i + batch_size],
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            ).to(DEVICE)
            feat = model.get_text_features(**inp)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
            tvecs.append(feat.cpu().numpy())
        q_embs = l2_norm(np.vstack(tvecs).astype(np.float32))
        q_ms = (time.perf_counter() - tq0) * 1000.0 / max(len(q_texts), 1)
        sims = q_embs @ img_embs.T
        rankings = {
            q["query_id"]: [photo_ids[idx] for idx in np.argsort(-sims[i])]
            for i, q in enumerate(eval_queries)
        }
        metrics = evaluate_rankings(rankings, qrels)
        row = {
            "model": "SigLIP 2 Base",
            "priority": "Alta",
            "lang": lang,
            **metrics,
            "query_latency_ms": round(q_ms, 2),
            "img_encode_s": round(img_sec, 2),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1) if DEVICE == "cuda" else 0.0,
        }
        rows.append(row)
        print(row)

df = pd.DataFrame(rows)
df.to_csv("/kaggle/working/siglip2_results.csv", index=False)
print(df.to_string(index=False))
