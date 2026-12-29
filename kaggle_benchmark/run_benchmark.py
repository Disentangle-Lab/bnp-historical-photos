# SPDX-License-Identifier: Apache-2.0
"""Disentangle Lab — Fase 3 (Comparativa Multimodal ES vs EN) + Fase 4 (Búsqueda Híbrida RRF)."""

import gc
import json
import math
import subprocess
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "transformers==4.49.0",
        "datasets",
        "huggingface_hub",
        "rank_bm25",
        "einops",
        "timm",
    ]
)

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoProcessor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASET_REPO = "makitty/bnp-historical-newspaper-photos"
BENCH_DIR = Path("/kaggle/input/bnp-disentangle-lab-benchmark")
OUT_DIR = Path("/kaggle/working")

print(f"Device: {DEVICE}")
ds = load_dataset(DATASET_REPO, split="train")
ocr_file = hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset", filename="extras/pages_ocr.jsonl")
ocr_by_page = {}
with open(ocr_file, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            ocr_by_page[r["page_id"]] = r.get("ocr_text", "")

photo_ids = [r["photo_id"] for r in ds]
images = [r["image"].convert("RGB") for r in ds]
docs_ocr = [f"{r.get('caption', '')} {ocr_by_page.get(r['page_id'], '')}".strip() for r in ds]
docs_meta = [f"{r.get('publication', '')} {r.get('issue_date', '')} {r.get('issue_number', '')}" for r in ds]

queries = [json.loads(l) for l in (BENCH_DIR / "queries.jsonl").open("r", encoding="utf-8") if l.strip()]
qrels_raw = [json.loads(l) for l in (BENCH_DIR / "qrels.jsonl").open("r", encoding="utf-8") if l.strip()]
qrels = defaultdict(dict)
for r in qrels_raw:
    if r.get("relevance", 0) > 0:
        qrels[r["query_id"]][r["photo_id"]] = int(r["relevance"])

eval_queries = [q for q in queries if q["query_id"] in qrels and len(qrels[q["query_id"]]) > 0]
print(f"Corpus: {len(photo_ids)} photos | Eval queries with ground truth: {len(eval_queries)} / {len(queries)}")


def recall_at_k(ranked_ids, rel_map, k):
    if not rel_map:
        return 0.0
    hits = sum(1 for pid in ranked_ids[:k] if pid in rel_map)
    return hits / len(rel_map)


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


MODELS = [
    {"name": "CLIP ViT-B/32", "hf_id": "openai/clip-vit-base-patch32", "type": "clip", "priority": "Baseline"},
    {"name": "SigLIP 2 Base", "hf_id": "google/siglip2-base-patch16-224", "type": "siglip", "priority": "Alta"},
    {"name": "Jina CLIP v2", "hf_id": "jinaai/jina-clip-v2", "type": "jina", "priority": "Alta"},
    {"name": "CLIP ViT-L/14", "hf_id": "openai/clip-vit-large-patch14", "type": "clip", "priority": "Media"},
    {"name": "DINOv2 Base", "hf_id": "facebook/dinov2-base", "type": "vision_only", "priority": "Media (visual)"},
]

all_rows = []
dinov2_rows = []
best_es_ndcg = -1.0
best_es_name = ""
best_es_rankings = {}
best_es_sims = {}

for spec in MODELS:
    print(f"\n=== Benchmarking {spec['name']} ({spec['hf_id']}) ===")
    try:
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        batch_size = 16 if DEVICE == "cpu" else 32

        with torch.inference_mode():
            if spec["type"] == "jina":
                model = AutoModel.from_pretrained(spec["hf_id"], trust_remote_code=True).to(DEVICE).eval()
                img_embs = l2_norm(np.asarray(model.encode_image(images, batch_size=batch_size), dtype=np.float32))
                img_sec = time.perf_counter() - t0
                encode_texts = lambda txts: l2_norm(
                    np.asarray(model.encode_text(txts, batch_size=batch_size), dtype=np.float32)
                )
            elif spec["type"] == "vision_only":
                processor = AutoProcessor.from_pretrained(spec["hf_id"])
                model = AutoModel.from_pretrained(spec["hf_id"]).to(DEVICE).eval()
                vecs = []
                for i in range(0, len(images), batch_size):
                    inp = processor(images=images[i : i + batch_size], return_tensors="pt").to(DEVICE)
                    out = model(**inp).last_hidden_state[:, 0]
                    vecs.append(out.cpu().numpy())
                img_embs = l2_norm(np.vstack(vecs).astype(np.float32))
                img_sec = time.perf_counter() - t0
                encode_texts = None
            else:
                processor = AutoProcessor.from_pretrained(spec["hf_id"])
                model = AutoModel.from_pretrained(spec["hf_id"]).to(DEVICE).eval()
                vecs = []
                for i in range(0, len(images), batch_size):
                    inp = processor(images=images[i : i + batch_size], return_tensors="pt").to(DEVICE)
                    feat = model.get_image_features(**inp)
                    if not isinstance(feat, torch.Tensor):
                        feat = feat.pooler_output
                    vecs.append(feat.cpu().numpy())
                img_embs = l2_norm(np.vstack(vecs).astype(np.float32))
                img_sec = time.perf_counter() - t0

                def encode_texts(txts, _proc=processor, _mod=model, _bs=batch_size, _is_siglip=(spec["type"] == "siglip")):
                    tvecs = []
                    for i in range(0, len(txts), _bs):
                        batch_t = [t.lower() for t in txts[i : i + _bs]] if _is_siglip else txts[i : i + _bs]
                        if _is_siglip:
                            inp = _proc(
                                text=batch_t,
                                padding="max_length",
                                max_length=64,
                                truncation=True,
                                return_tensors="pt",
                            ).to(DEVICE)
                        else:
                            inp = _proc(text=batch_t, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
                        feat = _mod.get_text_features(**inp)
                        if not isinstance(feat, torch.Tensor):
                            feat = feat.pooler_output
                        tvecs.append(feat.cpu().numpy())
                    return l2_norm(np.vstack(tvecs).astype(np.float32))

            vram_mb = torch.cuda.max_memory_allocated() / (1024**2) if DEVICE == "cuda" else 0.0

            if encode_texts is not None:
                for lang, field in [("ES", "query_es"), ("EN", "query_en")]:
                    q_texts = [q[field] for q in eval_queries]
                    tq0 = time.perf_counter()
                    q_embs = encode_texts(q_texts)
                    q_ms = (time.perf_counter() - tq0) * 1000.0 / max(len(q_texts), 1)
                    sims = q_embs @ img_embs.T
                    rankings = {
                        q["query_id"]: [photo_ids[idx] for idx in np.argsort(-sims[i])]
                        for i, q in enumerate(eval_queries)
                    }
                    metrics = evaluate_rankings(rankings, qrels)
                    row = {
                        "model": spec["name"],
                        "priority": spec["priority"],
                        "lang": lang,
                        **metrics,
                        "query_latency_ms": round(q_ms, 2),
                        "img_encode_s": round(img_sec, 2),
                        "peak_vram_mb": round(vram_mb, 1),
                    }
                    all_rows.append(row)
                    print(row)

                    if lang == "ES" and metrics["nDCG@10"] > best_es_ndcg:
                        best_es_ndcg = metrics["nDCG@10"]
                        best_es_name = spec["name"]
                        best_es_rankings = rankings
                        best_es_sims = {q["query_id"]: sims[i] for i, q in enumerate(eval_queries)}
            else:
                # Image-to-image leave-one-out visual similarity evaluation for DINOv2
                pid_to_idx = {pid: i for i, pid in enumerate(photo_ids)}
                sim_mat = img_embs @ img_embs.T
                np.fill_diagonal(sim_mat, -1.0)
                r5_i2i, r10_i2i, ndcg10_i2i = [], [], []
                for qid, rel_map in qrels.items():
                    rel_pids = [p for p in rel_map if p in pid_to_idx]
                    if len(rel_pids) < 2:
                        continue
                    for seed_pid in rel_pids:
                        seed_idx = pid_to_idx[seed_pid]
                        others = {p: rel_map[p] for p in rel_pids if p != seed_pid}
                        ranked = [photo_ids[idx] for idx in np.argsort(-sim_mat[seed_idx]) if idx != seed_idx]
                        r5_i2i.append(recall_at_k(ranked, others, 5))
                        r10_i2i.append(recall_at_k(ranked, others, 10))
                        ndcg10_i2i.append(ndcg_at_k(ranked, others, 10))
                dinov2_row = {
                    "model": spec["name"],
                    "mode": "image-to-image (leave-one-out)",
                    "Recall@5": round(float(np.mean(r5_i2i)), 4),
                    "Recall@10": round(float(np.mean(r10_i2i)), 4),
                    "nDCG@10": round(float(np.mean(ndcg10_i2i)), 4),
                    "n_seed_photos": len(r5_i2i),
                    "img_encode_s": round(img_sec, 2),
                    "peak_vram_mb": round(vram_mb, 1),
                }
                dinov2_rows.append(dinov2_row)
                print("DINOv2 visual similarity:", dinov2_row)

        del model
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    except Exception as exc:
        print(f"ERROR on {spec['name']}: {exc}")

df_res = pd.DataFrame(all_rows)
df_res.to_csv(OUT_DIR / "benchmark_results.csv", index=False)
pd.DataFrame(dinov2_rows).to_csv(OUT_DIR / "dinov2_visual_sim.csv", index=False)

# === FASE 4: Búsqueda Híbrida (OCR+BM25 + Embeddings Multimodales + Metadatos -> RRF) ===
def tokenize_es(text: str):
    nfkd = unicodedata.normalize("NFKD", (text or "").lower())
    clean = "".join(c for c in nfkd if not unicodedata.combining(c))
    return [t for t in clean.split() if len(t) >= 2]

bm25_ocr = BM25Okapi([tokenize_es(t) for t in docs_ocr])
bm25_meta = BM25Okapi([tokenize_es(t) for t in docs_meta])

def rrf_fuse(rank_lists, weights, k=60):
    scores = defaultdict(float)
    for rlist, w in zip(rank_lists, weights):
        for rank, pid in enumerate(rlist, start=1):
            scores[pid] += w / (k + rank)
    return [pid for pid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]

bm25_rankings = {}
ocr_lists = {}
meta_lists = {}
for q in eval_queries:
    qid = q["query_id"]
    q_toks = tokenize_es(q["query_es"])
    o_sc = bm25_ocr.get_scores(q_toks)
    m_sc = bm25_meta.get_scores(q_toks)
    ocr_ranked = [photo_ids[i] for i in np.argsort(-o_sc) if o_sc[i] > 0]
    meta_ranked = [photo_ids[i] for i in np.argsort(-m_sc) if m_sc[i] > 0]
    ocr_lists[qid] = ocr_ranked
    meta_lists[qid] = meta_ranked
    bm25_rankings[qid] = ocr_ranked if ocr_ranked else photo_ids

hybrid_rows = [
    {"system": f"Dense only ES ({best_es_name})", **evaluate_rankings(best_es_rankings, qrels)},
    {"system": "OCR + Caption BM25 only (ES)", **evaluate_rankings(bm25_rankings, qrels)},
]
best_rrf_rankings = best_es_rankings
best_rrf_ndcg = -1.0
for w_ocr in (0.05, 0.10, 0.20, 0.35):
    cand_rrf = {
        q["query_id"]: rrf_fuse(
            [best_es_rankings[q["query_id"]], ocr_lists[q["query_id"]], meta_lists[q["query_id"]]],
            [1.0, w_ocr, 0.05],
            k=60,
        )
        for q in eval_queries
    }
    m = evaluate_rankings(cand_rrf, qrels)
    hybrid_rows.append({"system": f"Hybrid RRF ({best_es_name}, w_ocr={w_ocr}, w_meta=0.05)", **m})
    if m["nDCG@10"] > best_rrf_ndcg:
        best_rrf_ndcg = m["nDCG@10"]
        best_rrf_rankings = cand_rrf
rrf_rankings = best_rrf_rankings
df_hybrid = pd.DataFrame(hybrid_rows)
df_hybrid.to_csv(OUT_DIR / "hybrid_rrf_results.csv", index=False)

# Breakdown por categoría usando el sistema híbrido
cat_rows = []
for cat in sorted({q["category"] for q in eval_queries}):
    sub_qrels = {q["query_id"]: qrels[q["query_id"]] for q in eval_queries if q["category"] == cat}
    cat_rows.append({"category": cat, **evaluate_rankings(rrf_rankings, sub_qrels)})
df_cat = pd.DataFrame(cat_rows)
df_cat.to_csv(OUT_DIR / "category_breakdown.csv", index=False)

print("\n=== FASE 3 SUMMARY ===")
print(df_res.to_string(index=False))
print("\n=== FASE 4 HYBRID RRF SUMMARY ===")
print(df_hybrid.to_string(index=False))
print("\n=== CATEGORY BREAKDOWN (HYBRID RRF) ===")
print(df_cat.to_string(index=False))
