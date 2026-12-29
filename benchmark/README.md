# Disentangle Lab — Benchmark de Recuperación Multimodal en Prensa Histórica Peruana

Licencia: **Apache License 2.0**

## Estructura del benchmark (100 consultas ES + EN)

| Categoría | Consultas |
|---|---:|
| Personas | 15 |
| Arquitectura | 15 |
| Vestimenta | 15 |
| Transporte | 10 |
| Eventos históricos | 15 |
| Vida cotidiana | 10 |
| Deportes | 10 |
| Escenas complejas | 10 |
| **Total** | **100** |

## Archivos

- `queries.template.jsonl`: 100 consultas semilla bilingües (`query_id`, `category`, `query_es`, `query_en`).
- `qrels.jsonl` (a completar durante la anotación sobre `v0.2`): pares `{"query_id": "q001", "photo_id": "...", "relevance": 2}` (`0` = irrelevante, `1` = parcialmente relevante, `2` = muy relevante).
- `../notebooks/disentangle_lab_multimodal_benchmark.ipynb`: notebook listo para **Kaggle (GPU)** que compara:
  1. `CLIP ViT-B/32` (Baseline)
  2. `SigLIP 2` (Alta)
  3. `Jina CLIP v2` (Alta)
  4. `CLIP ViT-L/14` (Media)
  5. `DINOv2` (Media, similitud visual imagen-a-imagen)
  - Métricas: `Recall@5`, `Recall@10`, `nDCG@10`, latencia (ms/query), VRAM pico (MB), brecha **ES vs EN**, y fusión híbrida **OCR+BM25 + Embeddings multimodales + Metadatos → Reciprocal Rank Fusion (RRF) + Reranking**.
