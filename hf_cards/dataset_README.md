---
license: apache-2.0
language:
  - es
tags:
  - cultural-heritage
  - glam
  - historical-newspapers
  - peru
  - bnp
  - photographs
  - rf-detr
  - sam2
  - multimodal-retrieval
  - public-domain
pretty_name: BNP Historical Newspaper Photographs (Peru) — v0.2
size_categories:
  - n<1K
---

# BNP Historical Newspaper Photographs (Peru) — v0.2 (Disentangle Lab)

A visually audited dataset (**v0.2**) of **376 public-domain photographs** extracted from historical Peruvian illustrated periodicals (1917–1935) digitized by the **Biblioteca Nacional del Perú (BNP Digital)**, built at **Disentangle Lab** (Maria Contreras) and inspired by Daniel van Strien's [`biglam/europeana-newspaper-photographs`](https://huggingface.co/datasets/biglam/europeana-newspaper-photographs).

- **GitHub Repository (Apache-2.0):** <https://github.com/Disentangle-Lab/bnp-historical-photos>
- **Interactive Explorer Space:** <https://huggingface.co/spaces/makitty/bnp-historical-newspaper-photos-search>
- **Photo Detector Used:** [`small-models-for-glam/historic-newspaper-photo-detector-rfdetr`](https://huggingface.co/small-models-for-glam/historic-newspaper-photo-detector-rfdetr) (RF-DETR-Medium ONNX, Apache-2.0)

## What's Included in v0.2

- **100% visual audit:** 12 false positives / duplicates removed (`376` clean photographs retained).
- **247 / 376** photographs enriched with Spanish captions (`caption`), plus full-page OCR text for **312 / 321 pages** in `extras/pages_ocr.jsonl` joined via `page_id`.
- **Historical Document Layout Analysis tags (`layout_tags`):** `overlapping_photo` (22), `inset_photo` (11), `rotated_photo` (9).
- **SAM 2.1 (`facebook/sam2.1-hiera-small`) geometric rectification:** 5 verified tilted photographs straightened and integrated while preserving all pre-rectification originals in `extras/originals/` and side-by-side panels in `extras/sam2_compare/`.
- **Disentangle Lab Bilingual Retrieval Benchmark (`benchmark/`):** 100 ES/EN queries defined across 8 categories (`queries.jsonl`), **88 visually verified queries** with relevant photos (`qrels.jsonl`, 510 relevant pairs; 12 zero-hit queries excluded from metric averages), and evaluation results for 4 text-to-image models + DINOv2 (`benchmark/results/`).

## Sources Included (Public Domain Mark 1.0)

| Publication | Date / Issue | Pages | Validated Photos | Source | Rights |
|---|---|---:|---:|---|---|
| *Revista de actualidades : semanario ilustrado* | 1917-12-22 (N° 26) | 40 | 22 | [BNP Digital](https://bibliotecadigital.bnp.gob.pe/items/5e70ff08-0a8a-4c04-ae86-f6adfe0d90af) | Public Domain Mark 1.0 |
| *Variedades : revista semanal ilustrada* | 1918-03-16 (Año 14 N° 524) | 26 | 44 | [BNP Digital](https://bibliotecadigital.bnp.gob.pe/items/052e96be-4dfd-437a-8841-87433313578b) | Public Domain Mark 1.0 |
| *Mundial : revista semanal ilustrada* | 1921-09-30 (Año 2 N° 72) | 40 | 70 | [BNP Digital](https://bibliotecadigital.bnp.gob.pe/items/f9455834-49a7-4dda-b876-9a922529ba0d) | Public Domain Mark 1.0 |
| *Variedades : revista semanal ilustrada* | 1930-10-01 (Año 26 N° 1178) | 66 | 68 | [BNP Digital](https://bibliotecadigital.bnp.gob.pe/items/daa7b404-3924-41ec-b16b-c807026f5cab) | Public Domain Mark 1.0 |
| *Social : la revista elegante* | 1932-12-24 (Año 2 N° 44) | 64 | 55 | [BNP Digital](https://bibliotecadigital.bnp.gob.pe/items/6aed2332-9209-4c91-877f-cef0567a4dfa) | Public Domain Mark 1.0 |
| *Prisma : revista ilustrada, de artes, letras, etc.* | 1935-12 (Ed. Francisco Bolognesi) | 85 | 117 | [BNP Digital](https://bibliotecadigital.bnp.gob.pe/items/66b42bdb-d0ec-4348-91e0-15600dee7d41) | Public Domain Mark 1.0 |

## Multimodal Retrieval Benchmark (88 Evaluated Queries · 4 Text→Image Models + DINOv2)

| Model | Lang | Recall@5 | Recall@10 | nDCG@10 | ES − EN Gap |
|---|---|---:|---:|---:|---:|
| **Jina CLIP v2** | ES | **0.5216** | 0.6714 | **0.6536** | +0.0338 |
| **Jina CLIP v2** | EN | 0.5043 | 0.6384 | 0.6198 | — |
| **CLIP ViT-B/32** | ES | 0.4964 | **0.6857** | 0.5873 | −0.2258 |
| **CLIP ViT-B/32** | EN | **0.6939** | **0.8086** | **0.8131** | — |
| **SigLIP 2 Base** | ES | 0.4272 | 0.6026 | 0.5841 | −0.0667 |
| **SigLIP 2 Base** | EN | 0.4985 | 0.6572 | 0.6508 | — |
| **CLIP ViT-L/14** | ES | 0.4123 | 0.5836 | 0.5321 | −0.0655 |
| **CLIP ViT-L/14** | EN | 0.4327 | 0.6079 | 0.5976 | — |
| **DINOv2 Base** *(image-to-image, 504 seeds)* | Visual | 0.2021 | 0.2936 | 0.3647 | — |

- **Language comparison:** `Jina CLIP v2` leads in Spanish `nDCG@10` (`0.6536`), whereas the faster `CLIP ViT-B/32` remains strongest in English (`nDCG@10 = 0.8131`) and Spanish `Recall@10` (`0.6857`).
- **Hybrid RRF tradeoff (`Jina CLIP v2` + OCR/Caption BM25 `w=0.05` + Metadata `w=0.05`):** marginally improves Spanish `Recall@10` over dense Jina CLIP v2 (`0.6714 → 0.6855`, still below `CLIP ViT-B/32`'s `0.6857`), at the cost of `Recall@5` (`0.5216 → 0.5054`) and `nDCG@10` (`0.6536 → 0.6429`).
- **Limitations:** Per-category slices (`n = 8`–`15`) are exploratory; ground truth is single-annotator / assisted; initial candidate pooling used `CLIP ViT-B/32` + OCR/captions, which introduces potential pooling bias favoring `CLIP ViT-B/32`.

## Licensing & Attribution

- **Source photographs:** Marked **Public Domain Mark 1.0** (`https://creativecommons.org/publicdomain/mark/1.0/deed.es`) on **Biblioteca Nacional del Perú — BNP Digital**.
- **Extraction pipeline, metadata, benchmark, and explorer:** **Apache License 2.0**.
- **Detector credits:** Daniel van Strien / `small-models-for-glam/historic-newspaper-photo-detector-rfdetr` (Apache-2.0).
