# BNP Historical Newspaper Photos — Disentangle Lab

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Pipeline reproducible de **Historical Document Layout Analysis** y **recuperación multimodal en español** sobre prensa histórica peruana (1917–1935) de la **Biblioteca Nacional del Perú (BNP Digital)**, desarrollado en **Disentangle Lab** (Maria Contreras).

- **Dataset en Hugging Face (`v0.2`, 376 fotos validadas, Public Domain Mark 1.0):** <https://huggingface.co/datasets/makitty/bnp-historical-newspaper-photos>
- **Explorador interactivo (Static Space):** <https://huggingface.co/spaces/makitty/bnp-historical-newspaper-photos-search>
- **Detector base (Apache-2.0):** [`small-models-for-glam/historic-newspaper-photo-detector-rfdetr`](https://huggingface.co/small-models-for-glam/historic-newspaper-photo-detector-rfdetr)

---

## Resumen del corpus `v0.2` (BNP Digital · Public Domain Mark 1.0)

| Publicación | Fecha / Número | Páginas | Fotos validadas | Fuente BNP Digital |
|---|---|---:|---:|---|
| *Revista de actualidades* | 1917-12-22 (N° 26) | 40 | 22 | [Registro BNP](https://bibliotecadigital.bnp.gob.pe/items/5e70ff08-0a8a-4c04-ae86-f6adfe0d90af) |
| *Variedades* | 1918-03-16 (Año 14 N° 524) | 26 | 44 | [Registro BNP](https://bibliotecadigital.bnp.gob.pe/items/052e96be-4dfd-437a-8841-87433313578b) |
| *Mundial* | 1921-09-30 (Año 2 N° 72) | 40 | 70 | [Registro BNP](https://bibliotecadigital.bnp.gob.pe/items/f9455834-49a7-4dda-b876-9a922529ba0d) |
| *Variedades* | 1930-10-01 (Año 26 N° 1178) | 66 | 68 | [Registro BNP](https://bibliotecadigital.bnp.gob.pe/items/daa7b404-3924-41ec-b16b-c807026f5cab) |
| *Social : la revista elegante* | 1932-12-24 (Año 2 N° 44) | 64 | 55 | [Registro BNP](https://bibliotecadigital.bnp.gob.pe/items/6aed2332-9209-4c91-877f-cef0567a4dfa) |
| *Prisma* | 1935-12 (Ed. Francisco Bolognesi) | 85 | 117 | [Registro BNP](https://bibliotecadigital.bnp.gob.pe/items/66b42bdb-d0ec-4348-91e0-15600dee7d41) |
| **Total** | **1917–1935** | **321** | **376** | **Public Domain Mark 1.0** |

- **312 / 321 páginas** con texto OCR embebido (`page_id`) y **247 / 376 fotos** con pie de foto en español (`caption`).
- **Auditoría visual completa (100%):** 12 falsos positivos/duplicados eliminados; etiquetado de composición editorial histórica (`overlapping_photo`: 22, `inset_photo`: 11, `rotated_photo`: 9).
- **Posprocesamiento con SAM 2.1 (`facebook/sam2.1-hiera-small` + `cv2.convexHull`):** 5 fotografías inclinadas rectificadas e integradas preservando siempre los recortes originales en `extras/originals/`.

---

## Benchmark Multimodal de Disentangle Lab (88 consultas verificadas · ES vs EN)

Evaluación sobre 88 consultas bilingües con relevancia graduada verificada visualmente (`benchmark/queries.jsonl` + `benchmark/qrels.jsonl`, 510 pares relevantes en 8 categorías):

| Modelo | Prioridad | Idioma | Recall@5 | Recall@10 | nDCG@10 | Brecha ES − EN | Latencia CPU (ms/q) |
|---|---|---|---:|---:|---:|---:|---:|
| **Jina CLIP v2** | Alta | **ES** | **0.5216** | 0.6714 | **0.6536** | **+0.0338** | 282.65 |
| **Jina CLIP v2** | Alta | EN | 0.5043 | 0.6384 | 0.6198 | — | 235.24 |
| **CLIP ViT-B/32** | Baseline | ES | 0.4964 | **0.6857** | 0.5873 | −0.2258 | 15.56 |
| **CLIP ViT-B/32** | Baseline | EN | 0.6939 | 0.8086 | 0.8131 | — | 10.81 |
| **SigLIP 2 Base** | Alta | ES | 0.4272 | 0.6026 | 0.5841 | −0.0667 | 98.92 |
| **SigLIP 2 Base** | Alta | EN | 0.4985 | 0.6572 | 0.6508 | — | 99.75 |
| **CLIP ViT-L/14** | Media | ES | 0.4123 | 0.5836 | 0.5321 | −0.0655 | 36.90 |
| **CLIP ViT-L/14** | Media | EN | 0.4327 | 0.6079 | 0.5976 | — | 25.12 |
| **DINOv2 Base** *(imagen→imagen, 504 semillas)* | Media | Visual | 0.2021 | 0.2936 | 0.3647 | — | — |

### Búsqueda Híbrida (Fase 4: `Jina CLIP v2` + OCR/Caption BM25 + Metadatos → RRF)

| Sistema (Español, 88 consultas) | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|
| Dense only ES (`Jina CLIP v2`) | **0.5216** | 0.6714 | **0.6536** |
| OCR + Caption BM25 only (ES) | 0.1002 | 0.1571 | 0.1346 |
| **Hybrid RRF (`w_ocr=0.05`, `w_meta=0.05`)** | 0.5054 | **0.6855** | 0.6429 |
| Hybrid RRF (`w_ocr=0.10`, `w_meta=0.05`) | 0.4895 | 0.6817 | 0.6241 |
| Hybrid RRF (`w_ocr=0.20`, `w_meta=0.05`) | 0.4827 | 0.6626 | 0.5928 |

### Hallazgos clave
1. **`Jina CLIP v2` lidera en español (`nDCG@10 = 0.6536`)** y revierte la brecha lingüística ES−EN (`+3.4` pts frente al inglés), mientras `CLIP ViT-B/32` cae `−22.6` pts en español y `SigLIP 2 Base` cae `−6.7` pts.
2. **SigLIP 2 requiere `padding="max_length", max_length=64` y texto en minúsculas**: sin ello su rendimiento colapsa (`0.0286` → `0.5841` en ES tras corregir el preprocesamiento).
3. **RRF híbrido con peso OCR bajo (`w_ocr=0.05`) eleva `Recall@10` (`0.6714 → 0.6855`)**; pesos mayores diluyen consultas puramente visuales donde las palabras no aparecen en el OCR.
4. **Categorías más desafiantes:** Vestimenta (`nDCG@10 = 0.5081`), Eventos históricos (`0.5600`) y Escenas complejas (`0.5706`), frente a Deportes (`0.9065`) y Transporte (`0.7616`).

---

## Instalación y comandos (`uv`)

```powershell
uv sync
uv run bnp-extract --input data/raw --output outputs/pilot --manifest data/manifest.csv --save-annotated
uv run bnp-index --input outputs/pilot
uv run bnp-export --input outputs/pilot --output outputs/hf_dataset
uv run bnp-app --data-dir outputs/pilot
uv run bnp-annotate --data-dir outputs/pilot --benchmark-dir benchmark --port 7862
```

## Estructura del repositorio

- `src/bnp_photos/` — pipeline de extracción RF-DETR ONNX (`detector.py`, `extract.py`), indexación CLIP (`index_embeddings.py`), validación `v0.2` (`validate_v02.py`, `review_v02.py`), posprocesamiento OBB/OpenCV (`postprocess_layout.py`), anotador de benchmark (`annotate_benchmark.py`) y app Gradio (`app.py`).
- `benchmark/` — 100 consultas bilingües (`queries.jsonl`), ground truth verificado (`qrels.jsonl`) y resultados consolidados (`results/`).
- `kaggle_sam2/`, `kaggle_benchmark/`, `kaggle_siglip2/` — scripts reproducibles para Kaggle API.
- `notebooks/disentangle_lab_multimodal_benchmark.ipynb` — notebook completo de Fases 3, 4 y SAM 2.
- `hf_static_space/` — explorador web estático (`index.html`).

## Licencia

- Código, scripts, notebooks y benchmark: **Apache License 2.0** (ver [LICENSE](LICENSE)).
- Fotografías históricas originales: **Public Domain Mark 1.0** vía **Biblioteca Nacional del Perú (BNP Digital)**.
