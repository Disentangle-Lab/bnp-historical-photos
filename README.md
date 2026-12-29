# BNP Historical Newspaper Photos — Disentangle Lab

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Pipeline reproducible de **Historical Document Layout Analysis** y **recuperación multimodal bilingüe (ES/EN)** sobre prensa histórica peruana (1917–1935) de la **Biblioteca Nacional del Perú (BNP Digital)**, desarrollado en **Disentangle Lab** (Maria Contreras).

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

## Benchmark Multimodal de Disentangle Lab (4 modelos texto→imagen + DINOv2)

Evaluación sobre **88 consultas evaluadas** con relevancia graduada verificada visualmente (de 100 consultas definidas en `benchmark/queries.jsonl`; 12 sin coincidencias reales en estos 6 ejemplares quedan excluidas del promedio, ver [benchmark/README.md](benchmark/README.md)):

| Modelo | Prioridad | Idioma | Recall@5 | Recall@10 | nDCG@10 | Brecha ES − EN | Latencia CPU (ms/q) |
|---|---|---|---:|---:|---:|---:|---:|
| **Jina CLIP v2** *(mejor nDCG en ES)* | Alta | ES | **0.5216** | 0.6714 | **0.6536** | +0.0338 | 282.65 |
| **Jina CLIP v2** | Alta | EN | 0.5043 | 0.6384 | 0.6198 | — | 235.24 |
| **CLIP ViT-B/32** *(mejor en EN y Recall@10 ES)* | Baseline | ES | 0.4964 | **0.6857** | 0.5873 | −0.2258 | 15.56 |
| **CLIP ViT-B/32** | Baseline | EN | **0.6939** | **0.8086** | **0.8131** | — | 10.81 |
| **SigLIP 2 Base** | Alta | ES | 0.4272 | 0.6026 | 0.5841 | −0.0667 | 98.92 |
| **SigLIP 2 Base** | Alta | EN | 0.4985 | 0.6572 | 0.6508 | — | 99.75 |
| **CLIP ViT-L/14** | Media | ES | 0.4123 | 0.5836 | 0.5321 | −0.0655 | 36.90 |
| **CLIP ViT-L/14** | Media | EN | 0.4327 | 0.6079 | 0.5976 | — | 25.12 |
| **DINOv2 Base** *(imagen→imagen, 504 semillas)* | Media | Visual | 0.2021 | 0.2936 | 0.3647 | — | — |

*(Las negritas en la tabla principal destacan el mejor valor por columna dentro de cada idioma: ES y EN).*

### Ablación de Búsqueda Híbrida (Fase 4: `Jina CLIP v2` + OCR/Caption BM25 + Metadatos → RRF)

| Sistema (Español, 88 consultas) | Recall@5 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|
| Dense only ES (`Jina CLIP v2`) | **0.5216** | 0.6714 | **0.6536** |
| OCR + Caption BM25 only (ES) | 0.1002 | 0.1571 | 0.1346 |
| Hybrid RRF (`w_ocr=0.05`, `w_meta=0.05`) | 0.5054 | 0.6855 | 0.6429 |
| Hybrid RRF (`w_ocr=0.10`, `w_meta=0.05`) | 0.4895 | 0.6817 | 0.6241 |
| Hybrid RRF (`w_ocr=0.20`, `w_meta=0.05`) | 0.4827 | 0.6626 | 0.5928 |

### Hallazgos clave
1. **Español vs. Inglés:** **`Jina CLIP v2`** lidera en **español** por `nDCG@10` (`0.6536`) y `Recall@5` (`0.5216`), revirtiendo la brecha ES−EN (`+0.0338`). Sin embargo, en **inglés** el modelo más rápido y ligero (**`CLIP ViT-B/32`**, `10.8 ms/q`) domina ampliamente (`nDCG@10 = 0.8131` frente a `0.6198` de Jina CLIP v2) y conserva el mayor `Recall@10` en español (`0.6857`).
2. **Preprocesamiento crítico en SigLIP 2:** requiere `padding="max_length", max_length=64` y texto en minúsculas; sin ello su desempeño colapsa (`0.0286` → `0.5841` en ES tras corregir el preprocesamiento).
3. **Compromiso (tradeoff) en RRF híbrido:** agregar `OCR + Caption BM25` con peso bajo (`w_ocr=0.05`) mejora marginalmente `Recall@10` sobre `Jina CLIP v2` puro (`0.6714 → 0.6855`, aún ligeramente por debajo de `0.6857` de `CLIP ViT-B/32`), a costa de una caída en `Recall@5` (`0.5216 → 0.5054`) y `nDCG@10` (`0.6536 → 0.6429`). Pesos mayores de OCR (`≥ 0.20`) degradan consultas puramente visuales cuyas palabras no figuran en el OCR.
4. **Categorías más desafiantes (exploratorio):** Vestimenta (`nDCG@10 = 0.5081`), Eventos históricos (`0.5600`) y Escenas complejas (`0.5706`), frente a Deportes (`0.9065`) y Transporte (`0.7616`).

### Limitaciones
- **Tamaño muestral por categoría (`n = 8` a `15` consultas):** las diferencias entre categorías son exploratorias y no son estadísticamente concluyentes.
- **Ground truth con un solo anotador:** la verificación de relevancia (`qrels.jsonl`) fue realizada por un solo anotador / revisión asistida, sin medición de acuerdo inter-anotador.
- **Sesgo de pooling:** el pool inicial de candidatos utilizó `CLIP ViT-B/32` (ES + EN) junto con OCR/pies de foto, lo que puede favorecer parcialmente a `CLIP ViT-B/32` en las métricas absolutas.

---

## Cómo reproducir desde los PDFs de la BNP

Los PDFs originales (~205 MB en total) no se versionan en Git. Para reproducir el pipeline completo:

1. Descarga los 6 PDFs en **Public Domain Mark 1.0** desde los enlaces de **BNP Digital** listados en la tabla superior (y en [data/manifest.csv](data/manifest.csv)) y guárdalos en `data/raw/` respetando la columna `filename` de `data/manifest.csv`.
2. Instala dependencias y ejecuta el pipeline:

```powershell
uv sync
uv run bnp-extract --input data/raw --output outputs/full_pilot --manifest data/manifest.csv --save-annotated
uv run bnp-index --input outputs/full_pilot
uv run bnp-export --input outputs/full_pilot --output outputs/hf_dataset_full
uv run bnp-app --data-dir outputs/full_pilot
uv run bnp-annotate --data-dir outputs/full_pilot --benchmark-dir benchmark --port 7862
```

3. Ejecutar pruebas unitarias:

```powershell
uv run pytest
```

## Estructura del repositorio

- `src/bnp_photos/` — extracción RF-DETR ONNX (`detector.py`, `extract.py`), indexación CLIP (`index_embeddings.py`), validación `v0.2` (`validate_v02.py`, `review_v02.py`), posprocesamiento OBB/OpenCV (`postprocess_layout.py`), anotador de benchmark (`annotate_benchmark.py`) y app Gradio local (`app.py`).
- `benchmark/` — 100 consultas bilingües (`queries.jsonl`), ground truth verificado para 88 consultas (`qrels.jsonl`) y resultados consolidados (`results/`).
- `kaggle_sam2/`, `kaggle_benchmark/`, `kaggle_siglip2/` — scripts reproducibles para Kaggle API.
- `notebooks/disentangle_lab_multimodal_benchmark.ipynb` — notebook de referencia para Fases 3, 4 y SAM 2.
- `hf_static_space/` — explorador web estático (`index.html`) publicado en Hugging Face Spaces.
- `tests/` — pruebas unitarias de guardrails, rectificación OBB e integridad del benchmark.

## Citación

Si utilizas este código, dataset o benchmark, por favor cita usando [CITATION.cff](CITATION.cff):

```bibtex
@software{contreras2026bnp_historical_photos,
  author       = {Contreras, Maria},
  title        = {BNP Historical Newspaper Photos: Layout Analysis \& Bilingual Multimodal Retrieval Benchmark},
  year         = {2026},
  version      = {0.2.0},
  publisher    = {Disentangle Lab},
  license      = {Apache-2.0},
  url          = {https://github.com/Disentangle-Lab/bnp-historical-photos}
}
```

## Licencia

- Código, scripts, notebooks y benchmark: **Apache License 2.0** (ver [LICENSE](LICENSE) y [NOTICE](NOTICE)).
- Fotografías históricas originales: **Public Domain Mark 1.0** vía **Biblioteca Nacional del Perú (BNP Digital)**.
