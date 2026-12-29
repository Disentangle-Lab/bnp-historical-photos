# Disentangle Lab — Benchmark de Recuperación Multimodal en Prensa Histórica Peruana

Licencia: **Apache License 2.0**

## Estructura del benchmark (100 consultas definidas · 88 evaluadas con ground truth)

El archivo `queries.jsonl` define **100 consultas bilingües (ES/EN)** en 8 categorías. Durante la verificación visual sobre el corpus `v0.2` (376 fotografías de 6 ejemplares de BNP Digital, 1917–1935), **88 consultas** presentaron al menos una fotografía relevante en el corpus (**510 pares relevantes**: `378` con `relevance=2` y `132` con `relevance=1`). Las **12 consultas restantes** sin coincidencias reales en estos 6 ejemplares quedaron vacías y se excluyen automáticamente del promedio de métricas.

| Categoría | Consultas definidas | Consultas evaluadas (`qrels > 0`) |
|---|---:|---:|
| Personas | 15 | 13 |
| Arquitectura | 15 | 13 |
| Vestimenta | 15 | 13 |
| Transporte | 10 | 8 |
| Eventos históricos | 15 | 15 |
| Vida cotidiana | 10 | 8 |
| Deportes | 10 | 8 |
| Escenas complejas | 10 | 10 |
| **Total** | **100** | **88** |

## Archivos

- `queries.jsonl`: 100 consultas bilingües (`query_id`, `category`, `query_es`, `query_en`).
- `qrels.jsonl`: ground truth graduado completo para las **88 consultas evaluadas** (`{"query_id": "q001", "photo_id": "...", "relevance": 2}`, donde `2` = muy relevante, `1` = parcialmente relevante, y ausente = `0`).
- `results/benchmark_results_all5.csv`: métricas de los **4 modelos texto→imagen** (`Jina CLIP v2`, `CLIP ViT-B/32`, `SigLIP 2 Base`, `CLIP ViT-L/14`) en ES y EN.
- `results/dinov2_visual_sim.csv`: evaluación de **DINOv2 Base** en similitud visual imagen→imagen (*leave-one-out* sobre 504 semillas).
- `results/hybrid_rrf_results.csv`: ablación de pesos RRF (`Jina CLIP v2` + OCR/Caption BM25 + Metadatos).
- `results/category_breakdown.csv`: desglose exploratorio por categoría.

## Limitaciones metodológicas

- **Tamaño por categoría (`n = 8` a `15`):** las diferencias entre categorías son exploratorias y no deben interpretarse como estadísticamente concluyentes.
- **Anotación única:** el ground truth fue construido por un solo anotador / revisión asistida, sin medición de acuerdo entre anotadores (*inter-annotator agreement*).
- **Sesgo de pooling:** el pool inicial de candidatos utilizó `CLIP ViT-B/32` (ES + EN) junto con OCR/pies de foto, lo que puede introducir un sesgo favorable hacia `CLIP ViT-B/32` frente a arquitecturas no presentes en el pool.
