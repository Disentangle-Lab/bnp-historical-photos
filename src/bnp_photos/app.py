# SPDX-License-Identifier: Apache-2.0
"""App Gradio (`bnp-app`): buscador semántico visual + OCR para fotografías históricas BNP."""

from __future__ import annotations

import argparse
import json
import os
import unicodedata
from pathlib import Path

import gradio as gr
import numpy as np
from fastembed import TextEmbedding

from bnp_photos.index_embeddings import TEXT_MODEL


def _normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


class PhotoSearchIndex:
    """Índice en memoria que une recortes, embeddings CLIP y texto OCR por `page_id`."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        meta_path = data_dir / "crops_metadata.jsonl"
        emb_path = data_dir / "clip_embeddings.npz"
        ocr_path = data_dir / "pages_ocr.jsonl"

        if not meta_path.exists():
            raise FileNotFoundError(f"Falta {meta_path}. Ejecuta `bnp-extract` primero.")
        if not emb_path.exists():
            raise FileNotFoundError(f"Falta {emb_path}. Ejecuta `bnp-index` primero.")

        self.ocr_by_page: dict[str, str] = {}
        if ocr_path.exists():
            with ocr_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    self.ocr_by_page[row["page_id"]] = row.get("ocr_text", "")

        rows_by_id: dict[str, dict] = {}
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                row["abs_path"] = str(data_dir / row["file_name"])
                row["ocr_text"] = self.ocr_by_page.get(row["page_id"], "")
                row["ocr_norm"] = _normalize_text(row["ocr_text"])
                rows_by_id[row["photo_id"]] = row

        npz = np.load(emb_path, allow_pickle=True)
        photo_ids = [str(x) for x in npz["photo_ids"].tolist()]
        raw_embs = np.asarray(npz["embeddings"], dtype=np.float32)

        self.records: list[dict] = []
        keep_indices: list[int] = []
        for idx, pid in enumerate(photo_ids):
            rec = rows_by_id.get(pid)
            if rec is not None and Path(rec["abs_path"]).exists():
                self.records.append(rec)
                keep_indices.append(idx)

        self.embeddings = raw_embs[keep_indices]
        self.publications = sorted({r.get("publication", "") for r in self.records if r.get("publication")})
        text_model_name = str(npz["text_model"].item()) if "text_model" in npz else TEXT_MODEL
        self.text_model = TextEmbedding(model_name=text_model_name)

    def _embed_query(self, query: str) -> np.ndarray:
        vec = np.asarray(next(self.text_model.embed([query])), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-12)

    def search(
        self,
        query: str,
        *,
        mode: str = "Híbrida (visual + OCR)",
        publication: str = "Todas",
        min_det_score: float = 0.45,
        top_k: int = 24,
    ) -> list[tuple[dict, float]]:
        q = (query or "").strip()
        indices = [
            i
            for i, r in enumerate(self.records)
            if r["score"] >= min_det_score and (publication == "Todas" or r.get("publication") == publication)
        ]
        if not indices:
            return []

        if not q:
            ordered = sorted(indices, key=lambda i: self.records[i]["score"], reverse=True)[:top_k]
            return [(self.records[i], float(self.records[i]["score"])) for i in ordered]

        sub_embs = self.embeddings[indices]
        clip_scores = (sub_embs @ self._embed_query(q)).astype(np.float32)

        q_tokens = [tok for tok in _normalize_text(q).split() if len(tok) >= 2]
        ocr_scores = np.zeros(len(indices), dtype=np.float32)
        if q_tokens:
            for pos, rec_idx in enumerate(indices):
                ocr_norm = self.records[rec_idx]["ocr_norm"]
                if not ocr_norm:
                    continue
                hits = sum(1 for tok in q_tokens if tok in ocr_norm)
                if hits:
                    ocr_scores[pos] = hits / len(q_tokens)

        if mode == "Semántica visual (CLIP)":
            final_scores = clip_scores
        elif mode == "Texto OCR de página (español)":
            mask = ocr_scores > 0
            if not np.any(mask):
                return []
            filtered = [(indices[pos], float(ocr_scores[pos])) for pos in np.where(mask)[0]]
            filtered.sort(key=lambda x: x[1], reverse=True)
            return [(self.records[i], sc) for i, sc in filtered[:top_k]]
        else:
            final_scores = clip_scores + 0.35 * ocr_scores

        order = np.argsort(-final_scores)[:top_k]
        return [(self.records[indices[pos]], float(final_scores[pos])) for pos in order]


def _format_detail(rec: dict) -> str:
    url = rec.get("source_url", "")
    url_md = f"[Ver registro original en BNP Digital]({url})" if url else "Sin enlace registrado"
    ocr_preview = (rec.get("ocr_text") or "").strip()
    if len(ocr_preview) > 1200:
        ocr_preview = ocr_preview[:1200] + "…"
    ocr_block = ocr_preview if ocr_preview else "_Esta página no tiene texto OCR embebido._"
    return (
        f"### {rec.get('publication') or rec['source_file']}\n\n"
        f"- **Fecha / Número:** {rec.get('issue_date', 's/f')} · {rec.get('issue_number', '')}\n"
        f"- **Página:** {rec['page_number']} (`{rec['page_id']}`)\n"
        f"- **Confianza RF-DETR:** `{rec['score']:.2f}` · **Tamaño recorte:** {rec['width']}×{rec['height']} px\n"
        f"- **Derechos:** {rec.get('rights', 'Public Domain Mark 1.0')} · {rec.get('institution', 'BNP')}\n"
        f"- **Fuente:** {url_md}\n\n"
        f"#### Texto OCR de la página\n\n{ocr_block}"
    )


def build_demo(data_dir: Path) -> gr.Blocks:
    index = PhotoSearchIndex(data_dir)

    with gr.Blocks(title="BNP Historical Photos — Buscador Semántico") as demo:
        gr.Markdown(
            "# Fotografía Histórica en Prensa Peruana (BNP Digital)\n"
            f"Explora **{len(index.records)} fotografías** en **Public Domain Mark 1.0** extraídas con "
            "`RF-DETR-Medium` (Apache-2.0) desde archivos digitalizados de la **Biblioteca Nacional del Perú**.\n\n"
            "Usa consultas visuales en inglés para CLIP (p. ej. `women playing volleyball`, `military portrait`, "
            "`crowd`, `historic building`) o términos en español sobre el texto OCR de cada página "
            "(p. ej. `Bolognesi`, `Stadium Nacional`, `Raimondi`, `Iquique`)."
        )

        with gr.Row():
            query_box = gr.Textbox(
                label="Búsqueda",
                placeholder="Ej: women playing volleyball | military portrait | Bolognesi | Stadium Nacional",
                scale=4,
            )
            mode_dd = gr.Dropdown(
                choices=["Híbrida (visual + OCR)", "Semántica visual (CLIP)", "Texto OCR de página (español)"],
                value="Híbrida (visual + OCR)",
                label="Modo",
                scale=2,
            )
            search_btn = gr.Button("Buscar", variant="primary", scale=1)

        with gr.Row():
            pub_dd = gr.Dropdown(
                choices=["Todas", *index.publications],
                value="Todas",
                label="Publicación",
                scale=2,
            )
            min_score = gr.Slider(
                minimum=0.45,
                maximum=0.95,
                value=0.45,
                step=0.05,
                label="Confianza mínima RF-DETR",
                scale=2,
            )
            top_k = gr.Slider(minimum=6, maximum=60, value=24, step=6, label="Resultados", scale=1)

        status_md = gr.Markdown()
        current_results = gr.State([])

        with gr.Row():
            gallery = gr.Gallery(
                label="Fotografías encontradas (haz clic para ver procedencia y OCR)",
                columns=4,
                height=560,
                object_fit="contain",
                scale=3,
            )
            with gr.Column(scale=2):
                selected_img = gr.Image(label="Fotografía seleccionada", height=280)
                detail_md = gr.Markdown("Haz clic en cualquier fotografía de la galería para ver sus metadatos y OCR.")

        def run_search(q: str, mode: str, pub: str, mscore: float, k: int):
            hits = index.search(q, mode=mode, publication=pub, min_det_score=mscore, top_k=int(k))
            items = [
                (
                    rec["abs_path"],
                    f"{rec.get('publication', '')[:28]} ({rec.get('issue_date', '')}) · p.{rec['page_number']} · sim {sc:.2f}",
                )
                for rec, sc in hits
            ]
            recs = [rec for rec, _ in hits]
            msg = f"Mostrando **{len(recs)}** resultados." if recs else "No se encontraron coincidencias."
            if recs:
                return items, recs, msg, recs[0]["abs_path"], _format_detail(recs[0])
            return items, recs, msg, None, "Sin selección."

        def on_select(evt: gr.SelectData, recs: list[dict]):
            if not recs or evt.index >= len(recs):
                return None, "Sin selección."
            rec = recs[evt.index]
            return rec["abs_path"], _format_detail(rec)

        inputs = [query_box, mode_dd, pub_dd, min_score, top_k]
        outputs = [gallery, current_results, status_md, selected_img, detail_md]

        search_btn.click(run_search, inputs=inputs, outputs=outputs)
        query_box.submit(run_search, inputs=inputs, outputs=outputs)
        pub_dd.change(run_search, inputs=inputs, outputs=outputs)
        min_score.release(run_search, inputs=inputs, outputs=outputs)
        mode_dd.change(run_search, inputs=inputs, outputs=outputs)
        gallery.select(on_select, inputs=[current_results], outputs=[selected_img, detail_md])
        demo.load(run_search, inputs=inputs, outputs=outputs)

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Lanza el buscador semántico Gradio de fotos históricas BNP.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("BNP_DATA_DIR", "outputs/full_pilot")),
        help="Carpeta generada por `bnp-extract` + `bnp-index` (default: outputs/full_pilot).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host del servidor (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Puerto del servidor (default: 7860).")
    args = parser.parse_args()

    demo = build_demo(args.data_dir)
    demo.launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
