# SPDX-License-Identifier: Apache-2.0
"""Fase 2 (Disentangle Lab): App Gradio con pooling híbrido para anotar `qrels.jsonl` (100 consultas)."""

from __future__ import annotations

import argparse
import json
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import gradio as gr
import numpy as np
from fastembed import TextEmbedding

from bnp_photos.index_embeddings import TEXT_MODEL


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


class BenchmarkPooler:
    """Genera un pool diverso (CLIP EN + CLIP ES + OCR/Caption) para anotar ground truth sin sesgo único."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        meta_path = data_dir / "crops_metadata.jsonl"
        emb_path = data_dir / "clip_embeddings.npz"
        ocr_path = data_dir / "pages_ocr.jsonl"

        ocr_by_page: dict[str, str] = {}
        if ocr_path.exists():
            for line in ocr_path.open("r", encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    ocr_by_page[r["page_id"]] = r.get("ocr_text", "")

        rows_by_id: dict[str, dict] = {}
        for line in meta_path.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            r["abs_path"] = str(data_dir / r["file_name"])
            cap = r.get("caption", r.get("caption_candidate", "")) or ""
            ocr = ocr_by_page.get(r["page_id"], "")
            r["hay_norm"] = _norm(f"{cap} {ocr} {r.get('publication', '')} {r.get('issue_date', '')}")
            rows_by_id[r["photo_id"]] = r

        npz = np.load(emb_path, allow_pickle=True)
        pids = [str(x) for x in npz["photo_ids"].tolist()]
        raw_embs = np.asarray(npz["embeddings"], dtype=np.float32)

        self.records: list[dict] = []
        keep: list[int] = []
        for idx, pid in enumerate(pids):
            rec = rows_by_id.get(pid)
            if rec is not None and Path(rec["abs_path"]).exists():
                self.records.append(rec)
                keep.append(idx)

        self.embeddings = raw_embs[keep]
        self.by_id = {r["photo_id"]: r for r in self.records}
        text_model_name = str(npz["text_model"].item()) if "text_model" in npz else TEXT_MODEL
        self.text_model = TextEmbedding(model_name=text_model_name)

    def _embed(self, text: str) -> np.ndarray:
        vec = np.asarray(next(self.text_model.embed([text])), dtype=np.float32)
        return vec / max(float(np.linalg.norm(vec)), 1e-12)

    def pool_candidates(self, query_es: str, query_en: str, pool_size: int = 24) -> list[dict]:
        """Combina top-CLIP(EN), top-CLIP(ES) y top-OCR/caption mediante RRF para construir el pool."""
        ranks: list[list[int]] = []

        if query_en.strip():
            s_en = self.embeddings @ self._embed(query_en.strip())
            ranks.append(np.argsort(-s_en)[:pool_size].tolist())

        if query_es.strip():
            s_es = self.embeddings @ self._embed(query_es.strip())
            ranks.append(np.argsort(-s_es)[:pool_size].tolist())

            toks = [t for t in _norm(query_es).split() if len(t) >= 3]
            if toks:
                lex_scores = [sum(1 for t in toks if t in r["hay_norm"]) for r in self.records]
                lex_ranked = [i for i in np.argsort(-np.array(lex_scores)) if lex_scores[i] > 0][:pool_size]
                if lex_ranked:
                    ranks.append(lex_ranked)

        rrf: dict[int, float] = defaultdict(float)
        for rlist in ranks:
            for pos, idx in enumerate(rlist, start=1):
                rrf[idx] += 1.0 / (30.0 + pos)

        ordered = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:pool_size]
        return [self.records[i] for i, _ in ordered]


def load_queries(queries_path: Path, template_path: Path) -> list[dict]:
    if not queries_path.exists():
        shutil.copy2(template_path, queries_path)
    return [json.loads(l) for l in queries_path.open("r", encoding="utf-8") if l.strip()]


def save_queries(queries_path: Path, queries: list[dict]) -> None:
    with queries_path.open("w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")


def load_qrels(qrels_path: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(dict)
    if qrels_path.exists():
        for line in qrels_path.open("r", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[r["query_id"]][r["photo_id"]] = int(r["relevance"])
    return out


def save_qrels(qrels_path: Path, qrels: dict[str, dict[str, int]]) -> None:
    with qrels_path.open("w", encoding="utf-8") as f:
        for qid in sorted(qrels):
            for pid, rel in sorted(qrels[qid].items()):
                if rel > 0:
                    f.write(json.dumps({"query_id": qid, "photo_id": pid, "relevance": rel}, ensure_ascii=False) + "\n")


def build_annotation_app(data_dir: Path, benchmark_dir: Path) -> gr.Blocks:
    pooler = BenchmarkPooler(data_dir)
    queries_path = benchmark_dir / "queries.jsonl"
    template_path = benchmark_dir / "queries.template.jsonl"
    qrels_path = benchmark_dir / "qrels.jsonl"

    queries = load_queries(queries_path, template_path)
    qrels = load_qrels(qrels_path)
    categories = ["Todas", *sorted({q["category"] for q in queries})]

    with gr.Blocks(title="Disentangle Lab — Anotador de Benchmark (100 consultas)") as demo:
        gr.Markdown(
            "# Disentangle Lab — Anotador de Ground Truth (`qrels.jsonl`)\n"
            f"Corpus v0.2: **{len(pooler.records)} fotografías** · Consultas: **{len(queries)}** (8 categorías). "
            "Para cada consulta se genera un **pool híbrido** (CLIP EN + CLIP ES + OCR/pie de foto). "
            "Marca las fotos relevantes (`2 = Muy relevante`, `1 = Parcialmente relevante`) y guarda."
        )

        with gr.Row():
            cat_dd = gr.Dropdown(choices=categories, value="Todas", label="Filtrar categoría", scale=2)
            pool_slider = gr.Slider(minimum=12, maximum=48, value=24, step=6, label="Tamaño del pool", scale=1)
            btn_prev = gr.Button("← Anterior", scale=1)
            btn_next = gr.Button("Siguiente →", scale=1)

        idx_state = gr.State(0)
        pool_ids_state = gr.State([])
        progress_md = gr.Markdown()

        with gr.Row():
            q_es_box = gr.Textbox(label="Consulta en Español (editable)", scale=2)
            q_en_box = gr.Textbox(label="Consulta en Inglés (editable)", scale=2)
            refresh_btn = gr.Button("Actualizar pool", variant="secondary", scale=1)

        gallery = gr.Gallery(
            label="Candidatos del pool (el índice #1..#N coincide con los checkboxes de abajo)",
            columns=6,
            height=460,
            object_fit="contain",
        )

        with gr.Row():
            rel2_cb = gr.CheckboxGroup(choices=[], value=[], label="Muy relevantes (relevance = 2)")
            rel1_cb = gr.CheckboxGroup(choices=[], value=[], label="Parcialmente relevantes (relevance = 1)")

        with gr.Row():
            save_next_btn = gr.Button("Guardar y Siguiente →", variant="primary")
            save_only_btn = gr.Button("Guardar sin avanzar", variant="secondary")
            no_rel_btn = gr.Button("Sin fotos relevantes en v0.2 (marcar 0)", variant="stop")

        save_status_md = gr.Markdown()

        def filtered_queries(cat: str) -> list[dict]:
            return queries if cat == "Todas" else [q for q in queries if q["category"] == cat]

        def render_query(cat: str, idx: int, pool_size: int, override_es: str | None = None, override_en: str | None = None):
            qlist = filtered_queries(cat)
            if not qlist:
                return 0, [], "Sin consultas.", "", "", [], gr.update(choices=[], value=[]), gr.update(choices=[], value=[])
            idx = max(0, min(idx, len(qlist) - 1))
            q = qlist[idx]
            qid = q["query_id"]
            q_es = q["query_es"] if override_es is None else override_es
            q_en = q["query_en"] if override_en is None else override_en

            candidates = pooler.pool_candidates(q_es, q_en, pool_size=int(pool_size))
            existing = qrels.get(qid, {})

            # Incluir cualquier foto ya anotada aunque no haya salido en el pool actual
            cand_ids = [c["photo_id"] for c in candidates]
            for pid in existing:
                if pid not in cand_ids and pid in pooler.by_id:
                    candidates.append(pooler.by_id[pid])
                    cand_ids.append(pid)

            gal_items = [
                (
                    c["abs_path"],
                    f"#{i + 1} · {c.get('publication', '')[:18]} ({c.get('issue_date', '')}) p.{c['page_number']}",
                )
                for i, c in enumerate(candidates)
            ]
            choices = [(f"#{i + 1} ({c['photo_id']})", c["photo_id"]) for i, c in enumerate(candidates)]
            val2 = [pid for pid in cand_ids if existing.get(pid) == 2]
            val1 = [pid for pid in cand_ids if existing.get(pid) == 1]

            annotated_q = sum(1 for k, v in qrels.items() if any(rel > 0 for rel in v.values()))
            cat_done = Counter(
                qq["category"] for qq in queries if any(rel > 0 for rel in qrels.get(qq["query_id"], {}).values())
            )
            prog = (
                f"**{qid}** [{q['category']}] · Consulta **{idx + 1} / {len(qlist)}** · "
                f"Progreso global con ground truth: **{annotated_q} / {len(queries)}** "
                f"({q['category']}: **{cat_done[q['category']]}**)"
            )
            return (
                idx,
                cand_ids,
                prog,
                q_es,
                q_en,
                gal_items,
                gr.update(choices=choices, value=val2),
                gr.update(choices=choices, value=val1),
            )

        def save_and_step(cat: str, idx: int, pool_size: int, q_es: str, q_en: str, r2: list[str], r1: list[str], step: int):
            qlist = filtered_queries(cat)
            q = qlist[max(0, min(idx, len(qlist) - 1))]
            qid = q["query_id"]

            # Persistir posibles ediciones de la consulta ES/EN
            q["query_es"] = q_es.strip()
            q["query_en"] = q_en.strip()
            save_queries(queries_path, queries)

            rel_map: dict[str, int] = {}
            for pid in r1 or []:
                rel_map[pid] = 1
            for pid in r2 or []:
                rel_map[pid] = 2  # prioridad a relevancia 2 si se marcó en ambos
            qrels[qid] = rel_map
            save_qrels(qrels_path, qrels)

            msg = f"Guardado `{qid}`: **{sum(1 for v in rel_map.values() if v == 2)}** muy relevantes, **{sum(1 for v in rel_map.values() if v == 1)}** parciales."
            next_idx = max(0, min(idx + step, len(qlist) - 1))
            res = render_query(cat, next_idx, pool_size)
            return (*res, msg)

        outs = [idx_state, pool_ids_state, progress_md, q_es_box, q_en_box, gallery, rel2_cb, rel1_cb]
        demo.load(lambda c, i, p: render_query(c, i, p), inputs=[cat_dd, idx_state, pool_slider], outputs=outs)
        cat_dd.change(lambda c, p: render_query(c, 0, p), inputs=[cat_dd, pool_slider], outputs=outs)
        pool_slider.release(lambda c, i, p: render_query(c, i, p), inputs=[cat_dd, idx_state, pool_slider], outputs=outs)
        refresh_btn.click(
            lambda c, i, p, es, en: render_query(c, i, p, override_es=es, override_en=en),
            inputs=[cat_dd, idx_state, pool_slider, q_es_box, q_en_box],
            outputs=outs,
        )
        btn_prev.click(lambda c, i, p: render_query(c, i - 1, p), inputs=[cat_dd, idx_state, pool_slider], outputs=outs)
        btn_next.click(lambda c, i, p: render_query(c, i + 1, p), inputs=[cat_dd, idx_state, pool_slider], outputs=outs)

        save_next_btn.click(
            lambda c, i, p, es, en, r2, r1: save_and_step(c, i, p, es, en, r2, r1, step=1),
            inputs=[cat_dd, idx_state, pool_slider, q_es_box, q_en_box, rel2_cb, rel1_cb],
            outputs=[*outs, save_status_md],
        )
        save_only_btn.click(
            lambda c, i, p, es, en, r2, r1: save_and_step(c, i, p, es, en, r2, r1, step=0),
            inputs=[cat_dd, idx_state, pool_slider, q_es_box, q_en_box, rel2_cb, rel1_cb],
            outputs=[*outs, save_status_md],
        )
        no_rel_btn.click(
            lambda c, i, p, es, en: save_and_step(c, i, p, es, en, [], [], step=1),
            inputs=[cat_dd, idx_state, pool_slider, q_es_box, q_en_box],
            outputs=[*outs, save_status_md],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Anotador Gradio con pooling híbrido para el benchmark Disentangle Lab.")
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/full_pilot"))
    parser.add_argument("--benchmark-dir", type=Path, default=Path("benchmark"))
    parser.add_argument("--port", type=int, default=7862)
    args = parser.parse_args()
    build_annotation_app(args.data_dir, args.benchmark_dir).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
