# SPDX-License-Identifier: Apache-2.0
"""Interfaz Gradio para curar el dataset v0.2 (calidad, pies de foto y etiquetas de maquetación)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import gradio as gr

LAYOUT_TAG_CHOICES = [
    ("Fotografía inclinada (rotated_photo)", "rotated_photo"),
    ("Fotografía superpuesta (overlapping_photo)", "overlapping_photo"),
    ("Fotografía insertada / medallón (inset_photo)", "inset_photo"),
]


def load_audit(data_dir: Path) -> list[dict]:
    audit_path = data_dir / "v02_audit.jsonl"
    if not audit_path.exists():
        raise SystemExit(f"Falta {audit_path}. Ejecuta primero `uv run python -m bnp_photos.validate_v02`.")
    rows: list[dict] = []
    with audit_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_decisions(decisions_path: Path) -> dict[str, dict]:
    if not decisions_path.exists():
        return {}
    out: dict[str, dict] = {}
    with decisions_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["photo_id"]] = r
    return out


def save_decisions(decisions_path: Path, decisions: dict[str, dict]) -> None:
    with decisions_path.open("w", encoding="utf-8") as f:
        for r in decisions.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_review_app(data_dir: Path) -> gr.Blocks:
    all_rows = load_audit(data_dir)
    decisions_path = data_dir / "v02_decisions.jsonl"
    decisions = load_decisions(decisions_path)

    flagged_rows = [r for r in all_rows if r.get("review_status") == "needs_review"]

    with gr.Blocks(title="Curaduría v0.2 — BNP Historical Photos") as demo:
        gr.Markdown(
            "# Curaduría Dataset v0.2 (Disentangle Lab)\n"
            f"Total: **{len(all_rows)}** fotos · Prioritarias para revisar: **{len(flagged_rows)}** · "
            "Puedes aprobar una foto y marcar a la vez si es `rotated_photo`, `overlapping_photo` o `inset_photo` "
            "para enviarla luego a rectificación OBB/OpenCV o segmentación SAM 2."
        )

        subset_dd = gr.Radio(
            choices=[f"Solo prioritarias ({len(flagged_rows)})", f"Todas ({len(all_rows)})"],
            value=f"Solo prioritarias ({len(flagged_rows)})",
            label="Conjunto a revisar",
        )
        idx_state = gr.State(0)
        progress_md = gr.Markdown()

        with gr.Row():
            crop_img = gr.Image(label="Recorte actual", height=420)
            page_img = gr.Image(label="Página completa anotada", height=420)

        meta_md = gr.Markdown()
        layout_tags_cb = gr.CheckboxGroup(
            choices=LAYOUT_TAG_CHOICES,
            value=[],
            label="Etiquetas de composición editorial (Historical Document Layout Analysis)",
        )
        caption_box = gr.Textbox(label="Pie de foto (editable)", lines=3)

        with gr.Row():
            btn_keep = gr.Button("Aprobar (keep)", variant="primary")
            btn_fp = gr.Button("Falso positivo", variant="stop")
            btn_dup = gr.Button("Duplicado", variant="secondary")
            btn_crop = gr.Button("Mal recortada", variant="secondary")
            btn_prev = gr.Button("← Anterior")
            btn_next = gr.Button("Siguiente →")

        export_btn = gr.Button("Exportar crops_metadata_v02.jsonl (con layout_tags y pies de foto)")
        export_md = gr.Markdown()

        def current_list(subset: str) -> list[dict]:
            return flagged_rows if subset.startswith("Solo") else all_rows

        def render_item(subset: str, idx: int):
            rows = current_list(subset)
            if not rows:
                return 0, "Sin elementos.", None, None, "", [], ""
            idx = max(0, min(idx, len(rows) - 1))
            r = rows[idx]
            pid = r["photo_id"]
            dec = decisions.get(pid, {})
            status = dec.get("label", r.get("review_status", "pending"))
            cap = dec.get("caption", r.get("caption_candidate", ""))
            tags = dec.get("layout_tags", [])

            crop_path = str(data_dir / r["file_name"])
            ann_candidate = data_dir / "annotated" / f"{r['page_id']}.jpg"
            ann_path = str(ann_candidate) if ann_candidate.exists() else None

            tag_counts = Counter(t for d in decisions.values() for t in d.get("layout_tags", []))
            prog = (
                f"Ítem **{idx + 1} / {len(rows)}** · Decididas: **{len(decisions)}** · "
                f"Estado actual: `{status}` · "
                f"`rotated_photo`: **{tag_counts['rotated_photo']}** · "
                f"`overlapping_photo`: **{tag_counts['overlapping_photo']}** · "
                f"`inset_photo`: **{tag_counts['inset_photo']}**"
            )
            flags_str = ", ".join(r.get("audit_flags", [])) or "ninguna"
            meta = (
                f"**{pid}** · *{r.get('publication', '')}* ({r.get('issue_date', '')}) · pág. {r['page_number']}\n\n"
                f"- Score RF-DETR: `{r['score']:.2f}` · Tamaño: {r['width']}×{r['height']} px\n"
                f"- Alertas automáticas: `{flags_str}`"
            )
            return idx, prog, crop_path, ann_path, meta, tags, cap

        def decide(label: str, subset: str, idx: int, tags: list[str], caption: str):
            rows = current_list(subset)
            r = rows[idx]
            decisions[r["photo_id"]] = {
                "photo_id": r["photo_id"],
                "label": label,
                "layout_tags": list(tags or []),
                "caption": caption.strip(),
            }
            save_decisions(decisions_path, decisions)
            next_idx = min(idx + 1, len(rows) - 1)
            return render_item(subset, next_idx)

        def export_v02():
            kept = []
            dropped = 0
            tag_counts: Counter[str] = Counter()
            for r in all_rows:
                dec = decisions.get(r["photo_id"])
                label = dec["label"] if dec else "keep"
                if label in ("false_positive", "duplicate"):
                    dropped += 1
                    continue
                out_row = {k: v for k, v in r.items() if k not in ("audit_flags", "review_status")}
                out_row["curation_label"] = label
                out_row["layout_tags"] = dec.get("layout_tags", []) if dec else []
                out_row["caption"] = dec["caption"] if dec else r.get("caption_candidate", "")
                for t in out_row["layout_tags"]:
                    tag_counts[t] += 1
                kept.append(out_row)

            out_path = data_dir / "crops_metadata_v02.jsonl"
            with out_path.open("w", encoding="utf-8") as f:
                for row in kept:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return (
                f"Exportado `{out_path}`: **{len(kept)}** fotos conservadas (`keep`/`bad_crop`), "
                f"**{dropped}** descartadas (`false_positive`/`duplicate`).\n"
                f"Etiquetas: `rotated_photo={tag_counts['rotated_photo']}`, "
                f"`overlapping_photo={tag_counts['overlapping_photo']}`, "
                f"`inset_photo={tag_counts['inset_photo']}`."
            )

        outs = [idx_state, progress_md, crop_img, page_img, meta_md, layout_tags_cb, caption_box]
        demo.load(render_item, inputs=[subset_dd, idx_state], outputs=outs)
        subset_dd.change(lambda s: render_item(s, 0), inputs=[subset_dd], outputs=outs)
        btn_prev.click(lambda s, i: render_item(s, i - 1), inputs=[subset_dd, idx_state], outputs=outs)
        btn_next.click(lambda s, i: render_item(s, i + 1), inputs=[subset_dd, idx_state], outputs=outs)
        btn_keep.click(
            lambda s, i, t, c: decide("keep", s, i, t, c),
            inputs=[subset_dd, idx_state, layout_tags_cb, caption_box],
            outputs=outs,
        )
        btn_fp.click(
            lambda s, i, t, c: decide("false_positive", s, i, t, c),
            inputs=[subset_dd, idx_state, layout_tags_cb, caption_box],
            outputs=outs,
        )
        btn_dup.click(
            lambda s, i, t, c: decide("duplicate", s, i, t, c),
            inputs=[subset_dd, idx_state, layout_tags_cb, caption_box],
            outputs=outs,
        )
        btn_crop.click(
            lambda s, i, t, c: decide("bad_crop", s, i, t, c),
            inputs=[subset_dd, idx_state, layout_tags_cb, caption_box],
            outputs=outs,
        )
        export_btn.click(export_v02, outputs=[export_md])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="App de curaduría rápida para generar el dataset v0.2.")
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/full_pilot"))
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    build_review_app(args.data_dir).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
