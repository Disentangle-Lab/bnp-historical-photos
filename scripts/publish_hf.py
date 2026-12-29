# SPDX-License-Identifier: Apache-2.0
"""Consolida v0.2 desde las decisiones de curaduría, re-indexa CLIP y publica Dataset + Static Space en HF."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi

DS_REPO = "makitty/bnp-historical-newspaper-photos"
SPACE_REPO = "makitty/bnp-historical-newspaper-photos-search"


def build_v02_metadata(base: Path) -> tuple[int, int, Counter[str]]:
    audit_path = base / "v02_audit.jsonl"
    decisions_path = base / "v02_decisions.jsonl"
    decisions: dict[str, dict] = {}
    if decisions_path.exists():
        for line in decisions_path.open("r", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                decisions[r["photo_id"]] = r

    kept: list[dict] = []
    dropped = 0
    tag_counts: Counter[str] = Counter()

    for line in audit_path.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        dec = decisions.get(r["photo_id"])
        label = dec["label"] if dec else "keep"
        if label in ("false_positive", "duplicate"):
            dropped += 1
            continue
        out_row = {k: v for k, v in r.items() if k not in ("audit_flags", "review_status")}
        out_row["curation_label"] = label
        out_row["layout_tags"] = list(dec.get("layout_tags", [])) if dec else []
        out_row["caption"] = dec["caption"] if dec else r.get("caption_candidate", "")
        for t in out_row["layout_tags"]:
            tag_counts[t] += 1
        kept.append(out_row)

    v02_path = base / "crops_metadata_v02.jsonl"
    with v02_path.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    raw_backup = base / "crops_metadata_v01_raw.jsonl"
    if not raw_backup.exists() and (base / "crops_metadata.jsonl").exists():
        shutil.copy2(base / "crops_metadata.jsonl", raw_backup)

    return len(kept), dropped, tag_counts


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    base = root / "outputs" / "full_pilot"
    space_dir = root / "hf_static_space"
    cards_dir = root / "hf_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Consolidate v0.2 metadata from audit + curation decisions
    kept_n, dropped_n, tag_counts = build_v02_metadata(base)
    print(f"v0.2 consolidated: {kept_n} kept, {dropped_n} dropped, tags={dict(tag_counts)}")

    # 2. Run OBB post-processing on tagged rotated_photo + compute spatial_relations
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bnp_photos.postprocess_layout",
            "--data-dir",
            str(base),
            "--metadata",
            str(base / "crops_metadata_v02.jsonl"),
            "--only-tagged",
        ],
        check=True,
    )

    # Promote clean v0.2 rectified metadata as active crops_metadata.jsonl
    shutil.copy2(base / "crops_metadata_v02_rectified.jsonl", base / "crops_metadata.jsonl")

    # 3. Re-index CLIP embeddings for the clean v0.2 set
    subprocess.run(
        [sys.executable, "-m", "bnp_photos.index_embeddings", "--input", str(base)],
        check=True,
    )

    # 4. Push Parquet dataset via bnp-export
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bnp_photos.export_hf",
            "--input",
            str(base),
            "--output",
            str(root / "outputs" / "hf_dataset_full"),
            "--push-to-hub",
            DS_REPO,
        ],
        check=True,
    )

    # 5. Gather OCR, embeddings, and per-issue stats
    pages_by_file: dict[str, int] = defaultdict(int)
    ocr_by_file: dict[str, int] = defaultdict(int)
    ocr_map: dict[str, str] = {}
    with (base / "pages_ocr.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sf = r["source_file"]
            pages_by_file[sf] += 1
            txt = (r.get("ocr_text") or "").strip()
            if len(txt) > 20:
                ocr_by_file[sf] += 1
            ocr_map[r["page_id"]] = txt[:1500]

    npz = np.load(base / "clip_embeddings.npz", allow_pickle=True)
    emb_map = {str(pid): [round(float(v), 3) for v in vec] for pid, vec in zip(npz["photo_ids"], npz["embeddings"])}

    photos_by_file: dict[str, int] = defaultdict(int)
    meta_by_file: dict[str, dict] = {}
    items: list[dict] = []
    valid_crop_names: set[str] = set()
    with_caption = 0

    with (base / "crops_metadata.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            pid = r["photo_id"]
            if pid not in emb_map:
                continue
            sf = r["source_file"]
            photos_by_file[sf] += 1
            meta_by_file[sf] = r
            cap = (r.get("caption") or "").strip()
            if cap:
                with_caption += 1
            valid_crop_names.add(Path(r["file_name"]).name)
            items.append(
                {
                    "photo_id": pid,
                    "page_id": r["page_id"],
                    "file_name": r["file_name"],
                    "page_number": r["page_number"],
                    "score": r["score"],
                    "width": r["width"],
                    "height": r["height"],
                    "publication": r.get("publication", ""),
                    "issue_date": r.get("issue_date", ""),
                    "issue_number": r.get("issue_number", ""),
                    "source_url": r.get("source_url", ""),
                    "institution": r.get("institution", "Biblioteca Nacional del Perú"),
                    "rights": r.get("rights", "Public Domain Mark 1.0"),
                    "caption": cap,
                    "curation_label": r.get("curation_label", "keep"),
                    "layout_tags": list(r.get("layout_tags", [])),
                    "ocr_text": ocr_map.get(r["page_id"], ""),
                    "emb": emb_map[pid],
                }
            )

    total_photos = len(items)
    total_pages = sum(pages_by_file.values())
    total_ocr = sum(ocr_by_file.values())

    rows_md = []
    for sf in sorted(meta_by_file, key=lambda x: meta_by_file[x].get("issue_date", "")):
        m = meta_by_file[sf]
        pub = m.get("publication", sf)
        dt = m.get("issue_date", "")
        num = m.get("issue_number", "")
        url = m.get("source_url", "")
        rows_md.append(
            f"| *{pub}* | {dt} ({num}) | {pages_by_file[sf]} | {photos_by_file[sf]} | [BNP Digital]({url}) | Public Domain Mark 1.0 |"
        )
    table_md = "\n".join(rows_md)

    ds_readme = f"""---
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
  - public-domain
pretty_name: BNP Historical Newspaper Photographs (Peru) — v0.2
size_categories:
  - n<1K
---

# BNP Historical Newspaper Photographs (Peru) — v0.2

A curated dataset (**v0.2**, validated) of **{total_photos} public-domain photographs** extracted from historical Peruvian illustrated periodicals (1917–1935) digitized by the **Biblioteca Nacional del Perú (BNP Digital)**, built as part of **Disentangle Lab** and inspired by Daniel van Strien's [`biglam/europeana-newspaper-photographs`](https://huggingface.co/datasets/biglam/europeana-newspaper-photographs).

- **Interactive Explorer Space:** [`{SPACE_REPO}`](https://huggingface.co/spaces/{SPACE_REPO})
- **Photo Detector Used:** [`small-models-for-glam/historic-newspaper-photo-detector-rfdetr`](https://huggingface.co/small-models-for-glam/historic-newspaper-photo-detector-rfdetr) (RF-DETR-Medium ONNX, Apache-2.0)

## What's New in v0.2

- Manual curation audit across flagged detections: **{dropped_n}** false positives / duplicates removed (`{total_photos}` clean photographs retained).
- **{with_caption} / {total_photos}** photographs enriched with candidate/curated Spanish captions (`caption`).
- Historical Document Layout Analysis tags (`layout_tags`) annotated for downstream SAM 2 / OBB post-processing: `rotated_photo` ({tag_counts['rotated_photo']}), `overlapping_photo` ({tag_counts['overlapping_photo']}), `inset_photo` ({tag_counts['inset_photo']}).

## Sources Included (Public Domain Mark 1.0)

Every photograph links back to its original record in **BNP Digital** and joins via `page_id` to full-page OCR text in `extras/pages_ocr.jsonl` ({total_ocr} / {total_pages} pages with embedded OCR):

| Publication | Date / Issue | Pages | Validated Photos | Source | Rights |
|---|---|---:|---:|---|---|
{table_md}

## Additional Files

- `extras/pages_ocr.jsonl`: Full-page OCR text extracted from the BNP Digital PDFs, keyed by `page_id`.
- `extras/clip_embeddings.npz`: Precomputed L2-normalized 512-dim CLIP visual embeddings (`Qdrant/clip-ViT-B-32-vision`) for semantic search.
- `extras/crops_metadata_v02.jsonl`: Full v0.2 metadata including `caption`, `curation_label`, `layout_tags`, and `spatial_relations`.

## Licensing & Attribution

- **Source photographs:** Marked **Public Domain Mark 1.0** (`https://creativecommons.org/publicdomain/mark/1.0/deed.es`) on **Biblioteca Nacional del Perú — BNP Digital**.
- **Extraction pipeline, metadata packaging, and search app:** **Apache License 2.0**.
- **Detector credits:** Daniel van Strien / `small-models-for-glam/historic-newspaper-photo-detector-rfdetr` (Apache-2.0).
"""
    (cards_dir / "dataset_README.md").write_text(ds_readme, encoding="utf-8")

    # 6. Sync Static Space files (removing dropped crops)
    crops_dst = space_dir / "crops"
    crops_dst.mkdir(parents=True, exist_ok=True)
    for existing in crops_dst.glob("*.jpg"):
        if existing.name not in valid_crop_names:
            existing.unlink()
    for fname in valid_crop_names:
        src_img = base / "crops" / fname
        if src_img.exists():
            shutil.copy2(src_img, crops_dst / fname)

    sp_readme = f"""---
title: BNP Historical Newspaper Photos
emoji: 📰
colorFrom: yellow
colorTo: red
sdk: static
pinned: false
license: apache-2.0
datasets:
  - {DS_REPO}
---

# BNP Historical Newspaper Photos (Peru) — v0.2

Static interactive explorer for **{total_photos} validated public-domain photographs** extracted from **Biblioteca Nacional del Perú (BNP Digital)** historical periodicals (1917–1935) using `small-models-for-glam/historic-newspaper-photo-detector-rfdetr` (Apache-2.0).
"""
    (space_dir / "README.md").write_text(sp_readme, encoding="utf-8")
    (space_dir / "data.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")

    # 7. Upload to Hugging Face Hub
    api = HfApi()
    api.upload_file(
        path_or_fileobj=str(cards_dir / "dataset_README.md"),
        path_in_repo="README.md",
        repo_id=DS_REPO,
        repo_type="dataset",
        commit_message=f"Release v0.2 Dataset Card ({total_photos} validated photos)",
    )
    api.upload_file(
        path_or_fileobj=str(base / "crops_metadata.jsonl"),
        path_in_repo="extras/crops_metadata_v02.jsonl",
        repo_id=DS_REPO,
        repo_type="dataset",
        commit_message=f"Release v0.2 curated metadata ({total_photos} photos)",
    )
    api.upload_file(
        path_or_fileobj=str(base / "clip_embeddings.npz"),
        path_in_repo="extras/clip_embeddings.npz",
        repo_id=DS_REPO,
        repo_type="dataset",
        commit_message=f"Update CLIP embeddings for v0.2 ({total_photos} photos)",
    )
    api.upload_folder(
        folder_path=str(space_dir),
        repo_id=SPACE_REPO,
        repo_type="space",
        delete_patterns=["crops/*.jpg"],
        commit_message=f"Sync Static Space to v0.2 ({total_photos} validated photos)",
    )

    print(f"RELEASE v0.2 LIVE: {total_photos} photos / {total_pages} pages / {with_caption} captions")


if __name__ == "__main__":
    main()
