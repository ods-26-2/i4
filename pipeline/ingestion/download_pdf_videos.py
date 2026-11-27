"""
download_pdf_videos.py
========================
Baixa os vídeos do YouTube linkados no livro didático (hiperlinks dos
"Figura N. <palavra>") e gera annotations.csv + videos/ no formato que
build_dataset_features.py espera.

Uso:
    python -m pipeline.ingestion.download_pdf_videos \
        --mapping-csv /tmp/pdf_video_map.csv --output-dir dataset/pdf-videos
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

_SAFE_CHARS = re.compile(r"[^A-Za-z0-9_]+")


def vid_id(url: str) -> str:
    m = re.search(r"(?:youtu\.be/|v=)([\w-]{11})", url)
    return m.group(1) if m else url


def normalize_label(label: str) -> str:
    label = label.strip().strip("-.")
    label = re.sub(r"[/\\]", "_", label)
    label = re.sub(r"\s+", "_", label)
    label = re.sub(r"_+", "_", label).strip("_")
    return label


def resolve_conflicts(rows: list[dict]) -> dict[str, str]:
    """1 vídeo pode ter sido pareado com mais de um rótulo (ruído de
    extração de texto do PDF) — fica com o mais curto (mais provável de
    ser a legenda limpa, não um parágrafo de explicação)."""
    by_vid: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by_vid[vid_id(r["url"])].append(r["label"])
    return {v: min(set(labs), key=len) for v, labs in by_vid.items()}


def download_all(mapping_csv: Path, output_dir: Path, limit: int | None = None) -> None:
    rows = list(csv.DictReader(open(mapping_csv, encoding="utf-8")))
    label_by_vid = resolve_conflicts(rows)
    url_by_vid = {vid_id(r["url"]): r["url"] for r in rows}

    videos_dir = output_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    items = list(label_by_vid.items())
    if limit:
        items = items[:limit]

    annot_rows = []
    ok, falhas = 0, 0
    for i, (vid, label) in enumerate(items, 1):
        url = url_by_vid[vid]
        class_label = normalize_label(label)
        video_id = f"livro_{vid}"
        dest = videos_dir / f"{video_id}.mp4"
        if not dest.exists():
            try:
                subprocess.run(
                    [sys.executable, "-m", "yt_dlp", "-f", "mp4/best", "-o", str(dest), url],
                    check=True, capture_output=True, timeout=120,
                )
            except Exception as e:
                print(f"  [{i}/{len(items)}] FALHOU {vid} ({label}): {e}")
                falhas += 1
                continue
        annot_rows.append({"video_id": video_id, "class": class_label, "user_id": f"livro_{vid}"})
        ok += 1
        if i % 20 == 0 or i == len(items):
            print(f"  [{i}/{len(items)}] baixados={ok} falhas={falhas}")

    pd.DataFrame(annot_rows).to_csv(output_dir / "annotations.csv", index=False)
    print(f"\n{ok} vídeos baixados, {falhas} falhas. annotations.csv salvo em {output_dir.resolve()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping-csv", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    download_all(args.mapping_csv, args.output_dir, args.limit)


if __name__ == "__main__":
    main()
