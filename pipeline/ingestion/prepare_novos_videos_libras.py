"""
prepare_novos_videos_libras.py
================================
Ingestão dos vídeos novos gravados em D:\\...\\Desktop\\Videos_libras
(um vídeo por sinal, nome do arquivo = sinal, já em português). Remuxa
pra .mp4 (sem recodificar) e gera annotations.csv no formato que
build_dataset_features.py já espera.

Convenção de rótulo: nome do arquivo sem extensão, sem sufixo numérico
de take repetido (amante2 -> Amante), palavras separadas por "_" com
cada uma capitalizada (ano_passado -> Ano_Passado).

Uso:
    python -m pipeline.ingestion.prepare_novos_videos_libras \
        --videos-dir "D:\\BKPPAULOAUGUSTO\\Desktop\\Videos_libras\\Videos_libras" \
        --output-dir dataset/videos-libras-novos \
        --signer-id novo_sinalizador_1
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import pandas as pd

VIDEO_EXTS = (".mov", ".mp4")


def label_from_stem(stem: str) -> str:
    key = stem.lower()
    key = re.sub(r"\d+$", "", key)  # remove sufixo de take repetido (amante2 -> amante)
    words = [w for w in key.split("_") if w]
    return "_".join(w.capitalize() for w in words)


def ingest(videos_dir: Path, output_dir: Path, signer_id: str, overwrite: bool = False) -> int:
    videos_out = output_dir / "videos"
    videos_out.mkdir(parents=True, exist_ok=True)

    rows = []
    files = sorted(p for p in videos_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    for i, src in enumerate(files, 1):
        label = label_from_stem(src.stem)
        video_id = f"{signer_id}_{src.stem}"
        dest = videos_out / f"{video_id}.mp4"
        if not dest.exists() or overwrite:
            if src.suffix.lower() == ".mp4":
                dest.write_bytes(src.read_bytes())
            else:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(src), "-c", "copy", str(dest)],
                    check=True, capture_output=True,
                )
        rows.append({"video_id": video_id, "class": label, "user_id": signer_id})
        if i % 50 == 0 or i == len(files):
            print(f"  [{i}/{len(files)}] processados")

    pd.DataFrame(rows).to_csv(output_dir / "annotations.csv", index=False)
    print(f"\n{len(rows)} vídeos prontos em {output_dir.resolve()}")
    print(f"classes únicas: {pd.DataFrame(rows)['class'].nunique()}")
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description="Ingestão dos vídeos novos (1 vídeo = 1 sinal, nome = rótulo).")
    ap.add_argument("--videos-dir", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--signer-id", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    ingest(args.videos_dir, args.output_dir, args.signer_id, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
