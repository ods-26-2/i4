"""
ao_vivo_calibrado_cache.py
==========================
Igual ao ao_vivo_calibrado.py (mesmos argumentos), mas com CACHE do
reconhecedor combinado. Arquivo separado: nao altera nada do Hugo.

Por que: ReconhecedorCalibrado.__init__ calcula a matriz DTW de TODOS contra
TODOS os exemplos (~1300 com 3 pessoas x 94 sinais x 5) a cada inicializacao.
Aqui o resultado e salvo em pipeline/libre_se/cache/ (pode ir no commit) e reaproveitado enquanto os
arquivos .npz, o vocabulario e o calibracao.py nao mudarem.

Uso (igual ao original):
    python -m pipeline.live.ao_vivo_calibrado_cache --camera 0 --usuarios hugo,lucas,giulia --preview
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from pipeline.libre_se import calibracao as cal_mod
from pipeline.live import ao_vivo_calibrado as base

# dentro de pipeline/ => vai no commit e na imagem Docker (Jetson/nuvem), independe da pasta de execucao
PASTA_CACHE = Path(cal_mod.__file__).parent / "cache"


def _assinatura(usuarios, vocab_arq: Path, pasta_base: Path) -> str:
    h = hashlib.sha1()
    # muda o algoritmo -> invalida (CRLF/LF normalizados: Windows x Linux dao o mesmo hash)
    h.update(Path(cal_mod.__file__).read_bytes().replace(b"\r\n", b"\n"))
    h.update(vocab_arq.read_bytes().replace(b"\r\n", b"\n"))
    for u in sorted(usuarios):
        pasta = pasta_base / cal_mod.slug(u)
        for a in sorted(pasta.rglob("*.npz")):
            h.update(f"{u}/{a.relative_to(pasta).as_posix()}:{a.stat().st_size}".encode())
    return h.hexdigest()[:16]


def reconhecedor_combinado_cache(usuarios, vocab_arq, pasta_base):
    vocab_arq, pasta_base = Path(vocab_arq), Path(pasta_base)
    t0 = time.time()
    chave = _assinatura(usuarios, vocab_arq, pasta_base)
    arq = PASTA_CACHE / f"rec_{chave}.npz"
    if arq.exists():
        try:
            with np.load(arq, allow_pickle=False) as d:
                rec = cal_mod.ReconhecedorCalibrado.__new__(cal_mod.ReconhecedorCalibrado)
                rec.classes = [str(c) for c in d["classes"]]
                rec.rotulos = d["rotulos"]
                rec.vetores = d["vetores"].astype(np.float64)
                rec.dist = d["dist"].astype(np.float64)
                rec.tipico = float(d["tipico"])
                rec.limite = {str(k): float(v) for k, v in zip(d["lim_k"], d["lim_v"])}
                rec.fps_calibracao = None
            print(f"Recognizer carregado do cache em {time.time() - t0:.1f}s ({arq.name}).", flush=True)
            return rec
        except Exception as e:  # noqa: BLE001
            print(f"Cache invalido ({e}); recalculando.", flush=True)
    rec = base.reconhecedor_combinado.__wrapped__(usuarios, vocab_arq, pasta_base)
    if rec is not None:
        PASTA_CACHE.mkdir(exist_ok=True)
        for velho in PASTA_CACHE.glob("rec_*.npz"):
            velho.unlink()
        np.savez_compressed(arq, classes=np.array(rec.classes), rotulos=rec.rotulos,
                            vetores=rec.vetores.astype(np.float32), dist=rec.dist.astype(np.float32), tipico=rec.tipico,
                            lim_k=np.array(list(rec.limite)), lim_v=np.array(list(rec.limite.values())))
        print(f"Recognizer calculado em {time.time() - t0:.1f}s e salvo em cache "
              f"({arq.stat().st_size / 1e6:.1f} MB).", flush=True)
    return rec


# guarda a original e troca pela versao com cache (main() procura o nome em runtime)
_original = base.reconhecedor_combinado
reconhecedor_combinado_cache.__wrapped__ = _original
base.reconhecedor_combinado = reconhecedor_combinado_cache

if __name__ == "__main__":
    base.main()