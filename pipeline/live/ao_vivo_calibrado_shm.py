"""
ao_vivo_calibrado_shm.py
========================
Igual ao ao_vivo_calibrado.py (modo CALIBRADO do libre-se: DTW com exemplos da
propria pessoa, recognizer combinado de varios perfis), mas a entrada de video
nao e mais uma camera/stream OpenCV: os frames vem da MEMORIA COMPARTILHADA do
P4 (P4ShmSource), a mesma fonte usada pelo ao_vivo.py.

Uso:
    python -m pipeline.live.ao_vivo_calibrado_shm --usuarios joao,maria,lucas --preview
    python -m pipeline.live.ao_vivo_calibrado_shm --usuarios joao,maria,lucas \
        --p4-source imx519 --calibracao-dir "D:/.../libre-se/calibracao" --publish
    python -m pipeline.live.ao_vivo_calibrado_shm --usuarios joao --socket /caminho/do/socket
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from pipeline.libre_se import calibracao as _cal_mod
from pipeline.libre_se.calibracao import (PASTA_CALIBRACAO, VOCAB_ARQ, Calibracao,
                                           ReconhecedorCalibrado, ler_vocabulario,
                                           segmentador_calibrado)
from pipeline.libre_se.detector import DetectorV3
from pipeline.live.p4_smh_reader import P4_SOCKETS, P4ShmSource


def _calcular_reconhecedor(usuarios: list[str], vocab_arq: Path,
                           pasta_base: Path) -> ReconhecedorCalibrado | None:
    """Junta os exemplos de varios perfis (calibracao/<usuario>/) num so
    recognizer: o vizinho mais proximo pode ser o exemplo de qualquer um dos
    usuarios, entao qualquer um deles e reconhecido sem trocar de perfil."""
    palavras = ler_vocabulario(vocab_arq)
    exemplos: dict[str, list] = {p: [] for p in palavras}
    for usuario in usuarios:
        cal = Calibracao(usuario=usuario, vocab_arq=vocab_arq, pasta_base=pasta_base)
        for p in palavras:
            exemplos[p].extend(cal.sequencias(p))
    exemplos = {p: s for p, s in exemplos.items() if s}
    if not exemplos:
        return None
    n_total = sum(len(s) for s in exemplos.values())
    print(f"Recognizer combinado: {len(usuarios)} perfil(is), {len(exemplos)} palavra(s), "
          f"{n_total} exemplo(s) no total.", flush=True)
    for p, s in sorted(exemplos.items()):
        if len(s) < 5:
            print(f"  aviso: '{p}' tem so {len(s)} exemplo(s) (ideal: 5+ por pessoa)", flush=True)
    return ReconhecedorCalibrado(exemplos)


# --- cache do reconhecedor ---------------------------------------------------
# O ReconhecedorCalibrado calcula o DTW de TODOS contra TODOS os exemplos (~100 s
# com 3 pessoas x 94 sinais x 5). O resultado fica em pipeline/libre_se/cache/ e
# e reaproveitado enquanto os .npz, o vocabulario e o calibracao.py nao mudarem.
PASTA_CACHE = Path(_cal_mod.__file__).parent / "cache"


def _assinatura(usuarios: list[str], vocab_arq: Path, pasta_base: Path) -> str:
    h = hashlib.sha1()
    h.update(Path(_cal_mod.__file__).read_bytes().replace(b"\r\n", b"\n"))  # CRLF == LF
    h.update(vocab_arq.read_bytes().replace(b"\r\n", b"\n"))
    for u in sorted(usuarios):
        pasta = pasta_base / _cal_mod.slug(u)
        for a in sorted(pasta.rglob("*.npz")):
            h.update(f"{u}/{a.relative_to(pasta).as_posix()}:{a.stat().st_size}".encode())
    return h.hexdigest()[:16]


def reconhecedor_combinado(usuarios: list[str], vocab_arq: Path,
                           pasta_base: Path) -> ReconhecedorCalibrado | None:
    """Igual ao calculo normal, mas carrega/salva o resultado em cache."""
    vocab_arq, pasta_base = Path(vocab_arq), Path(pasta_base)
    t0 = time.time()
    arq = PASTA_CACHE / f"rec_{_assinatura(usuarios, vocab_arq, pasta_base)}.npz"
    if arq.exists():
        try:
            with np.load(arq, allow_pickle=False) as d:
                rec = ReconhecedorCalibrado.__new__(ReconhecedorCalibrado)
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
    rec = _calcular_reconhecedor(usuarios, vocab_arq, pasta_base)
    if rec is not None:
        try:
            PASTA_CACHE.mkdir(exist_ok=True)
            for velho in PASTA_CACHE.glob("rec_*.npz"):
                velho.unlink()
            np.savez_compressed(arq, classes=np.array(rec.classes), rotulos=rec.rotulos,
                                vetores=rec.vetores.astype(np.float32), dist=rec.dist.astype(np.float32),
                                tipico=rec.tipico, lim_k=np.array(list(rec.limite)),
                                lim_v=np.array(list(rec.limite.values())))
            print(f"Recognizer calculado em {time.time() - t0:.1f}s e salvo em cache.", flush=True)
        except OSError as e:  # pasta somente leitura (ex.: container): segue sem cache
            print(f"Nao consegui salvar o cache ({e}); seguindo sem ele.", flush=True)
    return rec


def abrir_p4(caminho: str) -> P4ShmSource:
    """Tenta abrir o socket SHM do P4 ate conseguir (o P4 pode subir depois)."""
    while True:
        src = None
        try:
            src = P4ShmSource(caminho)
            return src
        except Exception as e:
            if src is not None:
                src.close()
            print(f"aguardando P4 em {caminho} ({e})", flush=True)
            time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p4-source", choices=sorted(P4_SOCKETS), default="imx519",
                    help="fonte do P4 para escolher o socket SHM padrao")
    ap.add_argument("--socket", default=None,
                    help="caminho do socket SHM do P4 (sobrescreve --p4-source)")
    ap.add_argument("--usuarios", required=True, help="perfis a combinar, separados por virgula (ex.: joao,maria,lucas)")
    ap.add_argument("--vocabulario", default=str(VOCAB_ARQ), help="vocabulario.txt (padrao: o do libre_se)")
    ap.add_argument("--calibracao-dir", default=str(PASTA_CALIBRACAO),
                    help="pasta com calibracao/<usuario>/ de cada perfil")
    ap.add_argument("--min-confianca", type=float, default=0.0,
                    help="abaixo disso (0-1, do painel) ignora mesmo se aceito pelo DTW (0 = so o limite do DTW)")
    ap.add_argument("--publish", action="store_true", help="publica no barramento Kafka (sem isso, so imprime)")
    ap.add_argument("--signer-id", default=None, help="opcional: vai no evento ods.i4.sign")
    ap.add_argument("--preview", action="store_true", help="mostra a janela da camera (q sai)")
    args = ap.parse_args()

    vocab_arq, pasta_cal = Path(args.vocabulario), Path(args.calibracao_dir)
    usuarios = [u.strip() for u in args.usuarios.split(",") if u.strip()]
    rec = reconhecedor_combinado(usuarios, vocab_arq, pasta_cal)
    if rec is None:
        raise SystemExit(f"Nenhum exemplo calibrado em {pasta_cal} para os perfis {usuarios}. Calibre primeiro.")

    # --- barramento Kafka -------------------------------------------------
    BusProducer = I4BusPublisher = None
    bus = None
    if args.publish:
        from ods_bus.client import BusProducer, ensure_topics, topic_for
        from pipeline.bus_publisher import I4BusPublisher
        ensure_topics([topic_for(s) for s in ("ods.i4.keypoints", "ods.i4.sign", "ods.i4.facial_marker")])
        bus = I4BusPublisher(BusProducer(), source_id="cam0", artifact_version="libre_se-calibrado")

    # --- detector + segmentador ------------------------------------------
    print("Carregando detectores (hands + pose)...", flush=True)
    det = DetectorV3()
    seg = segmentador_calibrado()

    # --- fonte: memoria compartilhada do P4 --------------------------------
    socket_path = args.socket or P4_SOCKETS[args.p4_source]
    print(f"Aguardando frames em {socket_path}...", flush=True)
    src = abrir_p4(socket_path)

    print(f"Pronto. Sinalize (qualquer um de {usuarios}) - a mao comeca o sinal, abaixar termina. q sai.", flush=True)
    last_session = None
    ultimo_frame = time.time()
    try:
        while True:
            # read() ja bloqueia ate 1 s; um pacote ruim nao deve derrubar a demo
            try:
                res = src.read()
            except Exception as e:
                print(f"erro lendo frame do P4 ({e}), ignorado", flush=True)
                continue
            if res is None:
                if time.time() - ultimo_frame > 3.0:
                    print(f"sem frames do P4 ha 3s+ ({socket_path} existe? P4 rodando?)", flush=True)
                    ultimo_frame = time.time()
                continue
            ultimo_frame = time.time()

            bgr, ts_ms, session_id, frame_index = res

            if session_id != last_session:
                # P4 reiniciou ou fez replay/seek: os timestamps podem voltar no
                # tempo, o que quebra o detector (timestamps monotonicos) e o
                # segmentador. Recria os dois e reabre o publisher com a sessao.
                if last_session is not None:
                    det = DetectorV3()
                seg = segmentador_calibrado()
                last_session = session_id
                print(f"[SESSAO] Nova sessao P4: {session_id}", flush=True)
                if args.publish:
                    bus = I4BusPublisher(BusProducer(), source_id="cam0",
                                         artifact_version="libre_se-calibrado",
                                         session_id=session_id)

            # tempo em SEGUNDOS, vindo do timestamp do frame (nao do relogio local):
            # o P4 so manda 1 a cada 3 frames, entao o ritmo real e o do ts.
            t = ts_ms / 1000.0
            h, w = bgr.shape[:2]
            aspecto_cam = w / h
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            maos, lado, pose = det.detectar(np.ascontiguousarray(rgb), t)
            presentes = [k for k in range(2) if not np.isnan(maos[k, 0, 0])]
            quadro = {"maos": maos, "lado": lado, "pose": pose} if presentes else None

            sinal = seg.update(quadro, t)
            if sinal is not None:
                t0 = time.time()
                res_dtw = rec.predict(sinal, aspecto_cam)
                dur_ms = int(len(sinal["maos"]) / max(sinal["fps"], 1.0) * 1000)
                resumo = ", ".join(f"{p} {c*100:.0f}%" for p, c in res_dtw["top"])
                print(f">> sinal de {len(sinal['maos'])} quadros ({dur_ms} ms) -> {resumo}"
                      f" | pronto em {time.time() - t0:.2f}s", flush=True)
                aceito = res_dtw["aceito"]
                if aceito is not None:
                    conf = next((c for p, c in res_dtw["top"] if p == aceito), 0.0)
                    if conf >= args.min_confianca:
                        print(f"   RECONHECIDO: {aceito}", flush=True)
                        if bus is not None:
                            # timestamps na mesma base do P4 (ts do ultimo frame)
                            fim_ms = int(ts_ms)
                            bus.publish_sign(
                                label=aceito, confidence=conf,
                                keypoint_frames=[{}] * 2, timestamps_ms=[fim_ms - dur_ms, fim_ms],
                                image_size=(w, h), signer_id=args.signer_id, publish_keypoints=False,
                            )
                    else:
                        print(f"   (confianca {conf:.2f} abaixo do minimo, ignorado)", flush=True)
                else:
                    print(f"   NAO RECONHECIDO (melhor: {res_dtw['melhor']}, distancia/limite {res_dtw['razao']:.2f})",
                          flush=True)

            if args.preview:
                vis = bgr.copy()
                cor = (0, 0, 255) if seg.recording else (0, 200, 0)
                cv2.circle(vis, (vis.shape[1] - 30, 30), 12, cor, -1)
                cv2.imshow("ao_vivo_calibrado_shm (q sai)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            src.close()
        except Exception:
            pass
        if args.preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()