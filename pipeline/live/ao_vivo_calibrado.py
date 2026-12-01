"""
ao_vivo_calibrado.py
======================
Ponte entre o modo CALIBRADO do libre-se (DTW com exemplos da propria pessoa,
pipeline/libre_se/) e o barramento Kafka do I4 (mesmo bus_publisher que
ao_vivo.py ja usa). Resolve o problema de generalizacao visto no classificador
treinado (model_versao_final.pt, 20/20 em treino mas quase zero ao vivo com
sinalizador/camera novos): aqui cada pessoa calibra o vocabulario com os
PROPRIOS exemplos, e o reconhecimento compara contra eles (vizinho mais
proximo por DTW), nao contra um modelo geral.

Suporta um recognizer COMBINADO de varios perfis (--usuarios joao,maria,lucas):
o DTW compara com os exemplos de todos ao mesmo tempo, entao qualquer um dos
calibrados e reconhecido sem precisar trocar de perfil no meio da demo.

Uso:
    python -m pipeline.live.ao_vivo_calibrado --camera 0 --usuarios joao,maria,lucas --preview
    python -m pipeline.live.ao_vivo_calibrado --camera http://192.168.0.8:4747/video \
        --usuarios joao,maria,lucas --calibracao-dir "D:/.../libre-se/calibracao" --publish
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from pipeline.libre_se.calibracao import (PASTA_CALIBRACAO, VOCAB_ARQ, Calibracao,
                                           ReconhecedorCalibrado, ler_vocabulario,
                                           segmentador_calibrado)
from pipeline.libre_se.detector import DetectorV3
from pipeline.live.ao_vivo_local import abrir_fonte


def reconhecedor_combinado(usuarios: list[str], vocab_arq: Path,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="0", help="indice (0), URL de stream (DroidCam) ou arquivo")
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

    bus = None
    if args.publish:
        from ods_bus.client import BusProducer, ensure_topics, topic_for
        from pipeline.bus_publisher import I4BusPublisher
        ensure_topics([topic_for(s) for s in ("ods.i4.keypoints", "ods.i4.sign", "ods.i4.facial_marker")])
        bus = I4BusPublisher(BusProducer(), source_id="cam0", artifact_version="libre_se-calibrado")

    print("Carregando detectores (hands + pose)...", flush=True)
    det = DetectorV3()
    seg = segmentador_calibrado()
    cap, eh_arquivo = abrir_fonte(args.camera)
    if eh_arquivo:
        raise SystemExit("este script precisa de camera (indice ou stream), nao de arquivo de video.")

    print(f"Pronto. Sinalize (qualquer um de {usuarios}) - a mao comeca o sinal, abaixar termina. q sai.", flush=True)
    t_start = time.time()
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            t = time.time()
            h, w = bgr.shape[:2]
            aspecto_cam = w / h
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            maos, lado, pose = det.detectar(np.ascontiguousarray(rgb), t)
            presentes = [k for k in range(2) if not np.isnan(maos[k, 0, 0])]
            quadro = {"maos": maos, "lado": lado, "pose": pose} if presentes else None

            sinal = seg.update(quadro, t)
            if sinal is not None:
                t0 = time.time()
                res = rec.predict(sinal, aspecto_cam)
                dur_ms = int(len(sinal["maos"]) / max(sinal["fps"], 1.0) * 1000)
                resumo = ", ".join(f"{p} {c*100:.0f}%" for p, c in res["top"])
                print(f">> sinal de {len(sinal['maos'])} quadros ({dur_ms} ms) -> {resumo}"
                      f" | pronto em {time.time() - t0:.2f}s", flush=True)
                aceito = res["aceito"]
                if aceito is not None:
                    conf = next((c for p, c in res["top"] if p == aceito), 0.0)
                    if conf >= args.min_confianca:
                        print(f"   RECONHECIDO: {aceito}", flush=True)
                        if bus is not None:
                            now_ms = int(time.time() * 1000)
                            bus.publish_sign(
                                label=aceito, confidence=conf,
                                keypoint_frames=[{}] * 2, timestamps_ms=[now_ms - dur_ms, now_ms],
                                image_size=(w, h), signer_id=args.signer_id, publish_keypoints=False,
                            )
                    else:
                        print(f"   (confianca {conf:.2f} abaixo do minimo, ignorado)", flush=True)
                else:
                    print(f"   NAO RECONHECIDO (melhor: {res['melhor']}, distancia/limite {res['razao']:.2f})",
                          flush=True)

            if args.preview:
                vis = bgr.copy()
                cor = (0, 0, 255) if seg.recording else (0, 200, 0)
                cv2.circle(vis, (vis.shape[1] - 30, 30), 12, cor, -1)
                cv2.imshow("ao_vivo_calibrado (q sai)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if args.preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
