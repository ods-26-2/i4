"""
calibrar_libre_se.py
======================
Calibracao do modo CALIBRADO (DTW), standalone, so com o que esta no
repositorio ODS - cada pessoa do grupo roda isso na propria casa, sem
precisar da pasta separada do projeto libre-se. Mesma logica de gravacao do
libras_camera.py (iniciar_calibracao/tratar_exemplo), em terminal.

Depois de calibrar, suba a pasta calibracao/<seu_usuario>/ (ela so tem
pontos/coordenadas, nenhuma imagem) e o ao_vivo_calibrado.py --usuarios
combina a sua com a dos outros.

Uso:
    python -m pipeline.live.calibrar_libre_se --usuario seu_nome --camera 0
    python -m pipeline.live.calibrar_libre_se --usuario seu_nome --camera http://192.168.0.8:4747/video --preview
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from pipeline.libre_se.calibracao import (PASTA_CALIBRACAO, VOCAB_ARQ, Calibracao,
                                           avaliar_exemplo, sequencia, segmentador_calibrado)
from pipeline.libre_se.detector import DetectorV3
from pipeline.live.ao_vivo_local import abrir_fonte
from pipeline.live.teclado import Teclado


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usuario", required=True, help="seu perfil (calibracao/<usuario>/)")
    ap.add_argument("--camera", default="0", help="indice (0), URL de stream (DroidCam) ou arquivo")
    ap.add_argument("--vocabulario", default=str(VOCAB_ARQ))
    ap.add_argument("--calibracao-dir", default=str(PASTA_CALIBRACAO))
    ap.add_argument("--preview", action="store_true", help="mostra a janela da camera (recomendado)")
    args = ap.parse_args()

    cal = Calibracao(usuario=args.usuario, vocab_arq=Path(args.vocabulario),
                     pasta_base=Path(args.calibracao_dir))
    print(f"Calibrando '{cal.usuario}' em {cal.pasta} - {len(cal.palavras)} palavra(s), "
          f"{cal.repeticoes} repeticoes cada.", flush=True)

    idx = cal.proxima_incompleta(0)
    if idx is None:
        print("Ja esta tudo calibrado (repeticoes completas em todas as palavras).")
        return
    rec_cal = cal.reconhecedor()  # None se ainda nao tem nada
    sessao: dict[str, list] = {}

    det = DetectorV3()
    seg = segmentador_calibrado()
    cap, eh_arquivo = abrir_fonte(args.camera)
    if eh_arquivo:
        raise SystemExit("precisa de camera (indice ou stream), nao de arquivo de video.")
    teclado = Teclado(usar_janela=args.preview)

    print(f"\nFaca o sinal e ABAIXE A MAO pra terminar cada repeticao. N/P pula pra outra palavra, "
          f"D desfaz o ultimo exemplo, Q sai (retoma de onde parou da proxima vez).")
    print(f"palavra {idx + 1}/{len(cal.palavras)}: {cal.palavras[idx]} ({cal.n(cal.palavras[idx])}/{cal.repeticoes})",
          flush=True)

    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            t = time.time()
            h, w = bgr.shape[:2]
            aspecto_cam = w / h
            tecla = teclado.ler()
            if tecla == "q":
                break
            if tecla in ("n", "p"):
                idx = (idx + (1 if tecla == "n" else -1)) % len(cal.palavras)
                seg.reset()
                print(f"palavra {idx + 1}/{len(cal.palavras)}: {cal.palavras[idx]} "
                      f"({cal.n(cal.palavras[idx])}/{cal.repeticoes})", flush=True)
            if tecla == "d":
                palavra = cal.palavras[idx]
                if cal.apagar_ultimo(palavra):
                    print(f"  desfeito o ultimo exemplo de '{palavra}' ({cal.n(palavra)}/{cal.repeticoes})",
                          flush=True)

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            maos, lado, pose = det.detectar(np.ascontiguousarray(rgb), t)
            presentes = [k for k in range(2) if not np.isnan(maos[k, 0, 0])]
            quadro = {"maos": maos, "lado": lado, "pose": pose} if presentes else None

            sinal = seg.update(quadro, t)
            if sinal is not None:
                palavra = cal.palavras[idx]
                seq = sequencia(sinal, aspecto_cam)
                if seq is None:
                    print("  sinal curto demais, repita.", flush=True)
                else:
                    problema = avaliar_exemplo(rec_cal, palavra, seq, sessao.get(palavra, []))
                    cal.salvar(palavra, sinal, aspecto_cam, sinal.get("fps", 30.0))
                    sessao.setdefault(palavra, []).append(seq)
                    n = cal.n(palavra)
                    print(f"  {palavra}: exemplo {n}/{cal.repeticoes}" + (f"  ({problema})" if problema else ""),
                          flush=True)
                    if n >= cal.repeticoes:
                        novos = sessao.pop(palavra, [])
                        if rec_cal is None:
                            rec_cal = cal.reconhecedor()
                        elif palavra in rec_cal.classes:
                            rec_cal = cal.reconhecedor()
                        else:
                            rec_cal = rec_cal.adicionar(palavra, novos)
                        prox = cal.proxima_incompleta(idx + 1)
                        if prox is None:
                            print("\nCalibracao completa! Rode a conferencia com --conferencia "
                                  "ou passe pro ao_vivo_calibrado.py.", flush=True)
                            break
                        idx = prox
                        print(f"palavra {idx + 1}/{len(cal.palavras)}: {cal.palavras[idx]} "
                              f"({cal.n(cal.palavras[idx])}/{cal.repeticoes})", flush=True)

            if args.preview:
                vis = bgr.copy()
                cor = (0, 0, 255) if seg.recording else (0, 200, 0)
                cv2.rectangle(vis, (0, 0), (vis.shape[1], 60), (0, 0, 0), -1)
                cv2.putText(vis, f"{cal.palavras[idx]} ({cal.n(cal.palavras[idx])}/{cal.repeticoes})",
                           (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, cor, 2)
                cv2.putText(vis, "N/P troca, D desfaz, Q sai", (12, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                cv2.imshow("calibrar_libre_se (q sai)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        teclado.fechar()
        cap.release()
        if args.preview:
            cv2.destroyAllWindows()

    faltam = [p for p in cal.palavras if cal.n(p) < cal.repeticoes]
    if faltam:
        print(f"\nAinda faltam {len(faltam)} palavra(s): {', '.join(faltam)}. Rode de novo pra continuar.")
    if rec_cal is not None:
        c = rec_cal.conferencia()
        if c["total"]:
            print(f"Conferencia: {c['certos']}/{c['total']} certos, {c['errados']} trocados, "
                  f"{c['recusados']} recusados.")
            for p, q, r in c["parecidos"][:5]:
                print(f"  PARECIDOS: '{p}' e '{q}' -> refaca um deles mais diferente/caprichado")


if __name__ == "__main__":
    main()
