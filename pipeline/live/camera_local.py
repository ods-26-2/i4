"""
camera_local.py
==================
Abertura de câmera local pro modo CALIBRADO (libre_se), em arquivo
separado de ao_vivo_local.py de propósito: esse último é mexido com
frequência (parte do pipeline ao vivo "oficial" do Hugo/I4), e
calibrar_libre_se.py / ao_vivo_calibrado.py não podem depender de algo
que muda por fora do escopo da calibração — se a versão de lá ficar
sem a função por qualquer motivo (como aconteceu), a calibração para
de funcionar sem nenhuma mudança no código da calibração em si.

Mesma lógica de abertura de câmera que já existia solta dentro do
main() de ao_vivo_local.py (backends DSHOW/MSMF/padrão no Windows,
FOURCC MJPG pro DroidCam), só que isolada numa função reaproveitável.

Uso:
    from pipeline.live.camera_local import abrir_fonte
    cap, eh_arquivo = abrir_fonte(args.camera)
"""

from __future__ import annotations

import cv2


def abrir_fonte(camera: str) -> tuple[cv2.VideoCapture, bool]:
    """Abre a fonte de vídeo indicada por --camera: índice de webcam local
    (ex.: "0"), URL de stream (DroidCam/EpocCam/RTSP) ou caminho de um
    arquivo de vídeo. Devolve (cap, eh_arquivo) — eh_arquivo=True quando
    for um arquivo, pra quem só aceita câmera ao vivo (calibrar_libre_se.py,
    ao_vivo_calibrado.py) recusar esse caso com uma mensagem clara."""
    if camera.startswith(("http://", "https://", "rtsp://")):
        cap = cv2.VideoCapture(camera)
        if not cap.isOpened():
            raise SystemExit(f"Não consegui abrir o stream {camera!r}")
        print(f"Câmera aberta via stream {camera!r}.", flush=True)
        return cap, False

    try:
        idx = int(camera)
    except ValueError:
        cap = cv2.VideoCapture(camera)
        if not cap.isOpened():
            raise SystemExit(f"Não consegui abrir o arquivo de vídeo {camera!r}")
        return cap, True

    cap = None
    for backend, nome in ((cv2.CAP_DSHOW, "DSHOW"), (cv2.CAP_MSMF, "MSMF"), (cv2.CAP_ANY, "padrão")):
        tentativa = cv2.VideoCapture(idx, backend)
        if tentativa.isOpened():
            cap = tentativa
            print(f"Câmera aberta com backend {nome}.", flush=True)
            break
        tentativa.release()
    if cap is None:
        raise SystemExit(
            f"Não consegui abrir a câmera de índice {idx} com nenhum backend "
            "(DSHOW/MSMF/padrão). Confirme que a câmera está conectada (ou o DroidCam "
            "ativo, se for o caso) e que nenhum outro programa está usando ela."
        )
    # DroidCam (e outras câmeras virtuais) às vezes só entregam frame de verdade
    # com o FOURCC explicitado — sem isso, fica preso numa tela verde "coringa".
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    return cap, False
