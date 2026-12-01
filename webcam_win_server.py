"""
webcam_win_server.py
Roda no Windows: captura a webcam local e envia quadros JPEG via HTTP POST
para o web_shm_publish.py rodando no WSL2 (http://127.0.0.1:8765/frame).

Exemplo:
    python webcam_win_server.py --camera 0 --width 640 --height 480 --fps 25 --port 8765
"""

from __future__ import annotations

import argparse
import http.client
import sys
import time

import cv2


def open_camera(index: int, width: int, height: int, fps: float) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise RuntimeError(f"Não consegui abrir a câmera {index} no Windows.")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def main() -> None:
    ap = argparse.ArgumentParser(description="Cliente HTTP da webcam no Windows -> WSL2")
    ap.add_argument("--host", default="127.0.0.1", help="host do web_shm_publish.py no WSL (padrão: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument(
        "--no-preview",
        action="store_true",
        help="desativa a janela pop-up da câmera no Windows",
    )
    args = ap.parse_args()

    show_preview = not args.no_preview
    win_name = "Webcam Windows (q ou ESC para sair)"

    cap = open_camera(args.camera, args.width, args.height, args.fps)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"câmera {args.camera}: {w}x{h} -> enviando para http://{args.host}:{args.port}/frame")

    interval = 1.0 / max(args.fps, 1.0)
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality]
    conn: http.client.HTTPConnection | None = None
    next_t = time.monotonic()
    n = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if show_preview and (cv2.waitKey(10) & 0xFF) in (ord("q"), 27):
                    break
                time.sleep(0.01)
                continue

            if show_preview:
                cv2.imshow(win_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                # Fecha se o usuário clicar no "X" da janela
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

            now = time.monotonic()
            if now < next_t:
                continue
            next_t = now + interval

            ok_jpg, buf = cv2.imencode(".jpg", frame, encode_params)
            if not ok_jpg:
                continue
            jpg_bytes = buf.tobytes()

            try:
                if conn is None:
                    conn = http.client.HTTPConnection(args.host, args.port, timeout=2.0)
                conn.request(
                    "POST",
                    "/frame",
                    body=jpg_bytes,
                    headers={"Content-Type": "image/jpeg", "Content-Length": str(len(jpg_bytes))},
                )
                resp = conn.getresponse()
                resp.read()
                if n == 0:
                    print("conectado ao web_shm_publish.py no WSL. Ctrl+C para sair.")
                n += 1
            except OSError:
                if conn is not None:
                    conn.close()
                    conn = None
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        if conn is not None:
            conn.close()
        cap.release()
        cv2.destroyAllWindows()
        print(f"{n} frames enviados")


if __name__ == "__main__":
    main()