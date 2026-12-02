"""
web_shm_publish.py
Roda no Linux/WSL2: sobe um servidor HTTP que recebe quadros JPEG do Windows
(POST /frame) e publica BGR8 (P4R1) no SHM via GStreamer.

Exemplo:
    python3 web_shm_publish.py --port 8765
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import struct
import threading
import time
import uuid

import cv2
import gi
import numpy as np

gi.require_version("Gst", "1.0")
from gi.repository import Gst

from pipeline.live.p4_smh_reader import P4_SOCKETS

Gst.init(None)


def criar_cabecalho_p4r1(
    source_id: str,
    session_id: str,
    frame_id: int,
    width: int,
    height: int,
    data_size: int,
    ts_monotonic_ns: int,
    ts_monotonic_raw_ns: int,
) -> bytes:
    campos = {
        "source_id": source_id,
        "session_id": session_id,
        "frame_id": frame_id,
        "timestamp": ts_monotonic_ns,
        "width": width,
        "height": height,
        "format": "BGR8",
        "raw": False,
        "data_size": data_size,
        "timestamp_monotonic_raw_ns": ts_monotonic_raw_ns,
        "timestamp_monotonic_raw_clock": "CLOCK_MONOTONIC_RAW",
    }
    conteudo = json.dumps(campos).encode("utf-8")
    return b"P4R1" + struct.pack("!I", len(conteudo)) + conteudo


class ShmBgrPublisher:
    def __init__(self, socket_path: str, width: int, height: int):
        if os.path.lexists(socket_path):
            raise RuntimeError(
                f"O socket SHM já existe: {socket_path}. "
                f"Se não houver outro processo ativo, remova com: rm -f {socket_path}"
            )
        desc = (
            "appsrc name=source is-live=true "
            "format=time do-timestamp=true block=true "
            "caps=application/x-ods-frame,version=1,"
            f"width={width},height={height},storage-bits=24,framerate=0/1 "
            f"! shmsink socket-path={socket_path} "
            "shm-size=33554432 wait-for-connection=false sync=false"
        )
        self.socket_path = socket_path
        self.width = width
        self.height = height
        self.pipeline = Gst.parse_launch(desc)
        self.source = self.pipeline.get_by_name("source")
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self.release()
            raise RuntimeError("Falha ao iniciar shmsink GStreamer.")

    def publish(self, cabecalho: bytes, frame_bytes: bytes) -> None:
        pacote = cabecalho + frame_bytes
        buf = Gst.Buffer.new_allocate(None, len(pacote), None)
        buf.fill(0, pacote)
        res = self.source.emit("push-buffer", buf)
        if res != Gst.FlowReturn.OK:
            raise RuntimeError(f"Falha ao publicar frame no SHM: {res}")

    def release(self) -> None:
        self.pipeline.set_state(Gst.State.NULL)
        if os.path.lexists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass


class FrameInbox:
    def __init__(self):
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._latest_jpg: bytes | None = None

    def put(self, jpg: bytes) -> None:
        with self._lock:
            self._latest_jpg = jpg
            self._event.set()

    def get(self, timeout: float = 0.2) -> bytes | None:
        if not self._event.wait(timeout=timeout):
            return None
        with self._lock:
            jpg = self._latest_jpg
            self._latest_jpg = None
            self._event.clear()
            return jpg


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 16


def make_handler(inbox: FrameInbox):
    class FrameHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            pass

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/health"):
                body = b"OK\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/frame":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            jpg = self.rfile.read(length)
            inbox.put(jpg)
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()

    return FrameHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Servidor HTTP (WSL) -> P4R1 BGR8 -> SHM (GStreamer)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--socket", default=P4_SOCKETS["file"],
                    help=f"caminho do socket SHM (padrão: {P4_SOCKETS['file']})")
    ap.add_argument("--source-id", default="webcam0")
    ap.add_argument("--preview", action="store_true", help="mostra o quadro BGR8 enviado ao SHM")
    args = ap.parse_args()

    inbox = FrameInbox()
    server = ReusableThreadingHTTPServer((args.host, args.port), make_handler(inbox))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    print(f"aguardando frames do Windows em http://{args.host}:{args.port}/frame ...", flush=True)

    session_id = str(uuid.uuid4())
    pub: ShmBgrPublisher | None = None
    n = 0

    try:
        while True:
            jpg = inbox.get(timeout=0.2)
            if jpg is None:
                continue

            bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue

            h, w = bgr.shape[:2]
            if pub is None:
                pub = ShmBgrPublisher(args.socket, w, h)
                print(f"primeiro frame recebido ({w}x{h}) -> publicando BGR8 em {args.socket} (sessão {session_id})", flush=True)
            elif (w, h) != (pub.width, pub.height):
                bgr = cv2.resize(bgr, (pub.width, pub.height), interpolation=cv2.INTER_AREA)

            ts_mono = time.monotonic_ns()
            ts_raw = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
            frame_bytes = bgr.tobytes()
            cab = criar_cabecalho_p4r1(
                args.source_id, session_id, n, pub.width, pub.height, len(frame_bytes), ts_mono, ts_raw
            )
            pub.publish(cab, frame_bytes)
            n += 1

            if args.preview:
                cv2.imshow("SHM BGR8 preview (q para sair)", bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        if pub is not None:
            pub.release()
        cv2.destroyAllWindows()
        print(f"{n} frames publicados em {args.socket}")


if __name__ == "__main__":
    main()