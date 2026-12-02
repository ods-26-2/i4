import struct, json, time
import numpy as np, cv2
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
from time import clock_gettime_ns, CLOCK_MONOTONIC, CLOCK_MONOTONIC_RAW

Gst.init(None)


P4_SOCKETS = {
    "imx519": "/tmp/p4_imx519_shm",
    "imx477": "/tmp/p4_imx477_shm",
    "file": "/tmp/p4_file_shm",
}


def ler_cabecalho(pacote: bytes):
    # copiado de p4/shm_protocol.py (evita importar o pacote do P4)
    if len(pacote) < 8 or pacote[:4] != b"P4R1":
        raise ValueError("cabeçalho inválido")
    n = struct.unpack("!I", pacote[4:8])[0]
    campos = json.loads(pacote[8:8 + n].decode("utf-8"))
    return campos, 8 + n


def raw_para_bgr(data: memoryview, w: int, h: int, fmt: str) -> np.ndarray:
    if fmt == "BGR8":
        esperado = w * h * 3
        if len(data) != esperado:
            raise ValueError(f"tamanho BGR8 inválido: {len(data)} (esperado {esperado})")
        return np.frombuffer(data, np.uint8, esperado).reshape(h, w, 3).copy()
    if fmt == "RG10":
        esperado = w * h * 2
        if len(data) != esperado:
            raise ValueError(f"tamanho RG10 inválido: {len(data)} (esperado {esperado})")
        # RAW10 na Jetson Orin (T_R16): 10 bits úteis nos bits superiores, alinhado a p4/src/image_processing.py
        raw16 = np.frombuffer(data, "<u2", w * h).reshape(h, w)
        raw10 = (raw16 >> 6).astype(np.float32)
        linear = np.maximum(raw10 - 64.0, 0.0)
        mosaico16 = np.clip(linear * (65535.0 / 959.0), 0, 65535).astype(np.uint16)
        bgr = cv2.cvtColor(mosaico16, cv2.COLOR_BayerRGGB2BGR).astype(np.float32) / 65535.0
        # balanço de branco "gray world" + gama 2.2
        brilho = bgr.mean(axis=2)
        mascara = (brilho > 0.03) & (bgr.max(axis=2) < 0.85)
        if np.count_nonzero(mascara) > 1000:
            medias = bgr[mascara].mean(axis=0)
            ganhos = np.clip(medias[1] / np.maximum(medias, 0.001), 0.4, 3.0)
            bgr *= ganhos
        bgr = np.power(np.clip(bgr, 0.0, 1.0), 1.0 / 2.2)
        return np.round(bgr * 255.0).astype(np.uint8)
    raise ValueError(f"formato não suportado: {fmt}")


class P4ShmSource:
    def __init__(self, socket_path=P4_SOCKETS["imx519"], width=None, height=None, storage_bits=None):
        caps_parts = ["application/x-ods-frame", "version=1"]
        if width is not None:
            caps_parts.append(f"width={width}")
        if height is not None:
            caps_parts.append(f"height={height}")
        if storage_bits is not None:
            caps_parts.append(f"storage-bits={storage_bits}")
        if width is not None or height is not None or storage_bits is not None:
            caps_parts.append("framerate=0/1")
        caps = ",".join(caps_parts)

        desc = (
            f"shmsrc socket-path={socket_path} is-live=true do-timestamp=true "
            f"! {caps} "
            "! appsink name=sink max-buffers=1 drop=true sync=false emit-signals=false"
        )
        self.socket_path = socket_path
        
        self.pipeline = Gst.parse_launch(desc)
        self.sink = self.pipeline.get_by_name("sink")
        ret = self.pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            self.pipeline.set_state(Gst.State.NULL)
            raise RuntimeError(f"não consegui abrir o shmsrc em {socket_path} (o P4 está rodando?)")

    def read(self, timeout_s=1.0):
        """(bgr, epoch_ms, session_id, frame_index) ou None se não chegou quadro."""
        sample = self.sink.emit("try-pull-sample", int(timeout_s * Gst.SECOND))
        if sample is None:
            return None
        buf = sample.get_buffer()
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            campos, ini = ler_cabecalho(bytes(info.data[:65536]))  # só o cabeçalho
            fim = ini + campos["data_size"]
            if fim > len(info.data):
                raise ValueError(f"pacote SHM truncado: {len(info.data)} < {fim}")
            bgr = raw_para_bgr(memoryview(info.data)[ini:fim],
                               campos["width"], campos["height"], campos["format"])
        finally:
            buf.unmap(info)

        # timestamp -> epoch ms (idade do quadro subtraída de "agora")
        if campos.get("timestamp_monotonic_raw_ns") is not None:
            ts, now = campos["timestamp_monotonic_raw_ns"], clock_gettime_ns(CLOCK_MONOTONIC_RAW)
        elif campos.get("timestamp") is not None:
            ts, now = campos["timestamp"], clock_gettime_ns(CLOCK_MONOTONIC)
        else:  # replay de arquivo: só existe o instante de reprodução
            ts, now = campos["received_at_monotonic_raw_ns"], clock_gettime_ns(CLOCK_MONOTONIC_RAW)
        epoch_ms = int((time.time_ns() - (now - ts)) / 1e6)

        self.session_id = campos["session_id"]
        self.frame_index = campos["frame_id"]
        return bgr, epoch_ms, campos["session_id"], campos["frame_id"]

    def close(self):
        self.pipeline.set_state(Gst.State.NULL)