import sys
import cv2
import numpy as np

arg = sys.argv[1] if len(sys.argv) > 1 else "0"

if arg.startswith(("http://", "https://", "rtsp://")):
    backends = ((cv2.CAP_ANY, "url"),)
    src = arg
else:
    backends = ((cv2.CAP_DSHOW, "DSHOW"), (cv2.CAP_MSMF, "MSMF"), (cv2.CAP_ANY, "padrao"))
    src = int(arg)

for backend, nome in backends:
    cap = cv2.VideoCapture(src, backend)
    print(f"\n=== backend {nome} ===")
    print("aberta?", cap.isOpened())
    if not cap.isOpened():
        cap.release()
        continue
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4))
    print(f"resolucao: {w}x{h}  fourcc: {fourcc_str!r}")
    for i in range(5):
        ok, frame = cap.read()
        if not ok:
            print(f"  frame {i}: falha ao ler")
            continue
        print(f"  frame {i}: shape={frame.shape} mean_bgr={frame.mean(axis=(0,1))} std={frame.std():.2f}")
    cap.release()
