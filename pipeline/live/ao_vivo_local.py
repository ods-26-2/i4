"""
ao_vivo_local.py
==================
Mesma lógica de ao_vivo.py (extração por frame + SignSegmenter + predict),
mas lendo direto de uma câmera local via OpenCV (cv2.VideoCapture), sem
precisar do servidor C++/shm (que só roda em Linux/WSL). Serve pra testar
localmente no Windows, inclusive com câmera virtual de celular (DroidCam,
EpocCam, etc. aparecem como índice de câmera normal).

Uso:
    python -m pipeline.live.ao_vivo_local --model models/model_versao_final.pt --camera 0
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from pipeline.feature_extraction.expression_features import RollingBaseline, base_features
from pipeline.feature_extraction.landmark_extractor import (
    DEFAULT_MODEL_PATH, LandmarkExtractionConfig, append_hand_velocity,
    ensure_model_downloaded, result_to_feature_vector,
)
from pipeline.live.segmenter import SignSegmenter
from pipeline.model.expression_classifier import ExpressionPredictor
from pipeline.model.expression_rules import RuleConfig, RuleExpressionPredictor
from pipeline.model.predict import SignPredictor
from pipeline.schema.sign_annotation import SignAnnotation

TARGET_FPS = 25.0
SIZE = (224, 224)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--camera", default="0",
                    help="índice da câmera (ex.: 0) OU uma URL de stream (ex.: http://192.168.0.X:4747/video)")
    ap.add_argument("--min-ms", type=int, default=150)
    ap.add_argument("--max-s", type=float, default=6.0)
    ap.add_argument("--expr-model", default=None)
    ap.add_argument("--expr-rules", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--min-confidence", type=float, default=0.5,
                    help="abaixo disso, reporta DESCONHECIDO em vez de chutar a classe mais provável (0 = desliga)")
    ap.add_argument("--preview", action="store_true", help="mostra a janela da câmera (q fecha)")
    args = ap.parse_args()

    predictor = SignPredictor(args.model, device=args.device)

    if args.expr_model:
        expr = ExpressionPredictor(args.expr_model, device=args.device)
    elif args.expr_rules:
        expr = RuleExpressionPredictor(RuleConfig() if args.expr_rules == "padrao" else RuleConfig.load(args.expr_rules))
    else:
        expr = None
    rolling = RollingBaseline(seconds=10.0, fps=25.0)

    cfg = LandmarkExtractionConfig()
    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model_downloaded(DEFAULT_MODEL_PATH))),
        running_mode=vision.RunningMode.IMAGE,
        min_pose_detection_confidence=0.5, min_face_detection_confidence=0.5,
        min_pose_landmarks_confidence=0.5, min_hand_landmarks_confidence=0.5,
    )
    landmarker = vision.HolisticLandmarker.create_from_options(options)
    seg = SignSegmenter(min_ms=args.min_ms, max_ms=int(args.max_s * 1000))

    is_url = args.camera.startswith(("http://", "https://", "rtsp://"))
    cap = None
    if is_url:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise SystemExit(f"Não consegui abrir o stream {args.camera!r}")
        print(f"Câmera aberta via stream {args.camera!r}.", flush=True)
    else:
        idx = int(args.camera)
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
                "(DSHOW/MSMF/padrão). Confirme que o DroidCam está conectado (status no app "
                "do PC e do iPhone) e que nenhum outro programa está usando a câmera."
            )
        # DroidCam (e outras câmeras virtuais) às vezes só entregam frame de verdade
        # com o FOURCC explicitado — sem isso, fica preso numa tela verde "coringa".
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    t_start = time.time()
    print("Câmera aberta. Aguardando sinais... (Ctrl+C pra sair)", flush=True)

    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            ts = int((time.time() - t_start) * 1000)

            if args.preview:
                cv2.imshow("ao_vivo_local (q sai)", bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), SIZE, interpolation=cv2.INTER_AREA)
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            row = result_to_feature_vector(result, cfg)

            if not seg.active:
                rolling.update(base_features(row[None, :])[0])

            estava_ativo = seg.active
            out = seg.feed(row, ts)

            if not estava_ativo and seg.active:
                print(">> Sinal detectado, gravando...", flush=True)
            if estava_ativo and not seg.active and out is None:
                print(">> Trecho descartado (curto demais)", flush=True)
            if out is None:
                continue

            rows, tss = out
            t0 = time.time()
            print(f">> Processando ({tss[-1] - tss[0]} ms, {len(tss)} frames)...", flush=True)

            alvo = np.linspace(tss[0], tss[-1], max(2, int((tss[-1] - tss[0]) / 1000 * TARGET_FPS)))
            idx = np.abs(np.array(tss)[None, :] - alvo[:, None]).argmin(axis=1)
            seq = append_hand_velocity(np.stack([rows[i] for i in idx]), cfg)
            ts_list = np.linspace(tss[0], tss[-1], len(seq)).astype(int).tolist()

            label, conf = predictor.predict(seq, min_confidence=args.min_confidence)
            print(f">> Pronto em {time.time() - t0:.2f}s", flush=True)
            print(SignAnnotation(sinal=label, confianca=conf,
                                  inicio_ms=int(tss[0]), fim_ms=int(tss[-1])).to_json(indent=2), flush=True)

            if expr:
                baseline = rolling.value
                if np.any(baseline):
                    for s in expr.predict_segments(seq, ts_list, baseline=baseline):
                        print(f"  expressão: {s.marker} (conf {s.confidence:.2f})", flush=True)
                else:
                    print("  expressão: aquecendo linha de base (faça um trecho com rosto neutro)", flush=True)
                for b in base_features(seq):
                    rolling.update(b)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if args.preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
