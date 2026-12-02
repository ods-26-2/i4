"""ao_vivo.py: lê frames da shm, segmenta por pausa e roda o pipeline."""
import argparse, os, time
from collections import deque
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import os
from pipeline.live.leitor import FrameReader
from pipeline.feature_extraction.landmark_extractor import extract_landmarks
from pipeline.model.predict import SignPredictor
from pipeline.schema.sign_annotation import SignAnnotation

from pipeline.feature_extraction.expression_features import RollingBaseline, base_features
from pipeline.model.expression_classifier import ExpressionPredictor
from pipeline.model.expression_rules import RuleConfig, RuleExpressionPredictor
from pipeline.schema.facial_marker import FacialMarker

from ods_bus.client import BusProducer
from pipeline.bus_publisher import I4BusPublisher
from pipeline.feature_extraction.landmark_extractor import sequence_to_keypoint_frames

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from pipeline.feature_extraction.landmark_extractor import (
    LandmarkExtractionConfig, ensure_model_downloaded, DEFAULT_MODEL_PATH,
    result_to_feature_vector, append_hand_velocity, sequence_to_keypoint_frames,
)
from pipeline.live.segmenter import SignSegmenter


from pipeline.live.p4_smh_reader import P4_SOCKETS, P4ShmSource


TARGET_FPS = 25.0        # o mesmo do PreprocessConfig (o treino usou isso)
SIZE = (224, 224)        # idem, resize esticado como no video_preprocessor


# def abrir():
#     while True:
#         try:
#             return FrameReader(SHM)
#         except (FileNotFoundError, AssertionError):
#             time.sleep(0.5)


def preparar(buf):
    """buf: [(bgr, ts_ms)] -> (frames RGB 224x224 a 25 fps, duração_ms).
    O servidor só grava 1 a cada 3 frames e só com rosto detectado, então os
    timestamps têm buracos. Reamostra por timestamp pra recuperar os 25 fps."""
    ts = np.array([t for _, t in buf], dtype=np.float64)
    dur = ts[-1] - ts[0]
    n = max(2, int(round(dur / 1000 * TARGET_FPS)))
    alvo = np.linspace(ts[0], ts[-1], n)
    idx = np.abs(ts[None, :] - alvo[:, None]).argmin(axis=1)

    cache = {}
    frames = []
    for i in idx:
        if i not in cache:
            rgb = cv2.cvtColor(buf[i][0], cv2.COLOR_BGR2RGB)
            cache[i] = cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA)
        frames.append(cache[i])
    return frames, int(dur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gap", type=float, default=1.0, help="s sem frame novo = fim do sinal")
    ap.add_argument("--end-ms", type=int, default=5000, help="ms com a mão abaixada para fechar o sinal")
    ap.add_argument("--min-ms", type=int, default=150, help="ignora trechos menores que isso")
    ap.add_argument("--max-s", type=float, default=6.0, help="corta trechos mais longos que isso")
    ap.add_argument("--expr-model", default=None, help="modelo treinado de expressões (.pt)")
    ap.add_argument("--expr-rules", default=None, help="expressões por regras: 'padrao' ou caminho do json de limiares")
    ap.add_argument("--publish", action="store_true", help="publica no barramento (sem isso, só imprime)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--p4-source", choices=sorted(P4_SOCKETS), default="imx519",
                    help="fonte do P4 para escolher o socket SHM padrão")
    ap.add_argument("--socket", default=None,
                    help="caminho do socket SHM do P4 (sobrescreve --p4-source)")
    ap.add_argument("--save-frames-dir", default="capturas/ao_vivo",
                    help="pasta base onde salvar os PNGs de cada trecho reconhecido (vazio = desliga)")
    ap.add_argument("--min-confidence", type=float, default=0.5,
                    help="abaixo disso, reporta DESCONHECIDO em vez de chutar a classe mais provável (0 = desliga)")
    ap.add_argument("--source", choices=list(P4_SOCKETS), default="imx519")
    
    args = ap.parse_args()

    predictor = SignPredictor(args.model, device=args.device)
    # reader = abrir()
    # inode = os.fstat(reader.f.fileno()).st_ino

    socket_path = args.socket or P4_SOCKETS[args.p4_source]
    

    if not os.path.exists(socket_path):
        raise RuntimeError(f"socket {socket_path} ainda não existe")
    
    def abrir_p4(caminho):
        while True:
            src = None
            try:
                src = P4ShmSource(caminho)
                return src
            except Exception as e:
                if src is not None:
                    src.close()
                print(f"aguardando P4 ({e})", flush=True)
                time.sleep(1.0)
    
    
    # src = P4ShmSource(socket_path=socket_path)
    
    src = abrir_p4(args.socket or P4_SOCKETS[args.source])

    last_session = None
    buf, last = [], time.time()
    print(f"Aguardando frames em {socket_path}...", flush=True)
    

    if args.publish:
        from ods_bus.client import BusProducer, ensure_topics, topic_for

    if args.publish:
        ensure_topics([topic_for(s) for s in (
            "ods.i4.keypoints", "ods.i4.sign", "ods.i4.facial_marker"
        )])
    
    
    bus = None
    if args.publish:
        from ods_bus.client import ensure_topics, topic_for
        ensure_topics([topic_for(s) for s in ("ods.i4.keypoints", "ods.i4.sign", "ods.i4.facial_marker")])
        # artifact_version reflete o arquivo de checkpoint carregado (--model),
        # em vez do default hardcoded do publisher (modelo antigo de 20 classes)
        bus = I4BusPublisher(BusProducer(), source_id="cam0", artifact_version=Path(args.model).stem)
    
    # bus = I4BusPublisher(BusProducer(), source_id="cam0")
    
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
    # seg = SignSegmenter(min_ms=args.min_ms, max_ms=int(args.max_s * 1000))
    # seg = SignSegmenter(
    #     start_ms=150,
    #     end_ms=args.end_ms,
    #     pre_ms=200,
    #     min_ms=args.min_ms,
    #     max_ms=int(args.max_s * 1000),
    #     lost_ms=1500
    # )
    
    
    seg = SignSegmenter(
        start_ms=150,
        end_ms=args.end_ms,
        pre_ms=300,
        min_ms=args.min_ms,
        max_ms=int(args.max_s * 1000),
        lost_ms=1500
    )
    
    
    rolling = RollingBaseline(seconds=10.0, fps=25.0)
    save_base_dir = Path(args.save_frames_dir) if args.save_frames_dir else None
    pre_frames = deque(maxlen=60)
    sinal_seq = 0
    seg_dir = None
    seg_saved = 0
    seg_start_ts = None

    def _salvar_frame_png(destino_dir: Path, ordem: int, f_idx: int, f_ts: int, img_bgr: np.ndarray):
        caminho = destino_dir / f"frame_{ordem:04d}_idx{f_idx}_{f_ts}.png"
        cv2.imwrite(str(caminho), img_bgr)

    while True:
        res = src.read()
        if res is None:
            continue
        
        bgr, ts, session_id, frame_index = res

        if session_id != last_session:            # P4 reiniciou ou fez replay/seek
            seg.reset()
            pre_frames.clear()
            seg_dir = None
            seg_saved = 0
            seg_start_ts = None
            last_session = session_id
            print(f"[SESSÃO] Nova sessão P4: {session_id}", flush=True)
            if args.publish:
                bus = I4BusPublisher(BusProducer(), source_id="cam0",
                                     artifact_version=Path(args.model).stem,
                                     session_id=session_id)  
        
    # while True:
    # # o servidor recria o arquivo quando o cliente reconecta
    #     try:
    #         if os.stat(SHM).st_ino != inode:
    #             reader.close()
    #             reader = abrir()
    #             inode = os.fstat(reader.f.fileno()).st_ino
    #             seg.reset()
    #     except FileNotFoundError:
    #         pass

    #     res = reader.ler()
    #     if res is None:
    #         time.sleep(0.005)
    #         continue

        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), SIZE, interpolation=cv2.INTER_AREA)
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        row = result_to_feature_vector(result, cfg)

        # a baseline de expressão precisa de frames em repouso: alimenta só quando não há sinal ativo
        if not seg.active:
            rolling.update(base_features(row[None, :])[0])

        estava_ativo = seg.active
        out = seg.feed(row, ts)

        if not estava_ativo:
            pre_frames.append((frame_index, ts, bgr))

        if not estava_ativo and seg.active:
            sinal_seq += 1
            seg_saved = 0
            seg_start_ts = seg.ts[0] if seg.ts else ts
            if save_base_dir is not None:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                seg_dir = save_base_dir / f"sinal_{sinal_seq:04d}_{stamp}"
                seg_dir.mkdir(parents=True, exist_ok=True)
                for p_idx, p_ts, p_bgr in pre_frames:
                    if p_ts >= seg_start_ts:
                        seg_saved += 1
                        _salvar_frame_png(seg_dir, seg_saved, p_idx, p_ts, p_bgr)
                print(f"[INÍCIO sinal #{sinal_seq}] ts={seg_start_ts} ms | frame={frame_index} | pasta={seg_dir}", flush=True)
            else:
                seg_dir = None
                print(f"[INÍCIO sinal #{sinal_seq}] ts={seg_start_ts} ms | frame={frame_index}", flush=True)
        elif seg.active and seg_dir is not None:
            seg_saved += 1
            _salvar_frame_png(seg_dir, seg_saved, frame_index, ts, bgr)

        if estava_ativo and not seg.active and out is None:
            info_pasta = f" | pngs_salvos={seg_saved} em {seg_dir}" if seg_dir is not None else ""
            print(f"[FIM sinal #{sinal_seq}] descartado (curto demais){info_pasta}", flush=True)
            seg_dir = None
            seg_saved = 0
            seg_start_ts = None

        if out is None:
            continue

        rows, tss = out
        t0 = time.time()
        dur_ms = int(tss[-1] - tss[0])

        print(f">> Processando sinal #{sinal_seq} ({dur_ms} ms, {len(tss)} frames)...", flush=True)

        alvo = np.linspace(tss[0], tss[-1], max(2, int((tss[-1] - tss[0]) / 1000 * TARGET_FPS)))
        idx = np.abs(np.array(tss)[None, :] - alvo[:, None]).argmin(axis=1)
        seq = append_hand_velocity(np.stack([rows[i] for i in idx]), cfg)
        ts_list = np.linspace(tss[0], tss[-1], len(seq)).astype(int).tolist()

        label, conf = predictor.predict(seq, min_confidence=args.min_confidence)
        dt = time.time() - t0
        info_pasta = f" | pngs_salvos={seg_saved} em {seg_dir}" if seg_dir is not None else ""
        print(
            f"[FIM sinal #{sinal_seq}] sinal={label} | conf={conf:.2f} | "
            f"duracao={dur_ms} ms | frames={len(tss)} | proc={dt:.2f} s{info_pasta}",
            flush=True,
        )
        print(SignAnnotation(sinal=label, confianca=conf,
                             inicio_ms=int(tss[0]), fim_ms=int(tss[-1])).to_json(indent=2), flush=True)
        seg_dir = None
        seg_saved = 0
        seg_start_ts = None


        if args.publish:
            bus.publish_sign(label=label, confidence=conf,
                             keypoint_frames=sequence_to_keypoint_frames(seq),
                             timestamps_ms=ts_list, image_size=(bgr.shape[1], bgr.shape[0]),
                             publish_keypoints=False)

        if expr:
            baseline = rolling.value
            if np.any(baseline):
                segs = expr.predict_segments(seq, ts_list, baseline=baseline)
                for s in segs:
                    print(f"  expressão: {s.marker} (conf {s.confidence:.2f})", flush=True)
                    if args.publish:
                        bus.publish_facial_marker(FacialMarker(s.marker, s.confidence, s.start_ms, s.end_ms))
                    else:
                        print("  expressão: aquecendo linha de base", flush=True)
                    for b in base_features(seq):
                        rolling.update(b)
            else:
                print(f"trecho curto demais ({len(buf)} frames), ignorado")
            buf = []
        else:
            time.sleep(0.005)


if __name__ == "__main__":
    main()