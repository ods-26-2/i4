"""
detector.py
============
So o DetectorV3 (duas maos + pose, mesmos detectores/limiares do libre-se)
extraido de extrair_minds_v3.py do projeto libre-se - o resto daquele arquivo
e so o pipeline de extracao dos videos do MINDS, que nao usamos aqui.

Os modelos (.task) sao baixados na 1a vez, mesmo esquema do
pipeline.feature_extraction.landmark_extractor do nosso proprio projeto.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import numpy as np

DEFAULT_MODEL_DIR = Path(__file__).parent / "models"
HAND_MODEL = DEFAULT_MODEL_DIR / "hand_landmarker.task"
POSE_MODEL = DEFAULT_MODEL_DIR / "pose_landmarker_lite.task"
HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")


def _garantir_modelo(caminho: Path, url: str) -> Path:
    if caminho.exists() and caminho.stat().st_size > 1_000_000:
        return caminho
    caminho.parent.mkdir(parents=True, exist_ok=True)
    print(f"Baixando {caminho.name}...", flush=True)
    try:
        tmp = caminho.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(caminho)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Nao consegui baixar o modelo ({e}).\nBaixe manualmente em {url}\ne salve como {caminho}")
    return caminho


def garantir_modelo_hand(caminho: Path = HAND_MODEL) -> Path:
    return _garantir_modelo(caminho, HAND_URL)


def garantir_modelo_pose(caminho: Path = POSE_MODEL) -> Path:
    return _garantir_modelo(caminho, POSE_URL)


def criar_detectores(hand_model: Path = HAND_MODEL, pose_model: Path = POSE_MODEL):
    """Hand Landmarker (2 maos) + Pose Landmarker, modo IMAGEM (igual ao libre-se)."""
    import mediapipe as mp
    v = mp.tasks.vision
    maos = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=hand_model.read_bytes()),
        num_hands=2, running_mode=v.RunningMode.IMAGE,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5))
    pose = v.PoseLandmarker.create_from_options(v.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=pose_model.read_bytes()),
        num_poses=1, running_mode=v.RunningMode.IMAGE,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
        output_segmentation_masks=False))
    return maos, pose


class DetectorV3:
    """Duas maos + pose com os MESMOS detectores/limiares da calibracao do
    libre-se. A pose (nariz e ombros) muda devagar: roda a cada `pose_cada`
    segundos e o ultimo resultado e reaproveitado."""

    def __init__(self, hand_model: Path | None = None, pose_model: Path | None = None,
                 pose_cada: float = 0.2) -> None:
        hand_model = garantir_modelo_hand(hand_model or HAND_MODEL)
        pose_model = garantir_modelo_pose(pose_model or POSE_MODEL)
        self.maos, self.pose = criar_detectores(hand_model, pose_model)
        self.pose_cada = pose_cada
        self._pose: np.ndarray | None = None
        self._t_pose = -1e9

    def detectar(self, imagem, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """imagem RGB (numpy) ou mp.Image -> (maos (2,21,3), lado (2,), pose (33,4)), NaN = ausente."""
        import mediapipe as mp
        img = mp.Image(mp.ImageFormat.SRGB, data=imagem) if isinstance(imagem, np.ndarray) else imagem
        maos = np.full((2, 21, 3), np.nan)
        lado = np.full(2, -1)
        res = self.maos.detect(img)
        if res and res.hand_landmarks:
            for k, mao in enumerate(res.hand_landmarks[:2]):
                maos[k] = [(q.x, q.y, q.z) for q in mao]
                if res.handedness and len(res.handedness) > k and res.handedness[k]:
                    lado[k] = 1 if res.handedness[k][0].category_name.lower().startswith("r") else 0
        if self._pose is None or t - self._t_pose >= self.pose_cada:
            self._pose = np.full((33, 4), np.nan)
            rp = self.pose.detect(img)
            if rp and rp.pose_landmarks:
                self._pose[:] = [(q.x, q.y, q.z, getattr(q, "visibility", 1.0) or 0.0)
                                 for q in rp.pose_landmarks[0]]
            self._t_pose = t
        return maos, lado, self._pose.copy()
