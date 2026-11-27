"""
predict.py
===========
Etapa [4] do pipeline em produção (inferência): carrega um checkpoint
treinado e classifica uma sequência de landmarks já extraída pela
etapa [3].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pipeline.model.classifier import load_checkpoint, load_checkpoint_meta


class SignPredictor:
    def __init__(self, model_path: str | Path, device: str = "cpu"):
        self.device = device
        self.model, self.label_classes = load_checkpoint(model_path, map_location=device)
        self.model.to(device)
        self.model.eval()
        # Mesmo pré-processamento do treino: se o modelo foi treinado com
        # 1 a cada N frames, a inferência tem que fazer o mesmo.
        meta = load_checkpoint_meta(model_path, map_location=device)
        self.frame_stride = max(1, int(meta.get("frame_stride", 1)))

    # Abaixo disso, a predição é tratada como "incerta demais" por quem
    # chama predict() com min_confidence — evita forçar uma classe em
    # trechos ambíguos (transição mal cortada, sinal não visto, ruído).
    UNKNOWN_LABEL = "DESCONHECIDO"

    def predict(self, sequence: np.ndarray, min_confidence: float = 0.0) -> tuple[str, float]:
        """Recebe uma sequência (T, F) e devolve (rótulo previsto, confiança em [0, 1]).
        A subamostragem de frames do treino (frame_stride) é aplicada aqui.

        `min_confidence` (0 = desligado, comportamento antigo): se a maior
        probabilidade ficar abaixo disso, devolve UNKNOWN_LABEL em vez de
        forçar a classe mais provável — o modelo erra "chutando" sinais
        parecidos principalmente nessa faixa de baixa confiança."""
        if self.frame_stride > 1:
            sequence = sequence[:: self.frame_stride]
        tensor = torch.from_numpy(sequence.astype(np.float32)).unsqueeze(0).to(self.device)
        lengths = torch.tensor([tensor.shape[1]], dtype=torch.long)
        with torch.no_grad():
            logits = self.model(tensor, lengths)
            probs = F.softmax(logits, dim=-1).squeeze(0)
            confidence, idx = torch.max(probs, dim=-1)
        conf = float(confidence.item())
        if conf < min_confidence:
            return self.UNKNOWN_LABEL, conf
        return self.label_classes[idx.item()], conf