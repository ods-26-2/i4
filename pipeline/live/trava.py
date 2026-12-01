"""
trava.py
=========
Trava de captura "símbolo a símbolo" pro ao vivo.

Antes, o SignSegmenter ficava ligado o tempo todo: qualquer mão acima do quadril abria um trecho, e numa
webcam enquadrada da cintura pra cima (quadril fora da imagem) a mão quase sempre conta como "levantada".
Resultado: trechos de até 6 s com conversa, ajeitar o cabelo, mão parada e transição entre sinais, que
nenhum sinal do treino parece -> DESCONHECIDO.

Com a trava, nada é capturado nem classificado até você liberar. Um sinal por vez:

    PRONTO  --(tecla)-->  CONTAGEM (opcional, ex.: 3-2-1)  -->  GRAVANDO  --(tecla de novo, ou tempo máximo)-->
    CLASSIFICA (1 sinal) --> PRONTO

Os quadros só são guardados durante GRAVANDO. O resto do tempo a câmera aparece no preview, mas não entra
no modelo. A trava não depende de onde vêm as teclas: quem chama passa `apertou=True` no quadro em que a
tecla foi pressionada (cv2.waitKey no preview, msvcrt no console, ou um comando externo).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TravaConfig:
    contagem_ms: int = 0          # 0 = começa a gravar na hora; ex.: 1500 dá tempo de levantar as mãos
    max_ms: int = 4000            # para sozinho depois disso (um sinal raramente passa de 3 s)
    min_ms: int = 400             # trecho menor que isso é descartado (tecla apertada duas vezes sem querer)
    auto_fim_mao_baixa_ms: int = 0  # >0: termina sozinho quando as mãos somem/abaixam por esse tempo


@dataclass
class TravaCaptura:
    cfg: TravaConfig = field(default_factory=TravaConfig)

    def __post_init__(self):
        self.estado = "PRONTO"
        self._t0 = 0
        self._rows: list = []
        self._ts: list = []
        self._sem_mao_desde: int | None = None

    # ---- o que a interface mostra ----
    def rotulo(self, ts: int) -> str:
        if self.estado == "PRONTO":
            return "PRONTO - aperte ESPACO para gravar 1 sinal"
        if self.estado == "CONTAGEM":
            falta = max(0, self.cfg.contagem_ms - (ts - self._t0))
            return f"PREPARE... {falta / 1000:.1f}s"
        return f"GRAVANDO {(ts - self._t0) / 1000:.1f}s - ESPACO para terminar"

    @property
    def gravando(self) -> bool:
        return self.estado == "GRAVANDO"

    def _comecar(self, ts: int):
        self.estado, self._t0, self._rows, self._ts, self._sem_mao_desde = "GRAVANDO", ts, [], [], None

    def _fechar(self):
        rows, tss = self._rows, self._ts
        self.estado, self._rows, self._ts = "PRONTO", [], []
        if len(tss) >= 2 and tss[-1] - tss[0] >= self.cfg.min_ms:
            return rows, tss
        return "CURTO"

    def feed(self, row, ts: int, apertou: bool = False, tem_mao: bool = True):
        """Devolve None (nada a fazer), "CURTO" (trecho descartado) ou (rows, ts) de UM sinal."""
        if self.estado == "PRONTO":
            if apertou:
                if self.cfg.contagem_ms > 0:
                    self.estado, self._t0 = "CONTAGEM", ts
                else:
                    self._comecar(ts)
            return None
        if self.estado == "CONTAGEM":
            if ts - self._t0 >= self.cfg.contagem_ms:
                self._comecar(ts)
            return None
        # GRAVANDO
        self._rows.append(row)
        self._ts.append(ts)
        if apertou or ts - self._t0 >= self.cfg.max_ms:
            return self._fechar()
        if self.cfg.auto_fim_mao_baixa_ms > 0:
            if tem_mao:
                self._sem_mao_desde = None
            else:
                self._sem_mao_desde = self._sem_mao_desde or ts
                if ts - self._sem_mao_desde >= self.cfg.auto_fim_mao_baixa_ms and ts - self._t0 >= self.cfg.min_ms:
                    return self._fechar()
        return None
