
import numpy as np


class SignSegmenter:
    """
    Segmenta sinais usando a posição das mãos.

    Estados:
      - Inativo: aguardando mão levantada.
      - Ativo: capturando o sinal.
      - Encerrando: aguardando confirmação de mão abaixada.
    """

    def __init__(
        self,
        start_ms=150,
        end_ms=900,
        pre_ms=200,
        min_ms=300,
        max_ms=6000,
        margin=0.15,
        fallback_y=1.2,
        lost_ms=1500
    ):
        self.start_ms = start_ms
        self.end_ms = end_ms
        self.pre_ms = pre_ms
        self.min_ms = min_ms
        self.max_ms = max_ms
        self.margin = margin
        self.fallback_y = fallback_y
        self.lost_ms = lost_ms

        self.reset()

    def reset(self):
        self.active = False

        self.rows = []
        self.ts = []

        self.pre = []

        self.up_since = None
        self.down_since = None
        self.unk_since = None

    
    # def _hand_up(self, row):
    #     """
    #     Retorna:
    #         True  -> pelo menos uma mão está levantada.
    #         False -> ambas as mãos foram detectadas e estão abaixadas.
    #         None  -> não há informação suficiente.
    #     """

    #     pose = row[:132].reshape(33, 4)

    #     # Índices dos landmarks:
    #     # 15 = pulso esquerdo
    #     # 16 = pulso direito
    #     # 23 = quadril esquerdo
    #     # 24 = quadril direito

    #     wrists = pose[[15, 16]]
    #     hips = pose[[23, 24]]

    #     # Verifica se os quadris foram detectados.
    #     if not (hips[:, 3] > 0.5).all():
    #         return None

    #     hip_y = hips[:, 1].mean()

    #     # Verifica cada pulso individualmente.
    #     for i, hand_start in enumerate([132, 195]):

    #         hand = row[hand_start:hand_start + 63]

    #         # Sem landmarks da mão, utiliza o pulso da pose.
    #         wrist_visible = wrists[i, 3] > 0.5

    #         if not wrist_visible:
    #             continue

    #         # A mão precisa estar acima da linha do quadril.
    #         if wrists[i, 1] < hip_y - self.margin:
    #             return True

    #     # Se não foi possível detectar nenhum pulso, não há informação.
    #     if not (wrists[:, 3] > 0.5).any():
    #         return None

    #     return False

    
    def _hand_up(self, row):
        """
        True  = pelo menos uma mão levantada.
        False = mãos detectadas e abaixadas.
        None  = informação insuficiente.
        """

        pose = row[:132].reshape(33, 4)

        # Pulsos
        wrists = pose[[15, 16]]

        # Quadris
        hips = pose[[23, 24]]

        # Considera os quadris disponíveis individualmente.
        hip_valid = hips[:, 3] > 0.3

        if not hip_valid.any():
            return None

        hip_y = hips[hip_valid, 1].mean()

        # Verifica os pulsos.
        wrist_valid = wrists[:, 3] > 0.3
    
        if not wrist_valid.any():
            return None
    
        # Coordenadas Y dos pulsos válidos.
        wrist_y = wrists[wrist_valid, 1]
    
        # No MediaPipe, quanto menor Y, mais alto está o ponto.
        return bool(np.any(wrist_y < hip_y - self.margin))
    
    # def _hand_up(self, row):
    #     """
    #     True  = pelo menos uma mão levantada.
    #     False = pulsos detectados e abaixo do limite.
    #     None  = informação insuficiente.
    #     """

    #     pose = row[:132].reshape(33, 4)

    #     # Pulsos esquerdo e direito
    #     wrists = pose[[15, 16]]

    #     # Confere se pelo menos um pulso foi detectado
    #     valid = wrists[:, 3] > 0.3

    #     if not valid.any():
    #         return None

    #     # Coordenadas Y dos pulsos detectados
    #     wrist_y = wrists[valid, 1]

    #     # No MediaPipe, Y menor significa posição mais alta.
    #     # 0.5 representa aproximadamente metade da imagem.
    #     return bool(np.any(wrist_y < 0.5 - self.margin))

    def feed(self, row, ts):

        up = self._hand_up(row)

        # --------------------------------------------------
        # ESTADO 1: aguardando início
        # --------------------------------------------------

        if not self.active:

            self.pre.append((row, ts))

            self.pre = [
                (r, t)
                for r, t in self.pre
                if ts - t <= self.pre_ms
            ]

            if up is True:

                if self.up_since is None:
                    self.up_since = ts

                # Confirma que a mão permaneceu levantada.
                if ts - self.up_since >= self.start_ms:

                    self.active = True

                    # Recupera o pré-roll, incluindo o movimento inicial.
                    self.rows = [r for r, _ in self.pre]
                    self.ts = [t for _, t in self.pre]

                    self.pre = []
                    self.down_since = None
                    self.unk_since = None

            elif up is False:
                self.up_since = None

            # None não deve ser interpretado como mão abaixada.
            return None

        # --------------------------------------------------
        # ESTADO 2: capturando sinal
        # --------------------------------------------------

        self.rows.append(row)
        self.ts.append(ts)

        if up is True:

            # A mão voltou a subir: cancela o encerramento.
            self.down_since = None
            self.unk_since = None

        elif up is False:

            self.unk_since = None

            if self.down_since is None:
                self.down_since = ts

        else:

            # Perda temporária de detecção.
            if self.unk_since is None:
                self.unk_since = ts

        # --------------------------------------------------
        # ESTADO 3: verificando encerramento
        # --------------------------------------------------

        fim_por_mao_abaixada = (
            self.down_since is not None
            and ts - self.down_since >= self.end_ms
        )

        fim_por_perda = (
            self.unk_since is not None
            and ts - self.unk_since >= self.lost_ms
        )

        fim_por_tempo = (
            ts - self.ts[0] >= self.max_ms
        )

        if not (
            fim_por_mao_abaixada
            or fim_por_perda
            or fim_por_tempo
        ):
            return None

        # --------------------------------------------------
        # Finalização do segmento
        # --------------------------------------------------

        rows = self.rows
        tss = self.ts

        if fim_por_mao_abaixada:
            corte = self.down_since

            # Remove os frames capturados durante a espera
            # de confirmação do encerramento.
            keep = [
                i for i, t in enumerate(tss)
                if t <= corte
            ]

            rows = [rows[i] for i in keep]
            tss = [tss[i] for i in keep]

        elif fim_por_perda:
            corte = self.unk_since

            keep = [
                i for i, t in enumerate(tss)
                if t < corte
            ]

            rows = [rows[i] for i in keep]
            tss = [tss[i] for i in keep]

        self.reset()

        if not tss:
            return None

        duracao = tss[-1] - tss[0]

        if duracao < self.min_ms:
            return None

        return rows, tss
