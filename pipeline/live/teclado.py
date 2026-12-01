"""Tecla pressionada sem bloquear: pela janela do OpenCV (preview) ou pelo console (Windows: msvcrt;
Linux/macOS: stdin em modo cbreak). Devolve o caractere (' ' pro espaço, 'q', ...) ou None."""
from __future__ import annotations

import sys


class Teclado:
    def __init__(self, usar_janela: bool):
        self.usar_janela = usar_janela
        self._unix = None
        if not usar_janela and sys.platform != "win32" and sys.stdin.isatty():
            import termios
            import tty
            self._unix = (sys.stdin.fileno(), termios.tcgetattr(sys.stdin.fileno()))
            tty.setcbreak(sys.stdin.fileno())

    def ler(self) -> str | None:
        if self.usar_janela:
            import cv2
            k = cv2.waitKey(1) & 0xFF
            return None if k == 255 else chr(k)
        if sys.platform == "win32":
            import msvcrt
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                return " " if ch in ("\r", "\n") else ch
            return None
        if self._unix:
            import select
            if select.select([sys.stdin], [], [], 0)[0]:
                ch = sys.stdin.read(1)
                return " " if ch in ("\r", "\n") else ch
        return None

    def fechar(self):
        if self._unix:
            import termios
            termios.tcsetattr(self._unix[0], termios.TCSADRAIN, self._unix[1])
