# audio.py
# Background music & SFX playback using Windows MCI (winmm.dll) with no external dependencies.

import ctypes
import os


class AudioManager:
    def __init__(self, bgm_path: str):
        self.bgm_path = os.path.abspath(bgm_path)
        self.alias = "bowmaster_bgm"
        self.is_playing = False
        self._sfx_counter = 0
        self._winmm = getattr(ctypes, "windll", None)
        if self._winmm is not None:
            self._winmm = ctypes.windll.winmm

    def _mci(self, cmd: str) -> int:
        if self._winmm is None:
            return -1
        buf = ctypes.create_unicode_buffer(256)
        return self._winmm.mciSendStringW(cmd, buf, 256, 0)

    def start_bgm(self, volume: int = 450) -> bool:
        """Open and loop the background MP3. volume is 0..1000."""
        if self._winmm is None or not os.path.exists(self.bgm_path):
            return False
        self.stop_bgm()
        err = self._mci(f'open "{self.bgm_path}" type mpegvideo alias {self.alias}')
        if err != 0:
            return False
        self._mci(f"setaudio {self.alias} volume to {max(0, min(1000, volume))}")
        err_play = self._mci(f"play {self.alias} repeat")
        self.is_playing = (err_play == 0)
        return self.is_playing

    def play_sfx(self, sfx_path: str, volume: int = 850) -> bool:
        """Play a one-shot MP3/WAV sound effect without interrupting BGM."""
        if self._winmm is None:
            return False
        abs_path = os.path.abspath(sfx_path)
        if not os.path.exists(abs_path):
            return False
        slot = f"bowmaster_sfx_{self._sfx_counter % 8}"
        self._sfx_counter += 1
        self._mci(f"stop {slot}")
        self._mci(f"close {slot}")
        err = self._mci(f'open "{abs_path}" type mpegvideo alias {slot}')
        if err != 0:
            return False
        self._mci(f"setaudio {slot} volume to {max(0, min(1000, volume))}")
        return self._mci(f"play {slot} from 0") == 0

    def stop_bgm(self) -> None:
        if self._winmm is not None:
            self._mci(f"stop {self.alias}")
            self._mci(f"close {self.alias}")
            for i in range(8):
                self._mci(f"stop bowmaster_sfx_{i}")
                self._mci(f"close bowmaster_sfx_{i}")
        self.is_playing = False
