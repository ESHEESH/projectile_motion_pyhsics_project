# audio.py
# Background music, random SFX, and victory music via Windows MCI.

import ctypes
import os
import random
import glob


class AudioManager:
    def __init__(self, bgm_path: str):
        self.bgm_path    = os.path.abspath(bgm_path)
        self.alias       = "bowmaster_bgm"
        self.is_playing  = False
        self._sfx_counter = 0
        self._winmm      = None
        if hasattr(ctypes, "windll"):
            self._winmm = ctypes.windll.winmm

        # Pre-collect random hit SFX
        self._sfx_pool = []
        sfx_dir = os.path.join(os.path.dirname(bgm_path), "sfx")
        if os.path.isdir(sfx_dir):
            self._sfx_pool = glob.glob(os.path.join(sfx_dir, "*.mp3"))

        # Victory tracks
        assets_dir = os.path.dirname(bgm_path)
        self._victory_tracks = []
        for name in ("sky-high-drop_qPEkuPE.mp3",
                     "twitch-donation-alert-upload.mp3"):
            p = os.path.join(assets_dir, name)
            if os.path.exists(p):
                self._victory_tracks.append(p)

    # ── MCI helper ────────────────────────────────────────────────────
    def _mci(self, cmd: str) -> int:
        if self._winmm is None:
            return -1
        buf = ctypes.create_unicode_buffer(256)
        return self._winmm.mciSendStringW(cmd, buf, 256, 0)

    # ── BGM ───────────────────────────────────────────────────────────
    def start_bgm(self, volume: int = 450) -> bool:
        if self._winmm is None or not os.path.exists(self.bgm_path):
            return False
        self.stop_bgm()
        err = self._mci(f'open "{self.bgm_path}" type mpegvideo alias {self.alias}')
        if err != 0:
            return False
        self._mci(f"setaudio {self.alias} volume to {max(0, min(1000, volume))}")
        ok = self._mci(f"play {self.alias} repeat") == 0
        self.is_playing = ok
        return ok

    def stop_bgm(self) -> None:
        if self._winmm is not None:
            self._mci(f"stop {self.alias}")
            self._mci(f"close {self.alias}")
        self.is_playing = False

    # ── SFX (one-shot) ────────────────────────────────────────────────
    def play_sfx(self, sfx_path: str, volume: int = 850) -> bool:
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

    def play_random_hit_sfx(self, volume: int = 900) -> bool:
        """Pick a random file from assets/sfx/ and play it."""
        if not self._sfx_pool:
            return False
        return self.play_sfx(random.choice(self._sfx_pool), volume)

    # ── Victory ───────────────────────────────────────────────────────
    def play_victory(self, volume: int = 800) -> bool:
        """Stop BGM and play a random victory track once."""
        self.stop_bgm()
        if not self._victory_tracks:
            return False
        track = random.choice(self._victory_tracks)
        abs_path = os.path.abspath(track)
        alias = "bowmaster_victory"
        self._mci(f"stop {alias}")
        self._mci(f"close {alias}")
        err = self._mci(f'open "{abs_path}" type mpegvideo alias {alias}')
        if err != 0:
            return False
        self._mci(f"setaudio {alias} volume to {max(0, min(1000, volume))}")
        return self._mci(f"play {alias} from 0") == 0

    def cleanup(self) -> None:
        self.stop_bgm()
        if self._winmm is not None:
            self._mci("stop bowmaster_victory")
            self._mci("close bowmaster_victory")
            for i in range(8):
                self._mci(f"stop bowmaster_sfx_{i}")
                self._mci(f"close bowmaster_sfx_{i}")
