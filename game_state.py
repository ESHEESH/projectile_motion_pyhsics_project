# game_state.py
# Turn / round / game state machine. No drawing, no physics, no input.

from enum import Enum, auto
import time


class Phase(Enum):
    MODE_SELECT  = auto()  # landing: choose PvAI or PvP
    MENU         = auto()  # difficulty select (PvAI only)
    PLAYER_READY = auto()  # player 1 must show both fists
    PLAYER_AIM   = auto()  # player 1 aiming
    PLAYER_SHOT  = auto()  # player 1 arrow in flight
    P2_READY     = auto()  # player 2 must show both fists (PvP)
    P2_AIM       = auto()  # player 2 aiming (PvP)
    P2_SHOT      = auto()  # player 2 arrow in flight (PvP)
    AI_THINK     = auto()  # AI thinking pause
    AI_SHOT      = auto()  # AI arrow in flight
    HIT_PAUSE    = auto()  # freeze after a hit
    ROUND_OVER   = auto()  # win / lose screen


class GameState:
    def __init__(self):
        self.phase      = Phase.MODE_SELECT
        self.mode       = "pvai"       # "pvai" | "pvp"
        self.difficulty = "normal"
        self.round_num  = 1
        self.arrow      = None
        self.phase_start = time.time()
        self.message    = ""
        self.last_hit_who = None       # "player" | "ai" / "p2"
        self.shot_angle = 0.0
        self.shot_power = 0.0

    def go(self, phase: Phase, message: str = ""):
        self.phase       = phase
        self.phase_start = time.time()
        self.message     = message

    def phase_elapsed(self) -> float:
        return time.time() - self.phase_start

    def set_difficulty(self, d: str):
        self.difficulty = d

    def set_mode(self, m: str):
        self.mode = m

    def next_round(self):
        self.round_num += 1
        self.arrow      = None
        self.message    = ""
        self.go(Phase.PLAYER_READY)

    def record_shot(self, angle: float, power: float):
        self.shot_angle = angle
        self.shot_power = power
