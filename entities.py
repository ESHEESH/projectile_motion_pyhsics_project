# entities.py
# Player and AI entity definitions with knockback physics. No drawing, no input.

import random
from physics import solve_angle

# ── Character proportions (pixels, matching Fernando sprite) ───────────
HEAD_R      = 26
TORSO_H     = 70
ARM_L       = 44
LEG_H       = 60
BODY_W      = 34     # half-width of hitbox
BODY_H      = 180    # full sprite render height

MAX_HP      = 3
MAX_SPEED   = 1400.0  # px/s at power=1.0 — covers full WORLD_W separation at 45°
KB_GRAVITY  = 1100.0  # px/s^2 for knockback hop


class Fighter:
    """Shared base for Player and AIPlayer with knockback & ground physics."""
    facing = 1
    color  = (60, 200, 60)

    def __init__(self, x: float, ground_y: float):
        self.x        = float(x)
        self.ground_y = float(ground_y)
        self.foot_y   = float(ground_y)
        self.vx       = 0.0
        self.vy       = 0.0
        self.hp       = MAX_HP
        self.alive    = True

    @property
    def cx(self) -> float:
        return self.x

    @property
    def cy(self) -> float:
        """Centre of mass (mid-torso)."""
        return self.foot_y - LEG_H - TORSO_H // 2

    @property
    def bow_origin(self):
        """Where the projectile launches from (throwing hand height)."""
        return (self.x + self.facing * (BODY_W + 10),
                self.foot_y - LEG_H - TORSO_H * 0.65)

    def take_hit(self):
        self.hp -= 1
        if self.hp <= 0:
            self.hp = 0
            self.alive = False

    def apply_knockback(self, direction: int, strength: float):
        """Knock the fighter backward with a small hop."""
        self.vx = direction * strength
        self.vy = -min(260.0, strength * 0.42)

    def update_physics(self, dt: float, world_w: int, margin: float = 120.0):
        """Advance knockback velocity, gravity, ground friction, wall bounce."""
        if abs(self.vx) > 0.5 or self.foot_y < self.ground_y or self.vy != 0.0:
            self.x      += self.vx * dt
            self.foot_y += self.vy * dt
            self.vy     += KB_GRAVITY * dt

            # Ground landing
            if self.foot_y >= self.ground_y:
                self.foot_y = self.ground_y
                self.vy     = 0.0
                self.vx    *= max(0.0, 1.0 - dt * 5.5)
                if abs(self.vx) < 8.0:
                    self.vx = 0.0

            # Wall bounce — reverse horizontal velocity and push inside
            if self.x < margin:
                self.x  = margin
                self.vx = abs(self.vx) * 0.6   # bounce forward (rightward)
            elif self.x > float(world_w) - margin:
                self.x  = float(world_w) - margin
                self.vx = -abs(self.vx) * 0.6  # bounce forward (leftward)

    def hitbox(self):
        """Returns (cx, cy, half_w, half_h)."""
        return (self.cx, self.cy, BODY_W, BODY_H // 2)


class Player(Fighter):
    """Human-controlled fighter (left side, faces right)."""
    facing = 1
    color  = (60, 200, 60)


class AIPlayer(Fighter):
    """AI-controlled fighter (right side, faces left)."""
    facing = -1
    color  = (220, 60, 60)

    def __init__(self, x: float, ground_y: float, difficulty: str = "normal"):
        super().__init__(x, ground_y)
        self.difficulty = difficulty.lower()

    def compute_shot(self, target_cx: float, target_cy: float) -> tuple:
        """
        Returns (angle_deg, power) based on difficulty.
        """
        ox, oy = self.bow_origin

        if self.difficulty == "easy":
            power  = random.uniform(0.45, 0.85)
            exact  = solve_angle(ox, oy, target_cx, target_cy, power, MAX_SPEED, self.facing)
            angle  = exact + random.uniform(-28, 28)
            power += random.uniform(-0.25, 0.25)

        elif self.difficulty == "normal":
            power  = random.uniform(0.55, 0.90)
            exact  = solve_angle(ox, oy, target_cx, target_cy, power, MAX_SPEED, self.facing)
            angle  = exact + random.uniform(-12, 12)
            power += random.uniform(-0.12, 0.12)

        else:   # hard
            power = random.uniform(0.70, 0.95)
            exact = solve_angle(ox, oy, target_cx, target_cy, power, MAX_SPEED, self.facing)
            angle = exact + random.uniform(-3, 3)
            power += random.uniform(-0.04, 0.04)

        angle = max(2.0,  min(85.0, angle))
        power = max(0.15, min(1.0,  power))
        return angle, power
