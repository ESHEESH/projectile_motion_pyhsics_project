# renderer.py
# All drawing: Grassland scene + random mountains, articulated Fernando rig,
# spinning turtle shell, HUD, menus, and camera tracking.

import cv2
import numpy as np
import math
import os
import random
from typing import Optional

from entities import HEAD_R, TORSO_H, ARM_L, LEG_H, BODY_H, MAX_HP
from physics import Arrow, GRAVITY

# ── Canvas & World ────────────────────────────────────────────────────
GW, GH = 1920, 1080   # viewport resolution (1080p)
WORLD_W = 3600        # scrollable world width

# ── Palette ───────────────────────────────────────────────────────────
SKY_TOP    = (255, 187, 80)    # BGR Grassland sky blue
SKY_BOT    = (255, 205, 120)
GROUND_COL = (40,  110,  40)
GROUND_H   = 160               # px from bottom
GROUND_Y   = GH - GROUND_H

COL_PLAYER    = (60,  210, 60)
COL_AI        = (60,  60, 220)
COL_ARROW_P   = (0,   220, 255)
COL_ARROW_AI  = (50,  50, 255)
COL_PULL_LINE = (255,  0, 255)   # magenta
COL_WHITE     = (255, 255, 255)
COL_BLACK     = (0,   0,   0)
COL_GOLD      = (0,   200, 255)
COL_HIT       = (0,   80, 255)
COL_HP_FULL   = (50,  220, 50)
COL_HP_EMPTY  = (60,  60,  60)
COL_UI_BG     = (20,  20,  20)

# ── Sprite & Tileset Loading (BGRA) ───────────────────────────────────
_ASSETS_DIR    = os.path.join(os.path.dirname(__file__), "assets")
_PARTS_DIR     = os.path.join(_ASSETS_DIR, "parts")
_GRASSLAND_DIR = os.path.join(_ASSETS_DIR, "Seasonal Tilesets", "1 - Grassland")
_BG_PARTS_DIR  = os.path.join(_GRASSLAND_DIR, "Background parts")


def _imread_unicode(path: str) -> Optional[np.ndarray]:
    if not os.path.exists(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


def _load_bgra(path: str, target_h: Optional[int] = None) -> Optional[np.ndarray]:
    img = _imread_unicode(path)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    if target_h is not None and img.shape[0] > 0:
        scale = target_h / img.shape[0]
        nw = max(1, int(round(img.shape[1] * scale)))
        img = cv2.resize(img, (nw, target_h), interpolation=cv2.INTER_AREA)
    return img


def _make_rival_part(sprite: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Flip horizontally and tint red clothing to cool rival blue/purple for AI."""
    if sprite is None:
        return None
    flipped = cv2.flip(sprite, 1).copy()
    bgr = flipped[:, :, :3].astype(np.int16)
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    red_dom = (r > 130) & (r - b > 50)
    bgr[red_dom, 0] = np.clip(r[red_dom] * 0.85, 0, 255)
    bgr[red_dom, 2] = np.clip(b[red_dom] * 0.85 + 45, 0, 255)
    flipped[:, :, :3] = bgr.astype(np.uint8)
    return flipped


# Individual articulated body parts (scaled proportionally to ~180 px character)
_P_HEAD      = _load_bgra(os.path.join(_PARTS_DIR, "head.png"), target_h=74)
_P_TORSO     = _load_bgra(os.path.join(_PARTS_DIR, "torso.png"), target_h=72)
_P_UPPER_ARM = _load_bgra(os.path.join(_PARTS_DIR, "upper_arm.png"), target_h=38)
_P_FOREARM   = _load_bgra(os.path.join(_PARTS_DIR, "forearm.png"), target_h=38)
_P_THIGH     = _load_bgra(os.path.join(_PARTS_DIR, "thigh.png"), target_h=34)
_P_SHIN      = _load_bgra(os.path.join(_PARTS_DIR, "shin.png"), target_h=36)

_AI_HEAD      = _make_rival_part(_P_HEAD)
_AI_TORSO     = _make_rival_part(_P_TORSO)
_AI_UPPER_ARM = _make_rival_part(_P_UPPER_ARM)
_AI_FOREARM   = _make_rival_part(_P_FOREARM)
_AI_THIGH     = _make_rival_part(_P_THIGH)
_AI_SHIN      = _make_rival_part(_P_SHIN)

_SHELL_SPRITE = _load_bgra(os.path.join(_ASSETS_DIR, "turtle_shell.png"), target_h=34)

_SKY_RAW     = _imread_unicode(os.path.join(_BG_PARTS_DIR, "5 - Sky_color.png"))
_CLOUDS_RAW  = _imread_unicode(os.path.join(_BG_PARTS_DIR, "3 - Cloud_cover_1.png"))
_HILLS_RAW   = _imread_unicode(os.path.join(_BG_PARTS_DIR, "2 - Hills.png"))
_TREES_RAW   = _imread_unicode(os.path.join(_BG_PARTS_DIR, "1 - Foreground_scenery.png"))
_TERRAIN_RAW = _imread_unicode(os.path.join(_GRASSLAND_DIR, "Terrain (16 x 16).png"))

# ── HP Bar (custom, 3 hearts) ─────────────────────────────────────────
# No sprite files needed — drawn entirely with cv2 primitives.

# ── Blood Hit Effect Packs (assets/NEw pack blood/1..5) ───────────────
_BLOOD_DIR = os.path.join(_ASSETS_DIR, "NEw pack blood")
_BLOOD_PACKS = []

def _load_blood_packs():
    for pack_idx in range(1, 6):
        pack_dir = os.path.join(_BLOOD_DIR, str(pack_idx))
        if not os.path.isdir(pack_dir):
            continue
        frames = []
        for f_idx in range(30):
            img = _imread_unicode(os.path.join(pack_dir, f"1_{f_idx}.png"))
            if img is not None:
                scaled = cv2.resize(img, (220, 220), interpolation=cv2.INTER_NEAREST)
                frames.append(scaled)
        if frames:
            _BLOOD_PACKS.append(frames)

_load_blood_packs()


class BloodEffect:
    """Layered frame-by-frame blood splatter that fades out smoothly."""
    def __init__(self, x: float, y: float):
        self.x = float(x)
        self.y = float(y)
        self.elapsed = 0.0
        self.fps = 30.0
        self.total_frames = 30
        self.fade_frames = 10
        if len(_BLOOD_PACKS) >= 2:
            self.layers = random.sample(range(len(_BLOOD_PACKS)), 2)
        elif len(_BLOOD_PACKS) == 1:
            self.layers = [0]
        else:
            self.layers = []

    @property
    def done(self) -> bool:
        return int(self.elapsed * self.fps) >= self.total_frames

    def update(self, dt: float) -> None:
        self.elapsed += dt


# ── Alpha Blending & Pivot Rotation ───────────────────────────────────
def _blit_bgra(canvas: np.ndarray, sprite: np.ndarray, cx: int, cy: int,
               opacity: float = 1.0) -> None:
    sh, sw = sprite.shape[:2]
    ch, cw = canvas.shape[:2]
    x1, y1 = cx - sw // 2, cy - sh // 2
    x2, y2 = x1 + sw, y1 + sh

    sx1, sy1 = max(0, -x1), max(0, -y1)
    sx2, sy2 = sw - max(0, x2 - cw), sh - max(0, y2 - ch)
    dx1, dy1 = max(0, x1), max(0, y1)
    dx2, dy2 = min(cw, x2), min(ch, y2)

    if dx1 >= dx2 or dy1 >= dy2:
        return

    crop = sprite[sy1:sy2, sx1:sx2]
    alpha = (crop[:, :, 3:4].astype(np.float32) / 255.0) * opacity
    roi = canvas[dy1:dy2, dx1:dx2].astype(np.float32)
    fg = crop[:, :, :3].astype(np.float32)
    canvas[dy1:dy2, dx1:dx2] = np.clip(fg * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)


def _rotate_bgra(sprite: np.ndarray, angle_deg: float) -> np.ndarray:
    sh, sw = sprite.shape[:2]
    diag = int(math.ceil(math.hypot(sw, sh))) + 4
    padded = np.zeros((diag, diag, 4), dtype=np.uint8)
    ox, oy = (diag - sw) // 2, (diag - sh) // 2
    padded[oy:oy + sh, ox:ox + sw] = sprite
    mat = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), -angle_deg, 1.0)
    return cv2.warpAffine(padded, mat, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))


def _draw_limb(canvas: np.ndarray, sprite: Optional[np.ndarray],
               pivot_world: tuple, angle_deg: float, length: float,
               pivot_local_y: float = 5.0) -> tuple:
    """
    Draw a limb sprite anchored at `pivot_world` rotated by `angle_deg`
    (0° = pointing straight down +y; positive = clockwise / right).
    Returns the distal joint position `(end_x, end_y)`.
    """
    rad = math.radians(angle_deg)
    end_x = pivot_world[0] - math.sin(rad) * length
    end_y = pivot_world[1] + math.cos(rad) * length

    if sprite is not None:
        sh, sw = sprite.shape[:2]
        diag = int(math.ceil(math.hypot(sw, sh))) + 8
        padded = np.zeros((diag, diag, 4), dtype=np.uint8)
        ox, oy = (diag - sw) // 2, (diag - sh) // 2
        padded[oy:oy + sh, ox:ox + sw] = sprite
        px, py = ox + sw / 2.0, oy + pivot_local_y
        mat = cv2.getRotationMatrix2D((px, py), -angle_deg, 1.0)
        rot = cv2.warpAffine(padded, mat, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        cx = int(pivot_world[0] + (diag / 2.0 - px))
        cy = int(pivot_world[1] + (diag / 2.0 - py))
        _blit_bgra(canvas, rot, cx, cy)
    else:
        cv2.line(canvas, (int(pivot_world[0]), int(pivot_world[1])),
                 (int(end_x), int(end_y)), (180, 180, 180), 6)

    return (end_x, end_y)


# ── Scene & Random Mountain Generation ────────────────────────────────
_SCENE_CACHE = None


def _draw_mountain_layer(scene: np.ndarray, base_y: int, num_peaks: int,
                         min_h: int, max_h: int, body_col: tuple,
                         shade_col: tuple, snow_col: Optional[tuple], rng: random.Random):
    h, w = scene.shape[:2]
    step = w / num_peaks
    for i in range(-1, num_peaks + 1):
        cx = int((i + 0.5) * step + rng.uniform(-step * 0.25, step * 0.25))
        peak_h = rng.randint(min_h, max_h)
        half_w = int(step * rng.uniform(0.7, 1.1))
        peak_y = max(60, base_y - peak_h)
        left_x = cx - half_w
        right_x = cx + half_w

        tri = np.array([[left_x, base_y], [cx, peak_y], [right_x, base_y]], dtype=np.int32)
        cv2.fillPoly(scene, [tri], body_col)
        shade = np.array([[cx, peak_y], [right_x, base_y], [cx + int(half_w * 0.08), base_y]], dtype=np.int32)
        cv2.fillPoly(scene, [shade], shade_col)

        if snow_col is not None:
            cap_t = 0.26
            sl_x = int(cx + (left_x - cx) * cap_t)
            sl_y = int(peak_y + (base_y - peak_y) * cap_t)
            sr_x = int(cx + (right_x - cx) * cap_t)
            sr_y = int(peak_y + (base_y - peak_y) * cap_t)
            mid_y = int((sl_y + sr_y) * 0.5 + peak_h * 0.05)
            cap = np.array([[cx, peak_y], [sl_x, sl_y], [cx, mid_y], [sr_x, sr_y]], dtype=np.int32)
            cv2.fillPoly(scene, [cap], snow_col)


def _overlay_colorkey_tiled(scene: np.ndarray, layer_bgr: Optional[np.ndarray],
                            dest_y1: int, dest_y2: int, key_white_thresh: int = 248):
    """Tile a 288x208 Grassland layer across WORLD_W, keying out white background."""
    if layer_bgr is None:
        return
    bgr = layer_bgr[:, :, :3]
    lh, lw = bgr.shape[:2]
    target_h = dest_y2 - dest_y1
    scale = target_h / lh
    tile_w = max(1, int(round(lw * scale)))
    scaled = cv2.resize(bgr, (tile_w, target_h), interpolation=cv2.INTER_NEAREST)

    # White background key: pixels that are nearly pure white are transparent
    is_bg = (scaled[:, :, 0] >= key_white_thresh) & (scaled[:, :, 1] >= key_white_thresh) & (scaled[:, :, 2] >= key_white_thresh)
    fg_mask = ~is_bg

    for x in range(0, scene.shape[1], tile_w):
        tw = min(tile_w, scene.shape[1] - x)
        roi = scene[dest_y1:dest_y2, x:x + tw]
        m = fg_mask[:, :tw]
        roi[m] = scaled[:, :tw][m]


def _build_scene(seed: Optional[int] = None) -> np.ndarray:
    rng = random.Random(seed)
    scene = np.zeros((GH, WORLD_W, 3), dtype=np.uint8)
    ground_y = GH - GROUND_H

    # 1. Pure sky blue from 5 - Sky_color.png
    if _SKY_RAW is not None:
        sky_col = _SKY_RAW[0, 0, :3].tolist()
        scene[:ground_y, :] = sky_col
    else:
        scene[:ground_y, :] = SKY_TOP

    # 2. Random clouds in upper sky (from 3 - Cloud_cover_1.png, non-white cloud shading)
    for _ in range(rng.randint(8, 13)):
        cx = rng.randint(100, WORLD_W - 100)
        cy = rng.randint(70, 260)
        rw = rng.randint(60, 120)
        rh = rng.randint(24, 42)
        cv2.ellipse(scene, (cx, cy), (rw, rh), 0, 0, 360, (255, 252, 245), -1)
        cv2.ellipse(scene, (cx - rw // 3, cy + 6), (rw // 2, rh // 2), 0, 0, 360, (255, 252, 245), -1)
        cv2.ellipse(scene, (cx + rw // 3, cy + 6), (rw // 2, rh // 2), 0, 0, 360, (255, 252, 245), -1)

    # 3. Random multi-layer mountains across WORLD_W
    _draw_mountain_layer(
        scene, base_y=ground_y - 30, num_peaks=rng.randint(9, 14),
        min_h=220, max_h=410,
        body_col=(185, 160, 125), shade_col=(150, 125, 95),
        snow_col=(248, 250, 255), rng=rng
    )
    _draw_mountain_layer(
        scene, base_y=ground_y - 15, num_peaks=rng.randint(12, 18),
        min_h=120, max_h=260,
        body_col=(120, 155, 95), shade_col=(90, 125, 70),
        snow_col=None, rng=rng
    )

    # 4. Crisp Grassland Hills + Foreground Scenery (white-keyed, zero white band!)
    _overlay_colorkey_tiled(scene, _HILLS_RAW, 0, ground_y)
    _overlay_colorkey_tiled(scene, _TREES_RAW, 0, ground_y)

    # 5. Tile the ground using Grassland Terrain (16x16) grass-top & dirt tiles
    if _TERRAIN_RAW is not None:
        t_bgr = _TERRAIN_RAW[:, :, :3]
        grass_tile = cv2.resize(t_bgr[16:32, 64:80], (48, 48), interpolation=cv2.INTER_NEAREST)
        dirt_tile  = cv2.resize(t_bgr[32:48, 64:80], (48, 48), interpolation=cv2.INTER_NEAREST)
        for y in range(ground_y, GH, 48):
            tile = grass_tile if y == ground_y else dirt_tile
            th = min(48, GH - y)
            for x in range(0, WORLD_W, 48):
                tw = min(48, WORLD_W - x)
                scene[y:y + th, x:x + tw] = tile[:th, :tw]
    else:
        cv2.rectangle(scene, (0, ground_y), (WORLD_W, GH), GROUND_COL, -1)
        cv2.line(scene, (0, ground_y), (WORLD_W, ground_y), (80, 160, 80), 3)

    return scene


def regenerate_environment(seed: Optional[int] = None) -> None:
    """Regenerate the Grassland background with a fresh random mountain range."""
    global _SCENE_CACHE
    _SCENE_CACHE = _build_scene(seed)


def draw_scene(canvas: np.ndarray, cam_x: float = 0.0):
    """Draw the visible viewport slice of the Grassland + random mountain world."""
    global _SCENE_CACHE
    if _SCENE_CACHE is None:
        _SCENE_CACHE = _build_scene()
    cx = max(0, min(WORLD_W - GW, int(round(cam_x))))
    canvas[:] = _SCENE_CACHE[:, cx:cx + GW]


# ── Articulated Character & Throwable Shell ───────────────────────────
def draw_stickman(canvas: np.ndarray, entity, aiming: bool = False,
                  angle_deg: float = 0.0, power: float = 0.0,
                  pull_screen: Optional[tuple] = None,
                  throw_progress: float = 0.0, anim_time: float = 0.0,
                  cam_x: float = 0.0):
    """
    Draw Fernando from individual articulated body parts:
    - Knees & thighs bend dynamically during aim charge and throw lunge.
    - Torso & head tilt toward the throwing angle / charge direction.
    - Shoulder -> Elbow -> Hand chain stays connected and holds the turtle shell.
    """
    fx     = int(round(entity.cx - cam_x))
    fy     = int(round(entity.foot_y))
    facing = entity.facing

    if fx < -180 or fx > GW + 180:
        return

    is_player = (facing == 1)
    p_head  = _P_HEAD      if is_player else _AI_HEAD
    p_torso = _P_TORSO     if is_player else _AI_TORSO
    p_uarm  = _P_UPPER_ARM if is_player else _AI_UPPER_ARM
    p_farm  = _P_FOREARM   if is_player else _AI_FOREARM
    p_thigh = _P_THIGH     if is_player else _AI_THIGH
    p_shin  = _P_SHIN      if is_player else _AI_SHIN

    # ── 1. Leg & Knee Bend Kinematics ─────────────────────────────────
    thigh_len = 28.0
    shin_len  = 30.0
    if aiming:
        knee_bend = 12.0 + power * 24.0
        bob_y = 0.0
    elif throw_progress > 0.0:
        knee_bend = 18.0 * throw_progress
        bob_y = 0.0
    else:
        knee_bend = 4.0 + math.sin(anim_time * 3.0 + (0.0 if is_player else 1.5)) * 2.0
        bob_y = math.sin(anim_time * 3.0 + (0.0 if is_player else 1.5)) * 2.0

    # Vertical hip height above ground based on knee bend
    bend_rad = math.radians(knee_bend)
    leg_span_y = thigh_len * math.cos(bend_rad) + shin_len * math.cos(bend_rad * 0.85)
    hip_y = fy - leg_span_y + bob_y
    hip_x = float(fx)

    # Back leg (braced behind) & Front leg (stepped forward)
    back_hip  = (hip_x - facing * 10.0, hip_y)
    front_hip = (hip_x + facing * 10.0, hip_y)

    back_thigh_ang  = facing * (knee_bend * 0.65)
    back_shin_ang   = -facing * (knee_bend * 0.45)
    front_thigh_ang = -facing * (knee_bend * 1.05)
    front_shin_ang  = facing * (knee_bend * 0.85)

    # ── 2. Torso & Head Tilt Toward Throw Angle (or Knockback) ────────
    if abs(getattr(entity, "vx", 0.0)) > 25.0:
        # Dramatic knockback lean in direction of impact
        kb_dir = 1.0 if entity.vx > 0 else -1.0
        torso_tilt = kb_dir * min(28.0, abs(entity.vx) * 0.06)
    elif aiming:
        # Tilt toward the throwing angle (high angle -> lean back, low angle -> lean forward)
        aim_bias = (42.0 - angle_deg) * 0.38
        charge_lean = -power * 10.0
        torso_tilt = facing * (aim_bias + charge_lean)
    elif throw_progress > 0.0:
        torso_tilt = facing * (16.0 * throw_progress)
    else:
        torso_tilt = math.sin(anim_time * 2.4 + (0.0 if is_player else 1.5)) * 1.5

    tilt_rad = math.radians(torso_tilt)

    def _torso_pt(local_x: float, local_y: float) -> tuple:
        """Transform point relative to hip (local_y negative = upward)."""
        wx = hip_x + local_x * math.cos(tilt_rad) - local_y * math.sin(tilt_rad)
        wy = hip_y + local_x * math.sin(tilt_rad) + local_y * math.cos(tilt_rad)
        return (wx, wy)

    back_sh  = _torso_pt(-facing * 18.0, -52.0)
    front_sh = _torso_pt(facing * 16.0, -52.0)
    neck_pt  = _torso_pt(0.0, -64.0)

    # ── 3. Arm Chain Angles (Shoulder -> Elbow -> Hand) ───────────────
    uarm_len = 28.0
    farm_len = 28.0
    if aiming:
        # Upper arm pulls back; forearm aims toward the throw angle
        uarm_ang = -facing * (45.0 + power * 45.0 + (angle_deg - 45.0) * 0.25)
        farm_ang = -facing * (125.0 - angle_deg * 0.55 + power * 20.0)
    elif throw_progress > 0.0:
        # Whip arm forward along throw release
        uarm_ang = facing * (80.0 * throw_progress)
        farm_ang = facing * (110.0 * throw_progress)
    else:
        uarm_ang = -facing * 12.0 + torso_tilt
        farm_ang = -facing * 24.0 + torso_tilt

    back_uarm_ang = facing * (18.0 if not aiming else 25.0 + power * 15.0) + torso_tilt
    back_farm_ang = back_uarm_ang + facing * 12.0

    # ── 4. Draw Back Limbs First (Depth Layering) ─────────────────────
    b_knee = _draw_limb(canvas, p_thigh, back_hip, back_thigh_ang, thigh_len, pivot_local_y=5.0)
    _draw_limb(canvas, p_shin, b_knee, back_shin_ang, shin_len, pivot_local_y=5.0)

    b_elbow = _draw_limb(canvas, p_uarm, back_sh, back_uarm_ang, uarm_len, pivot_local_y=7.0)
    _draw_limb(canvas, p_farm, b_elbow, back_farm_ang, farm_len, pivot_local_y=6.0)

    # ── 5. Draw Front Leg ─────────────────────────────────────────────
    f_knee = _draw_limb(canvas, p_thigh, front_hip, front_thigh_ang, thigh_len, pivot_local_y=5.0)
    _draw_limb(canvas, p_shin, f_knee, front_shin_ang, shin_len, pivot_local_y=5.0)

    # ── 6. Draw Torso & Head ──────────────────────────────────────────
    if p_torso is not None:
        th, tw = p_torso.shape[:2]
        diag = int(math.ceil(math.hypot(tw, th))) + 8
        padded = np.zeros((diag, diag, 4), dtype=np.uint8)
        ox, oy = (diag - tw) // 2, (diag - th) // 2
        padded[oy:oy + th, ox:ox + tw] = p_torso
        px, py = ox + tw / 2.0, oy + th - 6.0
        mat = cv2.getRotationMatrix2D((px, py), -torso_tilt, 1.0)
        rot_t = cv2.warpAffine(padded, mat, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        _blit_bgra(canvas, rot_t, int(hip_x + (diag / 2.0 - px)), int(hip_y + (diag / 2.0 - py)))

    head_tilt = torso_tilt * 0.75 + (-facing * (angle_deg - 35.0) * 0.25 if aiming else 0.0)
    if p_head is not None:
        hh, hw = p_head.shape[:2]
        diag = int(math.ceil(math.hypot(hw, hh))) + 8
        padded = np.zeros((diag, diag, 4), dtype=np.uint8)
        ox, oy = (diag - hw) // 2, (diag - hh) // 2
        padded[oy:oy + hh, ox:ox + hw] = p_head
        px, py = ox + hw / 2.0, oy + hh - 6.0
        mat = cv2.getRotationMatrix2D((px, py), -head_tilt, 1.0)
        rot_h = cv2.warpAffine(padded, mat, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        _blit_bgra(canvas, rot_h, int(neck_pt[0] + (diag / 2.0 - px)), int(neck_pt[1] + (diag / 2.0 - py)))

    # ── 7. Draw Front Throwing Arm (Shoulder -> Elbow -> Hand) ────────
    f_elbow = _draw_limb(canvas, p_uarm, front_sh, uarm_ang, uarm_len, pivot_local_y=7.0)
    f_hand  = _draw_limb(canvas, p_farm, f_elbow, farm_ang, farm_len, pivot_local_y=6.0)
    hx, hy = int(f_hand[0]), int(f_hand[1])

    # ── 8. Draw Turtle Shell Held in Hand & Aim Trajectory Preview ────
    if aiming:
        rad = math.radians(angle_deg)
        ox, oy = entity.bow_origin[0] - cam_x, entity.bow_origin[1]

        # Aim direction indicator from hand
        aim_end_x = int(hx + facing * math.cos(rad) * (40 + power * 70))
        aim_end_y = int(hy - math.sin(rad) * (40 + power * 70))
        cv2.line(canvas, (hx, hy), (aim_end_x, aim_end_y), COL_PULL_LINE, 2, cv2.LINE_AA)

        # Dotted trajectory preview
        speed = power * 900.0
        vx = facing * speed * math.cos(rad)
        vy = -speed * math.sin(rad)
        for step in range(1, 18):
            t = step * 0.06
            px = int(ox + vx * t)
            py = int(oy + vy * t + 0.5 * GRAVITY * t * t)
            if 0 <= px < GW and 0 <= py < GROUND_Y:
                cv2.circle(canvas, (px, py), max(2, 5 - step // 5), COL_GOLD, -1)

        if _SHELL_SPRITE is not None:
            held_shell = _rotate_bgra(_SHELL_SPRITE, farm_ang * 0.4)
            _blit_bgra(canvas, held_shell, hx, hy)
        else:
            cv2.circle(canvas, (hx, hy), 14, (40, 120, 220), -1)

        if pull_screen:
            bow_screen = (int(ox), int(oy))
            cv2.line(canvas, bow_screen, pull_screen, COL_PULL_LINE, 3)
            cv2.circle(canvas, bow_screen, 10, COL_PULL_LINE, -1)
            cv2.circle(canvas, pull_screen, 10, COL_PULL_LINE, -1)
    elif throw_progress <= 0.0 and _SHELL_SPRITE is not None:
        _blit_bgra(canvas, _SHELL_SPRITE, hx, hy)


# ── Throwable Turtle Shell ────────────────────────────────────────────
def draw_arrow(canvas: np.ndarray, arrow: Arrow, cam_x: float = 0.0):
    col = COL_ARROW_P if arrow.owner == "player" else COL_ARROW_AI
    icx = int(round(cam_x))
    for i, pt in enumerate(arrow.trail):
        sx = pt[0] - icx
        if -50 <= sx <= GW + 50:
            radius = max(2, int(2 + 4 * i / max(len(arrow.trail), 1)))
            cv2.circle(canvas, (sx, pt[1]), radius, col, -1)

    ax, ay = int(round(arrow.x - cam_x)), int(round(arrow.y))
    if -80 <= ax <= GW + 80:
        if _SHELL_SPRITE is not None:
            spun = _rotate_bgra(_SHELL_SPRITE, arrow.spin_deg)
            _blit_bgra(canvas, spun, ax, ay)
        else:
            cv2.circle(canvas, (ax, ay), 14, col, -1)


# ── Layered Blood Hit Effects ─────────────────────────────────────────
def draw_blood_effects(canvas: np.ndarray, effects: list, cam_x: float = 0.0):
    """Render all active layered blood splatters frame-by-frame with tail fade-out."""
    for fx in effects:
        idx = int(fx.elapsed * fx.fps)
        if idx >= fx.total_frames:
            continue
        fade_start = fx.total_frames - fx.fade_frames
        if idx >= fade_start:
            opacity = max(0.0, 1.0 - (idx - fade_start) / float(fx.fade_frames))
        else:
            opacity = 1.0

        sx = int(round(fx.x - cam_x))
        sy = int(round(fx.y))
        for layer_i, pack_idx in enumerate(fx.layers):
            pack = _BLOOD_PACKS[pack_idx]
            if idx < len(pack):
                # Slight offset on second layer for richer layered splatter
                ox = 12 * layer_i
                oy = -10 * layer_i
                _blit_bgra(canvas, pack[idx], sx + ox, sy + oy, opacity=opacity)


# ── HUD ───────────────────────────────────────────────────────────────
def _draw_heart(canvas, cx, cy, size, filled):
    """Draw a single heart at (cx, cy). filled=True → red, False → dark outline."""
    # Heart built from two circles + a triangle pointing down
    r  = size // 2
    ox = size // 4

    if filled:
        body_col  = (40,  40, 220)   # red (BGR)
        shade_col = (20,  20, 160)
        out_col   = (0,    0, 100)
    else:
        body_col  = (50,  50,  50)
        shade_col = (30,  30,  30)
        out_col   = (120, 120, 120)

    # Two lobes
    cv2.circle(canvas, (cx - ox, cy - size // 8), r, body_col, -1)
    cv2.circle(canvas, (cx + ox, cy - size // 8), r, body_col, -1)
    # Bottom triangle
    pts = np.array([
        [cx - size // 2, cy - size // 8],
        [cx + size // 2, cy - size // 8],
        [cx,              cy + size // 2],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [pts], body_col)
    # Shade (top-right lobe highlight)
    cv2.circle(canvas, (cx + ox, cy - size // 8), r, shade_col, -1)
    cv2.circle(canvas, (cx - ox, cy - size // 8), r - 2, body_col, -1)
    # Outline
    cv2.circle(canvas, (cx - ox, cy - size // 8), r, out_col, 2)
    cv2.circle(canvas, (cx + ox, cy - size // 8), r, out_col, 2)
    cv2.polylines(canvas, [pts], True, out_col, 2)


def draw_hud(canvas: np.ndarray, player_hp: int, ai_hp: int,
             round_num: int, difficulty: str):
    h, w = canvas.shape[:2]

    # Clear the full top strip — prevents any layering from previous frames
    HUD_H = 100
    canvas[0:HUD_H, 0:w] = 0

    HEART_SIZE = 42
    HEART_GAP  = 54   # centre-to-centre spacing
    HEART_Y    = 32   # vertical centre of hearts

    # ── Player hearts (top-left) ───────────────────────────────────────
    for i in range(MAX_HP):
        cx = 24 + HEART_SIZE // 2 + i * HEART_GAP
        _draw_heart(canvas, cx, HEART_Y, HEART_SIZE, filled=(i < player_hp))

    cv2.putText(canvas, "YOU",
                (24, HEART_Y + HEART_SIZE // 2 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COL_PLAYER, 2)

    # ── AI hearts (top-right, drawn right-to-left) ─────────────────────
    for i in range(MAX_HP):
        cx = w - 24 - HEART_SIZE // 2 - i * HEART_GAP
        _draw_heart(canvas, cx, HEART_Y, HEART_SIZE, filled=(i < ai_hp))

    cv2.putText(canvas, "AI",
                (w - 24 - 36, HEART_Y + HEART_SIZE // 2 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COL_AI, 2)

    # ── Round + difficulty (top-centre) ───────────────────────────────
    label = f"Round {round_num}   [{difficulty.upper()}]"
    (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.putText(canvas, label, (w // 2 - tw // 2, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COL_WHITE, 2)


def draw_aim_hud(canvas: np.ndarray, angle_deg: float, power: float,
                 entity_cx: float, entity_cy: float, cam_x: float = 0.0):
    """Power % and angle ° shown in a bubble near the player."""
    px = max(20, min(GW - 180, int(entity_cx - cam_x) - 60))
    py = int(entity_cy) - 125

    cv2.rectangle(canvas, (px - 10, py - 36), (px + 160, py + 10), COL_UI_BG, -1)
    cv2.rectangle(canvas, (px - 10, py - 36), (px + 160, py + 10), COL_WHITE, 1)
    cv2.putText(canvas, f"{int(power*100)}%  POWER",
                (px, py - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COL_GOLD, 2)
    cv2.putText(canvas, f"{int(angle_deg)}\u00b0  ANGLE",
                (px, py + 8),  cv2.FONT_HERSHEY_SIMPLEX, 0.65, COL_WHITE, 1)

    bar_x, bar_y = px, py + 18
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + 150, bar_y + 12), COL_UI_BG, -1)
    cv2.rectangle(canvas, (bar_x, bar_y),
                  (bar_x + int(150 * power), bar_y + 12), COL_PULL_LINE, -1)
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + 150, bar_y + 12), COL_WHITE, 1)
    tx = bar_x + int(150 * 0.18)
    cv2.line(canvas, (tx, bar_y - 3), (tx, bar_y + 15), (0, 255, 0), 2)


def draw_mode_select(canvas: np.ndarray, gesture_count: int = 0,
                     hold_progress: float = 0.0, held_num: int = 0):
    """
    Landing page: hold 1 finger = PvAI, hold 2 fingers = PvP.
    """
    h, w = canvas.shape[:2]
    draw_scene(canvas, cam_x=0.0)

    # Title
    title = "BOW MASTER"
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, 3.0, 5)
    cv2.putText(canvas, title, (w // 2 - tw // 2, h // 4),
                cv2.FONT_HERSHEY_DUPLEX, 3.0, COL_GOLD, 5)

    sub = "Choose your mode"
    (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.putText(canvas, sub, (w // 2 - sw // 2, h // 4 + 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, COL_WHITE, 2)

    options = [
        (1, "1",  "PLAYER VS AI",  "Solo",   (50, 200, 50)),
        (2, "2",  "PLAYER VS PLAYER", "Local 1v1", (50, 150, 220)),
    ]

    card_w, card_h = 340, 240
    gap            = 80
    total_w        = len(options) * card_w + gap
    start_x        = w // 2 - total_w // 2
    card_y         = h // 2 - card_h // 2 + 40

    for i, (num, symbol, label, sublabel, col) in enumerate(options):
        cx = start_x + i * (card_w + gap)
        is_sel = (gesture_count == num)

        bg  = (30, 30, 50) if not is_sel else tuple(max(0, c - 70) for c in col)
        bdr = col if is_sel else (120, 120, 120)
        thk = 4   if is_sel else 1

        cv2.rectangle(canvas, (cx, card_y), (cx + card_w, card_y + card_h), bg, -1)
        cv2.rectangle(canvas, (cx, card_y), (cx + card_w, card_y + card_h), bdr, thk)

        # Finger number
        (nw, _), _ = cv2.getTextSize(str(num), cv2.FONT_HERSHEY_DUPLEX, 4.5, 7)
        cv2.putText(canvas, str(num),
                    (cx + card_w // 2 - nw // 2, card_y + 110),
                    cv2.FONT_HERSHEY_DUPLEX, 4.5, col, 7)

        # Label
        (lw2, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
        cv2.putText(canvas, label,
                    (cx + card_w // 2 - lw2 // 2, card_y + card_h - 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2)

        # Sublabel
        (slw, _), _ = cv2.getTextSize(sublabel, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
        cv2.putText(canvas, sublabel,
                    (cx + card_w // 2 - slw // 2, card_y + card_h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, COL_WHITE, 1)

        # Progress arc
        if is_sel and hold_progress > 0:
            arc_cx = cx + card_w // 2
            arc_cy = card_y + card_h // 2
            angle  = int(360 * hold_progress)
            cv2.ellipse(canvas, (arc_cx, arc_cy),
                        (card_w // 2 - 10, card_h // 2 - 10),
                        -90, 0, 360, (60, 60, 60), 5)
            cv2.ellipse(canvas, (arc_cx, arc_cy),
                        (card_w // 2 - 10, card_h // 2 - 10),
                        -90, 0, angle, col, 7)

    # Bottom hint
    hint = "Hold  1  or  2  fingers  for  1.5 s  to  select"
    (hw2, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    cv2.putText(canvas, hint, (w // 2 - hw2 // 2, h - 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, COL_WHITE, 2)

    # Live detection feedback
    names = {1: "Player vs AI", 2: "Player vs Player"}
    cols  = {1: (50, 200, 50), 2: (50, 150, 220)}
    if gesture_count in names:
        fb = f"Detected: {gesture_count} finger  ->  {names[gesture_count]}"
        (fw2, _), _ = cv2.getTextSize(fb, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
        cv2.putText(canvas, fb, (w // 2 - fw2 // 2, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, cols[gesture_count], 2)


def draw_confetti(canvas: np.ndarray, particles: list) -> None:
    """Draw confetti particles. Each particle: [x, y, vx, vy, color, size, angle]."""
    for p in particles:
        x, y, vx, vy, col, size, angle = p
        pts = np.array([
            [int(x + size * np.cos(np.radians(angle))),
             int(y + size * np.sin(np.radians(angle)))],
            [int(x + size * np.cos(np.radians(angle + 120))),
             int(y + size * np.sin(np.radians(angle + 120)))],
            [int(x + size * np.cos(np.radians(angle + 240))),
             int(y + size * np.sin(np.radians(angle + 240)))],
        ], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], col)
    h, w = canvas.shape[:2]
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas)

    (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_DUPLEX, 2.5, 4)
    cv2.putText(canvas, msg, (w // 2 - tw // 2, h // 2),
                cv2.FONT_HERSHEY_DUPLEX, 2.5, COL_GOLD, 4)
    if sub:
        (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.putText(canvas, sub, (w // 2 - sw // 2, h // 2 + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, COL_WHITE, 2)


def draw_menu(canvas: np.ndarray, gesture_count: int = 0,
              hold_progress: float = 0.0, title_prefix: str = ""):
    h, w = canvas.shape[:2]
    draw_scene(canvas, cam_x=0.0)

    title = f"{title_prefix}SELECT DIFFICULTY" if title_prefix else "SELECT DIFFICULTY"
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, 2.2, 4)
    cv2.putText(canvas, title, (w // 2 - tw // 2, h // 4),
                cv2.FONT_HERSHEY_DUPLEX, 2.2, COL_GOLD, 4)

    options = [
        (1, "1", "EASY",   (50, 200, 50)),
        (2, "2", "NORMAL", (50, 200, 220)),
        (3, "3", "HARD",   (50, 50, 220)),
    ]
    card_w, card_h = 280, 220
    gap            = 60
    total_w        = len(options) * card_w + (len(options) - 1) * gap
    start_x        = w // 2 - total_w // 2
    card_y         = h // 2 - card_h // 2 + 30

    for i, (num, symbol, label, col) in enumerate(options):
        cx = start_x + i * (card_w + gap)
        is_selected = (gesture_count == num)

        bg_col = (40, 40, 60) if not is_selected else tuple(max(0, c - 60) for c in col)
        border = col if is_selected else (120, 120, 120)
        thick  = 4   if is_selected else 1

        cv2.rectangle(canvas, (cx, card_y), (cx + card_w, card_y + card_h), bg_col, -1)
        cv2.rectangle(canvas, (cx, card_y), (cx + card_w, card_y + card_h), border, thick)

        (nw, _), _ = cv2.getTextSize(str(num), cv2.FONT_HERSHEY_DUPLEX, 4.0, 6)
        cv2.putText(canvas, str(num), (cx + card_w // 2 - nw // 2, card_y + 100),
                    cv2.FONT_HERSHEY_DUPLEX, 4.0, col, 6)

        (lw2, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.putText(canvas, label, (cx + card_w // 2 - lw2 // 2, card_y + card_h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)

        if is_selected and hold_progress > 0:
            arc_cx = cx + card_w // 2
            arc_cy = card_y + card_h // 2
            angle  = int(360 * hold_progress)
            cv2.ellipse(canvas, (arc_cx, arc_cy), (card_w // 2 - 8, card_h // 2 - 8),
                        -90, 0, 360, (60, 60, 60), 5)
            cv2.ellipse(canvas, (arc_cx, arc_cy), (card_w // 2 - 8, card_h // 2 - 8),
                        -90, 0, angle, col, 6)

    sub = "Hold  1 / 2 / 3  fingers  for  1.5 s  to  select"
    (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    cv2.putText(canvas, sub, (w // 2 - sw // 2, h - 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, COL_WHITE, 2)

    if gesture_count in (1, 2, 3):
        names = {1: "EASY", 2: "NORMAL", 3: "HARD"}
        feedback = f"Detected: {gesture_count} finger{'s' if gesture_count > 1 else ''} -> {names[gesture_count]}"
        col_fb   = [c[3] for c in options if c[0] == gesture_count][0]
        (fw2, _), _ = cv2.getTextSize(feedback, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.putText(canvas, feedback, (w // 2 - fw2 // 2, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, col_fb, 2)
    elif gesture_count == 0:
        sub2 = "Show your hand to the camera"
        (sw2, _), _ = cv2.getTextSize(sub2, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 1)
        cv2.putText(canvas, sub2, (w // 2 - sw2 // 2, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (160, 160, 160), 1)


def draw_hit_flash(canvas: np.ndarray, cx: int, cy: int, cam_x: float = 0.0):
    sx = int(round(cx - cam_x))
    cv2.circle(canvas, (sx, cy), 55, COL_HIT, 4)
    cv2.circle(canvas, (sx, cy), 30, (0, 180, 255), -1)


# ── Camera pane ───────────────────────────────────────────────────────
CAM_W, CAM_H = 480, 360


def draw_camera_pane(frame_bgr, hs, phase_label: str = "",
                     ready: bool = False) -> np.ndarray:
    if frame_bgr is None:
        pane = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
    else:
        pane = cv2.resize(frame_bgr, (CAM_W, CAM_H))

    fh, fw = pane.shape[:2]
    orig_h = frame_bgr.shape[0] if frame_bgr is not None else CAM_H
    orig_w = frame_bgr.shape[1] if frame_bgr is not None else CAM_W
    sx = fw / orig_w
    sy = fh / orig_h

    lp = rp = None
    if hs.left_wrist_px:
        lp = (int(hs.left_wrist_px[0] * sx), int(hs.left_wrist_px[1] * sy))
    if hs.right_wrist_px:
        rp = (int(hs.right_wrist_px[0] * sx), int(hs.right_wrist_px[1] * sy))

    if lp and rp:
        mid = ((lp[0] + rp[0]) // 2, (lp[1] + rp[1]) // 2)
        cv2.line(pane, lp, rp, (255, 0, 255), 3)
        cv2.circle(pane, lp,  12, (255, 0, 255), -1)
        cv2.circle(pane, mid,  7, (255, 0, 255), -1)
        cv2.circle(pane, rp,  12, (255, 0, 255), -1)

        cv2.putText(pane, "AIM",   (lp[0] - 20, lp[1] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(pane, "THROW", (rp[0] - 28, rp[1] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        bar_x, bar_y, bar_w, bar_h2 = 10, fh - 36, fw - 20, 14
        cv2.rectangle(pane, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h2), (40, 40, 40), -1)
        filled = int(bar_w * hs.draw_power)
        bar_col = (255, 0, 255) if hs.draw_power >= 0.18 else (100, 100, 100)
        if filled > 0:
            cv2.rectangle(pane, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h2), bar_col, -1)
        cv2.rectangle(pane, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h2), (200, 200, 200), 1)
        tx = bar_x + int(bar_w * 0.18)
        cv2.line(pane, (tx, bar_y - 3), (tx, bar_y + bar_h2 + 3), (0, 255, 0), 2)
        cv2.putText(pane, f"PWR {int(hs.draw_power * 100)}%",
                    (bar_x, bar_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(pane, f"ANG {int(hs.angle_deg)}\u00b0",
                    (fw - 110, bar_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    if ready:
        banner_col = (0, 180, 0)
        banner_txt = "READY  -  Open palm to THROW"
    else:
        banner_col = (0, 60, 180)
        banner_txt = "Make BOTH FISTS to ready up"

    cv2.rectangle(pane, (0, 0), (fw, 28), banner_col, -1)
    cv2.putText(pane, banner_txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    if phase_label:
        (tw, _), _ = cv2.getTextSize(phase_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(pane, phase_label, (fw - tw - 6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 50), 1)

    cv2.rectangle(pane, (0, 0), (fw - 1, fh - 1), (200, 200, 200), 2)
    return pane
