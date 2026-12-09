# main.py
# Entry point: game loop + turn state machine.

import cv2
import numpy as np
import os
import random
import time

from game_state    import GameState, Phase
from entities      import Player, AIPlayer, BODY_W, BODY_H, MAX_HP, MAX_SPEED
from physics       import launch
from audio         import AudioManager
from renderer      import (GW, GH, WORLD_W, GROUND_Y, draw_scene, draw_stickman,
                            draw_arrow, draw_hud, draw_aim_hud,
                            draw_message, draw_menu, draw_hit_flash,
                            draw_camera_pane, regenerate_environment,
                            BloodEffect, draw_blood_effects)
from input_handler import InputHandler

# ── Tunables ──────────────────────────────────────────────────────────
MIN_PULL_FIRE     = 0.18    # minimum draw_power to allow firing
FIRE_COOLDOWN     = 0.7
AI_THINK_TIME     = 1.4
HIT_PAUSE_TIME    = 0.7
GESTURE_HOLD_TIME = 1.5     # hold finger gesture this long to pick difficulty
THROW_ANIM_TIME   = 0.28    # forward follow-through tilt duration after throwing

# ── Layout (random positions across 3600px world, never too close) ────
MIN_FIGHTER_DIST  = 1100    # minimum horizontal separation (px)
MARGIN_X          = 200


def spawn_fighters(difficulty: str):
    """Spawn player and AI at random X positions across WORLD_W, never too close."""
    px = random.randint(MARGIN_X, 750)
    min_ax = max(px + MIN_FIGHTER_DIST, 1550)
    ax = random.randint(min_ax, WORLD_W - MARGIN_X)
    regenerate_environment()
    return Player(px, GROUND_Y), AIPlayer(ax, GROUND_Y, difficulty)

# ── Helpers ───────────────────────────────────────────────────────────
def _hint(canvas, text, w, h, col=(200, 200, 200)):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(canvas, text, (w // 2 - tw // 2, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)

def letterbox(frame: np.ndarray, tw: int, th: int) -> np.ndarray:
    fh, fw  = frame.shape[:2]
    scale   = min(tw / fw, th / fh)
    nw, nh  = int(fw * scale), int(fh * scale)
    out     = np.zeros((th, tw, 3), dtype=np.uint8)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    ox, oy  = (tw - nw) // 2, (th - nh) // 2
    out[oy:oy+nh, ox:ox+nw] = resized
    return out

# ── Windows ───────────────────────────────────────────────────────────
WIN_GAME = "Bow Master"
WIN_CAM  = "Camera"

cv2.namedWindow(WIN_GAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN_GAME, 1280, 720)
cv2.setWindowProperty(WIN_GAME, cv2.WND_PROP_TOPMOST, 1)

cv2.namedWindow(WIN_CAM, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN_CAM, 480, 360)
# Position camera pane to the right of the game window
cv2.moveWindow(WIN_CAM, 1300, 100)

is_fullscreen = False

_ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
SFX_MISS    = os.path.join(_ASSETS_DIR, "original-fah.mp3")
SFX_HIT     = os.path.join(_ASSETS_DIR, "roblox-death-sound_1.mp3")

# ── Game objects ──────────────────────────────────────────────────────
gs     = GameState()
inp    = InputHandler(camera_index=0, rotate_cw='auto')
bgm    = AudioManager(os.path.join(_ASSETS_DIR, "atlasaudio-game-game-music-576637.mp3"))
bgm.start_bgm(volume=450)
canvas = np.zeros((GH, GW, 3), dtype=np.uint8)

player, ai = spawn_fighters("normal")
ai = None

last_fire          = 0.0
hit_target         = None
player_ready       = False   # True once both fists shown this turn
player_throw_until = 0.0
ai_throw_until     = 0.0
blood_effects      = []
cam_x              = max(0.0, min(float(WORLD_W - GW), player.cx - 380.0))

_gesture_held  = 0
_gesture_since = 0.0

pTime = time.time()

print("Bow Master  |  Hold 1/2/3 fingers to pick difficulty")
print("             Make BOTH FISTS on your turn to ready up")
print("             F = fullscreen  |  Q = quit  |  R = restart")

while True:
    now   = time.time()
    dt    = min(now - pTime, 0.05)
    pTime = now

    hs = inp.read()

    # ── keyboard ──────────────────────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('r'):
        gs             = GameState()
        player, _      = spawn_fighters("normal")
        ai             = None
        last_fire      = 0.0
        hit_target     = None
        player_ready   = False
        player_throw_until = 0.0
        ai_throw_until     = 0.0
        blood_effects.clear()
        cam_x          = max(0.0, min(float(WORLD_W - GW), player.cx - 380.0))
        _gesture_held  = 0
        _gesture_since = 0.0
    if key == ord('f'):
        is_fullscreen = not is_fullscreen
        prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(WIN_GAME, cv2.WND_PROP_FULLSCREEN, prop)
        if not is_fullscreen:
            cv2.resizeWindow(WIN_GAME, 1280, 720)

    # ── gesture hold: difficulty select ───────────────────────────────
    if gs.phase in (Phase.MENU, Phase.ROUND_OVER):
        fc = hs.finger_count
        if fc in (1, 2, 3):
            if fc != _gesture_held:
                _gesture_held  = fc
                _gesture_since = now
            elif now - _gesture_since >= GESTURE_HOLD_TIME:
                diff_map = {1: 'easy', 2: 'normal', 3: 'hard'}
                gs.set_difficulty(diff_map[fc])
                player, ai   = spawn_fighters(gs.difficulty)
                player_ready = False
                player_throw_until = 0.0
                ai_throw_until     = 0.0
                cam_x              = max(0.0, min(float(WORLD_W - GW), player.cx - 380.0))
                gs.go(Phase.PLAYER_READY)
                last_fire      = 0.0
                hit_target     = None
                _gesture_held  = 0
                _gesture_since = 0.0
        else:
            _gesture_held  = 0
            _gesture_since = 0.0

    # ── Update fighter knockback & blood effects ──────────────────────
    player.update_physics(dt, WORLD_W)
    if ai is not None:
        ai.update_physics(dt, WORLD_W)
    for fx in blood_effects:
        fx.update(dt)
    blood_effects[:] = [fx for fx in blood_effects if not fx.done]

    # ══════════════════════════════════════════════════════════════════
    #  CAMERA TRACKING + PHASE LOGIC
    # ══════════════════════════════════════════════════════════════════
    if gs.phase in (Phase.PLAYER_READY, Phase.PLAYER_AIM):
        target_cam_x = player.cx - 380.0
    elif gs.phase in (Phase.PLAYER_SHOT, Phase.AI_SHOT) and gs.arrow is not None:
        target_cam_x = gs.arrow.x - GW * 0.5
    elif gs.phase == Phase.AI_THINK and ai is not None:
        target_cam_x = ai.cx - (GW - 380.0)
    elif gs.phase == Phase.HIT_PAUSE and hit_target is not None:
        target_cam_x = hit_target[0] - GW * 0.5
    else:
        target_cam_x = cam_x

    target_cam_x = max(0.0, min(float(WORLD_W - GW), target_cam_x))
    cam_x += (target_cam_x - cam_x) * min(1.0, dt * 6.5)

    # ── MENU ──────────────────────────────────────────────────────────
    if gs.phase == Phase.MENU:
        hold_prog = 0.0
        if _gesture_held in (1, 2, 3):
            hold_prog = min((now - _gesture_since) / GESTURE_HOLD_TIME, 1.0)
        draw_menu(canvas, gesture_count=hs.finger_count, hold_progress=hold_prog)

    # ── PLAYER READY ──────────────────────────────────────────────────
    elif gs.phase == Phase.PLAYER_READY:
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, anim_time=now, cam_x=cam_x)
        draw_stickman(canvas, ai, anim_time=now, cam_x=cam_x)
        draw_hud(canvas, player.hp, ai.hp, gs.round_num, gs.difficulty)
        _hint(canvas,
              "Make BOTH FISTS to ready up",
              GW, GH, col=(255, 200, 50))

        if hs.both_fists and hs.both_visible:
            player_ready = True
            gs.go(Phase.PLAYER_AIM)

    # ── PLAYER AIM ────────────────────────────────────────────────────
    elif gs.phase == Phase.PLAYER_AIM:
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, aiming=True,
                      angle_deg=hs.angle_deg, power=hs.draw_power,
                      anim_time=now, cam_x=cam_x)
        draw_stickman(canvas, ai, anim_time=now, cam_x=cam_x)
        draw_hud(canvas, player.hp, ai.hp, gs.round_num, gs.difficulty)
        draw_aim_hud(canvas, hs.angle_deg, hs.draw_power, player.cx, player.cy, cam_x=cam_x)

        # Fire: open right palm + enough pull + cooldown
        if (hs.both_visible
                and hs.right_palm_open
                and hs.draw_power >= MIN_PULL_FIRE
                and now - last_fire >= FIRE_COOLDOWN):
            arrow = launch(player.bow_origin[0], player.bow_origin[1],
                           hs.angle_deg, hs.draw_power, MAX_SPEED, player.facing)
            gs.arrow = arrow
            gs.record_shot(hs.angle_deg, hs.draw_power)
            last_fire          = now
            player_throw_until = now + THROW_ANIM_TIME
            player_ready       = False
            gs.go(Phase.PLAYER_SHOT)

        if not hs.both_visible:
            _hint(canvas, "Show BOTH hands to aim", GW, GH)
        elif hs.draw_power < MIN_PULL_FIRE:
            _hint(canvas, "Move hands further apart to charge", GW, GH)
        else:
            _hint(canvas, "Open right palm to THROW!", GW, GH, col=(0, 255, 180))

    # ── PLAYER SHOT ───────────────────────────────────────────────────
    elif gs.phase == Phase.PLAYER_SHOT:
        gs.arrow.update(dt)
        p_throw = max(0.0, (player_throw_until - now) / THROW_ANIM_TIME)
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, throw_progress=p_throw, anim_time=now, cam_x=cam_x)
        draw_stickman(canvas, ai, anim_time=now, cam_x=cam_x)
        draw_arrow(canvas, gs.arrow, cam_x=cam_x)
        draw_blood_effects(canvas, blood_effects, cam_x=cam_x)
        draw_hud(canvas, player.hp, ai.hp, gs.round_num, gs.difficulty)

        if gs.arrow.hits_rect(ai.cx, ai.cy, BODY_W + 10, BODY_H // 2 + 10):
            ai.take_hit()
            bgm.play_sfx(SFX_HIT)
            hit_target      = (int(ai.cx), int(ai.cy))
            blood_effects.append(BloodEffect(gs.arrow.x, gs.arrow.y))
            if gs.arrow.is_sharp:
                # Sharp projectile (arrow) pierces without blunt knockback
                gs.arrow = None
            else:
                # Blunt projectile (turtle shell) knocks target back & bounces off
                kb_dir = 1 if gs.arrow.vx >= 0 else -1
                ai.apply_knockback(kb_dir, max(320.0, abs(gs.arrow.vx) * 0.65))
                gs.arrow.vx = -gs.arrow.vx * 0.35
                gs.arrow.vy = -220.0
                gs.arrow.bounced = True
            gs.last_hit_who = "ai"
            gs.go(Phase.HIT_PAUSE)
        elif gs.arrow.y >= GROUND_Y or gs.arrow.out_of_bounds(WORLD_W, GH):
            bgm.play_sfx(SFX_MISS)
            gs.arrow = None
            gs.go(Phase.AI_THINK) if ai.alive else gs.go(Phase.ROUND_OVER, "YOU WIN!")

    # ── AI THINK ──────────────────────────────────────────────────────
    elif gs.phase == Phase.AI_THINK:
        ai_aim_prog = min(gs.phase_elapsed() / AI_THINK_TIME, 1.0)
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, anim_time=now, cam_x=cam_x)
        draw_stickman(canvas, ai, aiming=True, angle_deg=45.0,
                      power=0.6 * ai_aim_prog, anim_time=now, cam_x=cam_x)
        draw_hud(canvas, player.hp, ai.hp, gs.round_num, gs.difficulty)
        _hint(canvas, "AI is aiming...", GW, GH, col=(255, 100, 100))

        if gs.phase_elapsed() >= AI_THINK_TIME:
            angle, power = ai.compute_shot(player.cx, player.cy)
            gs.arrow      = launch(ai.bow_origin[0], ai.bow_origin[1],
                                   angle, power, MAX_SPEED, ai.facing)
            ai_throw_until = now + THROW_ANIM_TIME
            gs.go(Phase.AI_SHOT)

    # ── AI SHOT ───────────────────────────────────────────────────────
    elif gs.phase == Phase.AI_SHOT:
        gs.arrow.update(dt)
        a_throw = max(0.0, (ai_throw_until - now) / THROW_ANIM_TIME)
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, anim_time=now, cam_x=cam_x)
        draw_stickman(canvas, ai, throw_progress=a_throw, anim_time=now, cam_x=cam_x)
        draw_arrow(canvas, gs.arrow, cam_x=cam_x)
        draw_blood_effects(canvas, blood_effects, cam_x=cam_x)
        draw_hud(canvas, player.hp, ai.hp, gs.round_num, gs.difficulty)

        if gs.arrow.hits_rect(player.cx, player.cy, BODY_W + 10, BODY_H // 2 + 10):
            player.take_hit()
            bgm.play_sfx(SFX_HIT)
            hit_target      = (int(player.cx), int(player.cy))
            blood_effects.append(BloodEffect(gs.arrow.x, gs.arrow.y))
            if gs.arrow.is_sharp:
                gs.arrow = None
            else:
                kb_dir = 1 if gs.arrow.vx >= 0 else -1
                player.apply_knockback(kb_dir, max(320.0, abs(gs.arrow.vx) * 0.65))
                gs.arrow.vx = -gs.arrow.vx * 0.35
                gs.arrow.vy = -220.0
                gs.arrow.bounced = True
            gs.last_hit_who = "player"
            gs.go(Phase.HIT_PAUSE)
        elif gs.arrow.y >= GROUND_Y or gs.arrow.out_of_bounds(WORLD_W, GH):
            gs.arrow = None
            if player.alive:
                player_ready = False
                gs.go(Phase.PLAYER_READY)
            else:
                gs.go(Phase.ROUND_OVER, "YOU LOSE!")

    # ── HIT PAUSE ─────────────────────────────────────────────────────
    elif gs.phase == Phase.HIT_PAUSE:
        if gs.arrow is not None:
            gs.arrow.update(dt)
            if gs.arrow.y >= GROUND_Y:
                gs.arrow = None
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, anim_time=now, cam_x=cam_x)
        draw_stickman(canvas, ai, anim_time=now, cam_x=cam_x)
        if gs.arrow is not None:
            draw_arrow(canvas, gs.arrow, cam_x=cam_x)
        draw_blood_effects(canvas, blood_effects, cam_x=cam_x)
        draw_hud(canvas, player.hp, ai.hp, gs.round_num, gs.difficulty)

        if gs.phase_elapsed() >= HIT_PAUSE_TIME:
            gs.arrow = None
            hit_target = None
            if not ai.alive:
                gs.go(Phase.ROUND_OVER, "YOU WIN!")
            elif not player.alive:
                gs.go(Phase.ROUND_OVER, "YOU LOSE!")
            elif gs.last_hit_who == "ai":
                gs.go(Phase.AI_THINK)
            else:
                player_ready = False
                gs.go(Phase.PLAYER_READY)

    # ── ROUND OVER ────────────────────────────────────────────────────
    elif gs.phase == Phase.ROUND_OVER:
        hold_prog = 0.0
        if _gesture_held in (1, 2, 3):
            hold_prog = min((now - _gesture_since) / GESTURE_HOLD_TIME, 1.0)
        draw_scene(canvas, cam_x=cam_x)
        if ai:
            draw_stickman(canvas, player, anim_time=now, cam_x=cam_x)
            draw_stickman(canvas, ai, anim_time=now, cam_x=cam_x)
            draw_hud(canvas, player.hp, ai.hp, gs.round_num, gs.difficulty)
        draw_message(canvas, gs.message, "Hold 1 / 2 / 3 fingers to play again")
        draw_menu(canvas, gesture_count=hs.finger_count, hold_progress=hold_prog)

    # ── FPS ───────────────────────────────────────────────────────────
    fps = 1 / max(dt, 0.001)
    cv2.putText(canvas, f"{int(fps)} FPS", (GW - 110, GH - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 140, 140), 1)

    # ── Game display ──────────────────────────────────────────────────
    if is_fullscreen:
        rect = cv2.getWindowImageRect(WIN_GAME)
        sw, sh = rect[2], rect[3]
        display = letterbox(canvas, sw, sh) if sw > 0 and sh > 0 else canvas
    else:
        display = canvas
    cv2.imshow(WIN_GAME, display)

    # ── Camera pane ───────────────────────────────────────────────────
    phase_label = gs.phase.name.replace("_", " ")
    cam_pane = draw_camera_pane(
        hs.frame_bgr,
        hs,
        phase_label=phase_label,
        ready=player_ready
    )
    cv2.imshow(WIN_CAM, cam_pane)

bgm.stop_bgm()
inp.release()
cv2.destroyAllWindows()
