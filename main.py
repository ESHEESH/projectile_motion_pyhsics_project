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
                            BloodEffect, draw_blood_effects,
                            draw_mode_select, draw_confetti)
from input_handler import InputHandler

# ── Tunables ──────────────────────────────────────────────────────────
MIN_PULL_FIRE     = 0.18
FIRE_COOLDOWN     = 0.7
AI_THINK_TIME     = 1.4
HIT_PAUSE_TIME    = 0.7
GESTURE_HOLD_TIME = 1.5
THROW_ANIM_TIME   = 0.28

# ── Layout ────────────────────────────────────────────────────────────
MIN_FIGHTER_DIST  = 1100
MARGIN_X          = 200


def spawn_fighters(mode_or_diff: str):
    """
    Spawn two fighters.
    For PvAI pass difficulty string ('easy','normal','hard').
    For PvP pass 'pvp' — returns two Players.
    """
    px = random.randint(MARGIN_X, 750)
    min_ax = max(px + MIN_FIGHTER_DIST, 1550)
    ax = random.randint(min_ax, WORLD_W - MARGIN_X)
    regenerate_environment()
    if mode_or_diff == "pvp":
        p1 = Player(px, GROUND_Y)
        p2 = Player(ax, GROUND_Y)
        p2.facing = -1
        p2.color  = (220, 100, 50)
        return p1, p2
    else:
        return Player(px, GROUND_Y), AIPlayer(ax, GROUND_Y, mode_or_diff)


# ── Helpers ───────────────────────────────────────────────────────────
def _hint(canvas, text, w, h, col=(200, 200, 200)):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(canvas, text, (w // 2 - tw // 2, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)


def _spawn_confetti(n: int = 200) -> list:
    cols = [(0,255,100),(0,100,255),(255,50,255),(0,220,255),
            (255,200,0),(255,80,80),(100,255,100),(255,165,0)]
    pts = []
    for _ in range(n):
        pts.append([
            random.randint(0, GW),
            random.randint(-120, 0),
            random.uniform(-2, 2),
            random.uniform(3, 8),
            random.choice(cols),
            random.randint(8, 18),
            random.uniform(0, 360),
        ])
    return pts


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
cv2.moveWindow(WIN_CAM, 1300, 100)

is_fullscreen = False

_ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
SFX_MISS    = os.path.join(_ASSETS_DIR, "original-fah.mp3")

# ── Game objects ──────────────────────────────────────────────────────
gs     = GameState()
inp    = InputHandler(camera_index=0, rotate_cw='auto')
bgm    = AudioManager(os.path.join(_ASSETS_DIR, "atlasaudio-game-game-music-576637.mp3"))
bgm.start_bgm(volume=450)
canvas = np.zeros((GH, GW, 3), dtype=np.uint8)

player, ai = spawn_fighters("normal")
ai = None
p2 = None

last_fire          = 0.0
p2_last_fire       = 0.0
hit_target         = None
player_ready       = False
p2_ready           = False
player_throw_until = 0.0
ai_throw_until     = 0.0
p2_throw_until     = 0.0
blood_effects      = []
cam_x              = max(0.0, min(float(WORLD_W - GW), player.cx - 380.0))
victory_played     = False
confetti_particles = []

_gesture_held  = 0
_gesture_since = 0.0

pTime = time.time()

print("Bow Master  |  Hold 1 finger = PvAI  |  Hold 2 fingers = PvP")
print("             Make BOTH FISTS on your turn to ready up")
print("             F = fullscreen  |  Q = quit  |  R = restart")

while True:
    now   = time.time()
    dt    = min(now - pTime, 0.05)
    pTime = now

    hs = inp.read()

    # ── Keyboard ──────────────────────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('r'):
        gs                 = GameState()
        player, _          = spawn_fighters("normal")
        ai                 = None
        p2                 = None
        last_fire          = 0.0
        p2_last_fire       = 0.0
        hit_target         = None
        player_ready       = False
        p2_ready           = False
        player_throw_until = 0.0
        ai_throw_until     = 0.0
        p2_throw_until     = 0.0
        blood_effects.clear()
        confetti_particles.clear()
        victory_played     = False
        cam_x              = max(0.0, min(float(WORLD_W - GW), player.cx - 380.0))
        _gesture_held      = 0
        _gesture_since     = 0.0
        bgm.start_bgm(volume=450)
    if key == ord('f'):
        is_fullscreen = not is_fullscreen
        prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(WIN_GAME, cv2.WND_PROP_FULLSCREEN, prop)
        if not is_fullscreen:
            cv2.resizeWindow(WIN_GAME, 1280, 720)

    # ── Gesture: mode select ──────────────────────────────────────────
    if gs.phase == Phase.MODE_SELECT:
        fc = hs.finger_count
        if fc in (1, 2):
            if fc != _gesture_held:
                _gesture_held  = fc
                _gesture_since = now
            elif now - _gesture_since >= GESTURE_HOLD_TIME:
                mode           = "pvai" if fc == 1 else "pvp"
                _gesture_held  = 0
                _gesture_since = 0.0
                gs.set_mode(mode)
                if mode == "pvai":
                    gs.go(Phase.MENU)
                else:
                    player, p2 = spawn_fighters("pvp")
                    ai         = None
                    player_ready = p2_ready = False
                    cam_x = max(0.0, min(float(WORLD_W - GW), player.cx - 380.0))
                    gs.go(Phase.PLAYER_READY)
        else:
            _gesture_held  = 0
            _gesture_since = 0.0

    # ── Gesture: difficulty select (PvAI menu + round over) ───────────
    elif gs.phase in (Phase.MENU, Phase.ROUND_OVER):
        fc = hs.finger_count
        if fc in (1, 2, 3):
            if fc != _gesture_held:
                _gesture_held  = fc
                _gesture_since = now
            elif now - _gesture_since >= GESTURE_HOLD_TIME:
                diff_map           = {1: 'easy', 2: 'normal', 3: 'hard'}
                gs.set_difficulty(diff_map[fc])
                player, ai         = spawn_fighters(gs.difficulty)
                p2                 = None
                player_ready       = False
                player_throw_until = 0.0
                ai_throw_until     = 0.0
                confetti_particles.clear()
                victory_played     = False
                cam_x = max(0.0, min(float(WORLD_W - GW), player.cx - 380.0))
                gs.go(Phase.PLAYER_READY)
                last_fire          = 0.0
                hit_target         = None
                _gesture_held      = 0
                _gesture_since     = 0.0
                bgm.start_bgm(volume=450)
        else:
            _gesture_held  = 0
            _gesture_since = 0.0

    # ── Physics update ────────────────────────────────────────────────
    player.update_physics(dt, WORLD_W)
    if ai is not None:
        ai.update_physics(dt, WORLD_W)
    if p2 is not None:
        p2.update_physics(dt, WORLD_W)
    for fx in blood_effects:
        fx.update(dt)
    blood_effects[:] = [fx for fx in blood_effects if not fx.done]

    # ── Confetti ──────────────────────────────────────────────────────
    for cp in confetti_particles:
        cp[0] += cp[2]
        cp[1] += cp[3]
        cp[6] += 4.0
    confetti_particles[:] = [cp for cp in confetti_particles if cp[1] < GH + 40]

    # ── Camera tracking ───────────────────────────────────────────────
    opponent = ai if ai is not None else p2
    if gs.phase in (Phase.PLAYER_READY, Phase.PLAYER_AIM):
        target_cam_x = player.cx - 380.0
    elif gs.phase in (Phase.P2_READY, Phase.P2_AIM) and p2:
        target_cam_x = p2.cx - (GW - 380.0)
    elif gs.phase in (Phase.PLAYER_SHOT, Phase.AI_SHOT, Phase.P2_SHOT) and gs.arrow:
        target_cam_x = gs.arrow.x - GW * 0.5
    elif gs.phase == Phase.AI_THINK and ai:
        target_cam_x = ai.cx - (GW - 380.0)
    elif gs.phase == Phase.HIT_PAUSE and hit_target:
        target_cam_x = hit_target[0] - GW * 0.5
    else:
        target_cam_x = cam_x
    target_cam_x = max(0.0, min(float(WORLD_W - GW), target_cam_x))
    cam_x += (target_cam_x - cam_x) * min(1.0, dt * 6.5)

    # ══════════════════════════════════════════════════════════════════
    #  PHASE RENDERING & LOGIC
    # ══════════════════════════════════════════════════════════════════

    # ── MODE SELECT ───────────────────────────────────────────────────
    if gs.phase == Phase.MODE_SELECT:
        hold_prog = 0.0
        if _gesture_held in (1, 2):
            hold_prog = min((now - _gesture_since) / GESTURE_HOLD_TIME, 1.0)
        draw_mode_select(canvas, gesture_count=hs.finger_count,
                         hold_progress=hold_prog, held_num=_gesture_held)

    # ── DIFFICULTY MENU ───────────────────────────────────────────────
    elif gs.phase == Phase.MENU:
        hold_prog = 0.0
        if _gesture_held in (1, 2, 3):
            hold_prog = min((now - _gesture_since) / GESTURE_HOLD_TIME, 1.0)
        draw_menu(canvas, gesture_count=hs.finger_count,
                  hold_progress=hold_prog, title_prefix="")

    # ── PLAYER 1 READY ────────────────────────────────────────────────
    elif gs.phase == Phase.PLAYER_READY:
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, anim_time=now, cam_x=cam_x)
        if opponent: draw_stickman(canvas, opponent, anim_time=now, cam_x=cam_x)
        draw_hud(canvas, player.hp, opponent.hp if opponent else 0,
                 gs.round_num, gs.difficulty or "PvP")
        _hint(canvas, "P1: Make BOTH FISTS to ready up  ✊✊",
              GW, GH, col=(255, 200, 50))
        if hs.both_fists and hs.both_visible:
            player_ready = True
            gs.go(Phase.PLAYER_AIM)

    # ── PLAYER 1 AIM ──────────────────────────────────────────────────
    elif gs.phase == Phase.PLAYER_AIM:
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, aiming=True,
                      angle_deg=hs.angle_deg, power=hs.draw_power,
                      anim_time=now, cam_x=cam_x)
        if opponent: draw_stickman(canvas, opponent, anim_time=now, cam_x=cam_x)
        draw_hud(canvas, player.hp, opponent.hp if opponent else 0,
                 gs.round_num, gs.difficulty or "PvP")
        draw_aim_hud(canvas, hs.angle_deg, hs.draw_power,
                     player.cx, player.cy, cam_x=cam_x)
        if (hs.both_visible and hs.right_palm_open
                and hs.draw_power >= MIN_PULL_FIRE
                and now - last_fire >= FIRE_COOLDOWN):
            gs.arrow           = launch(player.bow_origin[0], player.bow_origin[1],
                                        hs.angle_deg, hs.draw_power, MAX_SPEED, player.facing)
            gs.record_shot(hs.angle_deg, hs.draw_power)
            last_fire          = now
            player_throw_until = now + THROW_ANIM_TIME
            player_ready       = False
            gs.go(Phase.PLAYER_SHOT)
        if not hs.both_visible:
            _hint(canvas, "P1: Show BOTH hands to aim", GW, GH)
        elif hs.draw_power < MIN_PULL_FIRE:
            _hint(canvas, "P1: Move hands further apart to charge", GW, GH)
        else:
            _hint(canvas, "P1: Open right palm to FIRE!", GW, GH, col=(0, 255, 180))

    # ── PLAYER 1 SHOT ─────────────────────────────────────────────────
    elif gs.phase == Phase.PLAYER_SHOT:
        gs.arrow.update(dt)
        p_throw = max(0.0, (player_throw_until - now) / THROW_ANIM_TIME)
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, throw_progress=p_throw, anim_time=now, cam_x=cam_x)
        if opponent: draw_stickman(canvas, opponent, anim_time=now, cam_x=cam_x)
        draw_arrow(canvas, gs.arrow, cam_x=cam_x)
        draw_blood_effects(canvas, blood_effects, cam_x=cam_x)
        draw_hud(canvas, player.hp, opponent.hp if opponent else 0,
                 gs.round_num, gs.difficulty or "PvP")
        if opponent and gs.arrow.hits_rect(opponent.cx, opponent.cy,
                                           BODY_W + 10, BODY_H // 2 + 10):
            opponent.take_hit()
            bgm.play_random_hit_sfx()
            hit_target = (int(opponent.cx), int(opponent.cy))
            blood_effects.append(BloodEffect(gs.arrow.x, gs.arrow.y))
            kb_dir = 1 if gs.arrow.vx >= 0 else -1
            opponent.apply_knockback(kb_dir, max(320.0, abs(gs.arrow.vx) * 0.65))
            gs.arrow        = None
            gs.last_hit_who = "p2" if p2 else "ai"
            gs.go(Phase.HIT_PAUSE)
        elif gs.arrow.y >= GROUND_Y or gs.arrow.out_of_bounds(WORLD_W, GH):
            bgm.play_sfx(SFX_MISS)
            gs.arrow = None
            if opponent and not opponent.alive:
                gs.go(Phase.ROUND_OVER, "P1 WINS!" if p2 else "YOU WIN!")
            elif gs.mode == "pvp":
                p2_ready = False
                gs.go(Phase.P2_READY)
            else:
                gs.go(Phase.AI_THINK)

    # ── P2 READY (PvP) ────────────────────────────────────────────────
    elif gs.phase == Phase.P2_READY:
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, anim_time=now, cam_x=cam_x)
        if p2: draw_stickman(canvas, p2, anim_time=now, cam_x=cam_x)
        draw_hud(canvas, player.hp, p2.hp if p2 else 0, gs.round_num, "PvP")
        _hint(canvas, "P2: Make BOTH FISTS to ready up  ✊✊",
              GW, GH, col=(100, 180, 255))
        if hs.both_fists and hs.both_visible:
            p2_ready = True
            gs.go(Phase.P2_AIM)

    # ── P2 AIM (PvP) ──────────────────────────────────────────────────
    elif gs.phase == Phase.P2_AIM:
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, anim_time=now, cam_x=cam_x)
        if p2:
            draw_stickman(canvas, p2, aiming=True,
                          angle_deg=hs.angle_deg, power=hs.draw_power,
                          anim_time=now, cam_x=cam_x)
        draw_hud(canvas, player.hp, p2.hp if p2 else 0, gs.round_num, "PvP")
        if p2:
            draw_aim_hud(canvas, hs.angle_deg, hs.draw_power,
                         p2.cx, p2.cy, cam_x=cam_x)
        if (p2 and hs.both_visible and hs.right_palm_open
                and hs.draw_power >= MIN_PULL_FIRE
                and now - p2_last_fire >= FIRE_COOLDOWN):
            gs.arrow       = launch(p2.bow_origin[0], p2.bow_origin[1],
                                    hs.angle_deg, hs.draw_power, MAX_SPEED, p2.facing)
            p2_last_fire   = now
            p2_throw_until = now + THROW_ANIM_TIME
            p2_ready       = False
            gs.go(Phase.P2_SHOT)
        if not hs.both_visible:
            _hint(canvas, "P2: Show BOTH hands to aim", GW, GH, col=(100, 180, 255))
        elif hs.draw_power < MIN_PULL_FIRE:
            _hint(canvas, "P2: Move hands further apart to charge", GW, GH, col=(100, 180, 255))
        else:
            _hint(canvas, "P2: Open right palm to FIRE!", GW, GH, col=(0, 200, 255))

    # ── P2 SHOT (PvP) ─────────────────────────────────────────────────
    elif gs.phase == Phase.P2_SHOT:
        gs.arrow.update(dt)
        p2t = max(0.0, (p2_throw_until - now) / THROW_ANIM_TIME)
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, anim_time=now, cam_x=cam_x)
        if p2: draw_stickman(canvas, p2, throw_progress=p2t, anim_time=now, cam_x=cam_x)
        draw_arrow(canvas, gs.arrow, cam_x=cam_x)
        draw_blood_effects(canvas, blood_effects, cam_x=cam_x)
        draw_hud(canvas, player.hp, p2.hp if p2 else 0, gs.round_num, "PvP")
        if gs.arrow.hits_rect(player.cx, player.cy, BODY_W + 10, BODY_H // 2 + 10):
            player.take_hit()
            bgm.play_random_hit_sfx()
            hit_target = (int(player.cx), int(player.cy))
            blood_effects.append(BloodEffect(gs.arrow.x, gs.arrow.y))
            kb_dir = 1 if gs.arrow.vx >= 0 else -1
            player.apply_knockback(kb_dir, max(320.0, abs(gs.arrow.vx) * 0.65))
            gs.arrow        = None
            gs.last_hit_who = "player"
            gs.go(Phase.HIT_PAUSE)
        elif gs.arrow.y >= GROUND_Y or gs.arrow.out_of_bounds(WORLD_W, GH):
            bgm.play_sfx(SFX_MISS)
            gs.arrow = None
            if not player.alive:
                gs.go(Phase.ROUND_OVER, "P2 WINS!")
            else:
                player_ready = False
                gs.go(Phase.PLAYER_READY)

    # ── AI THINK ──────────────────────────────────────────────────────
    elif gs.phase == Phase.AI_THINK:
        aim_prog = min(gs.phase_elapsed() / AI_THINK_TIME, 1.0)
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, anim_time=now, cam_x=cam_x)
        if ai:
            draw_stickman(canvas, ai, aiming=True, angle_deg=45.0,
                          power=0.6 * aim_prog, anim_time=now, cam_x=cam_x)
        draw_hud(canvas, player.hp, ai.hp if ai else 0, gs.round_num, gs.difficulty)
        _hint(canvas, "AI is aiming...", GW, GH, col=(255, 100, 100))
        if gs.phase_elapsed() >= AI_THINK_TIME and ai:
            angle, power   = ai.compute_shot(player.cx, player.cy)
            gs.arrow       = launch(ai.bow_origin[0], ai.bow_origin[1],
                                    angle, power, MAX_SPEED, ai.facing)
            ai_throw_until = now + THROW_ANIM_TIME
            gs.go(Phase.AI_SHOT)

    # ── AI SHOT ───────────────────────────────────────────────────────
    elif gs.phase == Phase.AI_SHOT:
        gs.arrow.update(dt)
        at = max(0.0, (ai_throw_until - now) / THROW_ANIM_TIME)
        draw_scene(canvas, cam_x=cam_x)
        draw_stickman(canvas, player, anim_time=now, cam_x=cam_x)
        if ai: draw_stickman(canvas, ai, throw_progress=at, anim_time=now, cam_x=cam_x)
        draw_arrow(canvas, gs.arrow, cam_x=cam_x)
        draw_blood_effects(canvas, blood_effects, cam_x=cam_x)
        draw_hud(canvas, player.hp, ai.hp if ai else 0, gs.round_num, gs.difficulty)
        if gs.arrow.hits_rect(player.cx, player.cy, BODY_W + 10, BODY_H // 2 + 10):
            player.take_hit()
            bgm.play_random_hit_sfx()
            hit_target = (int(player.cx), int(player.cy))
            blood_effects.append(BloodEffect(gs.arrow.x, gs.arrow.y))
            kb_dir = 1 if gs.arrow.vx >= 0 else -1
            player.apply_knockback(kb_dir, max(320.0, abs(gs.arrow.vx) * 0.65))
            gs.arrow        = None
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
        if opponent: draw_stickman(canvas, opponent, anim_time=now, cam_x=cam_x)
        if gs.arrow: draw_arrow(canvas, gs.arrow, cam_x=cam_x)
        draw_blood_effects(canvas, blood_effects, cam_x=cam_x)
        draw_hud(canvas, player.hp, opponent.hp if opponent else 0,
                 gs.round_num, gs.difficulty or "PvP")
        if hit_target:
            draw_hit_flash(canvas, *hit_target, cam_x=cam_x)
        if gs.phase_elapsed() >= HIT_PAUSE_TIME:
            gs.arrow   = None
            hit_target = None
            p_alive    = player.alive
            opp_alive  = opponent.alive if opponent else False
            if not opp_alive:
                gs.go(Phase.ROUND_OVER, "P1 WINS!" if p2 else "YOU WIN!")
            elif not p_alive:
                gs.go(Phase.ROUND_OVER, "P2 WINS!" if p2 else "YOU LOSE!")
            elif gs.last_hit_who in ("ai", "p2"):
                if gs.mode == "pvp":
                    p2_ready = False
                    gs.go(Phase.P2_READY)
                else:
                    gs.go(Phase.AI_THINK)
            else:
                player_ready = False
                gs.go(Phase.PLAYER_READY)

    # ── ROUND OVER ────────────────────────────────────────────────────
    elif gs.phase == Phase.ROUND_OVER:
        if not victory_played:
            bgm.play_victory()
            confetti_particles.extend(_spawn_confetti(200))
            victory_played = True
        hold_prog = 0.0
        if _gesture_held in (1, 2, 3):
            hold_prog = min((now - _gesture_since) / GESTURE_HOLD_TIME, 1.0)
        draw_scene(canvas, cam_x=cam_x)
        if opponent:
            draw_stickman(canvas, player, anim_time=now, cam_x=cam_x)
            draw_stickman(canvas, opponent, anim_time=now, cam_x=cam_x)
            draw_hud(canvas, player.hp, opponent.hp,
                     gs.round_num, gs.difficulty or "PvP")
        draw_confetti(canvas, confetti_particles)
        draw_message(canvas, gs.message,
                     "Hold 1/2/3 fingers to play again  |  R = restart")
        if gs.mode == "pvp":
            # On round over in PvP go back to mode select (hold 1/2 fingers)
            hold_prog2 = 0.0
            if _gesture_held in (1, 2):
                hold_prog2 = min((now - _gesture_since) / GESTURE_HOLD_TIME, 1.0)
            draw_mode_select(canvas, gesture_count=hs.finger_count,
                             hold_progress=hold_prog2, held_num=_gesture_held)
        else:
            draw_menu(canvas, gesture_count=hs.finger_count,
                      hold_progress=hold_prog, title_prefix="")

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
    cam_pane    = draw_camera_pane(hs.frame_bgr, hs,
                                   phase_label=phase_label,
                                   ready=player_ready)
    cv2.imshow(WIN_CAM, cam_pane)

bgm.cleanup()
inp.release()
cv2.destroyAllWindows()
