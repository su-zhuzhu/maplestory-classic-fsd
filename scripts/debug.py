# -*- coding: utf-8 -*-
"""scripts/debug.py —— 人工只读审查预览（不读取键盘、不发送任何按键/鼠标、不写学习账本）

透明置顶叠加层直接浮在游戏客户区（1366x768）上：
  * monster 纯红框 / rope 纯黄框（原始模型输出，置信度两位小数）；
  * 玩家亮粉色固定框：名字牌像素锚点；认不出且超过 stale_sec 不画；
  * 局部注意力框亮青色叠加：当前默认固定单档大框（rx=1600/ry=900 半幅，覆盖整个客户区），标签显示固定档与 rx/ry；
  * HUD/终端状态来自真正的 navigator.Navigator（三状态 FIGHT_ON_PLATFORM / PATROL / TRANSITION），只预演决策，不发键；
  * 人工审查用洋红 HIT #id / 血条：只读 HitFeedbackDetector 证据轮询缓存，不代表 main 的 HIT/MISS 记账。

运行（无参数）： .venv\\Scripts\\python.exe scripts\\debug.py
运行（存档）：   .venv\\Scripts\\python.exe scripts\\debug.py --snapshot
  叠加层本身被系统排除在截屏/录屏之外；--snapshot 让 debug.py 每 5 秒把「原始游戏帧 + 当前绘制结果」
  直接合成为带框 PNG 存到项目根 tmp/ 目录，不经过系统截屏 API，只增写盘、不影响推理与叠加层输入。
游戏不在前台自动隐藏暂停，回前台恢复；Ctrl+C 结束。默认自动 OCR 小地图地图名并加载 data/maps/<地图名>.json，
算法参数与 main.py 完全一致（NavigatorConfig / HumanlikeConfig / 只读学习器快照）。
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from pathlib import Path
import math
import random
import sys
import time

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
for _p in (ROOT_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import config as cfg  # noqa: E402
from screen_capture import ScreenCapturer  # noqa: E402
from transparent_overlay import TransparentOverlay  # noqa: E402
from progressive_anchor import ProgressiveNameplateAnchor as PlayerPixelAnchor  # noqa: E402
from vision_core import (  # noqa: E402,F401
    MODEL_PATH, INFER_ROI, MONSTER_CONF_THRESHOLD, ROPE_CONF_THRESHOLD,
    NMS_IOU_THRESHOLD, MAX_DETECTIONS, Detection, YoloOnnxModel,
)
from hit_feedback import HitFeedbackDetector  # noqa: E402
from reactive_combat import MonsterTrackTracker, ReactiveConfig  # noqa: E402  仅用于本地只读ID/命中证据预览
from attack_range_learner import AttackRangeLearner, RangeLearnConfig  # noqa: E402
from humanlike_control import HumanlikeConfig  # noqa: E402
from navigator import (  # noqa: E402
    Navigator, NavigatorConfig, Observation, MapData, load_map, MinimapYellowDotProvider,
    FIGHT_ON_PLATFORM, PATROL, TRANSITION,
)
from minimap_name import MinimapNameReader, resolve_existing_map  # noqa: E402


# =============================================================================
# 1. 颜色与绘制常量（叠加层 BGRA）
# =============================================================================
CLASS_COLORS_BGRA = {
    "monster": (0, 0, 255, 255),      # 纯红
    "rope": (0, 255, 255, 255),       # 纯黄
}
BOX_THICKNESS = int(cfg.DRAW_BOX_THICKNESS)
CONF_DECIMALS = 2
TEXT_OUTLINE_BGRA = (0, 0, 0, 235)
FONT_FACE = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
FONT_THICKNESS = 1
PRINT_ORDER = ("monster", "rope")

PLAYER_BOX_WIDTH = 60
PLAYER_BOX_HEIGHT = 96
PLAYER_BOX_COLOR_BGRA = (180, 105, 255, 255)   # 亮粉 RGB(255,105,180)
PLAYER_BOX_THICKNESS = BOX_THICKNESS
PLAYER_ANCHOR_VALID_SOURCES = ("nameplate", "last_pixel")
ATTENTION_BOX_COLOR_BGRA = (255, 255, 0, 235)   # 亮青 RGB(0,255,255)
ATTENTION_TEXT_BGR = (255, 255, 0)
ATTENTION_BOX_THICKNESS = 2

PANEL_BG_BGR = (34, 24, 16)
HUD_TEXT_BGR = (255, 255, 255)
ROLE_FONT_SCALE = 0.42
HUD_FONT_SCALE = 0.47
HUD_X = 160
HUD_Y = 12

HIT_TAG_COLOR_BGR = (255, 0, 255)
HIT_BAR_COLOR_BGRA = (255, 0, 255, 235)
DEBUG_HIT_MIN_SEARCH_RANGE_PX = 120.0
DEBUG_HIT_MAX_TRACKS_PER_FRAME = 1

SNAPSHOT_DIR = ROOT_DIR / "tmp"
SNAPSHOT_INTERVAL_SEC = 5.0


def _make_text_panel(text: str, color_bgr, scale: float, thickness: int = FONT_THICKNESS,
                     pad_x: int = 4, pad_y: int = 2) -> np.ndarray:
    (tw, th), baseline = cv2.getTextSize(text, FONT_FACE, scale, thickness)
    panel = np.full((th + baseline + pad_y * 2, tw + pad_x * 2, 3), PANEL_BG_BGR, dtype=np.uint8)
    cv2.putText(panel, text, (pad_x, pad_y + th), FONT_FACE, scale, color_bgr, thickness, cv2.LINE_AA)
    return panel


def _paste_opaque_panel(layer: np.ndarray, panel_bgr: np.ndarray, x: int, y: int) -> None:
    img_h, img_w = layer.shape[:2]
    ph, pw = panel_bgr.shape[:2]
    x = max(0, min(int(x), img_w - pw))
    y = max(0, min(int(y), img_h - ph))
    if x < 0 or y < 0 or pw <= 0 or ph <= 0:
        return
    layer[y:y + ph, x:x + pw, :3] = panel_bgr
    layer[y:y + ph, x:x + pw, 3] = 255


# =============================================================================
# 2. 可扩展注意力框 / Navigator HUD / 只读命中标注 / 模型框
# =============================================================================
def _draw_expanding_bubble(layer: np.ndarray, player_center: tuple[float, float], nav: Navigator) -> None:
    """按 Navigator 当前 bubble_level 画亮青框；full_screen 画客户区边界。只读。"""
    pcx, pcy = float(player_center[0]), float(player_center[1])
    if not (np.isfinite(pcx) and np.isfinite(pcy)):
        return
    rx, ry = nav.bubble_radii()
    level = int(nav.bubble_level)
    scales = nav.cfg.bubble_scales
    h, w = layer.shape[:2]
    full = math.isinf(rx) or math.isinf(ry)
    if full:
        x1, y1, x2, y2 = 1, 1, w - 2, h - 2
        span = "full_screen"
    else:
        x1 = max(0, int(round(pcx - rx)))
        y1 = max(0, int(round(pcy - ry)))
        x2 = min(w - 1, int(round(pcx + rx)))
        y2 = min(h - 1, int(round(pcy + ry)))
        span = f"rx={rx:g} ry={ry:g}"
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    cv2.rectangle(layer, (x1, y1), (x2, y2), ATTENTION_BOX_COLOR_BGRA, ATTENTION_BOX_THICKNESS, cv2.LINE_AA)
    for cx, sx in ((x1, 1), (x2, -1)):
        for cy, sy in ((y1, 1), (y2, -1)):
            cv2.line(layer, (cx, cy), (cx + sx * 16, cy), ATTENTION_BOX_COLOR_BGRA, ATTENTION_BOX_THICKNESS, cv2.LINE_AA)
            cv2.line(layer, (cx, cy), (cx, cy + sy * 16), ATTENTION_BOX_COLOR_BGRA, ATTENTION_BOX_THICKNESS, cv2.LINE_AA)
    if len(scales) == 1:
        desc = "full_screen" if full else span
        caption = f"BUBBLE fixed {desc}"
    else:
        desc = "full_screen" if full else f"x{float(scales[level]):g} {span}"
        caption = f"BUBBLE L{level}/{len(scales) - 1} {desc}"
    chip = _make_text_panel(caption, ATTENTION_TEXT_BGR, ROLE_FONT_SCALE)
    cw, ch = chip.shape[1], chip.shape[0]
    _paste_opaque_panel(layer, chip, max(x1 + 4, x2 - cw - 4), max(y1 + 4, y2 - ch - 4))


def _draw_navigator_hud(layer: np.ndarray, step, nav: Navigator, hit_count: int = 0) -> None:
    """顶部精简 HUD：当前 Navigator 状态/阶段/动作；纯只读，不发送 command。"""
    plat = nav.current_platform.id if getattr(nav, "current_platform", None) is not None else "-"
    lines: list[str] = []
    if step is None:
        lines = [f"DEBUG | waiting first frame | hit {int(hit_count)}", "why: no observation yet"]
    elif step.state == FIGHT_ON_PLATFORM:
        f = step.fight
        if f is None:
            lines = [f"FIGHT_ON_PLATFORM | phase={step.phase} | hit {int(hit_count)}", "why: no target this frame"]
        elif f.action == "attack":
            tag = "PROBE" if f.probe else ("EXPLORE" if f.exploratory else str(f.attack_reason or "normal").upper())
            lines = [f"FIGHT_ON_PLATFORM #{f.target_id} | ATTACK(D) {f.direction.upper()} | {tag} | hit {int(hit_count)}",
                     f"why: abs_dx={f.abs_dx:.1f} dy={f.dy:+.1f} reason={f.attack_reason} (preview only, no keys)"]
        else:
            lines = [f"FIGHT_ON_PLATFORM #{f.target_id} | APPROACH {f.direction.upper()} | hit {int(hit_count)}",
                     f"why: abs_dx={f.abs_dx:.1f} dy={f.dy:+.1f} reason={f.attack_reason} -> hold {f.direction}"]
    elif step.state == PATROL:
        cmd = "" if step.command is None else f" | preview {step.command.kind} {'+'.join(step.command.keys)}"
        lines = [f"PATROL phase={step.phase} dir={nav.facing.upper()} platform={plat} | hit {int(hit_count)}{cmd}",
                 "why: no reachable monster -> scan platform ends / viewport edge -> idle"]
    elif step.state == TRANSITION:
        cmd = "" if step.command is None else f" | preview {step.command.kind} {'+'.join(step.command.keys)}"
        lines = [f"TRANSITION[{step.transition_kind}] -> {step.target_platform_id} | phase={step.phase} | hit {int(hit_count)}{cmd}",
                 "why: unified closed-loop jump/drop/climb; preview only, no keys sent"]
    else:
        lines = [f"{step.state} | phase={step.phase} | hit {int(hit_count)}", ""]
    if step is not None and step.events:
        last_event = step.events[-1]
        if len(lines) > 1 and lines[1].startswith("why:") and step.state in (PATROL, TRANSITION):
            lines[1] = "why: " + last_event.replace("[nav] ", "")
        elif step.state not in (FIGHT_ON_PLATFORM,):
            lines.append(last_event.replace("[nav] ", ""))
    rx, ry = nav.bubble_radii()
    level = int(nav.bubble_level)
    level_txt = f"L{level}/{len(nav.cfg.bubble_scales) - 1}"
    if math.isinf(rx) or math.isinf(ry):
        bubble_txt = "bubble=fixed full_screen" if len(nav.cfg.bubble_scales) == 1 else f"bubble={level_txt} full_screen"
    else:
        bubble_txt = f"bubble=fixed rx={rx:g} ry={ry:g}" if len(nav.cfg.bubble_scales) == 1 else f"bubble={level_txt} x{float(nav.cfg.bubble_scales[level]):g} rx={rx:g} ry={ry:g}"
    lock_txt = f" | lock=#{nav.target_id}" if nav.target_id is not None else ""
    lines.append(bubble_txt + lock_txt)
    pad_x, pad_y = 8, 4
    metrics = [cv2.getTextSize(t, FONT_FACE, HUD_FONT_SCALE, FONT_THICKNESS) for t in lines]
    max_w = max(m[0][0] for m in metrics)
    th = max(m[0][1] for m in metrics)
    baseline = max(m[1] for m in metrics)
    line_h = max(th + baseline + 3, 17)
    panel_w = max_w + pad_x * 2
    panel_h = pad_y * 2 + line_h * (len(lines) - 1) + th + baseline
    panel = np.full((panel_h, panel_w, 3), PANEL_BG_BGR, dtype=np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(panel, text, (pad_x, pad_y + th + i * line_h), FONT_FACE, HUD_FONT_SCALE, HUD_TEXT_BGR, FONT_THICKNESS, cv2.LINE_AA)
    x0 = max(4, min(HUD_X, layer.shape[1] - panel_w - 4))
    _paste_opaque_panel(layer, panel, x0, HUD_Y)


def render_overlay_layer(width: int, height: int, detections: list[Detection],
                         player_center: tuple[float, float] | None = None,
                         hit_marks: list[tuple[int, float, float, float, float]] | None = None,
                         hp_bars: tuple | list = (),
                         nav_step=None, nav: Navigator | None = None) -> np.ndarray:
    """生成 TransparentOverlay.update 的 BGRA 图层。只读可视化，不发任何输入。"""
    width, height = int(width), int(height)
    layer = np.zeros((height, width, 4), dtype=np.uint8)
    # 1) 模型框：低分先画；颜色/粗细只由类别决定
    for det in sorted(detections, key=lambda d: d.conf):
        color = CLASS_COLORS_BGRA.get(det.cls_name)
        if color is None:
            continue
        x1 = max(0, min(width - 1, int(round(det.x1))))
        y1 = max(0, min(height - 1, int(round(det.y1))))
        x2 = max(0, min(width - 1, int(round(det.x2))))
        y2 = max(0, min(height - 1, int(round(det.y2))))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cv2.rectangle(layer, (x1, y1), (x2, y2), color, BOX_THICKNESS, cv2.LINE_8)
        if det.cls_name == "monster" and getattr(det, "track_id", None) is not None:
            labels = [f"#{int(det.track_id)}", f"{det.conf:.{CONF_DECIMALS}f}"]
        else:
            labels = [f"{det.conf:.{CONF_DECIMALS}f}"]
        (tw, th), _baseline = cv2.getTextSize(labels[0], FONT_FACE, FONT_SCALE, FONT_THICKNESS)
        spacing = th + 4
        max_w = max(cv2.getTextSize(line, FONT_FACE, FONT_SCALE, FONT_THICKNESS)[0][0] for line in labels)
        tx = max(0, min(x1, max(0, width - max_w - 2)))
        # 多行标签整体叠在框上方；顶部空间不足时整体移到框下方。
        top_ty = y1 - 5 - spacing * (len(labels) - 1)
        if top_ty - th - 2 < 0:
            top_ty = max(0, min(y1 + th + 5, height - 2 - th - spacing * (len(labels) - 1)))
        for i, line in enumerate(labels):
            ty = top_ty + i * spacing
            cv2.putText(layer, line, (tx, ty), FONT_FACE, FONT_SCALE, TEXT_OUTLINE_BGRA, FONT_THICKNESS + 2, cv2.LINE_AA)
            cv2.putText(layer, line, (tx, ty), FONT_FACE, FONT_SCALE, color, FONT_THICKNESS, cv2.LINE_AA)
    # 2) 只读受击证据洋红标注
    for bar in hp_bars or ():
        try:
            bx, by, bw, bh = int(bar.x), int(bar.y), int(bar.width), int(bar.height)
        except (AttributeError, TypeError, ValueError):
            continue
        bx1, by1 = max(0, min(width - 1, bx)), max(0, min(height - 1, by))
        bx2, by2 = max(0, min(width - 1, bx + bw - 1)), max(0, min(height - 1, by + bh - 1))
        if bx2 >= bx1 and by2 >= by1:
            cv2.rectangle(layer, (bx1, by1), (bx2, by2), HIT_BAR_COLOR_BGRA, 1, cv2.LINE_8)
    for mark in hit_marks or ():
        try:
            tid, mx1, my1, mx2, my2 = int(mark[0]), float(mark[1]), float(mark[2]), float(mark[3]), float(mark[4])
        except (TypeError, ValueError, IndexError):
            continue
        if not all(np.isfinite(v) for v in (mx1, my1, mx2, my2)):
            continue
        chip = _make_text_panel(f"HIT #{tid}", HIT_TAG_COLOR_BGR, ROLE_FONT_SCALE, FONT_THICKNESS)
        ch, cw = chip.shape[:2]
        tx = int(round(mx2)) + 3
        if tx + cw > width:
            tx = max(0, min(int(round(mx1)), width - cw))
        _paste_opaque_panel(layer, chip, tx, max(0, min(int(round(my1)), height - ch)))
    # 3) 可扩展注意力框（亮青，反映当前档位）-> 玩家粉框
    if player_center is not None and nav is not None:
        _draw_expanding_bubble(layer, player_center, nav)
    if player_center is not None:
        pcx, pcy = float(player_center[0]), float(player_center[1])
        if np.isfinite(pcx) and np.isfinite(pcy):
            px1 = max(0, min(width - 1, int(round(pcx - PLAYER_BOX_WIDTH / 2.0))))
            py1 = max(0, min(height - 1, int(round(pcy - PLAYER_BOX_HEIGHT / 2.0))))
            px2 = max(0, min(width - 1, int(round(pcx + PLAYER_BOX_WIDTH / 2.0))))
            py2 = max(0, min(height - 1, int(round(pcy + PLAYER_BOX_HEIGHT / 2.0))))
            if px2 - px1 >= 1 and py2 - py1 >= 1:
                cv2.rectangle(layer, (px1, py1), (px2, py2), PLAYER_BOX_COLOR_BGRA, PLAYER_BOX_THICKNESS, cv2.LINE_8)
    # 4) HUD
    if nav is not None or nav_step is not None:
        _draw_navigator_hud(layer, nav_step, nav, hit_count=len(hit_marks or ()))
    return layer


def compose_snapshot(frame_bgr: np.ndarray, layer_bgra: np.ndarray) -> np.ndarray:
    """把 BGRA 叠加层按 alpha 合成到原始 BGR 游戏帧上，返回带框 BGR 图（不改动入参）。"""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"原始帧须为 (H,W,3) BGR，实际 {frame_bgr.shape}")
    if layer_bgra.ndim != 3 or layer_bgra.shape[2] != 4:
        raise ValueError(f"叠加层须为 (H,W,4) BGRA，实际 {layer_bgra.shape}")
    if frame_bgr.shape[:2] != layer_bgra.shape[:2]:
        raise ValueError(f"尺寸不一致：原始帧 {frame_bgr.shape[:2]} vs 叠加层 {layer_bgra.shape[:2]}")
    alpha = layer_bgra[:, :, 3].astype(np.float32)[:, :, None] / 255.0
    base = frame_bgr.astype(np.float32)
    over = layer_bgra[:, :, :3].astype(np.float32)
    return np.clip(base * (1.0 - alpha) + over * alpha + 0.5, 0.0, 255.0).astype(np.uint8)


def save_snapshot_png(path: Path, image_bgr: np.ndarray) -> None:
    """写 PNG；用 imencode + write_bytes 支持中文/任意路径。"""
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise OSError("cv2.imencode(.png) 失败")
    path.write_bytes(encoded.tobytes())


# =============================================================================
# 3. 窗口定位 / 前台判断
# =============================================================================
def _find_game_window_exact(title: str) -> int:
    user32 = ctypes.windll.user32
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _callback(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                if buf.value.strip() == title:
                    found.append(int(hwnd))
        return True

    user32.EnumWindows(_callback, 0)
    return found[0] if found else 0


def _foreground_title() -> str:
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return ""
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def _game_is_foreground(game_title: str) -> bool:
    return _foreground_title().strip() == str(game_title)


# =============================================================================
# 4. 主循环：抓屏 -> 推理 -> 名字牌/黄点 -> Navigator只读预演 -> 叠加层
# =============================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="debug.py 只读实时预览（不读键盘、不发键）")
    parser.add_argument("--snapshot", action="store_true",
                        help=f"每 {SNAPSHOT_INTERVAL_SEC:g} 秒保存一张带框合成图 PNG 到 {SNAPSHOT_DIR}")
    return parser.parse_args(argv)


def _snapshot_path(snapshot_dir: Path, seq: int) -> Path:
    return snapshot_dir / f"debug_{time.strftime('%Y%m%d_%H%M%S')}_{seq:04d}.png"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rx, ry, rw, rh = INFER_ROI
    print("[debug] 新视觉模型 + Navigator三状态只读预览（不读取键盘、不发送任何按键/鼠标输入）", flush=True)
    print(f"[debug] 推理活动带 ROI=(x={rx}, y={ry}, w={rw}, h={rh})；monster红框 rope黄框 | 置信度只写数字", flush=True)
    if not MODEL_PATH.is_file():
        print(f"[debug] 启动失败：找不到合并视觉模型：{MODEL_PATH}")
        return 1
    try:
        model = YoloOnnxModel(
            MODEL_PATH, display_name="mc_vision_v2",
            conf_thresholds={"monster": MONSTER_CONF_THRESHOLD, "rope": ROPE_CONF_THRESHOLD},
            max_detections={"monster": MAX_DETECTIONS["monster"], "rope": MAX_DETECTIONS["rope"]},
            nms_iou=NMS_IOU_THRESHOLD,
        )
    except Exception as exc:
        print(f"[debug] 启动失败，模型加载失败：{type(exc).__name__}: {exc}")
        return 1

    player_anchor = None
    try:
        player_anchor = PlayerPixelAnchor()
        if not player_anchor.available:
            print(f"[debug] 玩家名字牌锚点不可用（{player_anchor.error}）；不画玩家粉框。", flush=True)
            player_anchor = None
        else:
            print(f"[debug] 玩家=亮粉{PLAYER_BOX_WIDTH}×{PLAYER_BOX_HEIGHT}框；亮青框=当前可扩展注意力档位", flush=True)
    except Exception as exc:
        print(f"[debug] 名字牌锚点初始化失败（{type(exc).__name__}: {exc}）；不画玩家框。", flush=True)

    rcfg = ReactiveConfig(
        attack_skill_name="skill_d",
        same_layer_y_tolerance_px=float(cfg.SAME_LAYER_Y_TOLERANCE),
        player_feet_offset_y_px=float(cfg.PLAYER_FEET_OFFSET_Y_PX),
        target_switch_min_improvement_px=float(cfg.TARGET_SWITCH_MIN_IMPROVEMENT_PX),
    )
    hcfg = HumanlikeConfig()
    nav_cfg = NavigatorConfig(
        feet_offset_y_px=float(cfg.PLAYER_FEET_OFFSET_Y_PX), same_layer_y_tol_px=float(rcfg.same_layer_y_tolerance_px),
        attack_skill_name=str(rcfg.attack_skill_name), provisional_range_px=float(rcfg.provisional_range_px),
        confirm_hits=int(rcfg.target_confirm_hits), confirm_age_sec=float(rcfg.target_confirm_age_sec),
    )
    try:
        debug_learner = AttackRangeLearner(RangeLearnConfig(), learning_enabled=True)   # 只读加载快照；debug绝不 record/save
    except Exception as exc:
        print(f"[debug] 读取已学射程失败（{exc}）；预览用临时距离{rcfg.provisional_range_px:g}px。", flush=True)
        debug_learner = AttackRangeLearner(RangeLearnConfig(persist_path=None), learning_enabled=True)
    for warning in debug_learner.load_warnings:
        print(f"[debug] WARN {warning}")
    world_provider = MinimapYellowDotProvider()
    map_reader = MinimapNameReader()
    map_pending = True
    map_ocr_fails = 0
    map_data = MapData()
    navigator = Navigator(map_data, learner=debug_learner, hcfg=hcfg, config=nav_cfg, rng=random.Random())
    debug_hit_tracker = MonsterTrackTracker(ReactiveConfig())
    debug_hit_detector = HitFeedbackDetector()
    print(f"[debug] 选怪=局部注意力框(当前固定单档大框) base_rx={nav_cfg.base_rx:g} base_ry={nav_cfg.base_ry:g} scales={nav_cfg.bubble_scales}；黄点={type(world_provider).__name__}；地图自动OCR->data/maps/<地图名>.json", flush=True)
    print(f"[debug] Navigator只读预演：FIGHT_ON_PLATFORM(同层y2容差{nav_cfg.same_layer_y_tol_px:g}px,学习射程只读) / PATROL(固定注意力框+扫描待机) / TRANSITION(跳/落/爬绳)；不执行命令、不写账本", flush=True)

    capturer: ScreenCapturer | None = None
    overlay: TransparentOverlay | None = None
    paused = False
    frames = 0
    nav_step = None
    debug_hit_cache: dict[int, dict] = {}
    debug_hit_rr_cursor = 0
    debug_hit_last_scanned_id: int | None = None
    window_t = time.perf_counter()
    snapshot_enabled = bool(args.snapshot)
    snap_seq = 0
    last_snapshot_t = float("-inf")
    if snapshot_enabled:
        try:
            SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"[debug] WARN --snapshot 无法创建目录 {SNAPSHOT_DIR}（{exc}），本次不存图。", flush=True)
            snapshot_enabled = False
        else:
            print(f"[debug] --snapshot 已开启：每 {SNAPSHOT_INTERVAL_SEC:g} 秒存一张带框合成图 -> {SNAPSHOT_DIR}", flush=True)
    game_title = str(cfg.WINDOW_TITLE_KEYWORD)
    try:
        capturer = ScreenCapturer()
        game_hwnd = _find_game_window_exact(game_title)
        if not game_hwnd:
            print(f"[debug] 启动失败：没有找到标题正好为“{game_title}”的可见游戏窗口，请先启动游戏。")
            return 2
        capturer._hwnd = game_hwnd
        try:
            region = capturer.locate_client()
        except RuntimeError as exc:
            print("[debug] 启动失败：" + str(exc))
            return 2
        overlay = TransparentOverlay(region["left"], region["top"], region["width"], region["height"])
        if not overlay.capture_excluded:
            print("[debug] 警告：系统拒绝了叠加层抓屏排除设置，若出现框套框请告诉我。", flush=True)
        print("=" * 82)
        print("[debug] 实时预览已启动：透明置顶点击穿透；每秒终端打印 FPS/框数/Navigator状态。切出游戏自动隐藏暂停，Ctrl+C结束。")
        print("=" * 82, flush=True)

        while True:
            if not _game_is_foreground(game_title):
                if not paused:
                    overlay.hide()
                    if player_anchor is not None:
                        player_anchor.reset()
                    debug_hit_tracker.reset()
                    navigator.reset()
                    debug_hit_cache.clear()
                    debug_hit_rr_cursor = 0
                    debug_hit_last_scanned_id = None
                    nav_step = None
                    print("[debug] 游戏不在前台，已隐藏叠加层并暂停；切回游戏后自动继续。", flush=True)
                    paused = True
                time.sleep(0.03)
                continue
            try:
                frame = capturer.grab()
                region = capturer.locate_client()
                now = time.perf_counter()
                # 地图名自动 OCR（只读）；失败几次退回局部临时平台，不影响其它叠加。
                if map_pending:
                    detected_name = map_reader.read(frame)
                    if detected_name:
                        _name, map_file = resolve_existing_map(cfg.DATA_DIR / "maps", detected_name)
                        map_data = load_map(map_file)
                        navigator = Navigator(map_data, learner=debug_learner, hcfg=hcfg, config=nav_cfg, rng=random.Random())
                        map_pending = False
                        print(f"[debug] 小地图地图名=「{detected_name}」 -> {map_file} | 平台={len(map_data.platforms)} 绳子={len(map_data.ropes)}", flush=True)
                    else:
                        map_ocr_fails += 1
                        if map_ocr_fails >= 5:
                            map_pending = False
                            print("[debug] WARN 小地图地图名OCR失败 -> 仅用临时平台预览；其余检测照常", flush=True)
                detections: list[Detection] = []
                for _m in (model,):
                    detections.extend(_m.detect(frame))
                player_center: tuple[float, float] | None = None
                if player_anchor is not None and player_anchor.available:
                    ax, ay, anchor_source = player_anchor.locate(frame, now, tuple(cfg.PLAYER_CENTER_FALLBACK))
                    if anchor_source in PLAYER_ANCHOR_VALID_SOURCES:
                        player_center = (ax, ay)
                world_pos = world_provider.get_world_pos(frame, now, anchor=player_center, held_keys=())
                monster_dets = [d for d in detections if d.cls_name == "monster"]
                rope_dets = [d for d in detections if d.cls_name == "rope"]
                tracks = debug_hit_tracker.update(monster_dets, now)
                for t in tracks:
                    if t.observed and t.det_index is not None and 0 <= t.det_index < len(monster_dets):
                        monster_dets[t.det_index].track_id = int(t.track_id)
                if not map_pending or True:
                    # 与 main 相同观测口径；debug 不读取键盘，因此永不触发静态装饰拉黑。只预演，不执行 command。
                    nav_step = navigator.update(Observation(
                        now=now, anchor=player_center, world=world_pos,
                        monsters=tracks if player_center is not None else (), ropes=rope_dets,
                        active_token=None, viewport_width=float(region["width"]),
                    ))

                # ---- 人工只读命中证据：保持原逻辑，轮询缓存 observed 怪的血条提示 ----
                hit_marks: list[tuple[int, float, float, float, float]] = []
                hit_hp_bars: tuple = ()
                candidates: list[tuple[float, int, object]] = []
                if player_center is not None:
                    _est = debug_learner.get_estimate(rcfg.attack_skill_name)
                    max_attack_for_debug = (float(_est.max_cast_x) if (_est.ready and _est.max_cast_x is not None and _est.max_cast_x > 0) else float(DEBUG_HIT_MIN_SEARCH_RANGE_PX))
                    factor = float(getattr(cfg, "MONSTER_HPBAR_SEARCH_DISTANCE_FACTOR", 1.5))
                    review_radius = max_attack_for_debug * max(1e-6, factor)
                    for t in tracks:
                        if not t.observed:
                            continue
                        dist = ((t.cx - player_center[0]) ** 2 + (t.cy - player_center[1]) ** 2) ** 0.5
                        if dist <= review_radius + 1e-9:
                            candidates.append((float(dist), int(t.track_id), t))
                    candidates.sort(key=lambda item: (item[0], item[1]))
                valid_ids = {tid for _d, tid, _t in candidates}
                for stale_id in [cid for cid in debug_hit_cache if cid not in valid_ids]:
                    debug_hit_cache.pop(stale_id, None)
                if not candidates:
                    debug_hit_last_scanned_id = None
                n_scan = min(max(1, int(DEBUG_HIT_MAX_TRACKS_PER_FRAME)), len(candidates))
                for _ in range(n_scan):
                    idx = debug_hit_rr_cursor % len(candidates)
                    _dist, tid, tr = candidates[idx]
                    debug_hit_rr_cursor = (idx + 1) % len(candidates)
                    debug_hit_last_scanned_id = tid
                    try:
                        fb = debug_hit_detector.detect(frame, [tr], other_player_count=0, player_center=player_center, max_attack_distance_px=max_attack_for_debug)
                        if tid in set(fb.own_hit_tracks):
                            debug_hit_cache[tid] = {"hp_bars": tuple(b for b in fb.hp_bars if int(b.track_id) == tid), "at": now}
                        else:
                            debug_hit_cache.pop(tid, None)
                    except Exception:
                        debug_hit_cache.pop(tid, None)
                bars_all: list = []
                for _dist, tid, tr in candidates:
                    rec = debug_hit_cache.get(tid)
                    if rec is not None:
                        hit_marks.append((tid, tr.x1, tr.y1, tr.x2, tr.y2))
                        bars_all.extend(rec.get("hp_bars", ()))
                hit_hp_bars = tuple(bars_all)
            except Exception as exc:
                if not paused:
                    overlay.hide()
                    if player_anchor is not None:
                        player_anchor.reset()
                    debug_hit_tracker.reset()
                    navigator.reset()
                    debug_hit_cache.clear()
                    debug_hit_rr_cursor = 0
                    debug_hit_last_scanned_id = None
                    nav_step = None
                    print(f"[debug] 已暂停：{type(exc).__name__}: {exc}", flush=True)
                    paused = True
                time.sleep(0.25)
                continue

            if paused:
                overlay.show()
                paused = False
                window_t = time.perf_counter()
                frames = 0
                print("[debug] 已恢复显示。", flush=True)

            overlay.x, overlay.y = region["left"], region["top"]
            layer = render_overlay_layer(int(region["width"]), int(region["height"]), detections, player_center,
                                         hit_marks=hit_marks, hp_bars=hit_hp_bars, nav_step=nav_step, nav=navigator)
            try:
                overlay.update(layer)
            except Exception as exc:
                if not paused:
                    overlay.hide()
                    print(f"[debug] 叠加层更新失败，已隐藏并暂停：{type(exc).__name__}: {exc}", flush=True)
                    paused = True
                time.sleep(0.25)
                continue

            if snapshot_enabled and now - last_snapshot_t >= SNAPSHOT_INTERVAL_SEC:
                last_snapshot_t = now
                try:
                    shot = compose_snapshot(frame, layer)
                    out_path = _snapshot_path(SNAPSHOT_DIR, snap_seq)
                    save_snapshot_png(out_path, shot)
                    snap_seq += 1
                    print(f"[debug] snapshot #{snap_seq} -> {out_path}", flush=True)
                except Exception as exc:
                    print(f"[debug] WARN snapshot 保存失败：{type(exc).__name__}: {exc}", flush=True)

            frames += 1
            if now - window_t >= 1.0:
                counts = {name: 0 for name in PRINT_ORDER}
                for det in detections:
                    counts[det.cls_name] = counts.get(det.cls_name, 0) + 1
                if nav_step is not None:
                    nav_txt = f"state={nav_step.state}/{nav_step.phase} bubble=L{navigator.bubble_level}"
                    if nav_step.state == FIGHT_ON_PLATFORM and nav_step.fight is not None:
                        nav_txt += f" {nav_step.fight.action} #{nav_step.fight.target_id} {nav_step.fight.direction} dx={nav_step.fight.abs_dx:.1f}"
                    elif nav_step.state == TRANSITION:
                        nav_txt += f" {nav_step.transition_kind}->{nav_step.target_platform_id}"
                    elif nav_step.command is not None:
                        nav_txt += f" preview={nav_step.command.kind}:{'+'.join(nav_step.command.keys)}"
                else:
                    nav_txt = "state=wait"
                print(f"[debug] {frames / (now - window_t):4.1f} FPS | " + " | ".join(f"{name} {counts.get(name, 0)} 个" for name in PRINT_ORDER)
                      + f" | {nav_txt} | dot={world_provider.last_status}"
                      + f" | hit_scan={'#' + str(debug_hit_last_scanned_id) if debug_hit_last_scanned_id is not None else 'none'}/{len(candidates)}cand"
                      + f" | hit_evidence {len(hit_marks)} 个" + (f" {[m[0] for m in hit_marks]}" if hit_marks else "") + " (preview only, no keys sent)", flush=True)
                frames = 0
                window_t = now
    except KeyboardInterrupt:
        print("\n[debug] Ctrl+C，已停止显示。", flush=True)
    finally:
        if overlay is not None:
            try:
                overlay.close()
            except Exception:
                pass
        if capturer is not None:
            try:
                capturer.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
