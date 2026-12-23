# -*- coding: utf-8 -*-
"""scripts/debug.py —— 人工审核只读预览 + 被动地图录制（不发送任何按键/鼠标、不写学习账本）

除人工审核叠加层外，debug 默认还复用 record_map 的录制格式被动记录行走地图数据：只读旁听 left/right/up/down/
space(记作 jump) 按键 + 名字牌锚点 + 小地图黄点 + rope 框，逐帧追加到 data/recordings/<地图名>.jsonl。
规则与主动 record_map 一致：同地图文件有则追加、无则新建，不覆盖既有录制；追加段时间戳自动接在已有最大 t 之后。
只读键盘钩子要与提权游戏同权限，因此默认录制开启且当前非管理员时，会像 record_map/main 一样请求 UAC 提权重启。
只需看叠加层、不想录制也不想提权时传 --no-record。

透明置顶叠加层直接浮在游戏客户区上，只保留人工审核需要的图形信息：
  * monster 默认细红框；FIGHT_ON_PLATFORM 的锁定目标按意图改画粗绿框（ATTACK(D)）或粗黄框（APPROACH）；
    三种线宽在 config.py 的 DEBUG_*_THICKNESS 配置；rope 细黄框（原始模型输出，置信度两位小数）；
  * 玩家亮粉色固定框：名字牌像素锚点；认不出且超过 stale_sec 不画；
  * 方向箭头：FIGHT_ON_PLATFORM 按 fight.direction、PATROL 按 Navigator 当前朝向，在角色框左侧画 ← 或右侧画 →；
  * TRANSITION 动作位置箭头（亮橙色）：JUMP_UP 在计划起跳阈值点画水平跳跃方向箭头；DROP_DOWN 在重叠
    下跳点从当前平台向下跨到目标平台落点；CLIMB_UP / CLIMB_DOWN 在 Navigator 匹配的绳子上画 ↑ / ↓；
  * 注意力框不再绘制任何画面效果：不铺框外灰遮罩、不画框内透明区域、也不画亮青边界线；它只作为 Navigator 内部
    的固定单档选怪范围存在（多档注意力已废除，半径等仍打印在终端日志里）；
  * 画面内可见的平台在可见部分中点画黑底白字实心标签 `PLATFORM ID #<id>`（p3 显示为 #3）；
  * 人工审查用洋红 HIT #id / 血条：只读 HitFeedbackDetector 证据轮询缓存，不代表 main 的 HIT/MISS 记账。

顶部不再绘制任何调试 HUD；状态/阶段/意图/命令/锁定目标等非人工审核数据只打印到终端日志（决策变化时即时打印，
另有原有的每秒状态汇总）。算法参数与 main.py 保持一致（NavigatorConfig / HumanlikeConfig / 只读学习器快照），
debug 仍然只预演决策，不执行 command、不写学习账本。

运行（无参数，默认预览+被动录制）： .venv\\Scripts\\python.exe scripts/debug.py
只预览不录地图（也不提权）：       .venv\\Scripts\\python.exe scripts/debug.py --no-record
运行（存档）：                     .venv\\Scripts\\python.exe scripts/debug.py --snapshot
  叠加层本身被系统排除在截屏/录屏之外；--snapshot 让 debug.py 每 5 秒把「原始游戏帧 + 当前绘制结果」
  直接合成为带框 PNG 存到项目根 tmp/ 目录，不经过系统截屏 API，只增写盘、不影响推理与叠加层输入。
游戏不在前台自动隐藏暂停，回前台恢复；Ctrl+C 结束。默认自动 OCR 小地图地图名并加载 data/maps/<地图名>.json。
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
    JUMP_UP, DROP_DOWN, CLIMB_UP, CLIMB_DOWN,
)
from minimap_name import MinimapNameReader, resolve_existing_map  # noqa: E402
from logger import (  # noqa: E402
    ANSI_RESET, PARAM_COLORS, colorize_event_params, colors_enabled,
    enable_console_ansi, get_logger, log_kv, paint_param,
)
import keyboard_executor as ke  # noqa: E402
from elevation import relaunch_elevated  # noqa: E402
from record_map import KeyState, MapRecordingWriter, ropes_from_detections  # noqa: E402


# =============================================================================
# 1. 颜色、线宽与绘制常量（叠加层 BGRA；未预乘）
# =============================================================================
FONT_FACE = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
FONT_THICKNESS = 1
CONF_DECIMALS = 2
TEXT_OUTLINE_BGRA = (0, 0, 0, 235)
PRINT_ORDER = ("monster", "rope")

PLAYER_ANCHOR_VALID_SOURCES = ("nameplate", "last_pixel")

# ---- 模型框：怪物细红 / 锁定目标按意图粗绿或粗黄；绳子保持细黄 ----
def _cfg_box_thickness(name: str) -> int:
    value = int(getattr(cfg, name))
    if value < 1:
        raise ValueError(f"config.{name} 必须是 >=1 的整数线宽，实际 {value!r}")
    return value


MONSTER_THIN_COLOR_BGRA = (0, 0, 255, 255)       # 纯红 RGB(255,0,0)
TARGET_ATTACK_COLOR_BGRA = (0, 255, 0, 255)      # 纯绿 RGB(0,255,0)
TARGET_APPROACH_COLOR_BGRA = (0, 255, 255, 255)  # 纯黄 RGB(255,255,0)
ROPE_COLOR_BGRA = (0, 255, 255, 255)             # 纯黄（与接近目标同色，但线更细、框是绳）
MONSTER_THIN_THICKNESS = _cfg_box_thickness("DEBUG_MONSTER_THIN_THICKNESS")
TARGET_ATTACK_THICKNESS = _cfg_box_thickness("DEBUG_TARGET_ATTACK_THICKNESS")
TARGET_APPROACH_THICKNESS = _cfg_box_thickness("DEBUG_TARGET_APPROACH_THICKNESS")
ROPE_BOX_THICKNESS = int(cfg.DRAW_BOX_THICKNESS)

# ---- 玩家粉框 ----
PLAYER_BOX_WIDTH = 60
PLAYER_BOX_HEIGHT = 96
PLAYER_BOX_COLOR_BGRA = (180, 105, 255, 255)   # 亮粉 RGB(255,105,180)
PLAYER_BOX_THICKNESS = int(cfg.DRAW_BOX_THICKNESS)

# ---- 文本底板（HIT #id 等小标签用） ----
# 注意力框不在画面上绘制任何内容：无框外灰遮罩、无框内透明遮罩、无亮青边界线。
PANEL_BG_BGR = (34, 24, 16)

# ---- 箭头：FIGHT/PATROL 角色方向箭头白色，TRANSITION 动作位置箭头亮橙色 ----
ARROW_OUTLINE_BGRA = (0, 0, 0, 255)
DIRECTION_ARROW_COLOR_BGRA = (255, 255, 255, 255)
TRANSITION_ARROW_COLOR_BGRA = (0, 165, 255, 255)   # 亮橙 RGB(255,165,0)
DIRECTION_ARROW_LENGTH_PX = 42.0
DIRECTION_ARROW_GAP_PX = 12.0                      # 箭头尾端离玩家粉框边界的间隙
TRANSITION_ARROW_LENGTH_PX = 46.0
ARROW_SHAFT_HALF_PX = 3.0
ARROW_HEAD_HALF_PX = 9.5
ARROW_HEAD_LEN_PX = 15.0
JUMP_ARROW_LIFT_PX = 26.0                          # JUMP_UP 水平箭头浮在起跳点上方，避免压住地面
DROP_ARROW_SURFACE_GAP_PX = 3.0                    # DROP_DOWN 箭头两端离上下平台表面的小间隙

# ---- 平台 ID 标签：黑底白字实心矩形 ----
PLATFORM_LABEL_BG_BGR = (0, 0, 0)
PLATFORM_LABEL_TEXT_BGR = (255, 255, 255)
PLATFORM_LABEL_FONT_SCALE = 0.48
PLATFORM_LABEL_FONT_THICKNESS = 1
PLATFORM_LABEL_PAD_X = 5
PLATFORM_LABEL_PAD_Y = 3

# ---- 只读受击证据（人工复核） ----
HIT_TAG_COLOR_BGR = (255, 0, 255)
HIT_BAR_COLOR_BGRA = (255, 0, 255, 235)
DEBUG_HIT_MIN_SEARCH_RANGE_PX = 120.0
DEBUG_HIT_MAX_TRACKS_PER_FRAME = 1

SNAPSHOT_DIR = ROOT_DIR / "tmp"
SNAPSHOT_INTERVAL_SEC = 5.0

# 旧 debug.py 的顶部 HUD 已整体删除：这里不再有 HUD 面板、固定列或 why/bubble 行。


# =============================================================================
# 2. 文本底板 / 底板粘贴 / 矢量箭头 / 人工审核叠加层
# =============================================================================
def _make_text_panel(text: str, color_bgr, scale: float, thickness: int = FONT_THICKNESS,
                     pad_x: int = 4, pad_y: int = 2, bg_bgr=PANEL_BG_BGR) -> np.ndarray:
    (tw, th), baseline = cv2.getTextSize(text, FONT_FACE, scale, thickness)
    panel = np.full((th + baseline + pad_y * 2, tw + pad_x * 2, 3), bg_bgr, dtype=np.uint8)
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


def _draw_arrow(layer: np.ndarray, start: tuple[float, float], end: tuple[float, float], color_bgra,
                shaft_half_px: float = ARROW_SHAFT_HALF_PX,
                head_half_px: float = ARROW_HEAD_HALF_PX,
                head_len_px: float = ARROW_HEAD_LEN_PX) -> None:
    """在 BGRA 图层上画实心矢量箭头（尾 start → 尖 end），黑色描边保证压在各种背景上都清楚。"""
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    if not all(math.isfinite(v) for v in (sx, sy, ex, ey)):
        return
    vx, vy = ex - sx, ey - sy
    length = math.hypot(vx, vy)
    if length < 2.0:
        return
    ux, uy = vx / length, vy / length
    px, py = -uy, ux
    head_len = min(float(head_len_px), length * 0.66)
    head_half = min(float(head_half_px), max(2.0, length * 0.35))
    shaft_half = min(float(shaft_half_px), head_half * 0.55)
    hx, hy = ex - ux * head_len, ey - uy * head_len
    pts = [
        (sx + px * shaft_half, sy + py * shaft_half),
        (hx + px * shaft_half, hy + py * shaft_half),
        (hx + px * head_half, hy + py * head_half),
        (ex, ey),
        (hx - px * head_half, hy - py * head_half),
        (hx - px * shaft_half, hy - py * shaft_half),
        (sx - px * shaft_half, sy - py * shaft_half),
    ]
    poly = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(layer, [poly], color_bgra, lineType=cv2.LINE_AA)
    cv2.polylines(layer, [poly], True, ARROW_OUTLINE_BGRA, 1, lineType=cv2.LINE_AA)


def _draw_direction_arrow(layer: np.ndarray, player_center: tuple[float, float], direction) -> None:
    """在角色粉框左边画 ← 或右边画 →。direction 是目标/行进朝向（right=右侧，left=左侧）。"""
    try:
        pcx, pcy = float(player_center[0]), float(player_center[1])
    except (TypeError, ValueError, IndexError):
        return
    if not (math.isfinite(pcx) and math.isfinite(pcy)):
        return
    d = str(direction or "").strip().lower()
    half_w = PLAYER_BOX_WIDTH / 2.0 + DIRECTION_ARROW_GAP_PX
    length = DIRECTION_ARROW_LENGTH_PX
    if d == "right":
        start = (pcx + half_w, pcy)
        end = (start[0] + length, pcy)
    elif d == "left":
        start = (pcx - half_w, pcy)
        end = (start[0] - length, pcy)
    else:
        return
    _draw_arrow(layer, start, end, DIRECTION_ARROW_COLOR_BGRA,
                shaft_half_px=3.2, head_half_px=10.0, head_len_px=16.0)


def _world_to_screen(wx: float, wy: float, anchor: tuple[float, float], world, nav: Navigator) -> tuple[float, float]:
    """世界坐标(迷你地图 mm) → 客户区像素：与 Navigator 用名字牌锚点 + 像素/毫米比例换算的口径一致。"""
    cfg_nav = nav.cfg
    ax, ay = float(anchor[0]), float(anchor[1])
    sx = ax + (float(wx) - float(world.x)) * float(cfg_nav.px_per_mm_x)
    sy = (ay + float(cfg_nav.feet_offset_y_px)) + (float(wy) - float(world.y)) * float(cfg_nav.px_per_mm_y)
    return sx, sy


def _clip_segment_to_rect(x0: float, y0: float, x1: float, y1: float,
                          xmin: float, ymin: float, xmax: float, ymax: float):
    """Liang-Barsky：把屏幕线段裁到 [xmin,xmax]×[ymin,ymax]；完全在框外返回 None。"""
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
            continue
        t = q / p
        if p < 0.0:
            if t > t1:
                return None
            t0 = max(t0, t)
        else:
            if t < t0:
                return None
            t1 = min(t1, t)
    if t0 > t1 + 1e-12:
        return None
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def _format_platform_label(platform_id) -> str:
    """平台标签：p3 → PLATFORM ID #3；其他非 p+数字 的 id 原样显示。"""
    pid = str(platform_id)
    digits = pid[1:] if pid[:1].lower() == "p" else ""
    if digits.isdigit():
        return f"PLATFORM ID #{digits}"
    return f"PLATFORM ID #{pid}"


def _visible_platform_centers(nav: Navigator, anchor, world, width: int, height: int):
    """返回 [(platform_id, screen_x, screen_y), ...]：平台折线与客户区可见部分的水平中点（中线上的点）。"""
    if nav is None or anchor is None or world is None or width <= 0 or height <= 0:
        return []
    try:
        ax, ay = float(anchor[0]), float(anchor[1])
    except (TypeError, ValueError, IndexError):
        return []
    if not all(math.isfinite(v) for v in (ax, ay, float(world.x), float(world.y))):
        return []
    cfg_nav = nav.cfg
    out = []
    xmin, xmax = 0.0, float(width - 1)
    ymin, ymax = 0.0, float(height - 1)
    for p in getattr(nav, "platforms", ()) or ():
        try:
            if getattr(p, "points", None):
                wpts = [(float(px), float(py)) for px, py in p.points]
            else:
                wpts = [(float(p.x1), float(p.y_at(float(p.x1)))), (float(p.x2), float(p.y_at(float(p.x2))))]
            spts = [_world_to_screen(px, py, (ax, ay), world, nav) for px, py in wpts]
        except (TypeError, ValueError, AttributeError):
            continue
        vis_min_x, vis_max_x = math.inf, -math.inf
        for (sx0, sy0), (sx1, sy1) in zip(spts, spts[1:]):
            if not all(math.isfinite(v) for v in (sx0, sy0, sx1, sy1)):
                continue
            clipped = _clip_segment_to_rect(sx0, sy0, sx1, sy1, xmin, ymin, xmax, ymax)
            if clipped is None:
                continue
            cx0, _cy0, cx1, _cy1 = clipped
            vis_min_x = min(vis_min_x, cx0, cx1)
            vis_max_x = max(vis_max_x, cx0, cx1)
        if not (math.isfinite(vis_min_x) and math.isfinite(vis_max_x)) or vis_max_x < vis_min_x:
            continue
        mid_sx = (vis_min_x + vis_max_x) / 2.0
        mid_wx = float(world.x) + (mid_sx - ax) / float(cfg_nav.px_per_mm_x)
        mid_wx = min(max(mid_wx, float(p.x1)), float(p.x2))
        try:
            mid_wy = float(p.y_at(mid_wx))
            sx, sy = _world_to_screen(mid_wx, mid_wy, (ax, ay), world, nav)
        except (TypeError, ValueError, AttributeError):
            continue
        if math.isfinite(sx) and math.isfinite(sy) and ymin <= sy <= ymax:
            out.append((str(p.id), float(sx), float(sy)))
    return out


def _draw_platform_labels(layer: np.ndarray, nav: Navigator, anchor, world) -> None:
    h, w = layer.shape[:2]
    for pid, sx, sy in _visible_platform_centers(nav, anchor, world, w, h):
        text = _format_platform_label(pid)
        panel = _make_text_panel(text, PLATFORM_LABEL_TEXT_BGR, PLATFORM_LABEL_FONT_SCALE,
                                 thickness=PLATFORM_LABEL_FONT_THICKNESS,
                                 pad_x=PLATFORM_LABEL_PAD_X, pad_y=PLATFORM_LABEL_PAD_Y,
                                 bg_bgr=PLATFORM_LABEL_BG_BGR)
        ph, pw = panel.shape[:2]
        x = int(round(sx - pw / 2.0))
        y = int(round(sy - ph / 2.0))
        x = max(0, min(x, w - pw))
        y = max(0, min(y, h - ph))
        _paste_opaque_panel(layer, panel, x, y)


def _planned_jump_takeoff_world(nav: Navigator):
    """JUMP_UP 计划起跳阈值点：当前平台上距目标平台近边 jump_band_max_px 的屏幕换算点。返回 (wx, wy, dir) 或 None。"""
    target = getattr(nav, "target_platform", None)
    src = getattr(nav, "current_platform", None)
    direction = getattr(nav, "_jump_dir", None)
    if target is None or src is None or direction not in ("left", "right"):
        return None
    cfg_nav = nav.cfg
    reach_mm = float(cfg_nav.jump_band_max_px) / float(cfg_nav.px_per_mm_x)
    try:
        if direction == "right":
            wx = float(target.x1) - reach_mm
        else:
            wx = float(target.x2) + reach_mm
        wx = min(max(wx, float(src.x1)), float(src.x2))
        wy = float(src.y_at(wx))
    except (TypeError, ValueError, AttributeError):
        return None
    if not (math.isfinite(wx) and math.isfinite(wy)):
        return None
    return wx, wy, direction


def _draw_jump_up_arrow(layer: np.ndarray, nav: Navigator, anchor, world) -> None:
    planned = _planned_jump_takeoff_world(nav)
    if planned is None:
        return
    wx, wy, direction = planned
    h, w = layer.shape[:2]
    sx, sy = _world_to_screen(wx, wy, anchor, world, nav)
    if not (math.isfinite(sx) and math.isfinite(sy)):
        return
    cy = sy - JUMP_ARROW_LIFT_PX
    length = TRANSITION_ARROW_LENGTH_PX
    if direction == "right":
        start, end = (sx, cy), (sx + length, cy)
    else:
        start, end = (sx, cy), (sx - length, cy)
    if max(start[0], end[0]) < 0 or min(start[0], end[0]) > w - 1 or cy < 0 or cy > h - 1:
        return
    _draw_arrow(layer, start, end, TRANSITION_ARROW_COLOR_BGRA,
                shaft_half_px=3.5, head_half_px=10.5, head_len_px=16.0)


def _draw_drop_down_arrow(layer: np.ndarray, nav: Navigator, anchor, world) -> None:
    drop_x = getattr(nav, "_drop_x", None)
    src = getattr(nav, "current_platform", None)
    target = getattr(nav, "target_platform", None)
    if drop_x is None or src is None or target is None:
        return
    try:
        drop_x = float(drop_x)
        upper_wy = float(src.y_at(drop_x))
        lower_wy = float(target.y_at(drop_x))
    except (TypeError, ValueError, AttributeError):
        return
    sx_u, sy_u = _world_to_screen(drop_x, upper_wy, anchor, world, nav)
    sx_l, sy_l = _world_to_screen(drop_x, lower_wy, anchor, world, nav)
    if not all(math.isfinite(v) for v in (sx_u, sy_u, sx_l, sy_l)):
        return
    h, w = layer.shape[:2]
    if sx_u < 0 or sx_u > w - 1:
        return
    y0 = sy_u + DROP_ARROW_SURFACE_GAP_PX
    y1 = sy_l - DROP_ARROW_SURFACE_GAP_PX        # 箭头尖端指向并贴近下层目标平台的落点表面
    if y1 - y0 < 8.0:
        y0, y1 = sy_u, sy_l
    if y1 - y0 < 4.0:
        return                                    # 目标不真正在下方：不硬画向下箭头
    # 画面上下边缘裁剪：部分可见时仍在可见区域保留向下指向；完全在画面外则不画。
    y0 = max(y0, 2.0)
    y1 = min(y1, float(h - 3))
    if y1 - y0 < 6.0:
        return
    _draw_arrow(layer, (sx_u, y0), (sx_u, y1), TRANSITION_ARROW_COLOR_BGRA,
                shaft_half_px=3.5, head_half_px=10.5, head_len_px=16.0)


def _draw_climb_rope_arrow(layer: np.ndarray, nav: Navigator, anchor, world, kind: str) -> None:
    rope = getattr(nav, "_rope", None)
    if rope is None:
        return
    try:
        sx_t, sy_t = _world_to_screen(float(rope.x), float(rope.top_y), anchor, world, nav)
        sx_b, sy_b = _world_to_screen(float(rope.x), float(rope.bottom_y), anchor, world, nav)
    except (TypeError, ValueError, AttributeError):
        return
    if not all(math.isfinite(v) for v in (sx_t, sy_t, sx_b, sy_b)):
        return
    h, w = layer.shape[:2]
    x = (sx_t + sx_b) / 2.0
    if x < 0 or x > w - 1:
        return
    top = max(min(sy_t, sy_b), 2.0)
    bottom = min(max(sy_t, sy_b), float(h - 3))
    if bottom - top < 6.0:
        return
    if kind == CLIMB_UP:
        start, end = (x, bottom), (x, top)      # 箭头向上：尖端在绳子上端
    else:
        start, end = (x, top), (x, bottom)      # 箭头向下：尖端在绳子下端
    _draw_arrow(layer, start, end, TRANSITION_ARROW_COLOR_BGRA,
                shaft_half_px=3.2, head_half_px=10.5, head_len_px=16.0)


def _draw_state_arrows(layer: np.ndarray, nav_step, nav: Navigator, player_center, world) -> None:
    if nav_step is None:
        return
    state = getattr(nav_step, "state", None)
    if state == FIGHT_ON_PLATFORM:
        if player_center is None:
            return
        fight = getattr(nav_step, "fight", None)
        if fight is not None:
            _draw_direction_arrow(layer, player_center, getattr(fight, "direction", None))
    elif state == PATROL:
        if player_center is None or nav is None:
            return
        _draw_direction_arrow(layer, player_center, getattr(nav, "facing", None))
    elif state == TRANSITION:
        if nav is None or player_center is None or world is None:
            return
        kind = getattr(nav_step, "transition_kind", None) or getattr(nav, "transition_kind", None)
        if kind == JUMP_UP:
            _draw_jump_up_arrow(layer, nav, player_center, world)
        elif kind == DROP_DOWN:
            _draw_drop_down_arrow(layer, nav, player_center, world)
        elif kind in (CLIMB_UP, CLIMB_DOWN):
            _draw_climb_rope_arrow(layer, nav, player_center, world, kind)


def _fight_display_tag(fight) -> str:
    if getattr(fight, "action", None) == "attack":
        if getattr(fight, "probe", False):
            return "PROBE"
        if getattr(fight, "exploratory", False):
            return "EXPLORE"
    return str(getattr(fight, "attack_reason", "") or "normal").upper()


def render_overlay_layer(width: int, height: int, detections: list[Detection],
                         player_center: tuple[float, float] | None = None,
                         hit_marks: list[tuple[int, float, float, float, float]] | None = None,
                         hp_bars: tuple | list = (),
                         nav_step=None, nav: Navigator | None = None, world=None) -> np.ndarray:
    """生成 TransparentOverlay.update 的 BGRA 图层。只读可视化，不发任何输入。"""
    width = int(width)
    height = int(height)
    layer = np.zeros((height, width, 4), dtype=np.uint8)
    # 注意力框不产生任何画面元素：没有框外灰遮罩，也没有边界线；底层保持全透明。

    # 1) 模型框：低分先画；普通怪物细红，FIGHT 的锁定目标按意图粗绿/粗黄。
    target_tid = None
    target_action = None
    if nav_step is not None and getattr(nav_step, "state", None) == FIGHT_ON_PLATFORM:
        fight = getattr(nav_step, "fight", None)
        if fight is not None:
            target_tid = getattr(fight, "target_id", None)
            target_action = getattr(fight, "action", None)
    for det in sorted(detections, key=lambda d: d.conf):
        cls = det.cls_name
        if cls == "monster":
            color = MONSTER_THIN_COLOR_BGRA
            thickness = MONSTER_THIN_THICKNESS
            tid = getattr(det, "track_id", None)
            if target_tid is not None and tid is not None:
                try:
                    is_target = int(tid) == int(target_tid)
                except (TypeError, ValueError):
                    is_target = False
                if is_target and target_action == "attack":
                    color, thickness = TARGET_ATTACK_COLOR_BGRA, TARGET_ATTACK_THICKNESS
                elif is_target and target_action == "approach":
                    color, thickness = TARGET_APPROACH_COLOR_BGRA, TARGET_APPROACH_THICKNESS
        elif cls == "rope":
            color, thickness = ROPE_COLOR_BGRA, ROPE_BOX_THICKNESS
        else:
            continue
        x1 = max(0, min(width - 1, int(round(det.x1))))
        y1 = max(0, min(height - 1, int(round(det.y1))))
        x2 = max(0, min(width - 1, int(round(det.x2))))
        y2 = max(0, min(height - 1, int(round(det.y2))))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cv2.rectangle(layer, (x1, y1), (x2, y2), color, thickness, cv2.LINE_8)
        if cls == "monster" and getattr(det, "track_id", None) is not None:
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

    # 2) 只读受击证据洋红标注（人工复核，不是 main 的命中记账）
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
        chip = _make_text_panel(f"HIT #{tid}", HIT_TAG_COLOR_BGR, 0.42, FONT_THICKNESS)
        ch, cw = chip.shape[:2]
        tx = int(round(mx2)) + 3
        if tx + cw > width:
            tx = max(0, min(int(round(mx1)), width - cw))
        _paste_opaque_panel(layer, chip, tx, max(0, min(int(round(my1)), height - ch)))

    # 3) 平台 ID 标签（黑底白字实心矩形）与状态箭头
    if nav is not None:
        _draw_platform_labels(layer, nav, player_center, world)
    _draw_state_arrows(layer, nav_step, nav, player_center, world)

    # 4) 玩家亮粉固定框
    if player_center is not None:
        pcx, pcy = float(player_center[0]), float(player_center[1])
        if np.isfinite(pcx) and np.isfinite(pcy):
            px1 = max(0, min(width - 1, int(round(pcx - PLAYER_BOX_WIDTH / 2.0))))
            py1 = max(0, min(height - 1, int(round(pcy - PLAYER_BOX_HEIGHT / 2.0))))
            px2 = max(0, min(width - 1, int(round(pcx + PLAYER_BOX_WIDTH / 2.0))))
            py2 = max(0, min(height - 1, int(round(pcy + PLAYER_BOX_HEIGHT / 2.0))))
            if px2 - px1 >= 1 and py2 - py1 >= 1:
                cv2.rectangle(layer, (px1, py1), (px2, py2), PLAYER_BOX_COLOR_BGRA, PLAYER_BOX_THICKNESS, cv2.LINE_8)
    return layer


# =============================================================================
# 3. 终端日志（原顶部 HUD 的非人工审核数据改为带参数着色的纯文本打印）
# =============================================================================
# 参数名配色/着色/终端 ANSI 全部由 logger.py 统一提供；这里保留别名便于日志格式函数调用。
LOG_PARAM_COLORS = PARAM_COLORS
_ANSI_RESET = ANSI_RESET
_log_colors_enabled = colors_enabled
_enable_console_ansi = enable_console_ansi
_paint_param = paint_param
_log_kv = log_kv
_colorize_event_params = colorize_event_params
log = get_logger("debug")


def _format_nav_log(step, nav: Navigator | None = None, *, color: bool | None = None) -> str:
    """把一帧 Navigator 决策整理成单行终端日志；参数名按 LOG_PARAM_COLORS 着色，值保持默认色。"""
    use_color = _log_colors_enabled() if color is None else bool(color)
    if step is None:
        return f"{_paint_param('state', use_color)}=DEBUG waiting first frame"

    def kv(name: str, value) -> str:
        return _log_kv(name, value, use_color)

    state = str(getattr(step, "state", ""))
    phase = str(getattr(step, "phase", ""))
    parts = [kv("state", state), kv("phase", phase)]
    if state == FIGHT_ON_PLATFORM:
        f = getattr(step, "fight", None)
        if f is None:
            parts += [kv("target", "-"), kv("action", "-"), kv("direction", "-"), kv("abs_dx", "-"), kv("dy", "-"), kv("reason", "-")]
        else:
            action_txt = "ATTACK(D)" if f.action == "attack" else str(f.action).upper()
            parts += [
                kv("target", f"#{f.target_id}"), kv("action", action_txt),
                kv("direction", str(f.direction).upper()), kv("tag", _fight_display_tag(f)),
                kv("abs_dx", f"{float(f.abs_dx):.1f}"), kv("dy", f"{float(f.dy):+.1f}"), kv("reason", f.attack_reason),
            ]
            parts.append(kv("hint", "preview only, no keys") if f.action == "attack" else kv("hint", f"-> hold {f.direction}"))
    elif state == PATROL:
        facing = getattr(nav, "facing", "-") if nav is not None else "-"
        cur = getattr(nav, "current_platform", None) if nav is not None else None
        plat = getattr(cur, "id", "-") if cur is not None else "-"
        parts += [kv("direction", str(facing).upper()), kv("platform", plat)]
    elif state == TRANSITION:
        parts += [kv("kind", getattr(step, "transition_kind", None)), kv("target_platform", getattr(step, "target_platform_id", None))]
    else:
        parts.append(kv("detail", state))
    cmd = getattr(step, "command", None)
    if cmd is not None:
        parts.append(kv("command", f"{cmd.kind}:{'+'.join(str(k) for k in cmd.keys)}"))
    else:
        parts.append(kv("command", "-"))
    if nav is not None:
        try:
            rx, ry = nav.bubble_radii()
            parts.append(kv("bubble", "fixed full_screen" if (math.isinf(rx) or math.isinf(ry)) else f"fixed rx={rx:g} ry={ry:g}"))
        except (AttributeError, TypeError, ValueError):
            pass
        lock = getattr(nav, "target_id", None)
        parts.append(kv("lock", f"#{lock}") if lock is not None else kv("lock", "-"))
    events = [str(e).replace("[nav] ", "") for e in (getattr(step, "events", ()) or ())]
    if events:
        parts.append(kv("events", " ; ".join(events)))
    return " | ".join(parts)


def _nav_log_key(step, nav: Navigator | None = None):
    """即时日志去重键：只含离散决策字段；abs_dx/dy 等连续量由每秒汇总持续刷新。"""
    if step is None:
        return ("DEBUG",)
    fight = getattr(step, "fight", None)
    fight_key = None if fight is None else (
        getattr(fight, "target_id", None), getattr(fight, "action", None),
        str(getattr(fight, "direction", "")).lower(), bool(getattr(fight, "probe", False)),
        bool(getattr(fight, "exploratory", False)), str(getattr(fight, "attack_reason", "")),
    )
    cmd = getattr(step, "command", None)
    cmd_key = None if cmd is None else (getattr(cmd, "token", None), cmd.kind, tuple(cmd.keys))
    cur = getattr(nav, "current_platform", None) if nav is not None else None
    return (
        getattr(step, "state", None), getattr(step, "phase", None), fight_key, cmd_key,
        getattr(nav, "facing", None) if nav is not None else None,
        getattr(cur, "id", None) if cur is not None else None,
        getattr(step, "transition_kind", None), getattr(step, "target_platform_id", None),
        getattr(nav, "target_id", None) if nav is not None else None,
    )


def compose_snapshot(frame_bgr: np.ndarray, layer_bgra: np.ndarray) -> np.ndarray:
    """把 BGRA 叠加层按 alpha（未预乘）合成到原始 BGR 游戏帧上，返回带框 BGR 图（不改动入参）。"""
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
# 4. 窗口定位 / 前台判断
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
# 5. 主循环：抓屏 -> 推理 -> 名字牌/黄点 -> Navigator只读预演 -> 叠加层
# =============================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="debug.py 人工审核只读实时预览 + 被动地图录制（只读旁听按键、不发键）")
    parser.add_argument("--snapshot", action="store_true",
                        help=f"每 {SNAPSHOT_INTERVAL_SEC:g} 秒保存一张带框合成图 PNG 到 {SNAPSHOT_DIR}")
    parser.add_argument("--no-record", action="store_true",
                        help="关闭 debug 期间被动地图录制（默认开启：追加/新建 data/recordings/<地图名>.jsonl）；同时不请求提权")
    parser.add_argument("--no-elevate", action="store_true",
                        help="诊断用：不请求 UAC 提权（非管理员时只读键盘监听可能读不到提权游戏按键，录制可能不完整）")
    parser.add_argument("--pause-on-exit", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _snapshot_path(snapshot_dir: Path, seq: int) -> Path:
    return snapshot_dir / f"debug_{time.strftime('%Y%m%d_%H%M%S')}_{seq:04d}.png"


def _pause_on_exit() -> None:
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            input("\n[debug] 按回车键退出...")
    except (EOFError, KeyboardInterrupt):
        pass


def _run_debug(args: argparse.Namespace) -> int:
    rx, ry, rw, rh = INFER_ROI
    log.info("人工审核只读叠加层 + Navigator三状态预演（只读旁听按键用于地图录制、不发送任何按键/鼠标、不写学习账本）")
    log.info(f"推理活动带 ROI=(x={rx}, y={ry}, w={rw}, h={rh})；monster普通=细红框(线宽{MONSTER_THIN_THICKNESS}) "
             f"ATTACK目标=粗绿框(线宽{TARGET_ATTACK_THICKNESS}) APPROACH目标=粗黄框(线宽{TARGET_APPROACH_THICKNESS})；rope=细黄框 | 置信度只写数字")
    log.info("画面上不再绘制顶部调试 HUD；Navigator 的 state/phase/意图/命令等改为打印到本终端日志。")
    if not MODEL_PATH.is_file():
        log.error(f"启动失败：找不到合并视觉模型：{MODEL_PATH}")
        return 1
    try:
        model = YoloOnnxModel(
            MODEL_PATH, display_name="mc_vision_v2",
            conf_thresholds={"monster": MONSTER_CONF_THRESHOLD, "rope": ROPE_CONF_THRESHOLD},
            max_detections={"monster": MAX_DETECTIONS["monster"], "rope": MAX_DETECTIONS["rope"]},
            nms_iou=NMS_IOU_THRESHOLD,
        )
    except Exception as exc:
        log.error(f"启动失败，模型加载失败：{type(exc).__name__}: {exc}")
        return 1

    player_anchor = None
    try:
        player_anchor = PlayerPixelAnchor()
        if not player_anchor.available:
            log.warn(f"玩家名字牌锚点不可用（{player_anchor.error}）；不画玩家粉框。")
            player_anchor = None
        else:
            log.info(f"玩家=亮粉{PLAYER_BOX_WIDTH}×{PLAYER_BOX_HEIGHT}框；白箭头=FIGHT/PATROL角色朝向，橙箭头=TRANSITION动作位置")
    except Exception as exc:
        log.warn(f"名字牌锚点初始化失败（{type(exc).__name__}: {exc}）；不画玩家框。")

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
        bubble_scales=(1.0,),   # 多档注意力已废除：debug 只使用固定单档 base_rx×1 / base_ry×1
    )
    try:
        debug_learner = AttackRangeLearner(RangeLearnConfig(), learning_enabled=True)   # 只读加载快照；debug绝不 record/save
    except Exception as exc:
        log.warn(f"读取已学射程失败（{exc}）；预览用临时距离{rcfg.provisional_range_px:g}px。")
        debug_learner = AttackRangeLearner(RangeLearnConfig(persist_path=None), learning_enabled=True)
    for warning in debug_learner.load_warnings:
        log.warn(f"{warning}")
    world_provider = MinimapYellowDotProvider()
    map_reader = MinimapNameReader()
    map_pending = True
    map_ocr_fails = 0
    map_data = MapData()
    navigator = Navigator(map_data, learner=debug_learner, hcfg=hcfg, config=nav_cfg, rng=random.Random())
    debug_hit_tracker = MonsterTrackTracker(ReactiveConfig())
    debug_hit_detector = HitFeedbackDetector()

    # ---- 被动地图录制（复用 record_map）：默认开启；只读旁听按键，不发送任何键 ----
    record_enabled = not bool(args.no_record)
    record_keys: KeyState | None = None
    recorder: MapRecordingWriter | None = None
    record_t0 = 0.0
    record_stopped = False
    if record_enabled:
        if not ke.is_process_elevated():
            log.warn("当前非管理员且已禁用提权：只读键盘监听可能读不到提权游戏按键，录制数据可能不完整。")
        record_keys = KeyState()
        if not record_keys.start():
            log.warn(f"只读键盘监听启动失败（{record_keys.error}）-> 本次 debug 不录制地图，其余预览照常。")
            record_keys = None
            record_enabled = False
        else:
            log.info("地图录制：只读键盘旁听已就绪（left/right/up/down/jump），等待识别小地图地图名后写入 data/recordings/<地图名>.jsonl（有则追加、无则新建）。")

    _b_rx, _b_ry = navigator.bubble_radii()
    log.info(f"选怪=固定单档注意力框(多档已废除)：base_rx={nav_cfg.base_rx:g} base_ry={nav_cfg.base_ry:g} -> rx={_b_rx:g} ry={_b_ry:g}；"
             "注意力框仅是 Navigator 内部选怪范围，画面上不绘制灰遮罩/透明区域/边界线；"
             f"黄点={type(world_provider).__name__}；地图自动OCR->data/maps/<地图名>.json")
    log.info(f"Navigator只读预演：FIGHT_ON_PLATFORM(同层y2容差{nav_cfg.same_layer_y_tol_px:g}px,学习射程只读) / PATROL(固定注意力框+扫描待机) / TRANSITION(跳/落/爬绳)；不执行命令、不写账本")

    capturer: ScreenCapturer | None = None
    overlay: TransparentOverlay | None = None
    paused = False
    frames = 0
    nav_step = None
    last_nav_log_key = None
    last_nav_events: tuple = ()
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
            log.warn(f"--snapshot 无法创建目录 {SNAPSHOT_DIR}（{exc}），本次不存图。")
            snapshot_enabled = False
        else:
            log.info(f"--snapshot 已开启：每 {SNAPSHOT_INTERVAL_SEC:g} 秒存一张带框合成图 -> {SNAPSHOT_DIR}")
    game_title = str(cfg.WINDOW_TITLE_KEYWORD)
    try:
        capturer = ScreenCapturer()
        game_hwnd = _find_game_window_exact(game_title)
        if not game_hwnd:
            log.error(f"启动失败：没有找到标题正好为“{game_title}”的可见游戏窗口，请先启动游戏。")
            return 2
        capturer._hwnd = game_hwnd
        try:
            region = capturer.locate_client()
        except RuntimeError as exc:
            log.error("启动失败：" + str(exc))
            return 2
        overlay = TransparentOverlay(region["left"], region["top"], region["width"], region["height"])
        if not overlay.capture_excluded:
            log.warn("系统拒绝了叠加层抓屏排除设置，若出现框套框请告诉我。")
        log.info("=" * 82)
        log.info("实时预览已启动：透明置顶点击穿透；决策变化时即时打印导航日志，每秒打印状态汇总。切出游戏自动隐藏暂停，Ctrl+C结束。")
        log.info("=" * 82)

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
                    last_nav_log_key = None
                    last_nav_events = ()
                    log.info("游戏不在前台，已隐藏叠加层并暂停；切回游戏后自动继续。")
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
                        last_nav_log_key = None
                        last_nav_events = ()
                        log.info(f"小地图地图名=「{detected_name}」 -> {map_file} | 平台={len(map_data.platforms)} 绳子={len(map_data.ropes)}")
                        if record_enabled and record_keys is not None and recorder is None and not record_stopped:
                            record_map_name = str(_name or detected_name)
                            record_path = cfg.DATA_DIR / "recordings" / f"{record_map_name}.jsonl"
                            try:
                                recorder = MapRecordingWriter(record_path)   # 有则追加，无则新建，绝不覆盖
                                record_t0 = now
                                if recorder.existed:
                                    log.info(f"地图录制：追加 -> {recorder.path}（已有 {recorder.existing_lines} 条有效记录，新段 t 从 {recorder.time_offset:.2f}s 起）")
                                else:
                                    log.info(f"地图录制：新建 -> {recorder.path}")
                            except Exception as exc:
                                record_stopped = True
                                recorder = None
                                log.error(f"地图录制文件打开失败：{record_path}（{type(exc).__name__}: {exc}）-> 本次只预览不录制。")
                    else:
                        map_ocr_fails += 1
                        if map_ocr_fails >= 5:
                            map_pending = False
                            log.warn("小地图地图名OCR失败 -> 仅用临时平台预览；其余检测照常；无法确定地图名，本次也不录制行走地图")
                detections: list[Detection] = []
                for _m in (model,):
                    detections.extend(_m.detect(frame))
                player_center: tuple[float, float] | None = None
                if player_anchor is not None and player_anchor.available:
                    ax, ay, anchor_source = player_anchor.locate(frame, now, tuple(cfg.PLAYER_CENTER_FALLBACK))
                    if anchor_source in PLAYER_ANCHOR_VALID_SOURCES:
                        player_center = (ax, ay)
                held_now = record_keys.snapshot() if record_keys is not None else []
                world_pos = world_provider.get_world_pos(frame, now, anchor=player_center, held_keys=held_now)
                monster_dets = [d for d in detections if d.cls_name == "monster"]
                rope_dets = [d for d in detections if d.cls_name == "rope"]
                tracks = debug_hit_tracker.update(monster_dets, now)
                for t in tracks:
                    if t.observed and t.det_index is not None and 0 <= t.det_index < len(monster_dets):
                        monster_dets[t.det_index].track_id = int(t.track_id)
                if not map_pending or True:
                    # 与 main 相同观测口径；只读键盘旁听仅用于地图录制和静态装饰过滤，只预演、不执行 command。
                    nav_step = navigator.update(Observation(
                        now=now, anchor=player_center, world=world_pos,
                        monsters=tracks if player_center is not None else (), ropes=rope_dets,
                        active_token=None, viewport_width=float(region["width"]),
                    ))
                # 原顶部 HUD 的信息改为终端日志：离散决策一变化即时打印；数值距离由每秒 [status] 刷新。
                current_nav_key = _nav_log_key(nav_step, navigator)
                if current_nav_key != last_nav_log_key:
                    last_nav_log_key = current_nav_key
                    log.info(f"{time.strftime('%H:%M:%S')} {_format_nav_log(nav_step, navigator)}")
                current_events = tuple(getattr(nav_step, "events", ()) or ())
                if current_events:
                    if current_events != last_nav_events:
                        for _event in current_events:
                            log.info(f"{time.strftime('%H:%M:%S')} {_colorize_event_params(str(_event).replace('[nav] ', ''))}")
                    last_nav_events = current_events
                else:
                    last_nav_events = ()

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

                # ---- 被动录制：每帧原样写一行 record_map 格式（缺黄点/锚点就记 null，不猜不补）----
                if recorder is not None and _game_is_foreground(game_title):
                    try:
                        raw_dot = None
                        if world_pos is not None and world_pos.source == "minimap_yellow_dot":
                            raw_dot = (float(world_pos.x), float(world_pos.y))
                        recorder.write(
                            elapsed=max(0.0, now - record_t0),
                            dot=raw_dot,
                            anchor_xy=player_center,
                            keys=held_now,
                            ropes=ropes_from_detections(detections),
                        )
                    except Exception as exc:
                        failed_path = recorder.path
                        try:
                            recorder.close()
                        except Exception:
                            pass
                        recorder = None
                        record_enabled = False
                        record_stopped = True
                        log.error(f"地图录制写入失败：{type(exc).__name__}: {exc} -> 已停止录制（{failed_path}），叠加层预览继续。")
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
                    last_nav_log_key = None
                    last_nav_events = ()
                    log.error(f"已暂停：{type(exc).__name__}: {exc}")
                    paused = True
                time.sleep(0.25)
                continue

            if paused:
                overlay.show()
                paused = False
                window_t = time.perf_counter()
                frames = 0
                log.info("已恢复显示。")

            overlay.x, overlay.y = region["left"], region["top"]
            layer = render_overlay_layer(int(region["width"]), int(region["height"]), detections, player_center,
                                         hit_marks=hit_marks, hp_bars=hit_hp_bars, nav_step=nav_step, nav=navigator,
                                         world=world_pos)
            try:
                overlay.update(layer)
            except Exception as exc:
                if not paused:
                    overlay.hide()
                    log.error(f"叠加层更新失败，已隐藏并暂停：{type(exc).__name__}: {exc}")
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
                    log.info(f"snapshot #{snap_seq} -> {out_path}")
                except Exception as exc:
                    log.warn(f"snapshot 保存失败：{type(exc).__name__}: {exc}")

            frames += 1
            if now - window_t >= 1.0:
                counts = {name: 0 for name in PRINT_ORDER}
                for det in detections:
                    counts[det.cls_name] = counts.get(det.cls_name, 0) + 1
                nav_txt = _format_nav_log(nav_step, navigator)
                status_color = _log_colors_enabled()
                hit_scan_txt = '#' + str(debug_hit_last_scanned_id) if debug_hit_last_scanned_id is not None else 'none'
                if recorder is not None:
                    record_txt = f"{recorder.lines_written}行 -> {recorder.path}"
                elif record_stopped:
                    record_txt = "stopped(error)"
                elif record_enabled:
                    record_txt = "waiting-map-name"
                else:
                    record_txt = "off"
                log.info(f"{frames / (now - window_t):4.1f} FPS | " + " | ".join(f"{name} {counts.get(name, 0)} 个" for name in PRINT_ORDER)
                         + f" | {nav_txt} | {_log_kv('dot', world_provider.last_status, status_color)}"
                         + f" | {_log_kv('hit_scan', f'{hit_scan_txt}/{len(candidates)}cand', status_color)}"
                         + f" | {_paint_param('hit_evidence', status_color)} {len(hit_marks)} 个" + (f" {[m[0] for m in hit_marks]}" if hit_marks else "")
                         + f" | {_log_kv('record', record_txt, status_color)} (preview only, no keys sent)")
                frames = 0
                window_t = now
    except KeyboardInterrupt:
        log.info("Ctrl+C，已停止显示。")
    finally:
        if recorder is not None:
            done_writer = recorder
            recorder = None
            try:
                done_writer.close()
                log.info(f"地图录制已保存：本次写入 {done_writer.lines_written} 条 -> {done_writer.path}"
                         + ("（追加到历史文件）" if done_writer.existed else "（新文件）"))
            except Exception as exc:
                log.warn(f"地图录制收尾关闭失败：{type(exc).__name__}: {exc}（已写 {done_writer.lines_written} 条 -> {done_writer.path}）")
        if record_keys is not None:
            try:
                record_keys.stop()
            except Exception:
                pass
            record_keys = None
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _enable_console_ansi()
    # 默认开启被动地图录制：只读键盘监听提权游戏需要管理员权限；与 record_map/main 一样自动请求 UAC 提权重启。
    if not args.no_record and not args.no_elevate and not ke.is_process_elevated():
        log.info("当前非管理员：默认地图录制需要只读键盘旁听提权游戏的按键（不发送任何键），即将请求 UAC 提权重启 debug。")
        log.info("若只需预览叠加层、不需要录制行走地图：请按 Ctrl+C/关闭本窗口，改用 scripts\\debug.py --no-record（不提权）。")
        extra_args = sys.argv[1:] if argv is None else list(argv)
        ok, err = relaunch_elevated(__file__, extra_args)
        if not ok:
            log.error(f"提权启动失败：{err}")
            if args.pause_on_exit:
                _pause_on_exit()
            return 2
        log.info("已请求管理员权限并在新管理员窗口启动 debug；请到新窗口查看日志并在游戏前台行走。本窗口可关闭。")
        if args.pause_on_exit:
            _pause_on_exit()
        return 0
    rc = _run_debug(args)
    if args.pause_on_exit:
        _pause_on_exit()
    return rc


if __name__ == "__main__":
    sys.exit(main())
