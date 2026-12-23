# -*- coding: utf-8 -*-
"""scripts/debug.py —— 人工审核只读预览 + 被动地图录制（不发键/不写学习网格）。

只读复用生产感知与新的无 ID Utility 决策：
  * 抓帧 -> v2 ONNX(monster/rope) -> 名字牌锚点/小地图黄点 -> 当前帧无 ID 怪框 -> Navigator.update 只读预演；
  * 透明叠加层只画：怪物细红框（框上方标出该怪在最近预览拍单列表里的 Utility `score=...`）、绳细黄框、玩家粉色锚点框、
    检测到的原始血条框（洋红，无 track_id/HIT 标签）、当前预览决策的行动提示，以及画面内可见平台在可见部分水平中点处的
    黑底白字小标签 `PLATFORM ID #<id>`（p3 显示为 #3，随地图/玩家位置移动）；不再有攻击距离框或顶部信息框/HUD；
  * 行动提示严格跟随预览决策的实际胜者（不是简单取原始最高分），且两者互斥：
      - ATTACK：只给实际目标怪加粗亮绿框并标 `ATTACK NOW  score=...`，表示当下去打；不画寻怪路线；
      - MOVE / TRANSITION 且胜者是有世界坐标的高分怪：只画“我脚下 -> 该怪脚下”的路线，表示去寻这只怪；无攻击提示；
      - PATROL 或探索空平台（patrol_platform）：既不到怪路线，也不显示攻击提示。
    路线同/异平台地面步行青色沿坡面曲线，JUMP_UP 橙色示意弧、DROP_DOWN 紫红映射线、CLIMB_UP/DOWN 绿色沿绳竖线；
    异平台来自与执行层同一 TravelPlanner.plan（含失败封锁），仅 debug 示意，不参与决策/执行/学习。
  * 终端在决策变化时打印 intent/target_platform_id/direction/score；不再有注意力框、旧三状态、旧学习器/命中归因；
  * 默认复用 record_map 被动录制行走地图（只读旁听按键，--no-record 关闭且不提权）；--snapshot 定期存合成 PNG 到 tmp/。
游戏不在前台自动隐藏暂停；Ctrl+C 结束。
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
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
from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
from hp_bar_sampling import SampleBox  # noqa: E402
from hit_feedback import detect_hp_bars  # noqa: E402
from humanlike_control import HumanlikeConfig  # noqa: E402
from navigator import (  # noqa: E402
    INTENT_ATTACK, Navigator, NavigatorConfig, Observation, MapData, load_map, MinimapYellowDotProvider,
    RoutePreview, build_route_preview, chosen_monster_item,
)
from minimap_name import MinimapNameReader, resolve_existing_map  # noqa: E402
from logger import enable_console_ansi, get_logger  # noqa: E402
import keyboard_executor as ke  # noqa: E402
from elevation import relaunch_elevated  # noqa: E402
from record_map import KeyState, MapRecordingWriter, ropes_from_detections  # noqa: E402

SNAPSHOT_DIR = ROOT_DIR / "tmp"
SNAPSHOT_INTERVAL_SEC = 5.0
PLAYER_ANCHOR_VALID_SOURCES = ("nameplate", "last_pixel")
FONT_FACE = cv2.FONT_HERSHEY_SIMPLEX
TEXT_OUTLINE_BGRA = (0, 0, 0, 235)
log = get_logger("debug")


def _cfg_thickness(name: str) -> int:
    value = int(getattr(cfg, name))
    if value < 1:
        raise ValueError(f"config.{name} 必须是 >=1 的整数线宽，实际 {value!r}")
    return value


MONSTER_THIN_THICKNESS = _cfg_thickness("DEBUG_MONSTER_THIN_THICKNESS")
ROPE_BOX_THICKNESS = int(cfg.DRAW_BOX_THICKNESS)
PLAYER_BOX_WIDTH = 60
PLAYER_BOX_HEIGHT = 96
PLAYER_BOX_THICKNESS = int(cfg.DRAW_BOX_THICKNESS)

MONSTER_COLOR = (0, 0, 255, 255)       # BGRA 纯红
ROPE_COLOR = (0, 255, 255, 255)        # 纯黄
BAR_COLOR = (255, 0, 255, 235)         # 洋红：仅表示原始血条像素框
PLAYER_COLOR = (180, 105, 255, 255)    # 亮粉
TEXT_COLOR = (255, 255, 255, 255)
MONSTER_SCORE_COLOR = (120, 255, 255, 255)   # 浅黄白：细红框上的 Utility score 标签
ATTACK_HINT_COLOR = (0, 255, 0, 255)        # 纯亮绿：当前预览决策希望当下去攻击的实际目标怪
ATTACK_HINT_THICKNESS = 4                    # 明显粗于普通怪物细红框，避免被当成 track_id 锁定框
SCORE_MATCH_TOL_PX = 80.0                    # 决策拍之间目标移动时，最近得分项匹配到当前怪框脚底的最大屏幕偏差(px)


def _monster_score_map(detections, score_items, anchor, world, nav_cfg: NavigatorConfig) -> dict[int, float]:
    """把最近决策拍的原始单列表 monster ScoreItem 匹配到当前帧细红框，返回 {detections下标: score}。

    没有 track_id：按“得分项记录的目标世界脚底 -> 当前 anchor/world 投影到屏幕脚底”与当前怪框脚底最近且唯一匹配；
    决策拍当帧偏差为 0；拍间目标轻微移动在容差内仍跟随；新出现/离开的框没有可靠得分项就不标，等下一决策拍刷新。
    """
    if anchor is None or world is None or not detections:
        return {}
    try:
        float(anchor[0]); float(anchor[1]); float(world.x); float(world.y)
    except (TypeError, ValueError, IndexError, AttributeError):
        return {}
    items = []
    for it in score_items or ():
        if getattr(it, "kind", None) != "monster" or not math.isfinite(float(getattr(it, "score", float("nan")))):
            continue
        if getattr(it, "target_world_x", None) is None or getattr(it, "target_world_y", None) is None:
            continue
        try:
            sx, sy = _world_to_screen(float(it.target_world_x), float(it.target_world_y), anchor, world, nav_cfg)
        except (TypeError, ValueError):
            continue
        if math.isfinite(sx) and math.isfinite(sy):
            items.append((sx, sy, float(it.score)))
    if not items:
        return {}
    pairs = []
    for idx, det in enumerate(detections):
        if str(getattr(det, "cls_name", "")) != "monster":
            continue
        try:
            fx = (float(det.x1) + float(det.x2)) / 2.0
            fy = float(det.y2)
        except (TypeError, ValueError, AttributeError):
            continue
        if not (math.isfinite(fx) and math.isfinite(fy)):
            continue
        for j, (sx, sy, score) in enumerate(items):
            dist = math.hypot(sx - fx, sy - fy)
            if dist <= float(SCORE_MATCH_TOL_PX) + 1e-9:
                pairs.append((dist, idx, j, score))
    # 全局最近优先、一框一项/一项一框，避免两只怪相近时重复贴同一个分数。
    pairs.sort(key=lambda p: (p[0], p[1], p[2]))
    used_boxes: set[int] = set()
    used_items: set[int] = set()
    out: dict[int, float] = {}
    for _dist, idx, j, score in pairs:
        if idx in used_boxes or j in used_items:
            continue
        used_boxes.add(idx)
        used_items.add(j)
        out[idx] = score
    return out
# 路线示意色（BGRA）：步行/上跳/下跳/爬绳与检测框颜色区分
ROUTE_WALK_COLOR = (255, 255, 0, 255)      # 亮青：沿平台坡面的步行段
ROUTE_JUMP_COLOR = (0, 165, 255, 255)      # 亮橙：JUMP_UP 示意弧
ROUTE_DROP_COLOR = (255, 0, 160, 255)      # 紫红：DROP_DOWN 下落示意
ROUTE_CLIMB_COLOR = (0, 255, 0, 255)       # 亮绿：CLIMB_UP / CLIMB_DOWN 沿绳竖线
ROUTE_COLORS = {
    "WALK": ROUTE_WALK_COLOR,
    "JUMP_UP": ROUTE_JUMP_COLOR,
    "DROP_DOWN": ROUTE_DROP_COLOR,
    "CLIMB_UP": ROUTE_CLIMB_COLOR,
    "CLIMB_DOWN": ROUTE_CLIMB_COLOR,
}
# 平台 ID 标签：黑底白字实心小矩形（贴在世界坐标投影处，不是顶部 HUD 信息框）
PLATFORM_LABEL_BG_BGR = (0, 0, 0)
PLATFORM_LABEL_TEXT_BGR = (255, 255, 255)
PLATFORM_LABEL_FONT_SCALE = 0.48
PLATFORM_LABEL_FONT_THICKNESS = 1
PLATFORM_LABEL_PAD_X = 5
PLATFORM_LABEL_PAD_Y = 3


def _make_text_panel(text: str, color_bgr, scale: float, thickness: int = 1,
                     pad_x: int = 4, pad_y: int = 2, bg_bgr=(34, 24, 16)) -> np.ndarray:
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


def _format_platform_label(platform_id) -> str:
    """平台标签：p3 -> PLATFORM ID #3；其它 id 原样显示为 PLATFORM ID #<id>。"""
    pid = str(platform_id)
    digits = pid[1:] if pid[:1].lower() == "p" else ""
    if digits.isdigit():
        return f"PLATFORM ID #{digits}"
    return f"PLATFORM ID #{pid}"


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


def _world_to_screen(wx: float, wy: float, anchor: tuple[float, float], world, nav_cfg: NavigatorConfig) -> tuple[float, float]:
    ax, ay = float(anchor[0]), float(anchor[1])
    sx = ax + (float(wx) - float(world.x)) * float(nav_cfg.px_per_mm_x)
    sy = (ay + float(nav_cfg.feet_offset_y_px)) + (float(wy) - float(world.y)) * float(nav_cfg.px_per_mm_y)
    return sx, sy


def _visible_platform_centers(platforms, nav_cfg: NavigatorConfig, anchor, world, width: int, height: int):
    """返回 [(platform_id, screen_x, screen_y), ...]：平台折线与客户区可见部分的水平中点处屏幕坐标。"""
    if not platforms or anchor is None or world is None or width <= 0 or height <= 0:
        return []
    try:
        ax, ay = float(anchor[0]), float(anchor[1])
        wx0, wy0 = float(world.x), float(world.y)
    except (TypeError, ValueError, IndexError, AttributeError):
        return []
    if not all(math.isfinite(v) for v in (ax, ay, wx0, wy0)):
        return []
    out = []
    xmin, xmax = 0.0, float(width - 1)
    ymin, ymax = 0.0, float(height - 1)
    for p in platforms:
        try:
            if getattr(p, "points", None):
                wpts = [(float(px), float(py)) for px, py in p.points]
            else:
                wpts = [(float(p.x1), float(p.y_at(float(p.x1)))), (float(p.x2), float(p.y_at(float(p.x2))))]
            spts = [_world_to_screen(px, py, (ax, ay), world, nav_cfg) for px, py in wpts]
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
        mid_wx = float(world.x) + (mid_sx - float(anchor[0])) / float(nav_cfg.px_per_mm_x)
        mid_wx = min(max(mid_wx, float(p.x1)), float(p.x2))
        try:
            mid_wy = float(p.y_at(mid_wx))
            sx, sy = _world_to_screen(mid_wx, mid_wy, (ax, ay), world, nav_cfg)
        except (TypeError, ValueError, AttributeError):
            continue
        if math.isfinite(sx) and math.isfinite(sy) and ymin <= sy <= ymax:
            out.append((str(p.id), float(sx), float(sy)))
    return out


def _draw_platform_labels(layer: np.ndarray, navigator: Navigator, anchor, world) -> None:
    """在叠加层绘制可见平台 ID 标签（黑底白字，定位在平台可见部分水平中点）。"""
    h, w = layer.shape[:2]
    for pid, sx, sy in _visible_platform_centers(getattr(navigator, "platforms", ()), navigator.cfg, anchor, world, w, h):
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


def project_route(route: RoutePreview | None, anchor: tuple[float, float] | None, world,
                  nav_cfg: NavigatorConfig) -> tuple[tuple[str, tuple[tuple[int, int], ...]], ...]:
    """路线世界坐标(mm) -> 客户区屏幕像素；口径与 Navigator：脚底锚点 ax,ay+feet_offset，加 (world - player_world)*px_per_mm。"""
    if route is None or anchor is None or world is None:
        return ()
    try:
        ax, ay = float(anchor[0]), float(anchor[1])
        wx0, wy0 = float(world.x), float(world.y)
    except (TypeError, ValueError, IndexError, AttributeError):
        return ()
    if not all(math.isfinite(v) for v in (ax, ay, wx0, wy0)):
        return ()
    foot_y = ay + float(nav_cfg.feet_offset_y_px)
    sx_scale, sy_scale = float(nav_cfg.px_per_mm_x), float(nav_cfg.px_per_mm_y)
    out: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    for seg in route.segments:
        pts = tuple((int(round(ax + (float(px) - wx0) * sx_scale)),
                     int(round(foot_y + (float(py) - wy0) * sy_scale))) for px, py in seg.points)
        if pts:
            out.append((str(seg.kind), pts))
    return tuple(out)


def _clamp_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int):
    a = max(0, min(w - 1, int(round(x1))))
    b = max(0, min(h - 1, int(round(y1))))
    c = max(0, min(w - 1, int(round(x2))))
    d = max(0, min(h - 1, int(round(y2))))
    return a, b, c, d


def _match_target_detection(detections, item, anchor, world, nav_cfg: NavigatorConfig) -> int | None:
    """把决策选中的目标怪项匹配到当前帧怪框下标（无 ID）：目标世界脚底投影与当前怪框脚底最近且在容差内。"""
    if item is None or anchor is None or world is None or item.target_world_x is None or item.target_world_y is None:
        return None
    try:
        sx, sy = _world_to_screen(float(item.target_world_x), float(item.target_world_y), anchor, world, nav_cfg)
    except (TypeError, ValueError, IndexError, AttributeError):
        return None
    if not (math.isfinite(sx) and math.isfinite(sy)):
        return None
    best: tuple[float, int] | None = None
    for idx, det in enumerate(detections or ()):
        if str(getattr(det, "cls_name", "")) != "monster":
            continue
        try:
            fx = (float(det.x1) + float(det.x2)) / 2.0
            fy = float(det.y2)
        except (TypeError, ValueError, AttributeError):
            continue
        if not (math.isfinite(fx) and math.isfinite(fy)):
            continue
        dist = math.hypot(sx - fx, sy - fy)
        if dist <= float(SCORE_MATCH_TOL_PX) + 1e-9 and (best is None or (dist, idx) < best):
            best = (dist, idx)
    return None if best is None else best[1]


def render_overlay_layer(width: int, height: int, detections: list[Detection],
                         player_center: tuple[float, float] | None = None, bars=(),
                         route_screen: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (),
                         route_label: str | None = None,
                         monster_scores: dict[int, float] | None = None,
                         attack_hint: tuple[int, float] | None = None) -> np.ndarray:
    """生成透明叠加层 BGRA；画无 ID 检测框/玩家锚点/原始血条像素框/寻怪路线/怪物 score/攻击提示。

    attack_hint=(当前帧怪框下标, 分数) 时只给该怪画粗亮绿框和 `ATTACK NOW  score=...`；与 route_screen 互斥由调用方保证。
    """
    width, height = int(width), int(height)
    layer = np.zeros((height, width, 4), dtype=np.uint8)
    # 0) 寻怪路线（仅决策想 MOVE/TRANSITION 接近该高分怪时传入）：画在检测框下层。WALK 沿平台真实折线；换层段不同颜色。
    hop = 0
    for kind, pts in route_screen or ():
        color = ROUTE_COLORS.get(str(kind), ROUTE_WALK_COLOR)
        arr = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
        if len(pts) >= 2:
            cv2.polylines(layer, [arr], False, color, 2, cv2.LINE_AA)
        else:
            cv2.circle(layer, (int(pts[0][0]), int(pts[0][1])), 4, color, -1, cv2.LINE_AA)
        if kind != "WALK":
            hop += 1
            mx, my = pts[len(pts) // 2]
            _put_label(layer, f"{hop}:{kind}", int(mx) + 6, int(my) - 6, color)
    if route_label:
        sp = None
        for _kind, pts in route_screen or ():
            if pts:
                sp = pts[0]
                break
        if sp is not None:
            _put_label(layer, route_label, int(sp[0]) + 8, int(sp[1]) - 12, ROUTE_WALK_COLOR)
    attack_idx = None
    attack_score = None
    if attack_hint is not None:
        try:
            candidate_idx, candidate_score = int(attack_hint[0]), float(attack_hint[1])
            if math.isfinite(candidate_score):
                attack_idx, attack_score = candidate_idx, candidate_score
        except (TypeError, ValueError, IndexError):
            attack_idx, attack_score = None, None
    for det_idx, det in enumerate(detections or ()):
        cls = str(getattr(det, "cls_name", ""))
        is_attack_target = cls == "monster" and attack_idx is not None and det_idx == attack_idx
        if cls == "monster":
            color, thick = (ATTACK_HINT_COLOR, ATTACK_HINT_THICKNESS) if is_attack_target else (MONSTER_COLOR, MONSTER_THIN_THICKNESS)
        elif cls == "rope":
            color, thick = ROPE_COLOR, ROPE_BOX_THICKNESS
        else:
            continue
        x1, y1, x2, y2 = _clamp_box(det.x1, det.y1, det.x2, det.y2, width, height)
        if x2 > x1 and y2 > y1:
            cv2.rectangle(layer, (x1, y1), (x2, y2), color, thick, cv2.LINE_8)
        if cls == "monster" and monster_scores is not None and det_idx in monster_scores:
            # 每条怪物直接标出本拍单列表 Utility score；ATTACK 目标仍保留分数标签，另加一行当拍行动提示。
            score = float(monster_scores[det_idx])
            if math.isfinite(score):
                _put_label(layer, f"score={score:.1f}", x1 + 2, (y1 - 4) if y1 >= 18 else (y1 + 14), MONSTER_SCORE_COLOR)
        if is_attack_target and attack_score is not None:
            # 亮绿粗框 + 明确行动文字：表示预览决策此刻希望按 D 攻击这只怪（不是锁定 ID，也不是几何范围）。
            attack_y = (y1 - 22) if y1 >= 36 else min(max(14, y1 + 30), max(14, height - 6))
            _put_label(layer, f"ATTACK NOW  score={attack_score:.1f}", x1 + 2, attack_y, ATTACK_HINT_COLOR)
    for bar in bars or ():
        x1, y1, x2, y2 = _clamp_box(bar.x, bar.y, bar.x + bar.width - 1, bar.y + bar.height - 1, width, height)
        if x2 > x1 and y2 > y1:
            cv2.rectangle(layer, (x1, y1), (x2, y2), BAR_COLOR, 1, cv2.LINE_8)
    if player_center is not None:
        ax, ay = float(player_center[0]), float(player_center[1])
        hw, hh = PLAYER_BOX_WIDTH / 2.0, PLAYER_BOX_HEIGHT / 2.0
        x1, y1, x2, y2 = _clamp_box(ax - hw, ay - hh, ax + hw, ay + hh, width, height)
        cv2.rectangle(layer, (x1, y1), (x2, y2), PLAYER_COLOR, PLAYER_BOX_THICKNESS, cv2.LINE_8)
    return layer


def _put_label(layer: np.ndarray, text: str, x: int, y: int, color=TEXT_COLOR) -> None:
    cv2.putText(layer, text, (int(x) + 1, int(y) + 1), FONT_FACE, 0.5, TEXT_OUTLINE_BGRA, 2, cv2.LINE_AA)
    cv2.putText(layer, text, (int(x), int(y)), FONT_FACE, 0.5, color, 1, cv2.LINE_AA)


def compose_snapshot(frame_bgr: np.ndarray, layer_bgra: np.ndarray) -> np.ndarray:
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or layer_bgra.ndim != 3 or layer_bgra.shape[2] != 4:
        raise ValueError("compose_snapshot 需要 BGR 帧 + BGRA 图层")
    if frame_bgr.shape[:2] != layer_bgra.shape[:2]:
        raise ValueError("原始帧与叠加层尺寸不一致")
    alpha = layer_bgra[:, :, 3].astype(np.float32)[:, :, None] / 255.0
    return np.clip(frame_bgr.astype(np.float32) * (1.0 - alpha) + layer_bgra[:, :, :3].astype(np.float32) * alpha + 0.5,
                   0.0, 255.0).astype(np.uint8)


def save_snapshot_png(path: Path, image_bgr: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise OSError("cv2.imencode(.png) 失败")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def _format_decision(nav_step, nav: Navigator) -> str:
    dec = getattr(nav_step, "decision", None)
    if dec is None:
        txt = "DECISION -"
    else:
        txt = f"{dec.intent} target={dec.target_platform_id or '-'} dir={dec.direction or '-'} score={dec.score:.1f}"
    # debug 只读打分预览：不驱动有状态执行器，因此不显示宏阶段/理想命令，避免被误读为实际发键。
    return f"{txt} | preview_only (no executor)"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="debug.py 只读审核预览 + 被动地图录制（不发键/不写学习网格）")
    parser.add_argument("--snapshot", action="store_true", help=f"每 {SNAPSHOT_INTERVAL_SEC:g} 秒保存带框合成 PNG 到 {SNAPSHOT_DIR}")
    parser.add_argument("--no-record", action="store_true", help="关闭被动地图录制，同时不请求提权")
    parser.add_argument("--no-elevate", action="store_true", help="诊断用：不请求 UAC 提权")
    parser.add_argument("--pause-on-exit", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _pause_on_exit() -> None:
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            input("\n[debug] 按回车键退出...")
    except (EOFError, KeyboardInterrupt):
        pass


def _run_debug(args: argparse.Namespace) -> int:
    rx, ry, rw, rh = INFER_ROI
    log.info("只读 Utility 预演 + 被动地图录制（不发送任何按键/鼠标、不写命中率网格）")
    log.info(f"推理活动带 ROI=(x={rx}, y={ry}, w={rw}, h={rh})；只画无 ID 框：怪物红/绳黄/玩家粉/原始血条洋红；决策只打印终端")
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
            log.warning(f"玩家名字牌锚点不可用（{player_anchor.error}）；不画玩家粉框。")
            player_anchor = None
    except Exception as exc:
        log.warning(f"名字牌锚点初始化失败（{type(exc).__name__}: {exc}）；不画玩家框。")

    hcfg = HumanlikeConfig()
    nav_cfg = NavigatorConfig(feet_offset_y_px=float(cfg.PLAYER_FEET_OFFSET_Y_PX),
                              same_layer_y_tol_px=float(cfg.SAME_LAYER_Y_TOLERANCE))
    # 只读加载已持久化命中率网格用于预演；persist_path=None 复制到内存后不再保存/写盘。
    try:
        loaded_grid = HitRateGrid(HitRateConfig())
        for w in loaded_grid.load_warnings:
            log.warning(w)
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        grid._cells = {k: list(v) for k, v in loaded_grid._cells.items()}
    except Exception as exc:
        log.warning(f"只读命中率网格加载失败（{exc}）；预演用空网格。")
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
    world_provider = MinimapYellowDotProvider()
    map_reader = MinimapNameReader()
    map_pending = True
    map_ocr_fails = 0
    map_data = MapData()
    navigator = Navigator(map_data, grid=grid, hcfg=hcfg, config=nav_cfg, rng=__import__("random").Random())

    record_enabled = not bool(args.no_record)
    record_keys: KeyState | None = None
    recorder: MapRecordingWriter | None = None
    record_t0 = 0.0
    record_stopped = False
    if record_enabled:
        if not ke.is_process_elevated():
            log.warning("当前非管理员且已禁用提权：只读键盘监听可能读不到提权游戏按键，录制数据可能不完整。")
        record_keys = KeyState()
        if not record_keys.start():
            log.warning(f"只读键盘监听启动失败（{record_keys.error}）-> 本次 debug 不录制地图，其余预览照常。")
            record_keys = None
            record_enabled = False
        else:
            log.info("地图录制：只读键盘旁听已就绪，等待识别小地图地图名后追加/新建 data/recordings/<地图名>.jsonl。")

    snapshot_enabled = bool(args.snapshot)
    snap_seq = 0
    last_snapshot_t = float("-inf")
    if snapshot_enabled:
        try:
            SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            log.warning(f"--snapshot 无法创建目录 {SNAPSHOT_DIR}（{exc}），本次不存图。")
            snapshot_enabled = False

    game_title = str(cfg.WINDOW_TITLE_KEYWORD)
    capturer: ScreenCapturer | None = None
    overlay: TransparentOverlay | None = None
    paused = False
    frames = 0
    nav_step = None
    last_nav_log = None
    window_t = time.perf_counter()
    try:
        capturer = ScreenCapturer()
        game_hwnd = ke.find_visible_windows_exact_title(game_title)
        if not game_hwnd:
            log.error(f"启动失败：没有找到标题正好为“{game_title}”的可见游戏窗口。")
            return 2
        capturer._hwnd = game_hwnd[0]
        region = capturer.locate_client()
        overlay = TransparentOverlay(region["left"], region["top"], region["width"], region["height"])
        if not overlay.capture_excluded:
            log.warning("系统拒绝了叠加层抓屏排除设置，若出现框套框请告诉我。")
        log.info("只读预览已启动：透明置顶点击穿透；切出游戏自动隐藏暂停，Ctrl+C结束。")
        while True:
            if not ke.game_is_foreground(game_title, game_hwnd[0]):
                if not paused:
                    overlay.hide()
                    if player_anchor is not None:
                        player_anchor.reset()
                    navigator.reset()
                    nav_step = None
                    last_nav_log = None
                    log.info("游戏不在前台，已隐藏叠加层并暂停；切回游戏后自动继续。")
                    paused = True
                time.sleep(0.03)
                continue
            try:
                frame = capturer.grab()
                region = capturer.locate_client()
                now = time.perf_counter()
                if map_pending:
                    detected_name = map_reader.read(frame)
                    if detected_name:
                        _name, map_file = resolve_existing_map(cfg.DATA_DIR / "maps", detected_name)
                        map_data = load_map(map_file)
                        navigator = Navigator(map_data, grid=grid, hcfg=hcfg, config=nav_cfg, rng=__import__("random").Random())
                        map_pending = False
                        last_nav_log = None
                        log.info(f"小地图地图名=「{detected_name}」 -> {map_file} | 平台={len(map_data.platforms)} 绳子={len(map_data.ropes)}")
                        if record_enabled and record_keys is not None and recorder is None and not record_stopped:
                            record_path = cfg.DATA_DIR / "recordings" / f"{_name or detected_name}.jsonl"
                            try:
                                recorder = MapRecordingWriter(record_path)
                                record_t0 = now
                                log.info(f"地图录制：{'追加' if recorder.existed else '新建'} -> {recorder.path}")
                            except Exception as exc:
                                record_stopped = True
                                recorder = None
                                log.error(f"地图录制文件打开失败：{record_path}（{type(exc).__name__}: {exc}）-> 本次只预览不录制。")
                    else:
                        map_ocr_fails += 1
                        if map_ocr_fails >= 5:
                            map_pending = False
                            log.warning("小地图地图名OCR失败 -> 仅用临时平台预览；无法确定地图名，本次也不录制行走地图。")
                        time.sleep(0.01)
                        continue
                detections: list[Detection] = []
                for _m in (model,):
                    detections.extend(_m.detect(frame))
                player_center: tuple[float, float] | None = None
                if player_anchor is not None and player_anchor.available:
                    ax, ay, anchor_source = player_anchor.locate(frame, now, tuple(cfg.PLAYER_CENTER_FALLBACK))
                    if anchor_source in PLAYER_ANCHOR_VALID_SOURCES:
                        player_center = (float(ax), float(ay))
                held_now = record_keys.snapshot() if record_keys is not None else []
                world_pos = world_provider.get_world_pos(frame, now, anchor=player_center, held_keys=held_now)
                monster_dets = [d for d in detections if d.cls_name == "monster"]
                rope_dets = [d for d in detections if d.cls_name == "rope"]
                # 只读预览：只做平台同步与降频 Utility 打分；不调用有状态执行器 step，不推进/锁存任何宏动作。
                nav_step = navigator.preview_update(Observation(
                    now=now, anchor=player_center, world=world_pos,
                    monsters=tuple(monster_dets) if player_center is not None else (), ropes=rope_dets,
                    active_token=None, viewport_width=float(region["width"]),
                ))
                txt = _format_decision(nav_step, navigator)
                if txt != last_nav_log:
                    last_nav_log = txt
                    log.info(f"{time.strftime('%H:%M:%S')} {txt}")
                bars = ()
                if getattr(frame, "ndim", 0) == 3:
                    boxes = tuple(SampleBox(float(d.x1), float(d.y1), float(d.x2), float(d.y2)) for d in monster_dets)
                    try:
                        bars = detect_hp_bars(frame, boxes)
                    except Exception:
                        bars = ()
                if recorder is not None:
                    try:
                        raw_dot = (float(world_pos.x), float(world_pos.y)) if world_pos is not None and world_pos.source == "minimap_yellow_dot" else None
                        recorder.write(elapsed=max(0.0, now - record_t0), dot=raw_dot, anchor_xy=player_center,
                                       keys=held_now, ropes=ropes_from_detections(detections))
                    except Exception as exc:
                        failed = recorder.path
                        try:
                            recorder.close()
                        except Exception:
                            pass
                        recorder = None
                        record_stopped = True
                        log.error(f"地图录制写入失败：{type(exc).__name__}: {exc} -> 已停止录制（{failed}），预览继续。")
            except Exception as exc:
                if not paused:
                    overlay.hide()
                    if player_anchor is not None:
                        player_anchor.reset()
                    navigator.reset()
                    nav_step = None
                    last_nav_log = None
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
            # 行动提示严格跟随预览决策的实际胜者：ATTACK=粗绿框+ATTACK NOW；MOVE/TRANSITION 接近高分怪=只画寻怪路线；
            # PATROL/探索空平台不画怪路线也不显示攻击提示。两种提示互斥，避免“给攻击目标又画寻路”的语义冲突。
            route_preview = None
            route_screen: tuple = ()
            route_label = None
            attack_hint = None
            decision = nav_step.decision if nav_step is not None else None
            try:
                chosen_item = chosen_monster_item(decision)
                if chosen_item is not None and player_center is not None and world_pos is not None:
                    if decision.intent == INTENT_ATTACK:
                        # 只给决策选中的那只怪发攻击提示；若它刚好移出当前帧/匹配不上，本帧宁可不标也不抓别只。
                        hit_idx = _match_target_detection(detections, chosen_item, player_center, world_pos, nav_cfg)
                        if hit_idx is not None:
                            attack_hint = (hit_idx, float(chosen_item.score))
                    elif navigator.current_platform is not None and str(navigator.current_platform.id) != "__temp__":
                        # 去寻怪：仅当胜者确实是 routable 的目标怪时画路线；与执行层共用 TravelPlanner 路网。
                        route_preview = build_route_preview(navigator.planner, navigator.current_platform, world_pos,
                                                            chosen_item, now, nav_cfg)
                        route_screen = project_route(route_preview, player_center, world_pos, nav_cfg)
                        if route_preview is not None and route_screen:
                            route_label = (f"SEEK -> {route_preview.target_platform_id} score={route_preview.target_score:.1f} "
                                           f"cost={route_preview.total_cost_px:.1f}px hops={route_preview.hops}"
                                           + (" (same platform)" if route_preview.same_platform else ""))
                        else:
                            route_preview, route_screen, route_label = None, (), None
            except Exception:
                route_preview, route_screen, route_label, attack_hint = None, (), None, None
            # 所有可见怪细框的 Utility score：取最近预览拍原始单列表 monster 项，按世界脚底投影与怪框最近唯一匹配（无 track_id）。
            try:
                monster_scores = _monster_score_map(detections, decision.scores if decision is not None else (), player_center, world_pos, navigator.cfg)
            except Exception:
                monster_scores = {}
            layer = render_overlay_layer(int(region["width"]), int(region["height"]), detections, player_center, bars,
                                         route_screen=route_screen, route_label=route_label, monster_scores=monster_scores,
                                         attack_hint=attack_hint)
            # 可见平台 ID 标签：黑底白字实心小牌，位于平台可见部分的水平中点（随世界坐标投影移动，不是顶部信息框）。
            _draw_platform_labels(layer, navigator, player_center, world_pos)
            try:
                overlay.update(layer)
            except Exception as exc:
                if not paused:
                    overlay.hide()
                    log.error(f"叠加层更新失败，已隐藏并暂停：{type(exc).__name__}: {exc}")
                    paused = True
                time.sleep(0.25)
                continue
            if snapshot_enabled and now - last_snapshot_t >= SNAPSHOT_INTERVAL_SEC and getattr(frame, "ndim", 0) == 3:
                last_snapshot_t = now
                try:
                    shot = compose_snapshot(frame, layer)
                    out_path = SNAPSHOT_DIR / f"debug_{time.strftime('%Y%m%d_%H%M%S')}_{snap_seq:04d}.png"
                    save_snapshot_png(out_path, shot)
                    snap_seq += 1
                    log.info(f"snapshot #{snap_seq} -> {out_path}")
                except Exception as exc:
                    log.warning(f"snapshot 保存失败：{type(exc).__name__}: {exc}")
            frames += 1
            if now - window_t >= 1.0:
                counts = {"monster": 0, "rope": 0}
                for det in detections:
                    counts[det.cls_name] = counts.get(det.cls_name, 0) + 1
                rec_txt = "off"
                if recorder is not None:
                    rec_txt = f"{recorder.lines_written}行 -> {recorder.path}"
                elif record_enabled and not record_stopped:
                    rec_txt = "waiting-map-name"
                route_txt = route_label or "ROUTE -"
                log.info(f"{frames / max(1e-6, now - window_t):4.1f} FPS | monster {counts['monster']} 个 | rope {counts['rope']} 个 | "
                         f"{_format_decision(nav_step, navigator) if nav_step is not None else 'DECISION -'} | {route_txt} | bars={len(bars)} | record={rec_txt} (preview only, no keys sent)")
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
                log.info(f"地图录制已保存：本次写入 {done_writer.lines_written} 条 -> {done_writer.path}")
            except Exception as exc:
                log.warning(f"地图录制收尾关闭失败：{type(exc).__name__}: {exc}")
        if record_keys is not None:
            try:
                record_keys.stop()
            except Exception:
                pass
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
    enable_console_ansi()
    if not args.no_record and not args.no_elevate and not ke.is_process_elevated():
        log.info("当前非管理员：默认地图录制需要只读键盘旁听提权游戏的按键（不发送任何键），即将请求 UAC 提权重启 debug。")
        extra_args = sys.argv[1:] if argv is None else list(argv)
        ok, err = relaunch_elevated(__file__, extra_args)
        if not ok:
            log.error(f"提权启动失败：{err}")
            if args.pause_on_exit:
                _pause_on_exit()
            return 2
        log.info("已请求管理员权限并在新窗口启动 debug。")
        if args.pause_on_exit:
            _pause_on_exit()
        return 0
    rc = _run_debug(args)
    if args.pause_on_exit:
        _pause_on_exit()
    return rc


if __name__ == "__main__":
    sys.exit(main())
