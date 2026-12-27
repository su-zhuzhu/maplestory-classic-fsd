# -*- coding: utf-8 -*-
"""debug_overlay.py —— debug.py 与 main.py --overlay 共用的只读叠加层绘制/实时状态呈现。

  * 纯呈现：不发键、不改 Navigator/网格、不做感知。
  * supervision 圆角怪物框 + `置信度 · UtilityAI总分 · 攻击距离分` 三个数字标签直接画在透明 BGRA 图层；
    第三个数是计分实际使用的距离成本 walk_cost（同平台=abs(dx)px），不是总分或新模型分；缺失项省略；ATTACK 仅粗亮绿边框。
  * SEEK 路线与平台标签复用与 Navigator 相同的地图/坐标投影口径。
  * LiveOverlayPresenter 只用于 main 内置模式：分数取 main decider 最新原始项，行动提示严格取已提交的
    NavStep.fight / 决策 / 执行器正在进行的宏，不用独立预览的原始胜者。
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

import config as cfg
from navigator import (
    INTENT_ATTACK, INTENT_MOVE, INTENT_PATROL, INTENT_TRANSITION, Navigator, NavigatorConfig, RoutePreview,
    ScoreItem, build_patrol_route_preview, build_route_preview, chosen_monster_item, chosen_patrol_item,
)
from vision import Detection


FONT_FACE = cv2.FONT_HERSHEY_SIMPLEX
TEXT_OUTLINE_BGRA = (0, 0, 0, 235)


PLAYER_BOX_WIDTH = 60
PLAYER_BOX_HEIGHT = 96
PLAYER_BOX_THICKNESS = int(cfg.DRAW_BOX_THICKNESS)

BAR_COLOR = (255, 0, 255, 235)         # 洋红：仅表示原始血条像素框
PLAYER_COLOR = (180, 105, 255, 255)    # 亮粉
TEXT_COLOR = (255, 255, 255, 255)
SCORE_MATCH_TOL_PX = 80.0                    # 决策拍之间目标移动时，最近得分项匹配到当前怪框脚底的最大屏幕偏差(px)

# ---- supervision 怪物框/标签样式（仅 debug 呈现，不携带 track_id；所有怪统一珊瑚红，ATTACK 目标亮绿加粗）----
MONSTER_BOX_COLOR = sv.Color.from_hex("#F04438")
ATTACK_HINT_COLOR = sv.Color.from_hex("#00E676")
MONSTER_BGR = tuple(int(v) for v in MONSTER_BOX_COLOR.as_bgr())
ATTACK_HINT_BGR = tuple(int(v) for v in ATTACK_HINT_COLOR.as_bgr())
MONSTER_BOX_THICKNESS = max(1, int(cfg.DRAW_BOX_THICKNESS))   # 圆角框，默认 2px（旧手绘细红框已替换）
ATTACK_HINT_THICKNESS = 4                                      # 明显粗于普通框，仅边框变粗绿，不附加标签
MONSTER_BOX_ANNOTATOR = sv.RoundBoxAnnotator(
    color=MONSTER_BOX_COLOR, thickness=MONSTER_BOX_THICKNESS, color_lookup=sv.ColorLookup.CLASS, roundness=0.28,
)
ATTACK_BOX_ANNOTATOR = sv.RoundBoxAnnotator(
    color=ATTACK_HINT_COLOR, thickness=ATTACK_HINT_THICKNESS, color_lookup=sv.ColorLookup.CLASS, roundness=0.28,
)
MONSTER_LABEL_ANNOTATOR = sv.LabelAnnotator(
    color=MONSTER_BOX_COLOR, color_lookup=sv.ColorLookup.CLASS, text_color=sv.Color.WHITE,
    text_scale=0.5, text_thickness=1, text_padding=3, text_position=sv.Position.TOP_LEFT, text_offset=(0, -2),
    border_radius=4, smart_position=True,
)


def _monster_item_map(detections, score_items, anchor, world, nav_cfg: NavigatorConfig) -> dict[int, ScoreItem]:
    """把最近一拍原始单列表 monster ScoreItem 一一匹配到当前帧怪物框，返回 {detections下标: ScoreItem}。

    没有 track_id：按“得分项记录的目标世界脚底 -> 当前 anchor/world 投影到屏幕脚底”与当前怪框脚底最近且唯一匹配；
    决策拍当帧偏差为 0；拍间目标轻微移动在容差内仍跟随；新出现/离开的框没有可靠得分项就不标，等下一拍刷新。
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
            items.append((sx, sy, it))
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
        for j, (sx, sy, item) in enumerate(items):
            dist = math.hypot(sx - fx, sy - fy)
            if dist <= float(SCORE_MATCH_TOL_PX) + 1e-9:
                pairs.append((dist, idx, j, item))
    # 全局最近优先、一框一项/一项一框，避免两只怪相近时重复贴同一个分数。
    pairs.sort(key=lambda p: (p[0], p[1], p[2]))
    used_boxes: set[int] = set()
    used_items: set[int] = set()
    out: dict[int, ScoreItem] = {}
    for _dist, idx, j, item in pairs:
        if idx in used_boxes or j in used_items:
            continue
        used_boxes.add(idx)
        used_items.add(j)
        out[idx] = item
    return out


def _monster_score_map(detections, score_items, anchor, world, nav_cfg: NavigatorConfig) -> dict[int, float]:
    """兼容接口：只取每只已匹配怪物框的 Utility 总分 {detections下标: score}。"""
    return {idx: float(item.score) for idx, item in _monster_item_map(detections, score_items, anchor, world, nav_cfg).items()}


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
# 平台框背景色只用于两种诊断角色；其它平台保持原黑底白字不变。
# BGR：深绿=访问分最高平台，深黄=当前所在平台（当前优先）。
PLATFORM_DEFAULT_BG_BGR = PLATFORM_LABEL_BG_BGR
PLATFORM_BEST_BG_BGR = (0, 100, 0)       # 深绿 RGB(0,100,0)
PLATFORM_CURRENT_BG_BGR = (0, 128, 128)  # 深黄/橄榄黄 RGB(128,128,0)
# 冷却/封锁诊断：只加红色边框+剩余秒数，不改原有背景角色色。
COOLDOWN_BORDER_BGR = (0, 0, 255)        # 纯红 RGB(255,0,0)
COOLDOWN_BORDER_BGRA = (0, 0, 255, 255)
COOLDOWN_BORDER_THICKNESS = 2
ROPE_COOLDOWN_BOX_HALF_WIDTH_PX = 9
ROPE_COOLDOWN_BOX_PAD_Y_PX = 4


def _make_text_panel(text: str, color_bgr, scale: float, thickness: int = 1,
                     pad_x: int = 4, pad_y: int = 2, bg_bgr=(34, 24, 16),
                     border_bgr=None, border_thickness: int = COOLDOWN_BORDER_THICKNESS) -> np.ndarray:
    (tw, th), baseline = cv2.getTextSize(text, FONT_FACE, scale, thickness)
    panel = np.full((th + baseline + pad_y * 2, tw + pad_x * 2, 3), bg_bgr, dtype=np.uint8)
    cv2.putText(panel, text, (pad_x, pad_y + th), FONT_FACE, scale, color_bgr, thickness, cv2.LINE_AA)
    if border_bgr is not None and int(border_thickness) > 0:
        ph, pw = panel.shape[:2]
        if pw > 0 and ph > 0:
            cv2.rectangle(panel, (0, 0), (pw - 1, ph - 1), border_bgr, int(border_thickness), cv2.LINE_8)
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


def _platform_explore_scores(score_items) -> dict[str, float]:
    """从原始单列表 ScoreItem 提取各平台的访问/探索分（kind=patrol_platform）；只读诊断，不参与决策。"""
    out: dict[str, float] = {}
    for it in score_items or ():
        if getattr(it, "kind", None) != "patrol_platform":
            continue
        pid = getattr(it, "target_platform_id", None)
        if pid is None or str(pid) == "":
            continue
        try:
            score = float(getattr(it, "score"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue
        key = str(pid)
        if key not in out or score > out[key]:
            out[key] = score
    return out


def _format_remaining_seconds(seconds: float) -> int:
    """冷却剩余时间显示为向上取整秒数；仍生效的冷却最少显示1s，不显示0s。"""
    value = float(seconds)
    if not math.isfinite(value) or value <= 0.0:
        return 0
    return max(1, int(math.ceil(value - 1e-6)))


def _format_platform_label(platform_id, explore_score: float | None = None, block_seconds: float | None = None) -> str:
    """平台标签：p3 -> PLAT #P3；其它 id 原样显示为 PLAT #<id>。有访问分时追加 ` · 整数分`（四舍五入）。
    该平台是仍生效的 mark_blocked 路线的目标时再追加 ` · BLOCK Ns`（剩余秒数向上取整）。"""
    pid = str(platform_id)
    digits = pid[1:] if pid[:1].lower() == "p" else ""
    base = f"PLAT #P{digits}" if digits.isdigit() else f"PLAT #{pid}"
    if explore_score is not None:
        try:
            value = float(explore_score)
        except (TypeError, ValueError):
            value = float("nan")
        if math.isfinite(value):
            rounded = int(math.floor(value + 0.5)) if value >= 0.0 else -int(math.floor(-value + 0.5))   # 四舍五入(半值远离0)
            if rounded == 0:
                rounded = 0
            base = f"{base} · {rounded}"
    if block_seconds is not None:
        try:
            remain = float(block_seconds)
        except (TypeError, ValueError):
            remain = float("nan")
        secs = _format_remaining_seconds(remain)
        if secs > 0:
            base = f"{base} · BLOCK {secs}s"
    return base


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


def _platform_panel_bg_bgr(platform_id, current_platform_id, explore_scores: dict[str, float]):
    """平台框背景色：当前平台深黄（优先）；否则访问分最高平台深绿；其它保持原黑底。"""
    pid = str(platform_id)
    if current_platform_id is not None and pid == str(current_platform_id):
        return PLATFORM_CURRENT_BG_BGR
    if explore_scores:
        best = max(float(v) for v in explore_scores.values())
        score = explore_scores.get(pid)
        if score is not None and abs(float(score) - best) <= 1e-9:
            return PLATFORM_BEST_BG_BGR
    return PLATFORM_DEFAULT_BG_BGR


def _platform_block_seconds(navigator, now: float | None) -> dict[str, float]:
    """只读读取 planner 当前生效的 mark_blocked：返回 {目标平台id: 最长剩余秒数}。
    一条封锁边 (src,dst,kind) 标在它想去的目标平台框上；同一目标多条封锁取最长剩余时间。"""
    if now is None:
        return {}
    planner = getattr(navigator, "planner", None)
    getter = getattr(planner, "active_blocks", None)
    if not callable(getter):
        return {}
    try:
        now_f = float(now)
        if not math.isfinite(now_f):
            return {}
        active = getter(now_f)
    except (TypeError, ValueError, AttributeError):
        return {}
    out: dict[str, float] = {}
    for key, remain in (active or {}).items():
        try:
            dst = str(key[1])
            rem = float(remain)
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if not math.isfinite(rem) or rem <= 0.0:
            continue
        if dst not in out or rem > out[dst]:
            out[dst] = rem
    return out


def _rope_cooldown_seconds(navigator, now: float | None) -> dict[str, float]:
    """只读读取 planner 当前生效的绳子冷却：{rope_id: 剩余秒数}。"""
    if now is None:
        return {}
    planner = getattr(navigator, "planner", None)
    getter = getattr(planner, "active_rope_cooldowns", None)
    if not callable(getter):
        return {}
    try:
        now_f = float(now)
        if not math.isfinite(now_f):
            return {}
        active = getter(now_f)
    except (TypeError, ValueError, AttributeError):
        return {}
    out: dict[str, float] = {}
    for rid, remain in (active or {}).items():
        try:
            rem = float(remain)
        except (TypeError, ValueError):
            continue
        if math.isfinite(rem) and rem > 0.0:
            out[str(rid)] = rem
    return out


def _rope_cooldown_label(rope_id, seconds: float) -> str:
    return f"ROPE {rope_id} COOL {_format_remaining_seconds(seconds)}s"


def _draw_platform_labels(layer: np.ndarray, navigator: Navigator, anchor, world, score_items=None,
                          now: float | None = None) -> None:
    """在叠加层绘制可见平台标签（黑底白字，定位在平台可见部分水平中点）；score_items 中该平台的
    patrol_platform 原始分追加为 ` · 整数`，没有访问项（当前/已访问/被可见怪覆盖/不可达）则显示 ` · -`。
    背景诊断：当前平台深黄>访问分最高平台深绿>其它原黑底；文字白。
    若 now 给出且该平台是 planner 中仍生效的 mark_blocked 目标：面板保持原背景色，外圈加红框并追加 ` · BLOCK Ns`。只读呈现。"""
    h, w = layer.shape[:2]
    explore_scores = _platform_explore_scores(score_items)
    blocked_seconds = _platform_block_seconds(navigator, now)
    current = getattr(navigator, "current_platform", None)
    current_pid = None if current is None else str(current.id)
    for pid, sx, sy in _visible_platform_centers(getattr(navigator, "platforms", ()), navigator.cfg, anchor, world, w, h):
        pid_key = str(pid)
        score = explore_scores.get(pid_key)
        block_s = blocked_seconds.get(pid_key)
        if score is not None:
            text = _format_platform_label(pid, score, block_seconds=block_s)
        else:
            text = f"{_format_platform_label(pid)} · -"
            if block_s is not None:
                text = f"{text} · BLOCK {_format_remaining_seconds(block_s)}s"
        bg = _platform_panel_bg_bgr(pid, current_pid, explore_scores)
        panel = _make_text_panel(text, PLATFORM_LABEL_TEXT_BGR, PLATFORM_LABEL_FONT_SCALE,
                                 thickness=PLATFORM_LABEL_FONT_THICKNESS,
                                 pad_x=PLATFORM_LABEL_PAD_X, pad_y=PLATFORM_LABEL_PAD_Y,
                                 bg_bgr=bg,
                                 border_bgr=COOLDOWN_BORDER_BGR if block_s is not None else None)
        ph, pw = panel.shape[:2]
        x = int(round(sx - pw / 2.0))
        y = int(round(sy - ph / 2.0))
        x = max(0, min(x, w - pw))
        y = max(0, min(y, h - ph))
        _paste_opaque_panel(layer, panel, x, y)


def _draw_rope_cooldowns(layer: np.ndarray, navigator: Navigator, anchor, world, now: float | None = None) -> None:
    """给 planner 中仍在冷却的绳子画红色竖长框并标 `ROPE <id> COOL Ns`；未冷却/过期绳子不画。只读呈现。"""
    cooldowns = _rope_cooldown_seconds(navigator, now)
    if not cooldowns or anchor is None or world is None:
        return
    h, w = layer.shape[:2]
    nav_cfg = getattr(navigator, "cfg", None)
    if nav_cfg is None:
        return
    for rope in getattr(navigator, "ropes", ()) or ():
        rid = str(getattr(rope, "id", ""))
        remain = cooldowns.get(rid)
        if remain is None or remain <= 0.0:
            continue
        try:
            sx, sy_top = _world_to_screen(float(rope.x), float(rope.top_y), anchor, world, nav_cfg)
            _sx, sy_bottom = _world_to_screen(float(rope.x), float(rope.bottom_y), anchor, world, nav_cfg)
        except (TypeError, ValueError, AttributeError, IndexError):
            continue
        if not all(math.isfinite(v) for v in (sx, sy_top, sy_bottom)):
            continue
        y_hi, y_lo = min(sy_top, sy_bottom), max(sy_top, sy_bottom)
        x1, x2 = sx - ROPE_COOLDOWN_BOX_HALF_WIDTH_PX, sx + ROPE_COOLDOWN_BOX_HALF_WIDTH_PX
        y1, y2 = y_hi - ROPE_COOLDOWN_BOX_PAD_Y_PX, y_lo + ROPE_COOLDOWN_BOX_PAD_Y_PX
        if x2 < 0.0 or x1 > w - 1 or y2 < 0.0 or y1 > h - 1:
            continue
        bx1, by1, bx2, by2 = _clamp_box(x1, y1, x2, y2, w, h)
        if bx2 <= bx1 or by2 <= by1:
            continue
        cv2.rectangle(layer, (bx1, by1), (bx2, by2), COOLDOWN_BORDER_BGRA, COOLDOWN_BORDER_THICKNESS, cv2.LINE_8)
        label = _rope_cooldown_label(rid, remain)
        tx = max(2, min(bx1, w - 150))
        ty = by1 - 6 if by1 >= 18 else min(h - 4, by2 + 16)
        _put_label(layer, label, tx, ty, COOLDOWN_BORDER_BGRA)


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
                         attack_hint: tuple[int, float] | None = None,
                         route_arrow: bool = False,
                         attack_distance_scores: dict[int, float] | None = None) -> np.ndarray:
    """生成透明叠加层 BGRA；画无 ID 检测框/玩家锚点/原始血条像素框/寻怪路线/怪物分数/攻击提示。

    怪物圆角框与标签由 supervision 绘制。正常标签只有三个数：`置信度 · Utility总分 · 攻击距离分`
    （各保留2/1/1位小数，中间为 U+00B7）；置信度缺失时省略第一项，缺攻击距离分时省略第三项。
    attack_distance_scores={detections下标: 攻击距离成本}，即 ScoreItem.walk_cost（同平台=|dx|，跨平台=路网+落点后步行成本）；
    它只是 Utility总分里的距离成本项，不需要新增模型字段，也不参与任何决策。
    attack_hint=(当前帧怪框下标, 分数) 时只把该怪边框改成粗亮绿框，不添加任何额外文字；与 route_screen 互斥由调用方保证。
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
    if route_arrow and route_screen:
        # 巡逻路线终点箭头：沿实际路线最后一段的推进方向画，左右折返/向下探索一眼可见。
        prev = last = None
        last_kind = "WALK"
        for kind, pts in route_screen or ():
            for pt in pts or ():
                p = (int(pt[0]), int(pt[1]))
                if last is None:
                    last = p
                elif p != last:
                    prev, last, last_kind = last, p, str(kind)
        if prev is not None and last is not None and prev != last:
            cv2.arrowedLine(layer, prev, last, ROUTE_COLORS.get(last_kind, ROUTE_WALK_COLOR), 2, cv2.LINE_AA, tipLength=0.28)
    if route_label:
        sp = None
        for _kind, pts in route_screen or ():
            if pts:
                sp = pts[0]
                break
        if sp is not None:
            _put_label(layer, route_label, int(sp[0]) + 8, int(sp[1]) - 12, ROUTE_WALK_COLOR)
    # 1) 模型只提供怪物框；怪物框/标签交给 supervision（当前帧原生框 -> sv.Detections，无 tracker/ID）。
    #    绳只来自地图数据，由路线/决策层绘制，不在模型检测结果里画。
    # orig_indices 保存“有效怪物行 -> 原始 detections 下标”的映射，分数/ATTACK 目标仍按原始检测下标关联。
    orig_indices: list[int] = []
    monster_rows: list[tuple[float, float, float, float]] = []
    monster_confs: list[float] = []
    for det_idx, det in enumerate(detections or ()):
        if str(getattr(det, "cls_name", "")) != "monster":
            continue
        try:
            x1, y1, x2, y2 = _clamp_box(det.x1, det.y1, det.x2, det.y2, width, height)
        except (TypeError, ValueError):
            continue
        if x2 > x1 and y2 > y1:
            monster_rows.append((float(x1), float(y1), float(x2), float(y2)))
            orig_indices.append(det_idx)
            try:
                conf = float(det.conf)
            except (AttributeError, TypeError, ValueError):
                conf = float("nan")
            monster_confs.append(conf)
    attack_idx = None
    attack_score = None
    if attack_hint is not None:
        try:
            candidate_idx, candidate_score = int(attack_hint[0]), float(attack_hint[1])
            if math.isfinite(candidate_score):
                attack_idx, attack_score = candidate_idx, candidate_score
        except (TypeError, ValueError, IndexError):
            attack_idx, attack_score = None, None
    if monster_rows:
        n = len(monster_rows)
        all_dets = sv.Detections(xyxy=np.asarray(monster_rows, dtype=np.float32), class_id=np.zeros(n, dtype=np.int64))
        score_dets_xy: list[tuple[float, float, float, float]] = []
        score_labels: list[str] = []
        if monster_scores is not None:
            for row, det_idx in enumerate(orig_indices):
                if det_idx not in monster_scores:
                    continue
                try:
                    score = float(monster_scores[det_idx])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(score):
                    score_dets_xy.append(monster_rows[row])
                    conf = monster_confs[row]
                    # 精简为三个数：置信度(2位) · UtilityAI总分(1位) · 攻击距离分(1位,实际为walk_cost距离成本)；缺失项省略。
                    parts = [f"{conf:.2f}"] if math.isfinite(conf) else []
                    parts.append(f"{score:.1f}")
                    distance_cost = (attack_distance_scores or {}).get(det_idx)
                    if distance_cost is not None:
                        try:
                            distance_value = float(distance_cost)
                        except (TypeError, ValueError):
                            distance_value = float("nan")
                        if math.isfinite(distance_value):
                            parts.append(f"{distance_value:.1f}")
                    score_labels.append(" · ".join(parts))
        score_dets = (sv.Detections(xyxy=np.asarray(score_dets_xy, dtype=np.float32), class_id=np.zeros(len(score_dets_xy), dtype=np.int64))
                      if score_dets_xy else None)
        target_row = None
        if attack_idx is not None and attack_score is not None and attack_idx in orig_indices:
            target_row = orig_indices.index(attack_idx)
        target_dets = (sv.Detections(xyxy=np.asarray([monster_rows[target_row]], dtype=np.float32), class_id=np.zeros(1, dtype=np.int64))
                       if target_row is not None else None)

        # supervision 0.34 支持四通道 BGRA 原地绘制：颜色正确且只把落笔像素 alpha 置 255，其余保持透明。
        # 直接画在透明叠加层上，不再复制整帧 BGR/做整帧 diff（那会让 1366x768 的叠加层额外花 ~20ms/帧）。
        # 普通怪统一珊瑚红圆角框；ATTACK 目标随后覆盖为更粗亮绿圆角框。
        MONSTER_BOX_ANNOTATOR.annotate(scene=layer, detections=all_dets)
        if target_dets is not None:
            ATTACK_BOX_ANNOTATOR.annotate(scene=layer, detections=target_dets)
        if score_dets is not None:
            # 所有有分数的怪（包括 ATTACK 目标）统一显示“置信度 · UtilityAI总分 · 攻击距离分”；ATTACK 仍只改变边框粗细/颜色。
            MONSTER_LABEL_ANNOTATOR.annotate(scene=layer, detections=score_dets, labels=score_labels)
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


FIGHT_MATCH_TOL_PX = 24.0       # FightIntent 来自 main 当前帧实际目标，预测脚底与怪框脚底应几乎重合；仅防浮点舍入


def _match_fight_detection(detections, fight, anchor, nav_cfg: NavigatorConfig) -> int | None:
    """把 main 实际通过执行层复核的 FightIntent 对回当前帧怪框下标（无 ID）。

    FightIntent.dx_px/dy_px 是执行层当帧选中的怪脚底相对玩家脚底(anchor + feet_offset)的偏移，
    因此直接预测目标屏幕脚底，取最近且在很小容差内的怪物框；不再用原始高分列表猜目标。
    """
    if fight is None or anchor is None or str(getattr(fight, "action", "")) != "attack":
        return None
    try:
        ax, ay = float(anchor[0]), float(anchor[1])
        px = ax + float(fight.dx_px)
        py = ay + float(nav_cfg.feet_offset_y_px) + float(fight.dy_px)
    except (TypeError, ValueError, IndexError, AttributeError):
        return None
    if not all(math.isfinite(v) for v in (ax, ay, px, py)):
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
        dist = math.hypot(px - fx, py - fy)
        if dist <= FIGHT_MATCH_TOL_PX + 1e-9 and (best is None or (dist, idx) < best):
            best = (dist, idx)
    return None if best is None else best[1]


class LiveOverlayPresenter:
    """main.py --overlay 的只读呈现器：同一帧真实感知 + 真实网格 + 已提交决策/执行器状态。

    两种信息故意分工：
      * 每个怪的 `置信度 · 分数` 取当前帧检测置信度 + main decider 最近一拍实际算出的原始分，用于解释“为何想换目标”；
      * 粗绿 ATTACK 边框/SEEK/EXEC/PATROL 路线取 main 已提交且执行器当前真正执行的动作。
    空中/绳上不能抢占时锁存原换层目标；若决策已经改投别的动作，标签改为 EXEC（正在收尾旧宏，不冒充当前愿望）。
    仅缓存诊断用宏目标，不参与任何决策/执行。
    """

    def __init__(self) -> None:
        self._macro_target_id: str | None = None
        self._macro_item: ScoreItem | None = None
        self._macro_kind: str | None = None
        self._last_route_mode: str | None = None

    def reset(self) -> None:
        """暂停/失焦/切图/恢复或离开宏时丢弃诊断用宏目标锁存。"""
        self._macro_target_id = None
        self._macro_item = None
        self._macro_kind = None

    @property
    def latched_macro_target_id(self) -> str | None:
        return self._macro_target_id

    @property
    def latched_macro_kind(self) -> str | None:
        return self._macro_kind

    @property
    def last_route_mode(self) -> str | None:
        """最近一次 _compute_action 选中的提示语义：attack/seek/exec/patrol_local/patrol_transition/none。"""
        return self._last_route_mode

    def _macro_item_for_current_transition(self, navigator: Navigator, decision):
        if not bool(getattr(navigator, "macro_active", False)):
            self.reset()
            return None
        final_id = getattr(navigator, "executing_transition_target_id", None)
        if final_id is None:
            self.reset()
            return None
        final_id = str(final_id)
        if self._macro_target_id != final_id:
            self._macro_target_id = final_id
            self._macro_item = None
            self._macro_kind = None
        if self._macro_item is None and decision is not None and decision.intent == INTENT_TRANSITION \
                and decision.target_platform_id is not None and str(decision.target_platform_id) == final_id:
            if getattr(decision, "winner_kind", None) == "monster":
                cand = chosen_monster_item(decision)
                if cand is not None:
                    self._macro_item, self._macro_kind = cand, "monster"
            elif getattr(decision, "winner_kind", None) == "patrol_platform":
                cand = chosen_patrol_item(decision)
                if cand is not None:
                    self._macro_item, self._macro_kind = cand, "patrol"
        return self._macro_item

    def _route_from_item(self, navigator: Navigator, item: ScoreItem | None, *, player_center, world, now: float,
                         nav_cfg: NavigatorConfig):
        if item is None or player_center is None or world is None:
            return None, ()
        cur = navigator.current_platform
        if cur is None or str(cur.id) == "__temp__":
            return None, ()
        route = build_route_preview(navigator.planner, cur, world, item, float(now), nav_cfg)
        if route is None:
            return None, ()
        screen = project_route(route, player_center, world, nav_cfg)
        if not screen:
            return None, ()
        return route, screen

    @staticmethod
    def _transition_label(route: RoutePreview, prefix: str) -> str:
        return (f"{prefix} -> {route.target_platform_id} score={route.target_score:.1f} "
                f"cost={route.total_cost_px:.1f}px hops={route.hops}"
                + (" (same platform)" if route.same_platform else ""))

    def _compute_action(self, *, navigator, step, detections, player_center, world, nav_cfg: NavigatorConfig, now: float):
        """返回 (attack_hint, route_preview, route_screen, route_label)；只读，便于离线验证真实行动语义。"""
        decision = getattr(step, "decision", None) if step is not None else None
        attack_hint = None
        route = None
        route_screen: tuple = ()
        route_label = None
        self._last_route_mode = "none"
        current = navigator.current_platform
        current_id = None if current is None else str(current.id)
        if bool(getattr(navigator, "macro_active", False)):
            item = self._macro_item_for_current_transition(navigator, decision)
            route, route_screen = self._route_from_item(navigator, item, player_center=player_center, world=world,
                                                       now=now, nav_cfg=nav_cfg)
            if route is not None:
                if self._macro_kind == "patrol":
                    self._last_route_mode = "patrol_transition"
                    route_label = self._transition_label(route, "PATROL")
                else:
                    # 决策仍是同一怪目标 -> SEEK（当前愿望）；已改投别的目标/巡逻但不可抢占 -> EXEC（正在收尾旧宏）。
                    same_wish = (decision is not None and getattr(decision, "winner_kind", None) == "monster"
                                 and decision.intent == INTENT_TRANSITION and decision.target_platform_id is not None
                                 and str(decision.target_platform_id) == str(route.target_platform_id))
                    if same_wish:
                        self._last_route_mode = "seek"
                        route_label = self._transition_label(route, "SEEK")
                    else:
                        self._last_route_mode = "exec"
                        route_label = self._transition_label(route, "EXEC")
            return attack_hint, route, route_screen, route_label

        self.reset()
        fight = getattr(step, "fight", None) if step is not None else None
        if fight is not None and getattr(fight, "action", None) == "attack":
            hit_idx = _match_fight_detection(detections, fight, player_center, nav_cfg)
            if hit_idx is not None:
                attack_hint = (hit_idx, float(fight.score))
                self._last_route_mode = "attack"
            return attack_hint, None, (), None

        chosen = chosen_monster_item(decision)
        if chosen is not None and decision.intent in (INTENT_MOVE, INTENT_TRANSITION):
            if decision.intent == INTENT_TRANSITION and current_id is not None and str(decision.target_platform_id) == current_id:
                chosen = None      # 已在该平台，执行器不会继续换层，等下一拍真实决策
            route, route_screen = self._route_from_item(navigator, chosen, player_center=player_center, world=world,
                                                       now=now, nav_cfg=nav_cfg)
            if route is not None:
                self._last_route_mode = "seek"
                route_label = self._transition_label(route, "SEEK")
            return attack_hint, route, route_screen, route_label

        # 本层 PATROL：用执行器实际保持键方向（含到边反向），沿真实平台坡面画到折返点。
        if decision is not None and decision.intent == INTENT_PATROL and current is not None and current_id != "__temp__" and world is not None:
            direction = getattr(navigator, "patrol_direction", None) or decision.direction
            if direction in ("left", "right"):
                route = build_patrol_route_preview(navigator.planner, current, world, direction, nav_cfg)
                if route is not None:
                    route_screen = project_route(route, player_center, world, nav_cfg)
                    if route_screen:
                        self._last_route_mode = "patrol_local"
                        route_label = f"PATROL {current_id} -> {str(direction).upper()}"
                        return attack_hint, route, route_screen, route_label

        # 跨平台巡逻探索：patrol_platform 不是怪，不伪造怪坐标/怪分数；画可到达目标平台的真实换层路线。
        patrol_item = chosen_patrol_item(decision)
        if patrol_item is not None:
            route, route_screen = self._route_from_item(navigator, patrol_item, player_center=player_center, world=world,
                                                       now=now, nav_cfg=nav_cfg)
            if route is not None:
                self._last_route_mode = "patrol_transition"
                route_label = self._transition_label(route, "PATROL")
        return attack_hint, route, route_screen, route_label

    def render(self, *, width: int, height: int, detections, player_center, world, bars=(),
               navigator: Navigator, step, nav_cfg: NavigatorConfig, now: float) -> np.ndarray:
        """生成 main 当前帧的 BGRA 叠加层。纯只读；任何异常由调用方作为诊断附件故障隔离。"""
        score_items = tuple(getattr(navigator.decider, "last_items", ()) or ())
        item_by_det = _monster_item_map(detections, score_items, player_center, world, nav_cfg)
        monster_scores = {idx: float(item.score) for idx, item in item_by_det.items()}
        # 攻击距离分 = 该怪计分时实际扣除的距离成本 walk_cost（不是新模型分，更不是 Utility 总分）。
        attack_distance_scores = {
            idx: float(item.walk_cost) for idx, item in item_by_det.items()
            if getattr(item, "walk_cost", None) is not None and math.isfinite(float(item.walk_cost))
        }
        attack_hint, _route, route_screen, route_label = self._compute_action(
            navigator=navigator, step=step, detections=detections, player_center=player_center,
            world=world, nav_cfg=nav_cfg, now=now,
        )
        layer = render_overlay_layer(int(width), int(height), detections, player_center, bars,
                                     route_screen=route_screen, route_label=route_label,
                                     monster_scores=monster_scores, attack_hint=attack_hint,
                                     route_arrow=bool(route_label and route_label.startswith("PATROL")),
                                     attack_distance_scores=attack_distance_scores)
        _draw_platform_labels(layer, navigator, player_center, world, score_items=score_items, now=now)
        _draw_rope_cooldowns(layer, navigator, player_center, world, now=now)
        return layer
