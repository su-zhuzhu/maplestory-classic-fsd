# -*- coding: utf-8 -*-
"""route_preview.py —— 只读路线示意：把“当前玩家脚底 -> 最高分目标怪脚下”的可到达路线展开成世界坐标折线。

仅用于 debug 人工审核，不参与决策/执行/学习，也不产生任何 ID：
  * 同平台：沿当前平台 y_at(x) 曲线从玩家世界脚底画到目标怪世界脚下（WALK）。
  * 异平台：复用 TravelPlanner.plan 的换层 steps（与实际执行同一路网/代价/失败封锁），
       - 每跳前：在当前平台沿坡面走到绳/起跳点/下跳点（WALK）；
       - JUMP_UP：示意性向上抛物弧（非真实弹道，仅便于阅读）；
       - DROP_DOWN：直线下落示意；
       - CLIMB_UP / CLIMB_DOWN：绳位置竖直线；
       - 落地后：在目标平台沿坡面走到目标怪脚下（WALK）。
  * 总代价与 Utility score 用的可到达距离同口径：planner 路线代价 + 落点后走到目标怪的步行代价。
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .config import NavigatorConfig
from humanlike_control import DIR_LEFT, DIR_RIGHT
from .constants import CLIMB_DOWN, CLIMB_UP, DROP_DOWN, INTENT_ATTACK, INTENT_MOVE, INTENT_TRANSITION, JUMP_UP
from .map_data import Platform
from .observation import Decision, ScoreItem
from .routing import TravelPlanner
from .world import WorldPos

WALK = "WALK"


@dataclass(frozen=True)
class RouteSegment:
    kind: str                                   # WALK / JUMP_UP / DROP_DOWN / CLIMB_UP / CLIMB_DOWN
    src_id: str
    dst_id: str
    points: tuple[tuple[float, float], ...]     # 世界坐标 (mm) 折线；y 向下为正


@dataclass(frozen=True)
class RoutePreview:
    target_platform_id: str
    target_world_x: float
    target_world_y: float
    target_score: float
    total_cost_px: float
    hops: int
    same_platform: bool
    segments: tuple[RouteSegment, ...]


def highest_monster_item(items) -> ScoreItem | None:
    """从单列表原始打分项中取分数最高的可路由目标怪（不做滞回/平台锁筛选，便于 debug 看原始意图）。"""
    best: ScoreItem | None = None
    for it in items or ():
        if it.kind != "monster" or not math.isfinite(float(it.score)):
            continue
        if it.target_world_x is None or it.target_world_y is None:
            continue
        if best is None or (float(it.score), -(it.dx_px or 0.0)) > (float(best.score), -(best.dx_px or 0.0)):
            best = it
    return best


def chosen_monster_item(decision: Decision | None) -> ScoreItem | None:
    """返回预览决策实际选中的目标怪项；仅当意图是当下攻击或去靠近/换层寻该怪时非空。

    无 track_id：从该决策拍的原始单列表中，按 winner_kind/target_platform_id/direction 找实际胜者。
    PATROL、探索空平台的 patrol_platform 或不可达项一律返回 None，避免把“最高原始分怪”误当成当前意图。
    """
    if decision is None or decision.winner_kind != "monster" or decision.target_platform_id is None:
        return None
    if decision.intent not in (INTENT_ATTACK, INTENT_MOVE, INTENT_TRANSITION):
        return None
    pid = str(decision.target_platform_id)
    best: ScoreItem | None = None
    for it in decision.scores or ():
        if it.kind != "monster" or it.target_platform_id is None or str(it.target_platform_id) != pid:
            continue
        if decision.direction is not None and str(it.direction) != str(decision.direction):
            continue
        try:
            score = float(it.score)
            if not math.isfinite(score) or it.target_world_x is None or it.target_world_y is None:
                continue
            float(it.target_world_x); float(it.target_world_y)
        except (TypeError, ValueError):
            continue
        if best is None or score > float(best.score):
            best = it
    return best


def chosen_patrol_item(decision: Decision | None) -> ScoreItem | None:
    """返回已提交跨平台巡逻探索（winner_kind=patrol_platform, intent=TRANSITION）实际选中的平台项。"""
    if decision is None or decision.winner_kind != "patrol_platform" or decision.intent != INTENT_TRANSITION or decision.target_platform_id is None:
        return None
    pid = str(decision.target_platform_id)
    best: ScoreItem | None = None
    for it in decision.scores or ():
        if it.kind != "patrol_platform" or it.target_platform_id is None or str(it.target_platform_id) != pid:
            continue
        if decision.direction is not None and it.direction is not None and str(it.direction) != str(decision.direction):
            continue
        try:
            score = float(it.score)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue
        if best is None or score > float(best.score):
            best = it
    return best


def _surface_points(platform: Platform, x0: float, x1: float) -> tuple[tuple[float, float], ...]:
    """沿平台实际折线面取 x0->x1 的有序采样点；包含区间内真实折线拐点，坡面不画成直线弦。"""
    x0, x1 = float(x0), float(x1)
    lo, hi = (x0, x1) if x0 <= x1 else (x1, x0)
    xs = [lo]
    if platform.points:
        for px, _py in platform.points:
            if lo + 1e-9 < float(px) < hi - 1e-9:
                xs.append(float(px))
    xs.append(hi)
    pts = [(float(x), float(platform.y_at(x))) for x in xs]
    if x1 < x0:
        pts.reverse()
    return tuple(pts)


def _arc_points(p0: tuple[float, float], p1: tuple[float, float], apex_above_y: float, steps: int = 12) -> tuple[tuple[float, float], ...]:
    """二次 Bézier 抛物示意弧：控制点在两点上方 apex_above_y；仅可视化。"""
    x0, y0 = p0
    x1, y1 = p1
    cx, cy = (x0 + x1) / 2.0, min(y0, y1) - float(apex_above_y)
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / float(steps)
        u = 1.0 - t
        pts.append((u * u * x0 + 2.0 * u * t * cx + t * t * x1, u * u * y0 + 2.0 * u * t * cy + t * t * y1))
    return tuple(pts)


def patrol_anchor_x(platform: Platform, ropes, cfg: NavigatorConfig) -> float:
    """巡逻到达目标平台后的默认巡视起点：平台中心；若正压在执行/附着于该平台的绳列禁带内，向最近安全点偏移。"""
    x1, x2 = float(platform.x1), float(platform.x2)
    center = min(max(float(platform.center_x), x1), x2)
    clearance = float(cfg.drop_rope_clearance_mm)
    if clearance <= 0.0:
        return center
    bad = []
    for rope in ropes or ():
        try:
            attached = {str(getattr(rope, "low_platform_id", "") or ""), str(getattr(rope, "high_platform_id", "") or "")}
            if str(platform.id) not in attached:
                continue
            rx = float(getattr(rope, "x", getattr(rope, "mx", float("nan"))))
        except (TypeError, ValueError, AttributeError):
            continue
        if math.isfinite(rx):
            bad.append(rx)
    if not bad or all(abs(center - rx) + 1e-9 >= clearance for rx in bad):
        return center
    candidates = [center]
    for rx in bad:
        candidates.extend((rx - clearance, rx + clearance, x1, x2))
    safe = [min(max(c, x1), x2) for c in candidates]
    safe = [c for c in safe if all(abs(c - rx) + 1e-9 >= clearance for rx in bad)]
    return min(safe, key=lambda c: (abs(c - center), c)) if safe else center


def build_route_preview(planner: TravelPlanner, current_platform: Platform | None, world: WorldPos | None,
                        item: ScoreItem | None, now: float, cfg: NavigatorConfig) -> RoutePreview | None:
    """为目标怪或巡逻探索平台生成世界坐标路线；无世界坐标/无路网路线/其它 kind 返回 None。

    - monster：最后沿目标平台走到怪脚底 target_world_x/y；
    - patrol_platform（探索空平台）：最后走到目标平台的巡逻锚点（中心，避开附着绳列）；
      完全不伪造怪坐标或怪分数，target_score 仍是原始巡逻探索分。
    """
    if item is None or item.kind not in ("monster", "patrol_platform") or world is None or current_platform is None:
        return None
    wx, wy = float(world.x), float(world.y)
    if item.kind == "patrol_platform":
        goal = planner.by_id.get(str(item.target_platform_id))
        if goal is None:
            return None
        twx = patrol_anchor_x(goal, planner.ropes.values(), cfg)
        twy = float(goal.y_at(twx))
    else:
        if item.target_world_x is None or item.target_world_y is None:
            return None
        twx, twy = float(item.target_world_x), float(item.target_world_y)
        goal = planner.by_id.get(str(item.target_platform_id))
        if goal is None:
            goal = current_platform if str(item.target_platform_id) == str(current_platform.id) else None
        if goal is None:
            return None
    px_x, px_y = float(cfg.px_per_mm_x), float(cfg.px_per_mm_y)
    weight = float(cfg.walk_cost_px_per_px)
    segments: list[RouteSegment] = []

    if str(goal.id) == str(current_platform.id):
        pts = _surface_points(goal, wx, twx)
        if len(pts) == 1:
            # 同 x 原地：保留一个点，debug 画成圆点
            pass
        segments.append(RouteSegment(WALK, str(goal.id), str(goal.id), pts))
        total_cost = abs(twx - wx) * px_x * weight
        return RoutePreview(str(goal.id), twx, twy, float(item.score), float(total_cost), 0, True, tuple(segments))

    plan = planner.plan(current_platform, wx, goal, now)
    if plan is None or not plan.steps:
        return None
    cur_x = wx
    for step in plan.steps:
        src = planner.by_id.get(str(step.src_id))
        dst = planner.by_id.get(str(step.dst_id))
        if src is None or dst is None:
            return None
        if step.kind == JUMP_UP:
            action_x = float(step.point_x if step.point_x is not None else cur_x)
        elif step.kind == DROP_DOWN:
            action_x = float(step.point_x if step.point_x is not None else cur_x)
        elif step.kind in (CLIMB_UP, CLIMB_DOWN):
            action_x = float(step.rope_x if step.rope_x is not None else (step.point_x if step.point_x is not None else cur_x))
        else:
            return None
        # 1) 当前平台走到动作点
        if abs(action_x - cur_x) > 1e-9:
            segments.append(RouteSegment(WALK, str(src.id), str(src.id), _surface_points(src, cur_x, action_x)))
        else:
            segments.append(RouteSegment(WALK, str(src.id), str(src.id), ((cur_x, float(src.y_at(cur_x))),)))
        start_w = (action_x, float(src.y_at(action_x)))
        land_x = float(step.landing_x)
        end_w = (land_x, float(dst.y_at(land_x)))
        if step.kind == JUMP_UP:
            apex_mm = max(0.5, float(cfg.jump_max_height_px) / px_y * 0.80)
            pts = _arc_points(start_w, end_w, apex_mm)
            segments.append(RouteSegment(JUMP_UP, str(src.id), str(dst.id), pts))
        elif step.kind == DROP_DOWN:
            segments.append(RouteSegment(DROP_DOWN, str(src.id), str(dst.id), (start_w, end_w)))
        else:
            # 绳子竖直线：从源平台高度到目标平台高度（世界 x 固定为绳心）
            rope_x = action_x
            y_start = float(src.y_at(rope_x))
            y_end = float(dst.y_at(rope_x))
            if abs(y_end - y_start) <= 1e-9:
                y_end = float(dst.y_at(land_x))
            segments.append(RouteSegment(step.kind, str(src.id), str(dst.id), ((rope_x, y_start), (rope_x, y_end))))
        cur_x = land_x
    # 3) 落点后在目标平台沿坡面走到目标怪脚下
    if abs(twx - cur_x) > 1e-9:
        segments.append(RouteSegment(WALK, str(goal.id), str(goal.id), _surface_points(goal, cur_x, twx)))
    else:
        segments.append(RouteSegment(WALK, str(goal.id), str(goal.id), ((cur_x, float(goal.y_at(cur_x))),)))
    total_cost = float(plan.cost_px) + abs(twx - cur_x) * px_x * weight
    return RoutePreview(str(goal.id), twx, twy, float(item.score), float(total_cost), len(plan.steps), False, tuple(segments))


def build_patrol_route_preview(planner: TravelPlanner, current_platform: Platform | None, world: WorldPos | None,
                               direction: str | None, cfg: NavigatorConfig) -> RoutePreview | None:
    """调试用只读示意：本层 PATROL 沿真实平台坡面从当前脚底画到当前方向一侧的示意终点。
    注意：生产执行器已改为“视口覆盖看全即原地观察”，此函数不持有覆盖状态，箭头终点仅为旧版边缘示意，不代表执行器会走到那里。"""
    if current_platform is None or world is None or str(current_platform.id) == "__temp__":
        return None
    if direction not in (DIR_LEFT, DIR_RIGHT):
        return None
    cur = current_platform
    wx = float(world.x)
    margin = min(float(cfg.patrol_edge_margin_mm), float(cur.width) * 0.25)
    d = direction
    # 仅按保持键方向绘制示意段，不驱动执行器。
    if wx >= float(cur.x2) - margin - 1e-9:
        d = DIR_LEFT
    elif wx <= float(cur.x1) + margin + 1e-9:
        d = DIR_RIGHT
    target_x = (float(cur.x2) - margin) if d == DIR_RIGHT else (float(cur.x1) + margin)
    target_x = min(max(float(target_x), float(cur.x1)), float(cur.x2))
    target_y = float(cur.y_at(target_x))
    pts = _surface_points(cur, wx, target_x)
    cost = abs(target_x - wx) * float(cfg.px_per_mm_x) * float(cfg.walk_cost_px_per_px)
    seg = RouteSegment(WALK, str(cur.id), str(cur.id), pts)
    return RoutePreview(str(cur.id), target_x, target_y, 0.0, float(cost), 0, True, (seg,))
