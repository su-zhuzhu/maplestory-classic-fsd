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


def build_route_preview(planner: TravelPlanner, current_platform: Platform | None, world: WorldPos | None,
                        item: ScoreItem | None, now: float, cfg: NavigatorConfig) -> RoutePreview | None:
    """为当前原始最高分怪生成世界坐标路线示意；无世界坐标/无路网路线/非怪项返回 None。"""
    if item is None or item.kind != "monster" or world is None or current_platform is None:
        return None
    if item.target_world_x is None or item.target_world_y is None:
        return None
    wx, wy = float(world.x), float(world.y)
    twx, twy = float(item.target_world_x), float(item.target_world_y)
    px_x, px_y = float(cfg.px_per_mm_x), float(cfg.px_per_mm_y)
    weight = float(cfg.walk_cost_px_per_px)
    goal = planner.by_id.get(str(item.target_platform_id))
    if goal is None:
        goal = current_platform if str(item.target_platform_id) == str(current_platform.id) else None
    if goal is None:
        return None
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
