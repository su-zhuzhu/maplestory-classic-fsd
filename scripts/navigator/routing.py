# -*- coding: utf-8 -*-
"""routing.py —— 从当前帧玩家位置计算“去某平台需要多少可到达代价”的纯路网工具。

只消费 build_map 持久化的静态有向连通图（jump/drop/rope 边）；没有图时仅同平台可达（由调用方处理）。
每条边代价 = 当前所在平台走到绳/起跳点/下跳点的剩余水平路程（px，含步行权重）
           + 该换层动作的基础代价（配置 px，未标定起点）
           + 跳远后需反向起跳的转身/停顿惩罚。
多步可达用 Dijkstra；只用于决策比较与执行层选择下一跳，不产生 track_id。
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

from humanlike_control import DIR_LEFT, DIR_RIGHT

from .config import NavigatorConfig
from .constants import CLIMB_DOWN, CLIMB_UP, DROP_DOWN, JUMP_UP, _EPS
from .map_data import MapData, Platform, Rope, resolve_rope_attachments


def filter_planner_edges(raw_edges: dict[tuple[str, str], tuple[dict, ...]] | None) -> dict[tuple[str, str], tuple[dict, ...]]:
    """规划器实际消费的边集：同一对有向平台同一种换层方式已有实测边(observed_*)时只留实测选项。

    inferred 边是几何外推（p6->p4 曾因此优先选出向右起跳且更早的伪起跳点，实测记录是向左）。
    跳跃学习候选也从这份过滤后的边集生成，避免给已被淘汰的推断边建臂。
    """
    filtered: dict[tuple[str, str], tuple[dict, ...]] = {}
    for key, options in (raw_edges or {}).items():
        opts = tuple(options)
        observed_kinds = {str(edge.get("kind", "")) for edge in opts
                          if str(edge.get("evidence") or "").startswith("observed")}
        filtered[key] = tuple(edge for edge in opts
                              if str(edge.get("kind", "")) not in observed_kinds
                              or str(edge.get("evidence") or "").startswith("observed"))
    return filtered


@dataclass(frozen=True)
class EdgePlan:
    kind: str
    src_id: str
    dst_id: str
    walk_px: float
    base_px: float
    turn_px: float
    direction: str | None = None       # 瞬态方向提示：走向绳/起跳点或跳跃方向
    jump_direction: str | None = None  # JUMP_UP 真正起跳方向
    rope_id: str | None = None
    rope_x: float | None = None
    point_x: float | None = None       # 起跳/下跳 x（平台世界 mm）
    landing_x: float = 0.0             # 预计落到目标平台的 x（世界 mm，仅用于下一跳估算）
    evidence: str = ""                 # 地图连通边来源：observed_jump/observed_traversal 优先于 inferred

    @property
    def cost_px(self) -> float:
        return float(self.walk_px) + float(self.base_px) + float(self.turn_px)


@dataclass(frozen=True)
class RoutePlan:
    cost_px: float
    steps: tuple[EdgePlan, ...] = ()
    target_platform_id: str | None = None


class TravelPlanner:
    """静态平台图的代价查询/下一跳规划 + 失败路线/绳冷却记忆（仅本次 Navigator 实例）。"""

    def __init__(self, map_data: MapData, cfg: NavigatorConfig, rng=None) -> None:
        self.cfg = cfg
        self.rng = rng
        self.platforms: tuple[Platform, ...] = tuple(map_data.platforms)
        self.by_id: dict[str, Platform] = {str(p.id): p for p in self.platforms}
        self.ropes: dict[str, Rope] = {str(r.id): r for r in map_data.ropes}
        self.rope_ends = resolve_rope_attachments(map_data, cfg)
        raw_edges: dict[tuple[str, str], tuple[dict, ...]] = map_data.connectivity or {}
        # 同一对有向平台、同一种换层方式若已有实测边(observed_*)，只保留实测选项（候选臂同源）。
        self.edges: dict[tuple[str, str], tuple[dict, ...]] = filter_planner_edges(raw_edges)
        self.has_graph = map_data.connectivity is not None
        self._blocked: dict[tuple[str, str, str], float] = {}
        self._rope_blocked: dict[str, float] = {}

    # ------------------------------------------------------------------ 失败记忆
    def mark_blocked(self, src_id: str, dst_id: str, kind: str, now: float) -> None:
        sec = float(self.cfg.failed_transition_cooldown_sec)
        if sec <= 0.0:
            return
        key = (str(src_id), str(dst_id), str(kind))
        until = float(now) + sec
        self._blocked[key] = max(self._blocked.get(key, float("-inf")), until)

    def is_blocked(self, src_id: str, dst_id: str, kind: str, now: float) -> bool:
        return self._blocked.get((str(src_id), str(dst_id), str(kind)), float("-inf")) > float(now) + _EPS

    def cool_rope(self, rope_id: str, now: float) -> float:
        c = self.cfg
        if self.rng is not None:
            cd = float(self.rng.uniform(c.rope_cooldown_min_sec, c.rope_cooldown_max_sec))
        else:
            cd = float(c.rope_cooldown_min_sec)
        until = float(now) + cd
        self._rope_blocked[str(rope_id)] = max(self._rope_blocked.get(str(rope_id), float("-inf")), until)
        return until

    def rope_blocked(self, rope_id: str, now: float) -> bool:
        return self._rope_blocked.get(str(rope_id), float("-inf")) > float(now) + _EPS

    # ------------------------------------------------------------------ 只读冷却查询（叠加层诊断用，不清理/不改写状态）
    def active_blocks(self, now: float) -> dict[tuple[str, str, str], float]:
        """当前仍生效的失败路线封锁：{(src_id, dst_id, kind): 剩余秒数}；过期项不返回。"""
        now = float(now)
        return {key: float(until) - now for key, until in self._blocked.items() if float(until) > now + _EPS}

    def active_rope_cooldowns(self, now: float) -> dict[str, float]:
        """当前仍生效的绳子冷却：{rope_id: 剩余秒数}；过期项不返回。"""
        now = float(now)
        return {rid: float(until) - now for rid, until in self._rope_blocked.items() if float(until) > now + _EPS}

    def _walk(self, dx_mm: float) -> float:
        return abs(float(dx_mm)) * float(self.cfg.px_per_mm_x) * float(self.cfg.walk_cost_px_per_px)

    # ------------------------------------------------------------------ 单边执行方式
    def _options(self, src: Platform, dst: Platform, edge: dict, x: float, now: float) -> list[EdgePlan]:
        c = self.cfg
        kind = str(edge.get("kind", ""))
        if self.is_blocked(src.id, dst.id, kind, now):
            return []
        out: list[EdgePlan] = []
        if kind == JUMP_UP:
            jdir = str(edge.get("direction", DIR_RIGHT))
            for lo, hi in edge.get("takeoff_ranges", ()):
                lo, hi = float(lo), float(hi)
                if x < lo - _EPS:
                    approach, px_x = DIR_RIGHT, lo
                elif x > hi + _EPS:
                    approach, px_x = DIR_LEFT, hi
                else:
                    approach, px_x = None, x
                walk = self._walk(px_x - x)
                reverse = approach is not None and approach != jdir
                turn = float(c.turn_penalty_px) if reverse else 0.0
                land = min(max(float(px_x), float(dst.x1)), float(dst.x2))
                out.append(EdgePlan(kind, str(src.id), str(dst.id), walk, float(c.jump_cost_px), turn,
                                    direction=approach or jdir, jump_direction=jdir, point_x=float(px_x), landing_x=land,
                                    evidence=str(edge.get("evidence") or "")))
        elif kind == DROP_DOWN:
            # 避开附着在源/目标平台上的绳心列：down+jump 落点贴近绳会变成挂绳而非下跳。
            blocked_rope_x = sorted({float(r.x) for rid, r in self.ropes.items()
                                     for ends in (self.rope_ends.get(rid),) if ends is not None
                                     for attached in (ends[0], ends[1]) if attached is not None
                                     and str(attached.id) in (str(src.id), str(dst.id))})
            clearance = float(c.drop_rope_clearance_mm)
            for lo, hi in edge.get("drop_ranges", ()):
                lo, hi = float(lo), float(hi)
                x_drop = self._safe_drop_x(float(x), lo, hi, blocked_rope_x, clearance)
                if x_drop is None:
                    continue
                approach = DIR_RIGHT if x_drop > x + _EPS else (DIR_LEFT if x_drop < x - _EPS else None)
                land = min(max(float(x_drop), float(dst.x1)), float(dst.x2))
                out.append(EdgePlan(kind, str(src.id), str(dst.id), self._walk(x_drop - x), float(c.drop_cost_px), 0.0,
                                    direction=approach, point_x=float(x_drop), landing_x=land,
                                    evidence=str(edge.get("evidence") or "")))
        elif kind in (CLIMB_UP, CLIMB_DOWN):
            base = float(c.climb_up_cost_px if kind == CLIMB_UP else c.climb_down_cost_px)
            for rid in edge.get("rope_ids", ()):
                rope = self.ropes.get(str(rid))
                if rope is None or self.rope_blocked(str(rid), now):
                    continue
                delta = float(rope.x) - x
                approach = DIR_RIGHT if delta > _EPS else (DIR_LEFT if delta < -_EPS else None)
                land = min(max(float(rope.x), float(dst.x1)), float(dst.x2))
                out.append(EdgePlan(kind, str(src.id), str(dst.id), self._walk(delta), base, 0.0,
                                    direction=approach or DIR_RIGHT, rope_id=str(rid), rope_x=float(rope.x),
                                    point_x=float(rope.x), landing_x=land, evidence=str(edge.get("evidence") or "")))
        return out

    @staticmethod
    def _safe_drop_x(x: float, lo: float, hi: float, blocked_rope_x: list[float], clearance: float) -> float | None:
        """在 [lo,hi] 内选离 x 最近且距所有 blocked 绳心 >= clearance 的下跳点；整段都被绳禁带覆盖则返回 None。"""
        if clearance <= 0.0 or not blocked_rope_x:
            return min(max(x, lo), hi)
        candidates: list[float] = []
        base = min(max(x, lo), hi)
        for rx in blocked_rope_x:
            candidates.extend((rx - clearance, rx + clearance, lo, hi, base))
        candidates = [min(max(c, lo), hi) for c in candidates]
        safe = [c for c in candidates if all(abs(c - rx) + 1e-9 >= clearance for rx in blocked_rope_x)]
        if not safe:
            return None
        return min(safe, key=lambda c: (abs(c - x), c))

    # ------------------------------------------------------------------ 路径查询
    def plan(self, cur: Platform | None, wx: float, target: Platform | None, now: float) -> RoutePlan | None:
        if cur is None or target is None:
            return None
        if str(cur.id) == str(target.id):
            return RoutePlan(0.0, (), str(target.id))
        if not self.has_graph or not self.platforms:
            return None
        start_id, goal_id = str(cur.id), str(target.id)
        if start_id not in self.by_id or goal_id not in self.by_id:
            return None
        # Dijkstra：每个平台只保留目前最便宜的一条到达路径与该路径的到达 x（图很小）。
        best: dict[str, tuple[float, float]] = {start_id: (0.0, float(wx))}
        parent: dict[str, tuple[str, EdgePlan]] = {}
        pq: list[tuple[float, str]] = [(0.0, start_id)]
        while pq:
            cost, uid = heapq.heappop(pq)
            if cost > best.get(uid, (float("inf"), 0.0))[0] + 1e-9:
                continue
            if uid == goal_id:
                break
            u = self.by_id.get(uid)
            if u is None:
                continue
            _, ux = best[uid]
            for (sid, did), edges in self.edges.items():
                if sid != uid:
                    continue
                dst = self.by_id.get(did)
                if dst is None:
                    continue
                for edge in edges:
                    for opt in self._options(u, dst, edge, ux, now):
                        nc = cost + opt.cost_px
                        if nc + 1e-9 < best.get(did, (float("inf"), 0.0))[0]:
                            best[did] = (nc, float(opt.landing_x))
                            parent[did] = (uid, opt)
                            heapq.heappush(pq, (nc, did))
        if goal_id not in best:
            return None
        steps: list[EdgePlan] = []
        node = goal_id
        while node != start_id:
            prev, edge = parent[node]
            steps.append(edge)
            node = prev
        steps.reverse()
        return RoutePlan(best[goal_id][0], tuple(steps), goal_id)

    def cost(self, cur: Platform | None, wx: float, target: Platform | None, now: float) -> float:
        if cur is not None and target is not None and str(cur.id) == str(target.id):
            return 0.0
        plan = self.plan(cur, wx, target, now)
        return float("inf") if plan is None else float(plan.cost_px)
