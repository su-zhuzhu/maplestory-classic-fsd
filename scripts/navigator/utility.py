# -*- coding: utf-8 -*-
"""utility.py —— 单一候选列表的 Utility 决策层（纯逻辑；降频调用，不读画面/不发键）。

用户确认的口径：
  * 不再分 Attack 候选池 / Transition 候选池。每个当前帧可见怪是一个瞬态目标项，只有一个 score：
        收益(命中率后验均值 + 不确定性 UCB 折算) - 从当前帧算起的可到达距离成本 - 转身惩罚 + 移动趋势补偿。
    同平台成本=剩余走路距离；异平台默认成本=路网 Dijkstra 求出的到目标平台全部换层+步行代价。
    最高分怪决定意图：任意平台只要同一二维命中包络且不是“可靠坏格”即可原地 ATTACK（跨平台开关可关）；
    同平台但不够 ATTACK -> MOVE_TO 靠近；异平台且不能原地打 -> TRANSITION 沿路线换层。
    目标平台ID始终描述怪物站位/归因；TRANSITION(T)期间T进入可打的近距格时立即原地化ATTACK，不等滞回。
  * 废除注意力框与多帧 track 确认；所有当前帧有效检测框直接入列，没有 track_id/observed。
  * 不设硬平台锁/候选过滤：所有当前帧可见怪都进入同一列表打分；平台 ID 只是动作目标参数。
    目标/方向粘性由连续性加分、切换 margin+confirm 延迟、MOVE 方向最小保持与 ATTACK 授权即时撤销提供。
    在绳上的 ClimbOff 与其他项同一个列表打分，但挑战当前动作时有额外高切换门槛。
  * Patrol 是保底项；同一列表还包含低优先级的平台探索项，使没有可见怪时仍能离开逛完的平台。
  * 降频：由 Navigator 按 decision_period_sec 调用；切换意图/平台需领先 margin 并持续 confirm_sec。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import copy
import math

from humanlike_control import DIR_LEFT, DIR_RIGHT

from hit_rate_grid import HitRateGrid

from .config import NavigatorConfig
from .constants import (
    INTENT_ATTACK, INTENT_CLIMB_OFF, INTENT_MOVE, INTENT_PATROL, INTENT_TRANSITION, TEMP_PLATFORM_ID, _EPS,
)
from .map_data import MapData, Platform, _monster_platform
from .observation import Decision, ScoreItem
from .routing import RoutePlan, TravelPlanner
from .world import WorldPos


@dataclass
class PlatformVisitState:
    """探索记账：踩到不等于有效访问；完成访问后按真实离场时间恢复探索价值。"""
    touched: bool = False
    completed: bool = False
    dwell_sec: float = 0.0
    last_presence_at: float | None = None
    last_left_at: float | None = None


@dataclass(frozen=True)
class MonsterCandidate:
    """当前帧一只怪的瞬态候选（帧内没有持久 ID）。"""
    box: object
    platform_id: str
    dx_px: float          # 怪框中心x - 玩家锚点x
    dy_px: float          # 怪框底边(脚底)y - 玩家脚底y
    platform: Platform | None
    raw_platform_id: str | None = None   # 仅诊断：被规范化合并的原始碎片 id（如 p9 -> canonical p10）
    track_id: int | None = None          # 本次运行内瞬态目标记忆 id；无记忆/旧调用为 None


def box_xyxy(box) -> tuple[float, float, float, float] | None:
    try:
        x1, y1, x2, y2 = float(box.x1), float(box.y1), float(box.x2), float(box.y2)
    except (AttributeError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def classify_monsters(monsters, *, anchor: tuple[float, float] | None, world: WorldPos | None,
                      current_platform: Platform | None, platforms: tuple[Platform, ...],
                      cfg: NavigatorConfig, raw_platforms: tuple[Platform, ...] | None = None,
                      platform_aliases: dict[str, str] | None = None,
                      track_ids: dict[int, int] | None = None) -> list[MonsterCandidate]:
    """把当前帧怪框归属到平台并算脚底相对偏移；无 map/世界坐标时全部暂属当前临时平台。

    track_ids 仅把短时目标记忆给当前帧确认框的瞬态 id 挂到候选上作承诺关联/诊断；不参与打分公式。
    """
    if anchor is None or current_platform is None:
        return []
    try:
        ax, ay = float(anchor[0]), float(anchor[1])
    except (TypeError, ValueError, IndexError):
        return []
    if not (math.isfinite(ax) and math.isfinite(ay)):
        return []
    feet_y = ay + float(cfg.feet_offset_y_px)
    real_mode = bool(platforms and world is not None and str(current_platform.id) != TEMP_PLATFORM_ID)
    out: list[MonsterCandidate] = []
    for box in monsters or ():
        xy = box_xyxy(box)
        if xy is None:
            continue
        x1, y1, x2, y2 = xy
        dx = (x1 + x2) / 2.0 - ax
        dy = y2 - feet_y
        tid = None if track_ids is None else track_ids.get(id(box))
        if real_mode:
            mx = float(world.x) + dx / float(cfg.px_per_mm_x)
            my = float(world.y) + dy / float(cfg.px_per_mm_y)
            p = _monster_platform(platforms, mx, my, cfg)
            raw_id = None
            if raw_platforms and platform_aliases:
                raw_p = _monster_platform(raw_platforms, mx, my, cfg)
                if raw_p is not None:
                    rid = str(raw_p.id)
                    root_id = platform_aliases.get(rid, rid)
                    if root_id != rid:
                        # 脚底明确落在已合并碎片原表面上：稳定归其 canonical 主平台，不再随最近邻在多个主平台间抖。
                        root = next((q for q in platforms if str(q.id) == root_id), None)
                        if root is not None:
                            p, raw_id = root, rid
                    elif p is not None and str(p.id) != rid and root_id == str(p.id):
                        raw_id = rid
            if p is None:
                continue
            out.append(MonsterCandidate(box, str(p.id), dx, dy, p, raw_id, tid))
        else:
            out.append(MonsterCandidate(box, str(current_platform.id), dx, dy, current_platform, track_id=tid))
    return out


def resolve_attack_direction(monsters, *, anchor, world, current_platform, platforms, cfg,
                             target_platform_id: str | None, hint_direction: str | None,
                             eligibility=None, strict_direction: bool = False):
    """执行/采样层在 D 真实按下前后用最新帧目标做资格与方向校验。

    返回 (fresh_direction | None, chosen_candidate | None)。
    - 只接受实际在 target_platform_id 上的当前帧怪框；目标平台可以不同于玩家当前平台（近距跨平台ATTACK）。
    - eligibility(dx_px, dy_px)->bool 若提供：候选还必须通过 attack envelope / 可靠坏格 / 未知格限制。
    - strict_direction=True：只允许与已授权方向 hint_direction 相同的同侧候选；该侧没有合格目标就返回 (None,None)，
      禁止“提示侧没目标就退回任意同平台怪”去抓反方向/几百像素外的怪。
    - strict_direction=False 仅保留旧离线调用兼容：优先提示侧，否则取全部合格候选最近。
    """
    if target_platform_id is None:
        return None, None
    cands = [c for c in classify_monsters(monsters, anchor=anchor, world=world, current_platform=current_platform,
                                          platforms=platforms, cfg=cfg)
             if str(c.platform_id) == str(target_platform_id)]
    if eligibility is not None:
        cands = [c for c in cands if eligibility(float(c.dx_px), float(c.dy_px))]
    if not cands:
        return None, None

    def key(c: MonsterCandidate):
        return (abs(c.dx_px), abs(c.dy_px), float(c.box.x1), float(c.box.y2))

    on_hint = [c for c in cands if (hint_direction == DIR_RIGHT and c.dx_px > _EPS) or (hint_direction == DIR_LEFT and c.dx_px < -_EPS)]
    if strict_direction:
        if hint_direction not in (DIR_LEFT, DIR_RIGHT) or not on_hint:
            return None, None
        chosen = min(on_hint, key=key)
    else:
        chosen = min(on_hint or cands, key=key)
    if abs(chosen.dx_px) <= _EPS:
        fresh = hint_direction if hint_direction in (DIR_LEFT, DIR_RIGHT) else DIR_RIGHT
    else:
        fresh = DIR_RIGHT if chosen.dx_px > 0 else DIR_LEFT
    return fresh, chosen


class UtilityDecider:
    """单列表 Utility 打分 + 平台锁 + 降频滞回（纯逻辑，可完全离线测试）。"""

    def __init__(self, grid: HitRateGrid, cfg: NavigatorConfig, map_data: MapData | None = None, *, planner: TravelPlanner | None = None) -> None:
        self.grid = grid
        self.cfg = cfg
        md = map_data or MapData()
        self.platforms: tuple[Platform, ...] = tuple(md.platforms)
        self.raw_platforms: tuple[Platform, ...] = tuple(md.raw_platforms or ())
        self.platform_aliases: dict[str, str] = dict(md.platform_aliases or {})
        self.planner = planner or TravelPlanner(md, cfg)
        # 兼容只读诊断属性：硬平台锁已废除，恒为 None（平台 ID 仍作为动作目标参与 key/连续性加分）。
        self._locked_platform_id: str | None = None
        self._committed: Decision | None = None
        self._pending_key: tuple[str, str | None] | None = None
        self._pending_since: float | None = None
        self._visits: dict[str, PlatformVisitState] = {}
        self._presence_pid: str | None = None
        self._last_exploratory_attack_at: float | None = None   # 仅尝试数为0的未知格 ATTACK 承诺计时（冷却门控）
        # 同平台 MOVE_TO 方向滞回：当前已承诺的移动方向、所属平台及开始时间
        self._move_direction: str | None = None
        self._move_direction_platform: str | None = None
        self._move_direction_since: float | None = None
        self.last_items: tuple[ScoreItem, ...] = ()       # 最近一拍原始打分项（未滞回/未筛选，供 debug 路线示意）

    # ------------------------------------------------------------------ 只读状态
    @property
    def locked_platform_id(self) -> str | None:
        return self._locked_platform_id

    @property
    def committed(self) -> Decision | None:
        return self._committed

    def reset(self) -> None:
        """前台暂停恢复：清瞬态承诺/方向计时/打分项；关闭在场段但保留停留累计/访问完成/离场冷却记忆。"""
        self._close_presence()
        self._locked_platform_id = None
        self._committed = None
        self._pending_key = None
        self._pending_since = None
        self._last_exploratory_attack_at = None
        self._move_direction = None
        self._move_direction_platform = None
        self._move_direction_since = None
        self.last_items = ()

    def invalidate_commitment(self) -> None:
        """换层失败/未知时作废旧目标承诺，但保留学习、访问记忆、未知格探索冷却等长期状态。

        只清瞬态承诺与瞬态 MOVE 方向记忆；下一次 decide() 必须从真实落点重新比较所有候选。
        """
        self._committed = None
        self._pending_key = None
        self._pending_since = None
        self._move_direction = None
        self._move_direction_platform = None
        self._move_direction_since = None

    @property
    def _visited(self) -> set[str]:
        """只读兼容诊断：已有效访问完成的平台集合；评分不再用它做永久二值切换。"""
        return {pid for pid, st in self._visits.items() if st.completed}

    def _close_presence(self) -> None:
        pid = self._presence_pid
        self._presence_pid = None
        if pid is None:
            return
        st = self._visits.get(pid)
        if st is not None and st.last_presence_at is not None:
            st.last_left_at = st.last_presence_at

    def observe_presence(self, now: float, platform_id: str | None) -> None:
        """喂入新鲜小地图确认的接地真实平台；只有连续在场观测才累计有效停留，切换时记录旧平台离场。"""
        if platform_id is None or str(platform_id) == TEMP_PLATFORM_ID:
            self._close_presence()
            return
        pid, now = str(platform_id), float(now)
        if self._presence_pid is not None and self._presence_pid != pid:
            self._close_presence()
        st = self._visits.setdefault(pid, PlatformVisitState())
        was_here = self._presence_pid == pid and st.last_presence_at is not None
        if was_here and not st.completed:
            dt = now - float(st.last_presence_at)
            if dt > 0.0:
                st.dwell_sec += dt
                if st.dwell_sec + _EPS >= float(self.cfg.explore_visit_min_dwell_sec):
                    st.completed = True
        st.touched = True
        st.last_presence_at = now
        self._presence_pid = pid

    def observe_absence(self) -> None:
        """本帧没有可靠的接地真实平台（绳上/换层/位置不明/暂停）：关闭在场段，不累计停留。"""
        self._close_presence()

    def note_visited(self, platform_id: str | None, now: float | None = None) -> None:
        """显式标记有效访问完成（兼容测试/预置）；now 给定时可作为离开该平台的冷却起点。"""
        if platform_id is None or str(platform_id) == TEMP_PLATFORM_ID:
            return
        pid = str(platform_id)
        st = self._visits.setdefault(pid, PlatformVisitState())
        st.touched = True
        st.completed = True
        if now is not None:
            st.last_left_at = float(now)


    # ------------------------------------------------------------------ Attack 资格（决策/执行/采样共用）
    def attack_target_eligible(self, dx_px: float, dy_px: float, *, now: float | None = None) -> tuple[bool, str]:
        """同一套 Attack 硬资格：物理包络 + 未知格更紧水平包络 + 可靠坏格 + 未知格冷却。

        只按怪框水平中心/脚底落在的唯一桶评估，不对相邻或跨桶命中率取均值。
        低样本格（attempts < reliable_min_attempts）即使暂时 Miss 较多也继续允许尝试；
        只有达到可靠样本门槛且后验均值仍低于 attack_intent_min_mean 的“可靠坏格”才封锁。
        未知格（attempts==0）的240px只是新技能冷启动半径，不是攻击距离上限：技能已有任一可靠好格后，
        未知格可在完整二维包络（默认水平400/上300/下300）内探索并由 UCB + 命中反馈继续学习。
        now=None 用于执行/采样层复核“已获 ATTACK 授权的本次出招”：不再检查冷却（授权时已消耗），
        但仍严格检查同包络、未知格冷启动限制与可靠坏格；可靠坏格/包络外一律不合格。
        """
        cfg = self.cfg
        dx, dy = float(dx_px), float(dy_px)
        est = self.grid.estimate(dx, dy)
        if abs(dx) > float(cfg.attack_max_abs_dx_px) + _EPS:
            return False, "outside_attack_envelope"
        if not (-float(cfg.attack_max_dy_up_px) - _EPS <= dy <= float(cfg.attack_max_dy_down_px) + _EPS):
            return False, "outside_attack_envelope"
        if int(est.attempts) == 0 and abs(dx) > float(cfg.attack_unknown_max_abs_dx_px) + _EPS:
            # 240px仅约束“全新/尚未证明过自己的技能”的未知区探索；有可靠好格后放开到通用包络。
            if not self.grid.has_reliable_positive(cfg.attack_intent_min_mean):
                return False, "outside_unknown_attack_envelope"
        # “可靠坏格”才封锁：低样本的均值波动不作为永久排除依据，避免一次 Miss 在近处打出锯齿洞。
        if bool(est.reliable) and float(est.mean) + _EPS < float(cfg.attack_intent_min_mean):
            return False, "posterior_mean_low"
        if now is not None and int(est.attempts) == 0 and self._last_exploratory_attack_at is not None:
            if (float(now) - float(self._last_exploratory_attack_at)) + _EPS < float(cfg.exploratory_attack_cooldown_sec):
                return False, "unknown_cell_explore_cooldown"
        return True, "attack_ok"

    def execution_attack_eligible(self, dx_px: float, dy_px: float) -> bool:
        """执行/采样层回调：只读复核候选是否仍具 Attack 资格（不改变决策状态/冷却计时）。"""
        ok, _reason = self.attack_target_eligible(dx_px, dy_px, now=None)
        return bool(ok)

    def preview(self, now: float, **kwargs) -> Decision:
        """只读预览：在状态快照副本上跑同一 decide()，不提交承诺、不消耗探索冷却/方向计时、不改原 decider。"""
        clone = copy.copy(self)
        return clone.decide(now, **kwargs)

    # ------------------------------------------------------------------ 打分
    def _monster_group_bonuses(self, candidates, *, current_platform: Platform | None, world: WorldPos | None,
                               now: float) -> dict[str, tuple[float, int]]:
        """当前帧跨平台群怪奖励：{平台: (有上限的加成, 该平台可见怪总数)}。无历史/无track，不动当前平台。"""
        cfg = self.cfg
        weights = tuple(float(w) for w in cfg.monster_group_weights)
        if not weights or current_platform is None or world is None:
            return {}
        current_id = str(current_platform.id)
        by_platform: dict[str, list[float]] = {}
        reachable: dict[str, bool] = {}
        for c in candidates:
            pid = str(c.platform_id)
            if pid == current_id:
                continue
            target = self.planner.by_id.get(pid)
            if target is None:
                continue
            if pid not in reachable:
                plan = self.planner.plan(current_platform, float(world.x), target, now)
                reachable[pid] = plan is not None and bool(plan.steps)
            if not reachable[pid]:
                continue
            est = self.grid.estimate(c.dx_px, c.dy_px)
            reward = float(cfg.attack_reward_px) * float(est.ucb)
            if math.isfinite(reward) and reward > 0.0:
                by_platform.setdefault(pid, []).append(reward)
        out: dict[str, tuple[float, int]] = {}
        cap = float(cfg.monster_group_bonus_cap_px)
        for pid, rewards in by_platform.items():
            rewards.sort(reverse=True)
            # 最高预期收益的怪已由自身完整单怪分计入；其余按预期收益排序递减加权，数量随权重序列封顶。
            raw_bonus = sum(w * r for w, r in zip(weights, rewards[1:1 + len(weights)]))
            out[pid] = (min(cap, max(0.0, raw_bonus)), len(rewards))
        return out

    def _monster_item(self, c: MonsterCandidate, *, now: float, anchor_x: float, current_platform: Platform | None,
                      world: WorldPos | None, heading: str, moving_direction: str | None,
                      committed: Decision | None, group_bonus: float = 0.0, group_count: int = 0
                      ) -> tuple[ScoreItem, str, str | None, RoutePlan | None]:
        cfg = self.cfg
        est = self.grid.estimate(c.dx_px, c.dy_px)
        desired = DIR_RIGHT if c.dx_px > _EPS else (DIR_LEFT if c.dx_px < -_EPS else heading)
        reward = float(cfg.attack_reward_px) * float(est.ucb)
        same = current_platform is not None and str(c.platform_id) == str(current_platform.id)
        route: RoutePlan | None = None
        if world is not None:
            target_world_x = float(world.x) + c.dx_px / float(cfg.px_per_mm_x)
            target_world_y = float(world.y) + c.dy_px / float(cfg.px_per_mm_y)
        else:
            target_world_x = target_world_y = None
        gate = "attack_ok"
        path_cost = 0.0
        dest_walk = 0.0
        hops = 0
        cost_mode = "travel"
        cross_attack_allowed = bool(same or bool(cfg.cross_platform_attack_enabled))
        if cross_attack_allowed:
            # 攻击资格只看当前站位相对目标的二维偏移与技能学习后验，不看平台ID是否相同。
            # 跨平台时target_platform_id仍表示怪物所在平台，只用于定位/复核/归因；执行仍站在原地。
            allowed_attack, gate = self.attack_target_eligible(c.dx_px, c.dy_px, now=now)
        else:
            allowed_attack = False
        if allowed_attack:
            # 同平台/跨平台可原地出招：不再需要路网换层。沿用abs(dx)*walk_cost作为瞄准/站位成本，
            # 不走route.cost_px/dest_walk，保证同屏距离相近的目标可比，不因跨台而虚构赶路成本。
            walk = abs(c.dx_px) * float(cfg.walk_cost_px_per_px)
            dest_walk = walk if same else 0.0
            effective_dir = desired
            intent = INTENT_ATTACK
            cost_mode = "in_place_attack_same" if same else "in_place_attack_cross"
        elif same:
            walk = abs(c.dx_px) * float(cfg.walk_cost_px_per_px)
            dest_walk = walk
            effective_dir = desired
            intent = INTENT_MOVE
        else:
            target_p = self.planner.by_id.get(str(c.platform_id))
            route = self.planner.plan(current_platform, float(world.x) if world is not None else 0.0, target_p, now) if world is not None else None
            if route is None or not route.steps:
                return (ScoreItem(kind="monster_unreachable", score=float("-inf"), target_platform_id=c.platform_id,
                                  dx_px=c.dx_px, dy_px=c.dy_px, p_mean=est.mean, p_ucb=est.ucb,
                                  cell=(est.ix, est.iy), reliable=est.reliable, attempts=est.attempts,
                                  detail=(f"platform={c.platform_id} mean={est.mean:.3f} ucb={est.ucb:.3f} n={est.attempts} "
                                          f"route=none gate={gate} cross=1 cost_mode=travel reward={reward:.2f} walk=inf path=inf dest=inf turn=0.00 trend=0.00 continuity=0.00 net=-inf"
                                          + (f" raw_platform={c.raw_platform_id}->{c.platform_id}" if c.raw_platform_id else "")),
                                  track_id=c.track_id),
                        INTENT_PATROL, None, None)
            # 可到达距离 = 路网换层及落点前步行 + 落点后在目标平台走到怪脚下的剩余步行（同单位换算 px）。
            path_cost = float(route.cost_px)
            hops = len(route.steps)
            dest_walk = abs(float(target_world_x) - float(route.steps[-1].landing_x)) * float(cfg.px_per_mm_x) * float(cfg.walk_cost_px_per_px)
            walk = path_cost + float(dest_walk)
            effective_dir = route.steps[0].direction or desired
            intent = INTENT_TRANSITION
        turn = float(cfg.turn_penalty_px) if effective_dir != heading and effective_dir in (DIR_LEFT, DIR_RIGHT) else 0.0
        trend = float(cfg.movement_trend_bonus_px) if moving_direction is not None and effective_dir == moving_direction else 0.0
        continuity = 0.0
        if committed is not None and str(committed.target_platform_id) == str(c.platform_id):
            continuity = float(cfg.action_continuity_bonus_px)
        # 同平台趋向目标的方向用目标侧；异平台 direction 提示用路网第一跳执行方向。
        direction_hint = desired if same else effective_dir
        group_bonus = 0.0 if same else float(group_bonus)
        score = reward - float(walk) - turn + trend + continuity + group_bonus
        raw_txt = f" raw_platform={c.raw_platform_id}->{c.platform_id}" if c.raw_platform_id else ""
        detail = (f"platform={c.platform_id} mean={est.mean:.3f} ucb={est.ucb:.3f} n={est.attempts} "
                  f"route={'same' if same else 'graph'} gate={gate} hops={hops} reward={reward:.2f} walk={float(walk):.2f} "
                  f"path={float(path_cost):.2f} dest={float(dest_walk):.2f} turn={turn:.2f} trend={trend:.2f} "
                  f"continuity={continuity:.2f} group_bonus={group_bonus:.2f} group_n={int(group_count)} net={score:.2f} "
                  f"cross={0 if same else 1} cost_mode={cost_mode}{raw_txt}")
        return (ScoreItem(kind="monster", score=score, target_platform_id=str(c.platform_id), direction=direction_hint,
                          dx_px=c.dx_px, dy_px=c.dy_px, walk_cost=float(walk), p_mean=est.mean, p_ucb=est.ucb,
                          cell=(est.ix, est.iy), reliable=est.reliable, attempts=est.attempts, detail=detail,
                          target_world_x=target_world_x, target_world_y=target_world_y, track_id=c.track_id),
                intent, direction_hint, route)

    def _explore_value(self, pid: str, now: float) -> tuple[bool, float, str, float | None]:
        """返回(是否进探索候选, 纯探索收益, 状态, 离场秒数)；冷却只排除探索，不碰任何 monster 项。"""
        cfg = self.cfg
        full_unvisited = float(cfg.exploration_reward_px) + float(cfg.explore_unvisited_bonus_px)
        st = self._visits.get(pid)
        if st is None or not st.touched:
            return True, full_unvisited, "unvisited", None
        left = st.last_left_at
        if left is None:
            # 已手动标记完成但未经历真实离场：视为足够陈旧；真实观察中的当前平台另由 current 排除。
            if st.completed:
                return True, float(cfg.explore_revisit_max_reward_px), "stale", None
            return True, full_unvisited, "incomplete", None
        dt = max(0.0, float(now) - float(left))
        cooldown = float(cfg.explore_revisit_cooldown_sec)
        if dt + _EPS < cooldown:
            return False, 0.0, "cooldown", dt
        if not st.completed:
            return True, full_unvisited, "incomplete", dt
        span = float(cfg.explore_stale_full_sec) - cooldown
        frac = max(0.0, min(1.0, (dt - cooldown) / span))
        return True, float(cfg.explore_revisit_max_reward_px) * frac, "stale", dt

    def _explore_items(self, *, now: float, current_platform: Platform | None, world: WorldPos | None,
                       covered_platforms: set[str], heading: str, moving_direction: str | None,
                       committed: Decision | None) -> list[tuple[ScoreItem, RoutePlan]]:
        cfg = self.cfg
        if not self.platforms or current_platform is None or world is None:
            return []
        cur_id = str(current_platform.id)
        cur_visit = self._visits.get(cur_id)
        if self._presence_pid == cur_id and cur_visit is not None and cur_visit.touched and not cur_visit.completed:
            # 纯探索到达后先给本次停留机会：完成有效访问前不另选探索目标；打怪等非探索项不受影响。
            return []
        out: list[tuple[ScoreItem, RoutePlan]] = []
        for p in self.platforms:
            pid = str(p.id)
            if pid == str(current_platform.id) or pid in covered_platforms:
                continue
            plan = self.planner.plan(current_platform, float(world.x), p, now)
            if plan is None or not plan.steps:
                continue
            eligible, value, state, dt = self._explore_value(pid, now)
            if not eligible:
                continue
            first = plan.steps[0].direction or heading
            turn = float(cfg.turn_penalty_px) if first != heading and first in (DIR_LEFT, DIR_RIGHT) else 0.0
            trend = float(cfg.movement_trend_bonus_px) if moving_direction is not None and first == moving_direction else 0.0
            continuity = 0.0
            if committed is not None and committed.target_platform_id == pid and committed.intent == INTENT_TRANSITION:
                continuity = float(cfg.action_continuity_bonus_px)
            raw_cost = float(plan.cost_px)
            factor = float(cfg.explore_route_cost_factor)
            charged_cost = raw_cost * factor
            score = value - charged_cost - turn + trend + continuity
            dt_txt = "-" if dt is None else f"{dt:.2f}s"
            out.append((ScoreItem(kind="patrol_platform", score=score, target_platform_id=pid, direction=first,
                                  walk_cost=charged_cost,
                                  detail=(f"{state} raw_cost={raw_cost:.1f} factor={factor:g} charged_cost={charged_cost:.1f} "
                                          f"reward={value:.1f} dt={dt_txt} turn={turn:.1f} trend={trend:.1f} continuity={continuity:.1f} net={score:.1f}")),
                        plan))
        return out

    def decide(self, now: float, *, anchor: tuple[float, float], world: WorldPos | None, monsters,
               current_platform: Platform | None, facing: str = DIR_RIGHT, moving_direction: str | None = None,
               on_rope: bool = False, rope_id: str | None = None, in_transit_to: str | None = None,
               track_ids: dict[int, int] | None = None, occluded_targets=()) -> Decision:
        """执行一次（降频后的）完整决策：所有可见怪公平入列打分，无硬平台锁过滤，带软承诺与切换滞回。

        track_ids/occluded_targets 来自短时目标记忆：只为承诺保护提供身份，occluded 永不进入正常怪物候选池。
        """
        cfg = self.cfg
        now = float(now)
        heading = moving_direction or facing or DIR_RIGHT
        committed_for_bonus = self._committed
        current_id = None if current_platform is None else str(current_platform.id)
        # 不按“锁定平台”过滤候选：当前帧所有可归属平台的怪都参与打分；靠近的贴脸怪不会被去别台的路线饿死。
        all_cands = classify_monsters(monsters, anchor=anchor, world=world, current_platform=current_platform,
                                      platforms=self.platforms, cfg=cfg, raw_platforms=self.raw_platforms,
                                      platform_aliases=self.platform_aliases, track_ids=track_ids)
        cands = all_cands
        group_bonuses = self._monster_group_bonuses(all_cands, current_platform=current_platform, world=world, now=now)

        # ---------------- 单一列表打分 ----------------
        raw_items: list[tuple[ScoreItem, str, str | None]] = []
        for c in cands:
            bonus, group_n = group_bonuses.get(str(c.platform_id), (0.0, 0))
            item, intent, direction, _route = self._monster_item(c, now=now, anchor_x=float(anchor[0]), current_platform=current_platform,
                                                                 world=world, heading=heading, moving_direction=moving_direction,
                                                                 committed=committed_for_bonus, group_bonus=bonus, group_count=group_n)
            raw_items.append((item, intent, direction))
        covered = {str(c.platform_id) for c in all_cands}
        for item, _plan in self._explore_items(now=now, current_platform=current_platform, world=world, covered_platforms=covered,
                                               heading=heading, moving_direction=moving_direction, committed=committed_for_bonus):
            raw_items.append((item, INTENT_TRANSITION, item.direction))
        # 在绳上：ClimbOff 照常入列参与同一分数比较；挑战当前动作需额外高门槛（在提交阶段加）。
        if on_rope:
            best_mon = max(((it, intent, dr) for it, intent, dr in raw_items if it.kind == "monster"), key=lambda x: x[0].score, default=None)
            target_pid = None if best_mon is None else best_mon[0].target_platform_id
            if best_mon is not None and best_mon[0].direction in (DIR_LEFT, DIR_RIGHT):
                off_dir = best_mon[0].direction
            else:
                off_dir = DIR_RIGHT if facing != DIR_LEFT else DIR_LEFT
            base = float(cfg.climb_off_base_score)
            reward_part = 0.0 if best_mon is None else max(0.0, float(best_mon[0].score))
            score = base + 0.5 * reward_part
            if committed_for_bonus is not None and committed_for_bonus.intent == INTENT_CLIMB_OFF:
                score += float(cfg.action_continuity_bonus_px)
            raw_items.append((ScoreItem(kind="climb_off", score=score, target_platform_id=target_pid, direction=off_dir,
                                        detail=f"on_rope={rope_id or '-'} base={base:g} margin={cfg.climb_off_switch_margin:g}"),
                              INTENT_CLIMB_OFF, off_dir))
        # Patrol 永远存在的保底项。
        patrol_score = float(cfg.patrol_baseline_score)
        if committed_for_bonus is not None and committed_for_bonus.intent == INTENT_PATROL:
            patrol_score += float(cfg.action_continuity_bonus_px)
        raw_items.append((ScoreItem(kind="patrol", score=patrol_score, target_platform_id=current_id, direction=None,
                                    detail="fallback"), INTENT_PATROL, None))

        # 排序：分数高优先；同分确定性按 kind 优先级、平台 ID、方向；skip -inf unreachable diagnostics kept out of winner.
        kind_rank = {"monster": 0, "climb_off": 1, "patrol_platform": 3, "patrol": 4}
        valid = [(item, intent, direction) for item, intent, direction in raw_items if math.isfinite(item.score)]
        valid.sort(key=lambda x: (-x[0].score, kind_rank.get(x[0].kind, 9), str(x[0].target_platform_id), str(x[0].direction)))
        best_item, best_intent, best_dir = valid[0]
        decision_reason = f"top:{best_item.kind} {best_item.detail}"
        # ---------------- 同平台 MOVE_TO 方向滞回/最小保持 ----------------
        # 只在“原始最高项是朝反方向的同平台 MOVE_TO”时介入：新方向既要等当前方向保持满 min_hold，
        # 又必须比当前方向上的最好候选高出 reverse_margin 才准掉头；否则本拍仍选当前方向的 MOVE 候选。
        if self._move_direction_platform != current_id:
            self._move_direction = None
            self._move_direction_platform = None
            self._move_direction_since = None
        held_dir = self._move_direction
        if (best_intent == INTENT_MOVE and best_dir in (DIR_LEFT, DIR_RIGHT) and held_dir in (DIR_LEFT, DIR_RIGHT)
                and best_dir != held_dir and best_item.target_platform_id is not None
                and str(best_item.target_platform_id) == current_id and self._move_direction_since is not None):
            held_alt = None
            for it, it_intent, it_dir in raw_items:
                if (it_intent == INTENT_MOVE and it_dir == held_dir and it.kind == "monster"
                        and float(it.score) > float("-inf") and it.target_platform_id is not None
                        and str(it.target_platform_id) == current_id):
                    if held_alt is None or float(it.score) > float(held_alt[0].score):
                        held_alt = (it, it_intent, it_dir)
            if held_alt is not None:
                elapsed = float(now) - float(self._move_direction_since)
                advantage = float(best_item.score) - float(held_alt[0].score)
                hold_ok = elapsed + _EPS >= float(cfg.move_direction_min_hold_sec)
                margin_ok = advantage + _EPS >= float(cfg.move_direction_reverse_margin)
                if not (hold_ok and margin_ok):
                    best_item, best_intent, best_dir = held_alt
                    decision_reason = (f"direction_hold:{held_dir} elapsed={max(0.0, elapsed):.2f}s/{float(cfg.move_direction_min_hold_sec):g}s "
                                       f"reverse_adv={advantage:.1f}<margin{float(cfg.move_direction_reverse_margin):g} -> 保持当前移动方向")
        raw = Decision(intent=best_intent, target_platform_id=best_item.target_platform_id, direction=best_dir,
                       score=float(best_item.score), reason=decision_reason,
                       decided_at=now, scores=tuple(it for it, _i, _d in raw_items),
                       locked_platform_id=None, winner_kind=best_item.kind,
                       target_track_id=best_item.track_id if best_item.kind == "monster" else None)
        self.last_items = tuple(it for it, _i, _d in raw_items)

        # ---------------- 短时遮挡目标记忆：只保护已承诺的怪物目标，不把 occluded 当可见候选 ----------------
        # 仅当本拍没有任何可见怪物成为 raw winner（否则照常处理眼前可见怪），且原承诺赢家轨正被遮挡，才保持原承诺。
        committed_now = self._committed
        if (committed_now is not None and committed_now.winner_kind == "monster"
                and committed_now.intent in (INTENT_ATTACK, INTENT_MOVE, INTENT_TRANSITION)
                and committed_now.target_track_id is not None and raw.winner_kind != "monster"):
            occ = next((t for t in occluded_targets or () if getattr(t, "track_id", None) == committed_now.target_track_id), None)
            if occ is not None:
                held = replace(
                    committed_now, decided_at=now, memory_hold=True,
                    reason=(f"memory_hold: track={committed_now.target_track_id} platform={committed_now.target_platform_id or '-'} "
                            f"occluded_for={max(0.0, now - float(occ.last_seen_at)):.2f}s "
                            f"raw_winner={raw.winner_kind} -> 保留原承诺，无可见检测不出招"),
                )
                self._committed = held
                return held
        if self._committed is not None and self._committed.memory_hold:
            # 本拍不再满足记忆保持（通常已有可见怪成为 raw winner 或遮挡已到期）：先摘掉 memory_hold 标记。
            # 之后完全走现行撤销/切换/滞回；若滞回还需短暂保留旧承诺，它也只是普通旧承诺，不再标成遮挡保持。
            self._committed = replace(
                self._committed, memory_hold=False,
                reason=f"memory_released: raw_winner={raw.winner_kind} -> 结束遮挡保持，按现行规则继续",
            )

        def commit(decision: Decision) -> Decision:
            kind = decision.winner_kind
            if kind == "monster" and decision.intent == INTENT_ATTACK:
                top = max((it for it in decision.scores if it.kind == "monster" and math.isfinite(it.score)),
                          key=lambda it: it.score, default=None)
                if top is not None and int(top.attempts) == 0:
                    # 未知格探索：在真正承诺 ATTACK 时消耗一次冷却；命中后均值升高走正常攻击，Miss 后均值降低不再攻击该格。
                    self._last_exploratory_attack_at = now
            # MOVE_TO 方向承诺计时：首拍或真正换向成功才重置 since；同向刷新不重置最小保持时间。
            if decision.intent == INTENT_MOVE and decision.direction in (DIR_LEFT, DIR_RIGHT):
                pid_txt = None if decision.target_platform_id is None else str(decision.target_platform_id)
                if (self._move_direction != decision.direction or self._move_direction_platform != pid_txt
                        or self._move_direction_since is None):
                    self._move_direction = decision.direction
                    self._move_direction_platform = pid_txt
                    self._move_direction_since = now
            else:
                self._move_direction = None
                self._move_direction_platform = None
                self._move_direction_since = None
            decision = replace(decision, locked_platform_id=None)
            self._committed = decision
            return decision

        # 同目标从“需要换层”变为“原地已能打到”：旧承诺TRANSITION(T)只是去T的交通方式，
        # 最新原始最高项已是同一目标平台/怪物的合法ATTACK(T)。目标没变，立即切换，不等margin/confirm，
        # 让执行层在仍处可抢占地面阶段时撤销助跑/下跳准备，避免已经起跳后才跨台可打。
        # 不同平台的新ATTACK属于换目标，不走此快速通道；空中/绳上由执行层继续完成安全闭环。
        fast_prev = self._committed
        if (fast_prev is not None and fast_prev.intent == INTENT_TRANSITION
                and raw.intent == INTENT_ATTACK and raw.winner_kind == "monster"
                and current_id is not None and raw.target_platform_id is not None
                and str(raw.target_platform_id) != str(current_id)       # 仅跨平台原地化；落台后同平台ATTACK走原滞回
                and fast_prev.target_platform_id is not None
                and str(fast_prev.target_platform_id) == str(raw.target_platform_id)):
            self._pending_key = None
            self._pending_since = None
            raw = replace(raw, reason=(f"transition_to_inplace_attack old_target={fast_prev.target_platform_id} "
                                       f"new_intent=ATTACK | {raw.reason}"))
            return commit(raw)

        # ---------------- 降频滞回：挑战者需领先 margin 且持续 confirm_sec ----------------
        committed = self._committed
        if committed is None:
            self._pending_key = None
            self._pending_since = None
            return commit(raw)
        # ATTACK 授权不可滞回续命：一旦最新原始结果不再是同一方向/平台的合法 ATTACK（冷却、均值、包络失效或目标换侧），
        # 立即撤销旧授权并采用新 raw，不走 margin/confirm 延迟。
        if committed.intent == INTENT_ATTACK and not (raw.intent == INTENT_ATTACK and raw.key == committed.key and raw.direction == committed.direction):
            self._pending_key = None
            self._pending_since = None
            return commit(raw)
        if raw.key == committed.key:
            # 同一意图+平台：只刷新瞬态方向/分数，不算切换；平台锁不变。（ATTACK 换方向已在上面立即撤销）
            self._pending_key = None
            self._pending_since = None
            return commit(raw)
        best_by_key: dict[tuple[str, str | None], float] = {}
        for it, intent, _d in raw_items:
            if not math.isfinite(it.score):
                continue
            key = (intent, it.target_platform_id)
            best_by_key[key] = max(best_by_key.get(key, float("-inf")), float(it.score))
        incumbent_score = best_by_key.get(committed.key, float("-inf"))
        margin = float(cfg.decision_switch_margin)
        if best_intent == INTENT_CLIMB_OFF:
            margin += float(cfg.climb_off_switch_margin)
        if math.isfinite(incumbent_score):
            advantage = float(raw.score) - float(incumbent_score)
        else:
            advantage = float("inf")       # 当前承诺在新一拍已无合法候选（目标消失/路线失效）-> 允许进入确认延迟
        if advantage + _EPS >= margin:
            if self._pending_key == raw.key and self._pending_since is not None:
                if now - float(self._pending_since) + _EPS >= float(cfg.decision_switch_confirm_sec):
                    self._pending_key = None
                    self._pending_since = None
                    return commit(raw)
            else:
                self._pending_key = raw.key
                self._pending_since = now
        else:
            self._pending_key = None
            self._pending_since = None
        # 保持旧承诺；但瞬态 direction 提示可由最新帧同 key 观测安全刷新的情况没有（key 不同这里不刷新）。
        return committed
