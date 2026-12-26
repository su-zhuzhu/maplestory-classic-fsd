# -*- coding: utf-8 -*-
"""core.py —— Navigator：把降频 Utility 决策层与原频率执行层组装成每帧 update(obs) -> NavStep。

2026-12-24 重构后的完整关系：
    Observation(当前帧无 ID 怪框) -> [按决策拍] UtilityDecider.decide() -> Decision(intent, target_platform_id, direction?)
                                 -> [每帧] NavigationExecutor.step() -> NavCommand / FightIntent / release
学习闭环不在这里：main 在 D 真实按下时让 HpBarSampler 用最新帧同平台目标开样本，之后把新血条事件写进 HitRateGrid；
UtilityDecider 每拍只读 HitRateGrid 的后验均值/UCB。本类不保留任何 track_id、注意力框或多档 bubble。
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import math
import random

from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig, MotionComposer
from logger import format_log_line

from hit_rate_grid import HitRateConfig, HitRateGrid

from .config import NavigatorConfig
from .constants import INTENT_ATTACK, INTENT_CLIMB_OFF, INTENT_MOVE, INTENT_PATROL, INTENT_TRANSITION, TEMP_PLATFORM_ID, _EPS
from .execution import NavigationExecutor
from .map_data import MapData, Platform, Rope
from .observation import Decision, FightIntent, NavCommand, NavStep, Observation
from .routing import TravelPlanner
from .target_memory import TargetMemory
from .utility import UtilityDecider, classify_monsters
from .world import WorldPos


class Navigator:
    """喂入每帧 Observation，取出 NavStep。顶层决策降频；执行层每帧原频率闭环。"""

    def __init__(self, map_data: MapData | None = None, *, grid: HitRateGrid | None = None,
                 hcfg: HumanlikeConfig | None = None, config: NavigatorConfig | None = None,
                 rng: random.Random | None = None, rope_profile_path: str | Path | None = None,
                 jump_profile_path: str | Path | None = None, perf=None) -> None:
        md = map_data or MapData()
        # 可选性能统计器（scripts/frame_perf.py 的 FrameProfiler/NullProfiler）；None=旧调用零计时旁路。
        self._perf = perf
        self.platforms: tuple[Platform, ...] = tuple(md.platforms)
        self.ropes: tuple[Rope, ...] = tuple(md.ropes)
        self.has_map = bool(self.platforms)
        self.cfg = config or NavigatorConfig()
        self.grid = grid if grid is not None else HitRateGrid(HitRateConfig(), load=False)
        self.rng = rng if rng is not None else random.Random()
        self.hcfg = hcfg or HumanlikeConfig()
        self.composer = MotionComposer(self.hcfg, self.rng)
        self.planner = TravelPlanner(md, self.cfg, self.rng)
        self.decider = UtilityDecider(self.grid, self.cfg, md, planner=self.planner)
        # 仅本次运行内的短时目标记忆（遮挡保护 + 诊断），不持久化、不参与正常可见怪打分/出招/命中采样。
        self.target_memory = TargetMemory(self.cfg, self.rng)
        self.executor = NavigationExecutor(md, self.cfg, planner=self.planner, hcfg=self.hcfg, rng=self.rng,
                                           composer=self.composer, rope_profile_path=rope_profile_path,
                                           jump_profile_path=jump_profile_path)
        # 执行层 D 前方向重校验与采样层共用决策层的 Attack 资格（包络/均值/未知格限制）。
        self.executor.attack_eligibility = self.decider.execution_attack_eligible
        self._events: list[str] = []
        self._motion_hist: list[tuple[float, float]] = []
        self._decision: Decision | None = None
        self._last_decision_at: float | None = None
        self._last_decision_announced: tuple | None = None
        # debug 只读预览状态（不运行执行层宏动作，不提交决策承诺/冷却）
        self._preview_decision: Decision | None = None
        self._preview_items: tuple = ()
        self._preview_at: float | None = None
        self.reset()

    # ================================================================== 生命周期 / 只读属性
    def reset(self) -> None:
        """暂停恢复/重新开始：清瞬态决策承诺、平台锁与执行动作；保留网格学习器与探索记忆。"""
        self.executor.reset()
        self.decider.reset()
        self.target_memory.reset("navigator_reset")
        self._motion_hist = []
        self._decision = None
        self._last_decision_at = None
        self._last_decision_announced = None
        self._events = []
        self._preview_decision = None
        self._preview_items = ()
        self._preview_at = None

    @property
    def token(self) -> int:
        return self.executor.token

    @property
    def current_platform(self) -> Platform | None:
        return self.executor.current_platform

    @current_platform.setter
    def current_platform(self, value: Platform | None) -> None:
        self.executor.current_platform = value

    @property
    def facing(self) -> str:
        return self.executor.facing

    @property
    def phase(self) -> str:
        return self.executor.phase

    @property
    def decision(self) -> Decision | None:
        return self._decision

    @property
    def target_platform_id(self) -> str | None:
        return None if self._decision is None else self._decision.target_platform_id

    @property
    def locked_platform_id(self) -> str | None:
        return self.decider.locked_platform_id

    @property
    def transition_kind(self) -> str | None:
        return self.executor.transition_kind

    @property
    def target_platform(self) -> Platform | None:
        return self.executor._target_platform

    @property
    def patrol_direction(self) -> str | None:
        """只读：执行器当前 PATROL 保持键的实际方向（含到边反向），非巡逻为 None。"""
        return self.executor.patrol_direction

    @property
    def macro_active(self) -> bool:
        """只读：执行器是否正在推进换层/爬绳宏（不同于决策层 intent）。"""
        return self.executor.macro_active

    @property
    def executing_transition_target_id(self) -> str | None:
        """只读：正在执行的换层宏最终目标平台 ID；空闲为 None。"""
        return self.executor.macro_final_target_id

    # ================================================================== 观测趋势 / 主入口
    def _record_motion(self, now: float, anchor: tuple[float, float] | None) -> str | None:
        if anchor is None:
            self._motion_hist = []
            return None
        ax = float(anchor[0])
        self._motion_hist.append((now, ax))
        horizon = float(self.cfg.movement_trend_window_sec)
        while len(self._motion_hist) > 2 and now - self._motion_hist[0][0] > horizon + _EPS:
            self._motion_hist.pop(0)
        if len(self._motion_hist) >= 2:
            dx = self._motion_hist[-1][1] - self._motion_hist[0][1]
            if dx > 1.5:
                return DIR_RIGHT
            if dx < -1.5:
                return DIR_LEFT
        return None

    def _record_motion_only(self, anchor: tuple[float, float] | None, now: float) -> None:
        # _record_motion 同时返回趋势；单独每帧调用保持短窗最新。
        self._record_motion(now, anchor)

    def _perf_stage(self, name: str):
        # 子层只展示，charge=False：不从主循环顶层残差重复扣除。perf=None 旧路径无计时开销。
        return nullcontext() if self._perf is None else self._perf.stage(name, charge=False)

    def _decide_now(self, now: float, anchor: tuple[float, float], obs: Observation, moving: str | None) -> Decision:
        """执行一次真实（有状态）决策并写决策事件；决策节拍与换层失败后的强制重决策共用。"""
        with self._perf_stage("导航·Utility决策打分"):
            decision = self.decider.decide(
                now, anchor=anchor, world=obs.world, monsters=obs.monsters,
                current_platform=self.executor.current_platform, facing=self.executor.facing,
                moving_direction=moving, on_rope=self.executor.on_rope, rope_id=self.executor.rope_id,
                in_transit_to=self.executor.in_transit_to,
                track_ids=self.target_memory.visible_track_ids, occluded_targets=self.target_memory.occluded,
            )
        if decision.memory_hold:
            raw_items = getattr(self.decider, "last_items", ())
            raw_winner = "none"
            if raw_items:
                try:
                    raw_winner = max((it for it in raw_items if math.isfinite(float(it.score))), key=lambda it: float(it.score)).kind
                except (ValueError, TypeError):
                    raw_winner = "unknown"
            self.target_memory.note_hold(decision.target_track_id, intent=decision.intent,
                                         direction=decision.direction, raw_winner=raw_winner)
        self._last_decision_at = now
        self._decision = decision
        sig = (decision.intent, decision.target_platform_id, decision.direction, decision.locked_platform_id)
        if sig != self._last_decision_announced:
            self._last_decision_announced = sig
            cur = self.executor.current_platform
            cur_txt = "-" if cur is None else str(cur.id)
            self._events.append(format_log_line(
                "nav", "INFO",
                f"DECISION {decision.intent} platform={decision.target_platform_id or '-'} dir={decision.direction or '-'} "
                f"current={cur_txt} score={decision.score:.1f} lock={decision.locked_platform_id or '-'} ({decision.reason})",
            ))
        return decision

    # ================================================================== 短时遮挡目标记忆（只读诊断出口）
    def _update_target_memory(self, now: float, anchor: tuple[float, float], obs: Observation) -> None:
        """每帧用确认检测更新瞬态轨道；occluded 仅进承诺保护/诊断，不混入 obs.monsters 或执行层。"""
        if not bool(self.cfg.target_memory_enabled):
            return
        with self._perf_stage("导航·遮挡记忆与分类"):
            classified = classify_monsters(
                obs.monsters, anchor=anchor, world=obs.world, current_platform=self.executor.current_platform,
                platforms=self.platforms, cfg=self.cfg, raw_platforms=self.decider.raw_platforms,
                platform_aliases=self.decider.platform_aliases,
            )
            self.target_memory.update(now, anchor, classified, getattr(obs, "raw_monster_candidates", ()))

    def drain_target_memory_logs(self) -> list[tuple[str, str]]:
        return self.target_memory.drain_logs()

    @property
    def target_memory_summary(self) -> str:
        return self.target_memory.summary()

    def update(self, obs: Observation) -> NavStep:
        now = float(obs.now)
        self._events = []
        anchor = None
        if obs.anchor is not None:
            try:
                ax, ay = float(obs.anchor[0]), float(obs.anchor[1])
                if ax == ax and ay == ay and abs(ax) != float("inf") and abs(ay) != float("inf"):
                    anchor = (ax, ay)
            except (TypeError, ValueError, IndexError):
                anchor = None
        if anchor is None:
            self._motion_hist = []
            self.target_memory.reset("anchor_lost", now)
            # 锚点失效不能沿用任何旧承诺（含 memory_hold 副本）；恢复后从真实观测重新决策。
            self.decider.invalidate_commitment()
            self._decision = None
            self._last_decision_at = None
            self._last_decision_announced = None
            self.decider.observe_absence()
            invalid_before = int(self.executor.transition_invalidations)
            with self._perf_stage("导航·执行器状态机step"):
                cmd, release, fight, events = self.executor.step(obs, None, now)
            self._events.extend(events)
            if int(self.executor.transition_invalidations) != invalid_before:
                # 锚点丢失导致换层中止：作废旧目标承诺，待锚点恢复立即重新决策，不能重启旧 final。
                self.decider.invalidate_commitment()
                self._decision = None
                self._last_decision_at = None
                self._last_decision_announced = None
            return NavStep(decision=self._decision, command=cmd, release=release, fight=fight, events=tuple(self._events),
                           phase=self.executor.phase, intent=self._decision.intent if self._decision is not None else "")

        # 先用最新观测做平台同步（粘性/宽限），决策拍才能用当前平台算可达距离。
        # 同步产生的事件必须与随后执行层事件一起输出：先清空上次事件，step(keep_events=True) 不再抹掉它们。
        self.executor.events = []
        sync_invalid_before = int(self.executor.transition_invalidations)
        self.executor._sync_platform(anchor, obs.world, float(obs.viewport_width), now)
        if int(self.executor.transition_invalidations) != sync_invalid_before:
            # 平台重绑（含丢观测/下绳失败后的立即重同步）：旧平台上的承诺不可复用，本帧按真实平台重新决策。
            self.decider.invalidate_commitment()
            self.target_memory.reset("platform_resync", now)
            self._decision = None
            self._last_decision_at = None
            self._last_decision_announced = None
        self._update_target_memory(now, anchor, obs)
        grounded_pid = self.executor.grounded_real_platform_id(obs.world)
        if grounded_pid is None:
            self.decider.observe_absence()
        else:
            self.decider.observe_presence(now, grounded_pid)
        moving = self._record_motion(now, anchor) or self.executor.moving_direction
        need_decision = self._last_decision_at is None or now - self._last_decision_at + _EPS >= float(self.cfg.decision_period_sec)
        if need_decision:
            self._decide_now(now, anchor, obs, moving)
        invalid_before = int(self.executor.transition_invalidations)
        with self._perf_stage("导航·执行器状态机step"):
            cmd, release, fight, events = self.executor.step(obs, self._decision, now, keep_events=True)
        self._events.extend(events)
        if int(self.executor.transition_invalidations) != invalid_before:
            # 换层失败/落点未知：当帧立即作废旧承诺并按真实平台/世界位置重新决策；旧 final 不再自动续跳。
            # decider.invalidate_commitment 只清瞬态承诺，不调用 reset，保留学习/visited/探索冷却。
            self.decider.invalidate_commitment()
            self.target_memory.reset("transition_invalidated", now)
            self._decide_now(now, anchor, obs, moving)
        intent = self._decision.intent if self._decision is not None else ""
        return NavStep(decision=self._decision, command=cmd, release=release, fight=fight, events=tuple(self._events),
                       phase=self.executor.phase, intent=intent)

    # ================================================================== debug 只读打分预览
    @property
    def preview_items(self) -> tuple:
        return self._preview_items

    def preview_update(self, obs: Observation) -> NavStep:
        """只读预览（debug 专用）：同步平台归属 + 降频调用 UtilityDecider.preview()，不执行任何宏动作/不发键/不写状态。

        与生产决策同一套单列表打分（所有可见怪都入列），但：
          * 不进入 Jump/Drop/Climb 等有状态物理阶段，因此不会出现 debug 不按键却卡 DROP_POSITION、进而锁死目标的情况；
          * preview() 在 decider 状态副本上运行，不消耗未知格探索冷却、不提交 committed/方向保持；
          * 返回的 NavStep.command/fight 恒为空，决策文字仅用于审核 score/gate/路线。
        """
        now = float(obs.now)
        anchor = None
        if obs.anchor is not None:
            try:
                ax, ay = float(obs.anchor[0]), float(obs.anchor[1])
                if ax == ax and ay == ay and abs(ax) != float("inf") and abs(ay) != float("inf"):
                    anchor = (ax, ay)
            except (TypeError, ValueError, IndexError):
                anchor = None
        # 预览实例里的 executor 只用于同步“我在哪个平台”的只读上下文；绝不调用 executor.step()。
        self.executor.events = []
        if anchor is None:
            self._motion_hist = []
            return NavStep(decision=self._preview_decision, command=None, release=False, fight=None,
                           events=tuple(self.executor.events), phase="PREVIEW",
                           intent=self._preview_decision.intent if self._preview_decision is not None else "")
        self.executor._sync_platform(anchor, obs.world, float(obs.viewport_width), now)
        moving = self._record_motion(now, anchor)
        need = self._preview_at is None or now - self._preview_at + _EPS >= float(self.cfg.decision_period_sec)
        if need:
            decision = self.decider.preview(
                now, anchor=anchor, world=obs.world, monsters=obs.monsters,
                current_platform=self.executor.current_platform, facing=self.executor.facing,
                moving_direction=moving, on_rope=False, rope_id=None, in_transit_to=None,
            )
            self._preview_at = now
            self._preview_decision = decision
            self._preview_items = tuple(decision.scores)
        decision = self._preview_decision
        return NavStep(decision=decision, command=None, release=False, fight=None,
                       events=tuple(self.executor.events), phase="PREVIEW", intent=decision.intent if decision is not None else "")
