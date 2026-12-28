# -*- coding: utf-8 -*-
"""execution.py —— 原频率运行的执行层：消费决策层 (intent, target_platform_id, direction?)，闭环播放动作。

决策降频，执行不降频：
  * ATTACK：在决策目标平台上用最新帧怪框校验方向提示并交出出招意图；真正按 D 瞬间由 main/采样器再次校验。
  * MOVE_TO / PATROL：持续方向保持、换向/松键；Patrol 在当前平台边缘间往返。
  * TRANSITION：以平台 ID 为唯一持久目标，内部按当前帧位置向路网要下一跳，执行 JUMP_UP / DROP_DOWN / CLIMB_UP / CLIMB_DOWN 物理闭环。
  * CLIMB_OFF：仅在已附着绳上时接受，方向+跳脱离后按目标平台落地校验。
底层只产出 humanlike_control.KeyTimeline 包装成的 NavCommand；不抓屏、不读像素、不发键、不保留任何怪物 track_id。
"""
from __future__ import annotations

from bisect import bisect_right
import math
from pathlib import Path
import random
import statistics

from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig, KeyTimeline, MotionComposer
from logger import format_log_line

from .config import NavigatorConfig
from .constants import (
    CLIMB_DOWN, CLIMB_UP, DROP_DOWN, INTENT_ATTACK, INTENT_CLIMB_OFF, INTENT_MOVE, INTENT_PATROL,
    INTENT_TRANSITION, JUMP_UP, TEMP_PLATFORM_ID, _EPS,
)
from .jump_learning import JumpArm, JumpArmLearner, JumpLearningStore, jump_arm_candidates
from .map_data import MapData, Platform, Rope, resolve_rope_attachments
from .observation import Decision, FightIntent, NavCommand, Observation
from .routing import EdgePlan, TravelPlanner
from .rope_launch import LaunchArm, RopeLaunchLearner, RopePulsePlanner, hold_range_for_bucket
from .rope_learning import RopeLearningStore
from .utility import MonsterCandidate, resolve_attack_direction
from .world import WorldPos


class NavigationExecutor:
    """三状态旧内核的物理执行部分保留为宏动作闭环；顶层选择完全由 UtilityDecider 驱动。"""

    def __init__(self, map_data: MapData, cfg: NavigatorConfig, *, planner: TravelPlanner,
                 hcfg: HumanlikeConfig | None = None, rng: random.Random | None = None,
                 composer: MotionComposer | None = None, rope_profile_path: str | Path | None = None,
                 jump_profile_path: str | Path | None = None) -> None:
        md = map_data or MapData()
        self.cfg = cfg
        self.platforms: tuple[Platform, ...] = tuple(md.platforms)
        self.ropes: tuple[Rope, ...] = tuple(md.ropes)
        self.has_map = bool(self.platforms)
        self.rope_attachments = resolve_rope_attachments(md, cfg)
        self.planner = planner
        self.hcfg = hcfg or HumanlikeConfig()
        self.rng = rng if rng is not None else random.Random()
        self.composer = composer or MotionComposer(self.hcfg, self.rng)
        self._token = 0
        self.events: list[str] = []
        self.attack_eligibility = None      # Navigator 注入：decider.execution_attack_eligible(dx,dy)->bool
        # 抓上后的在线反校准原始样本只属本次运行；已通过门限的 bias 可随独立学习档案恢复。
        self._rope_calib_samples: dict[str, list[float]] = {}
        self._rope_calib_last_x: dict[str, float] = {}
        self._rope_calib_bias: dict[str, float] = {}
        # 长期学习：抓绳臂成功率、脉冲位移增益、保守绳心偏差；rope_profile_path=None 时纯内存（测试/debug）。
        self._rope_launch = RopeLaunchLearner(self.rng)
        self._rope_pulse = RopePulsePlanner(rng=self.rng, humanize_strength=float(self.hcfg.humanize_strength))
        self._rope_store: RopeLearningStore | None = None
        self._last_rope_save_warn: str | None = None
        if rope_profile_path is not None:
            store = RopeLearningStore(rope_profile_path, Path(rope_profile_path).stem, self.ropes, self.cfg)
            store.restore_into(self._rope_launch, self._rope_pulse, self._rope_calib_bias)
            self._rope_store = store
        # 跳跃起跳位置学习：只针对规划器保留的 evidence=observed_jump 上跳边，每段实测区间一个中点候选。
        # jump_profile_path=None 时纯内存（测试/debug 不写真实 data）；给路径时启动恢复、每次结算原子保存。
        self._jump_arm_learner = JumpArmLearner(self.rng)
        self._jump_arms_by_edge: dict[tuple[str, str, str, str], tuple[JumpArm, ...]] = {}
        for arm in jump_arm_candidates(self.planner.edges):
            key = arm.edge_key
            self._jump_arms_by_edge[key] = self._jump_arms_by_edge.get(key, ()) + (arm,)
        self._jump_store: JumpLearningStore | None = None
        self._last_jump_save_warn: str | None = None
        if jump_profile_path is not None:
            jump_store = JumpLearningStore(jump_profile_path, Path(jump_profile_path).stem, self.platforms, self.planner.edges)
            jump_store.restore_into(self._jump_arm_learner)
            self._jump_store = jump_store
        self.reset()

    # ================================================================== 生命周期
    def reset(self) -> None:
        self.current_platform: Platform | None = None
        self.facing = DIR_RIGHT
        self.phase = ""
        self._hold: tuple[int, str, str] | None = None      # (token, direction, kind)
        self._wx_hist: list[tuple[float, float]] = []   # (now, 新鲜小地图世界 x/mm)：绳对准进度、速度、停稳只认它，不用屏幕锚点
        self._patrol_dir: str | None = None
        self._target_platform: Platform | None = None
        self.transition_kind: str | None = None
        self._transition_source: Platform | None = None
        self._rope: Rope | None = None
        self._t0: float | None = None
        self._phase_token: int | None = None
        self._land_samples: list[tuple[float, float]] = []
        self._land_started_at: float | None = None
        self._jump_dir: str | None = None
        self._jump_takeoff_x: float | None = None
        self._jump_approach_dir: str | None = None
        self._jump_settle_until: float | None = None
        self._jump_arm: JumpArm | None = None              # 本次 JUMP_RUN 选中的学习候选臂（仅实测上跳边）
        self._jump_arm_source: str | None = None           # prior/exploit/explore
        self._pending_jump_arm: JumpArm | None = None      # 已真正发出起跳指令、等待落地归因的臂
        self._drop_x: float | None = None
        self._drop_release_at: float | None = None
        self._macro_final_target_id: str | None = None
        self._macro_progress_x: float | None = None
        self._macro_progress_at: float | None = None
        self._align_hold: tuple[int, str] | None = None
        self._align_seen_active = False
        self._align_ref_x: float | None = None
        self._align_ref_t: float | None = None
        self._align_settling = False
        self._align_release_at: float | None = None
        self._align_wait_since: float | None = None
        self._align_pause_until: float | None = None
        self._align_target_x: float | None = None   # 本次对准目标（绳心或扫掠起跳站位）；None=绳心
        self._align_corrections = 0
        self._climb_mode: str | None = None         # CLIMB_UP: SWEEP / INPLACE；CLIMB_DOWN: DOWN
        self._sweep_direction: str | None = None
        self._sweep_launch_side: int = 0            # -1=站在绳左, +1=站在绳右
        self._sweep_offset_mm: float | None = None
        # sweep 脉冲对准状态（与 INPLACE/CLIMB_DOWN 的旧中心对准字段分开）
        self._stage_arm: LaunchArm | None = None
        self._stage_phase: str | None = None         # PULSE / SETTLE
        self._stage_pulse_started_at: float | None = None
        self._stage_pulse_duration: float | None = None
        self._stage_pulse_start_x: float | None = None
        self._stage_pulse_sign: int | None = None
        self._stage_pulse_count = 0
        self._stage_next_pulse_at: float | None = None
        self._stage_attempt_started_at: float | None = None
        self._stage_settle_started_at: float | None = None
        self._stage_settle_prev_x: float | None = None
        self._stage_settle_prev_t: float | None = None
        self._stage_prev_duration: float | None = None
        self._stage_prev_move_mm: float | None = None
        self._stage_prev_direction_sign: int | None = None
        self._stage_last_stop_x: float | None = None
        self._stage_success_recorded = False
        # 意外挂绳识别/自救（非主动GRAB/DESCEND）
        self._rope_hang_rope_id: str | None = None
        self._rope_hang_since: float | None = None
        self._rope_hang_ref_y: float | None = None
        self._rope_recover_token: int | None = None
        self._rope_recover_started_at: float | None = None
        self._rope_recover_start_y: float | None = None
        self._rope_recover_best_y: float | None = None
        self._rope_recover_last_progress_at: float | None = None
        self._rope_recover_land_hits = 0
        self._rope_hang_retry_at: float | None = None
        self._grab_confirmed = False
        self._grab_start_world_y: float | None = None
        self._grab_world_best_y: float | None = None
        self._grab_world_last_y: float | None = None
        self._grab_world_samples = 0
        self._grab_world_y_progress = 0.0
        self._grab_failures = 0
        self._grab_started_at: float | None = None
        self._grab_start_y: float | None = None
        self._grab_best_y: float | None = None
        self._grab_last_progress_at: float | None = None
        self._grab_peak_rise = 0.0
        self._grab_rose = False
        self._grab_near_since: float | None = None
        self._descent_started_at: float | None = None
        self._descent_start_y: float | None = None
        self._descent_left = False
        self._descent_left_at: float | None = None
        self._descent_delay: float | None = None
        self._dismount_start_x: float | None = None   # 爬到顶起跳离绳那一帧的新鲜world.x（无新鲜值用有效绳心）
        self._dismount_land_hits = 0                   # 连续满足“已横移离开绳列且world落在目标平台”的新鲜帧数
        self._world_land_hits = 0                      # 腾空阶段连续满足落地证据的帧数
        self._air_best_world_y: float | None = None    # 本次腾空新鲜world脚底到过的最高点(y最小)
        self._air_apex_at: float | None = None         # 最近一次刷新最高点的时刻
        self._air_left_source = False                  # 是否已观察到离开源平台(不再匹配源/匹配到别处/无所属)
        self._jump_retry_index = 0                     # 本次跳跃宏已用掉的额外重试次数(不含首次)
        self._jump_retry_not_before: float | None = None  # RETRY_WAIT：松键停顿到这个时刻才重新接近起跳/下跳点
        self._local_fallback = False
        self._aborted = False
        # 平台粘性/丢失宽限 + 空中落地世界确认（无 track_id）
        self._platform_lost_since: float | None = None
        self._platform_rebind_candidate: str | None = None
        self._platform_rebind_since: float | None = None
        self._land_unknown_since: float | None = None
        self._transition_invalidations = 0
        self._platform_resync_reason: str | None = None   # ABORT/下绳失败后待用新鲜世界位置恢复真实平台
        self._patrol_diag_obs: tuple | None = None        # 仅诊断：PATROL 观测分类变化时打印一行，不改巡逻决策
        # PATROL 视口覆盖：当前平台 [x1,x2] mm 内已“见到”的区间 [(lo, hi, last_seen_at), ...]（不跨平台/不跨过期）
        self._patrol_coverage: list[tuple[float, float, float]] = []
        self._patrol_coverage_platform: str | None = None
        self._patrol_mode: str | None = None              # None=未开始; WALK=走向未见区; OBSERVE=已看全原地观察; PAUSE=无有效位置暂歇

    def grounded_real_platform_id(self, world: WorldPos | None) -> str | None:
        """只读：新鲜小地图脚底确实匹配当前真实平台且不在换层/绳上时才返回平台 id（探索停留记账用）。"""
        if not self.has_map or self.macro_active or self.on_rope:
            return None
        pos = self._fresh_map_world(world)
        cur = self.current_platform
        if pos is None or cur is None or str(cur.id) == TEMP_PLATFORM_ID:
            return None
        return str(cur.id) if self._platform_matches_world(cur, pos) else None

    def _mark_transition_invalidated(self) -> None:
        # 单调计数：换层失败/丢弃且旧目标承诺不再可靠；成功着陆/主动抢占不计。
        self._transition_invalidations += 1

    @property
    def transition_invalidations(self) -> int:
        return self._transition_invalidations

    @property
    def patrol_direction(self) -> str | None:
        """只读：执行器当前 PATROL 保持键的实际方向（到边反向后的值，不在巡逻时为 None）。"""
        if self.phase == "HOLD" and self._hold is not None and self._hold[2] == "PATROL":
            return self._hold[1]
        return None

    @property
    def token(self) -> int:
        return self._token

    def _emit(self, message: str, level: str = "INFO") -> None:
        self.events.append(format_log_line("nav", level, message))

    # ------------------------------------------------------------------ 爬绳学习档案（只读诊断 / 即时原子保存）
    @property
    def rope_profile_path(self) -> Path | None:
        return None if self._rope_store is None else self._rope_store.path

    @property
    def rope_learning_summary(self) -> str | None:
        return None if self._rope_store is None else self._rope_store.data.summary()

    @property
    def rope_learning_warnings(self) -> tuple[str, ...]:
        return () if self._rope_store is None else tuple(self._rope_store.warnings)

    @property
    def rope_learning_save_error(self) -> str | None:
        return None if self._rope_store is None else self._rope_store.last_save_error

    def _persist_rope_learning(self, reason: str) -> bool:
        store = self._rope_store
        if store is None:
            return True
        if store.save(self._rope_launch, self._rope_pulse, self._rope_calib_bias):
            self._last_rope_save_warn = None
            return True
        error = store.last_save_error or "unknown"
        if self._last_rope_save_warn != error:
            self._last_rope_save_warn = error
            self._emit(f"ROPE_LEARNING_SAVE_FAILED reason={reason} path={store.path} error={error} -> 内存学习继续，不改地图JSON", "WARN")
        return False

    # ------------------------------------------------------------------ 跳跃起跳位置学习（只读诊断 / 即时原子保存）
    @property
    def jump_profile_path(self) -> Path | None:
        return None if self._jump_store is None else self._jump_store.path

    @property
    def jump_learning_summary(self) -> str | None:
        return None if self._jump_store is None else self._jump_store.data.summary()

    @property
    def jump_learning_warnings(self) -> tuple[str, ...]:
        return () if self._jump_store is None else tuple(self._jump_store.warnings)

    @property
    def jump_learning_save_error(self) -> str | None:
        return None if self._jump_store is None else self._jump_store.last_save_error

    def _persist_jump_learning(self, reason: str) -> bool:
        store = self._jump_store
        if store is None:
            return True
        if store.save(self._jump_arm_learner):
            self._last_jump_save_warn = None
            return True
        error = store.last_save_error or "unknown"
        if self._last_jump_save_warn != error:
            self._last_jump_save_warn = error
            self._emit(f"JUMP_LEARNING_SAVE_FAILED reason={reason} path={store.path} error={error} -> 内存学习继续，不改地图JSON", "WARN")
        return False

    def _jump_arms_for_edge(self, edge: EdgePlan) -> tuple[JumpArm, ...]:
        if edge.kind != JUMP_UP or str(edge.evidence or "") != "observed_jump":
            return ()
        direction = str(edge.jump_direction or "")
        return self._jump_arms_by_edge.get((str(edge.src_id), str(edge.dst_id), str(edge.kind), direction), ())

    def _choose_jump_arm(self, edge: EdgePlan) -> tuple[JumpArm | None, str]:
        arms = self._jump_arms_for_edge(edge)
        if not arms:
            return None, ""
        arm, source = self._jump_arm_learner.choose(arms, epsilon=float(self.cfg.jump_arm_explore_epsilon))
        if arm is not None:
            success, fail = self._jump_arm_learner.stats(arm)
            self._emit(
                f"JUMP_ARM_SELECT {arm.label} source={source} stats=success:{success} fail:{fail} candidates={len(arms)}"
            )
        return arm, source

    def _settle_pending_jump(self, outcome: str, reason: str) -> None:
        """一次已发出的实测上跳尝试获得确认落点：成功/失败各记一次并立即落盘。"""
        arm = self._pending_jump_arm
        if arm is None or self.transition_kind != JUMP_UP:
            return
        self._pending_jump_arm = None
        if outcome == "success":
            self._jump_arm_learner.record_success(arm)
        else:
            self._jump_arm_learner.record_fail(arm)
        success, fail = self._jump_arm_learner.stats(arm)
        saved = self._persist_jump_learning(f"jump_{outcome}")
        tail = "" if saved else " -> 写盘失败，仅保留内存计数"
        self._emit(f"JUMP_LEARN outcome={outcome} {arm.label} reason={reason} stats=success:{success} fail:{fail}{tail}")

    # ------------------------------------------------------------------ 只读执行状态
    @property
    def on_rope(self) -> bool:
        return self.phase in ("GRAB", "DESCEND")

    @property
    def rope_id(self) -> str | None:
        return None if self.on_rope is False or self._rope is None else str(self._rope.id)

    @property
    def macro_active(self) -> bool:
        return self.phase not in ("", "HOLD")

    @property
    def macro_final_target_id(self) -> str | None:
        """只读诊断：正在执行的换层宏最终目标平台（多跳时不同于本跳 _target_platform）；空闲为 None。"""
        return self._macro_final_target_id if self.macro_active else None

    @property
    def moving_direction(self) -> str | None:
        if self.phase == "HOLD" and self._hold is not None:
            return self._hold[1]
        return None

    @property
    def platform_sync_pending(self) -> bool:
        """只读：宏结束后平台归属仍在待重同步/重绑确认中；此间禁止启动新转换。"""
        return (not self.macro_active) and (self._platform_resync_reason is not None or self._platform_rebind_since is not None)

    @property
    def in_transit_to(self) -> str | None:
        if self.macro_active and self.transition_kind in (JUMP_UP, DROP_DOWN, CLIMB_UP, CLIMB_DOWN) and self._target_platform is not None:
            return str(self._target_platform.id)
        return None

    # ================================================================== 小工具 / 指令构造
    def _next_token(self) -> int:
        self._token += 1
        return self._token

    def _dir_key(self, direction: str) -> str:
        return self.hcfg.key_left if direction == DIR_LEFT else self.hcfg.key_right

    def _make_command(self, kind: str, timeline: KeyTimeline, *, continuous: bool = True) -> NavCommand:
        keys = tuple(dict.fromkeys(str(h.key) for h in timeline.holds))
        return NavCommand(self._next_token(), kind, keys, timeline, continuous)

    def _dir_timeline(self, direction: str, tag: str = "hold_direction") -> KeyTimeline:
        tl = KeyTimeline()
        tl.add(self._dir_key(direction), 0.0, float(self.cfg.hold_max_sec), tag)
        return tl

    def _tap_len(self) -> float:
        return max(0.02, float(self.composer.sample_jump_tap()))

    def _jump_timeline(self, direction: str) -> KeyTimeline:
        tl = self._dir_timeline(direction, "run_jump_direction_hold")
        gap = float(self.composer.sample_chord_stagger())       # 新默认：方向先下，space 错开10–35ms；旧模式=0
        tap = self._tap_len()
        tl.add(self.hcfg.key_jump, gap, gap + tap, "jump_tap")
        return tl

    # 抓取时间线统一由 MotionComposer 生成：扫掠 plan_sweep_grab / 原地 plan_jump_climb（都是 Up 先于 jump）。

    def _down_timeline(self) -> KeyTimeline:
        tl = KeyTimeline()
        tl.add("down", 0.0, float(self.cfg.hold_max_sec), "hold_down_slide")
        return tl

    def _drop_timeline(self) -> KeyTimeline:
        cfg = self.cfg
        if float(self.hcfg.humanize_strength) > 0.0:
            # 实测重标定：down 按住是双成分重尾（短约0.15–0.47s占83%，长约0.49–1.55s占17%）；
            # down 已按住时叠的 space 用更短的 down_jump_tap（实测均值123.5ms），先 down 后正错开 pre 再点 space。
            total = float(self.composer.sample_down_hold())
            pre = float(self.composer.sample_chord_stagger())
            tap = float(self.composer.sample_down_jump_tap())
            total = max(total, tap + 0.015)          # 极端边界：保证 space 完整落在 down 按住期间
        else:
            total = max(float(cfg.drop_pre_sec) + 0.10, float(self.composer.jittered_wait(cfg.drop_total_sec)))
            pre = min(float(self.composer.jittered_wait(cfg.drop_pre_sec)), total * 0.4)
            tap = max(0.03, float(self.composer.jittered_wait(self.hcfg.jump_tap_sec)))
        # 极端边界仍保证 pre 非负且 space 完全包含于 down。
        pre = max(0.0, min(pre, max(0.0, total - tap)))
        tl = KeyTimeline()
        tl.add("down", 0.0, total, "hold_down_for_drop")
        tl.add(self.hcfg.key_jump, pre, min(total, pre + tap), "jump_tap_while_down")
        return tl

    def _ensure_hold(self, kind: str, direction: str, tag: str) -> NavCommand | None:
        # 顶层移动/巡逻才把 phase 设为 HOLD；JUMP_RUN/DROP_POSITION 等宏阶段有自己的 phase，不能被保持键覆盖。
        if self.phase == "":
            self.phase = "HOLD"
            self._hold = None
        if self._hold is not None and self._hold[1] == direction:
            self._hold = (self._hold[0], direction, kind)
            return None
        cmd = self._make_command(kind, self._dir_timeline(direction, tag))
        self._hold = (cmd.token, direction, kind)
        self.facing = direction
        return cmd

    def _clear_hold(self) -> bool:
        if self._hold is not None:
            self._hold = None
            return True
        return False

    # 只有仍在地面走位/助跑/对准的宏阶段可被新决策抢占；一旦腾空/抓绳/贴绳下降，必须让物理闭环走完。
    _PREEMPTIBLE_GROUND_PHASES = frozenset({"JUMP_RUN", "DROP_POSITION", "DROP_WAIT_RELEASE", "DROP_PAUSE", "ROPE_ALIGN", "ALIGN_PAUSE"})

    def _clear_transition_fields(self) -> None:
        if self._pending_jump_arm is not None:
            # 未结算的已起跳尝试（追踪丢失/抢占/超时/落点未知/意外挂绳等）：截断样本，不计成功也不计失败。
            self._emit(f"JUMP_ATTEMPT_DISCARDED {self._pending_jump_arm.label} -> 未确认落地结果，不计成败")
            self._pending_jump_arm = None
        self.phase = ""
        self._target_platform = None
        self._macro_final_target_id = None
        self._macro_progress_x = None
        self._macro_progress_at = None
        self.transition_kind = None
        self._transition_source = None
        self._rope = None
        self._t0 = None
        self._phase_token = None
        self._land_samples = []
        self._land_started_at = None
        self._land_unknown_since = None
        self._jump_dir = None
        self._jump_takeoff_x = None
        self._jump_approach_dir = None
        self._jump_settle_until = None
        self._jump_arm = None
        self._jump_arm_source = None
        self._pending_jump_arm = None
        self._drop_x = None
        self._drop_release_at = None
        self._reset_align_fields()
        self._align_target_x = None
        self._climb_mode = None
        self._sweep_direction = None
        self._sweep_launch_side = 0
        self._sweep_offset_mm = None
        self._stage_arm = None
        self._stage_phase = None
        self._stage_pulse_started_at = None
        self._stage_pulse_duration = None
        self._stage_pulse_start_x = None
        self._stage_pulse_sign = None
        self._stage_pulse_count = 0
        self._stage_next_pulse_at = None
        self._stage_attempt_started_at = None
        self._stage_settle_started_at = None
        self._stage_settle_prev_x = None
        self._stage_settle_prev_t = None
        self._stage_prev_duration = None
        self._stage_prev_move_mm = None
        self._stage_prev_direction_sign = None
        self._stage_last_stop_x = None
        self._stage_success_recorded = False
        self._grab_failures = 0
        self._grab_confirmed = False
        self._grab_start_world_y = None
        self._grab_world_best_y = None
        self._grab_world_last_y = None
        self._grab_world_samples = 0
        self._grab_world_y_progress = 0.0
        self._dismount_start_x = None
        self._dismount_land_hits = 0
        self._world_land_hits = 0
        self._air_best_world_y = None
        self._air_apex_at = None
        self._air_left_source = False
        self._jump_retry_index = 0
        self._jump_retry_not_before = None
        self._rope_hang_rope_id = None
        self._rope_hang_since = None
        self._rope_hang_ref_y = None
        self._rope_recover_token = None
        self._rope_recover_started_at = None
        self._rope_recover_start_y = None
        self._rope_recover_best_y = None
        self._rope_recover_last_progress_at = None
        self._rope_recover_land_hits = 0
        self._rope_hang_retry_at = None

    def _reset_align_fields(self) -> None:
        self._align_hold = None
        self._align_seen_active = False
        self._align_ref_x = None
        self._align_ref_t = None
        self._align_settling = False
        self._align_release_at = None
        self._align_wait_since = None
        self._align_pause_until = None
        self._align_corrections = 0

    # ================================================================== 平台绑定 / 观测换算
    def _make_temp_platform(self, anchor: tuple[float, float], world: WorldPos, viewport_width: float) -> Platform:
        ax = float(anchor[0])
        x1 = float(world.x) - ax
        x2 = x1 + float(viewport_width)
        return Platform(TEMP_PLATFORM_ID, x1, x2, float(world.y))

    def _local_world(self, anchor: tuple[float, float]) -> WorldPos:
        return WorldPos(anchor[0], anchor[1] + float(self.cfg.feet_offset_y_px), "screen_local")

    def _match_map_platform(self, world: WorldPos | None) -> Platform | None:
        if not self.has_map or world is None:
            return None
        wx, wy = float(world.x), float(world.y)
        if not (math.isfinite(wx) and math.isfinite(wy)):
            return None
        tol = float(self.cfg.platform_land_y_tol_mm)
        x_tol = float(self.cfg.platform_end_tol_mm)
        chosen, best_key = None, None
        for p in self.platforms:
            if not p.contains_x(wx, tol=x_tol):
                continue
            dy = abs(p.y_at(wx) - wy)
            if dy > tol + _EPS:
                continue
            dx = 0.0 if p.contains_x(wx) else min(abs(wx - p.x1), abs(wx - p.x2))
            key = (dy, dx, p.id)
            if best_key is None or key < best_key:
                best_key, chosen = key, p
        return chosen

    def _platform_matches_world(self, platform: Platform | None, world: WorldPos | None) -> bool:
        if platform is None or world is None or platform.id == TEMP_PLATFORM_ID or not self.has_map:
            return False
        wx, wy = float(world.x), float(world.y)
        if not (math.isfinite(wx) and math.isfinite(wy)):
            return False
        if abs(wy - float(platform.y_at(wx))) > float(self.cfg.platform_land_y_tol_mm) + _EPS:
            return False
        return platform.contains_x(wx, tol=float(self.cfg.platform_land_x_margin_mm))

    def _sync_platform(self, anchor: tuple[float, float], world: WorldPos | None, viewport_width: float, now: float) -> None:
        """空闲时的平台归属：粘性保持 + 切换连续确认 + 世界脚底短暂失配宽限（绝不因单帧未知立刻降级 __temp__）。"""
        if self.macro_active:
            return
        cfg = self.cfg
        cur = self.current_platform
        cur_real = cur is not None and str(cur.id) != TEMP_PLATFORM_ID
        real = self._match_map_platform(world) if (self.has_map and world is not None) else None
        fresh = self._fresh_map_world(world) is not None
        resync = self._platform_resync_reason

        if cur_real and world is not None and self._platform_matches_world(cur, world):
            # 重叠平台共享边界：当前平台仍吻合就保持，不因另一平台更近的单帧噪声翻转。
            self._platform_lost_since = None
            self._platform_rebind_candidate = None
            self._platform_rebind_since = None
            self._local_fallback = False
            if resync is not None and fresh:
                self._platform_resync_reason = None
                self._emit(f"PLATFORM_RESYNCED keep={cur.id} reason={resync} world=({float(world.x):.2f},{float(world.y):.2f})")
            return

        if resync is not None and cur_real:
            # 丢观测/下绳失败后：只认新鲜的黄点位置；一帧明确匹配另一真实平台就立即重绑，不等连续确认窗。
            if not fresh:
                return
            if real is not None:
                old_id = str(cur.id)
                self.current_platform = real
                self._platform_resync_reason = None
                self._platform_lost_since = None
                self._platform_rebind_candidate = None
                self._platform_rebind_since = None
                self._local_fallback = False
                self._mark_transition_invalidated()   # 让 Navigator 丢弃基于旧平台作出的承诺并立即重算
                self._emit(f"PLATFORM_REBOUND {old_id}->{real.id} reason=resync_after_{resync} "
                           f"world=({float(world.x):.2f},{float(world.y):.2f}) -> 重锁/失败后立即回到真实平台")
                return

        if real is not None:
            if cur_real:
                # 当前平台确实不再吻合：另一真实平台必须连续匹配 platform_rebind_confirm_sec 才切换。
                self._platform_lost_since = None
                if self._platform_rebind_candidate == str(real.id) and self._platform_rebind_since is not None:
                    if now - self._platform_rebind_since + _EPS >= float(cfg.platform_rebind_confirm_sec):
                        old_id = str(cur.id)
                        self.current_platform = real
                        self._platform_rebind_candidate = None
                        self._platform_rebind_since = None
                        self._mark_transition_invalidated()   # 平台归属变了：旧承诺不能再沿用
                        self._emit(f"PLATFORM_REBOUND {old_id}->{real.id} reason=confirmed world=({float(world.x):.2f},{float(world.y):.2f})")
                else:
                    self._platform_rebind_candidate = str(real.id)
                    self._platform_rebind_since = now
                self._local_fallback = False
                return
            # 首次绑定或从真正降级后的临时状态恢复：立即绑定真实平台
            if cur is None or str(cur.id) != str(real.id):
                self._emit(f"PLATFORM_BOUND platform={real.id} world=({float(world.x):.2f},{float(world.y):.2f})")
            self.current_platform = real
            self._platform_resync_reason = None
            self._platform_lost_since = None
            self._platform_rebind_candidate = None
            self._platform_rebind_since = None
            self._local_fallback = False
            return

        # 没有找到任何匹配的真实平台（世界坐标 None、在绳上/空中或小地图瞬态量化）
        if cur_real:
            if self._platform_lost_since is None:
                self._platform_lost_since = now
                w_txt = "None" if world is None else f"({float(world.x):.2f},{float(world.y):.2f})"
                self._emit(f"PLATFORM_LOST_HOLD keep={cur.id} world={w_txt} grace={float(cfg.platform_lost_grace_sec):g}s")
            if now - self._platform_lost_since + _EPS <= float(cfg.platform_lost_grace_sec):
                return          # 宽限内保留最后可信真实平台；不创建临时平台、不影响平台锁
            self._emit(
                f"PLATFORM_LOST_FALLBACK last={cur.id} after={now - self._platform_lost_since:.2f}s "
                f"-> 退化到 {TEMP_PLATFORM_ID} 本地临时平台（仅层内移动/攻击，不写学习档案）",
                level="WARN",
            )
        # 首次无任何真实平台可绑定（无地图/世界缺失/世界不匹配）也属于进入 __temp__ 退化态：
        # 记一条 WARN；之后 cur 已是 __temp__ 不再重复刷屏，直到恢复到真实平台后再次退化。
        if cur is None:
            reason = "no_map" if not self.has_map else ("world_unavailable" if world is None else "no_matching_platform")
            w_txt = "None" if world is None else f"({float(world.x):.2f},{float(world.y):.2f})"
            self._emit(
                f"PLATFORM_TEMP_FALLBACK reason={reason} world={w_txt} "
                f"-> 无真实平台可绑定，退化到 {TEMP_PLATFORM_ID} 本地临时平台（仅层内移动/攻击，不写学习档案）",
                level="WARN",
            )
        self._local_fallback = True
        self._platform_rebind_candidate = None
        self._platform_rebind_since = None
        if world is not None and self.has_map:
            self._current_temp_world = world
            self.current_platform = self._make_temp_platform(anchor, world, viewport_width)
        else:
            lw = self._local_world(anchor)
            self.current_platform = self._make_temp_platform(anchor, lw, viewport_width)

    def _record_wx(self, now: float, world: WorldPos | None) -> None:
        """只记录本帧小地图黄点直接定位的 x/mm；世界 x 的推进/速度/停稳才是绳对准的物理量。"""
        if self._fresh_map_world(world) is None:
            return
        now, wx = float(now), float(world.x)
        if self._wx_hist and abs(now - self._wx_hist[-1][0]) <= _EPS:
            self._wx_hist[-1] = (now, wx)
        else:
            self._wx_hist.append((now, wx))
        horizon = float(self.cfg.rope_velocity_window_sec)
        while len(self._wx_hist) > 2 and now - self._wx_hist[0][0] > horizon + _EPS:
            self._wx_hist.pop(0)

    def _velocity_world_mm_s(self) -> float:
        if len(self._wx_hist) < 2:
            return 0.0
        t0, x0 = self._wx_hist[0]
        t1, x1 = self._wx_hist[-1]
        dt = t1 - t0
        if dt + _EPS < float(self.cfg.rope_velocity_min_span_sec):
            return 0.0
        return (x1 - x0) / dt

    # ================================================================== 落地确认
    def _push_land_sample(self, now: float, feet: float) -> None:
        self._land_samples.append((float(now), float(feet)))
        cutoff = now - 0.8
        while len(self._land_samples) > 4 and self._land_samples[0][0] < cutoff:
            self._land_samples.pop(0)

    def _landing_stable(self, now: float) -> bool:
        cfg = self.cfg
        if self._land_started_at is None or now - self._land_started_at + _EPS < float(cfg.land_min_air_sec):
            return False
        window = float(cfg.land_stable_sec)
        recent = [(t, y) for t, y in self._land_samples if t >= now - window - _EPS]
        if len(recent) < 3:
            return False
        if recent[-1][0] - recent[0][0] + _EPS < window * 0.70:
            return False
        ys = [y for _t, y in recent]
        return (max(ys) - min(ys)) <= float(cfg.land_stable_tol_px) + _EPS

    def _start_air_world_tracking(self, now: float, world: WorldPos | None) -> None:
        """起跳/下跳/离绳瞬间建立世界脚底轨迹基线：之后只有观测到离开源平台并出现下落/停顶证据才算落地。"""
        pos = self._fresh_map_world(world)
        self._air_best_world_y = None if pos is None else float(pos.y)
        self._air_apex_at = float(now) if pos is not None else None
        self._air_left_source = False
        self._world_land_hits = 0

    def _landed_on(self, target: Platform, world: WorldPos | None) -> bool:
        if world is None:
            return False
        cfg = self.cfg
        wx = float(world.x)
        if abs(float(world.y) - float(target.y_at(wx))) > float(cfg.platform_land_y_tol_mm) + _EPS:
            return False
        margin = float(cfg.platform_land_x_margin_mm)
        return target.x1 - margin <= wx <= target.x2 + margin

    def _direction_into_platform(self, target: Platform, wx: float) -> str:
        wx = float(wx)
        if wx < target.x1 - _EPS:
            return DIR_RIGHT
        if wx > target.x2 + _EPS:
            return DIR_LEFT
        if wx < target.center_x - _EPS:
            return DIR_RIGHT
        if wx > target.center_x + _EPS:
            return DIR_LEFT
        return self.facing

    # ------------------------------------------------------------------ 换层成功/失败收尾
    def _finish_macro(self, target: Platform, reason: str) -> tuple[None, bool]:
        kind = self.transition_kind
        if kind == JUMP_UP and self._pending_jump_arm is not None:
            self._settle_pending_jump("success", reason)
        self.current_platform = target
        self._platform_resync_reason = None
        self._platform_lost_since = None
        self._platform_rebind_candidate = None
        self._platform_rebind_since = None
        self._local_fallback = False
        self._clear_hold()
        self._clear_transition_fields()
        self._emit(f"DONE {kind} on={target.id} reason={reason}")
        return None, True

    def _fail_macro(self, target: Platform | None, world: WorldPos | None, now: float, reason: str) -> tuple[None, bool]:
        kind = self.transition_kind
        src = self._transition_source
        actual = self._match_map_platform(world) if (self.has_map and world is not None) else None
        if kind == JUMP_UP and actual is not None and self._pending_jump_arm is not None:
            # 只有确认落到真实平台（源或落错平台）才把本次算失败；actual=None 的未决路径随后由清状态丢弃。
            self._settle_pending_jump("fail", reason)
        if actual is not None:
            self.current_platform = actual
            self._platform_lost_since = None
            self._platform_resync_reason = None
        # 跳跃失败但落回源平台：先不封锁/不作废旧承诺，松键停顿后原目标再试；首次+N次重试全用完才 mark_blocked。
        if (kind in (JUMP_UP, DROP_DOWN) and src is not None and target is not None
                and actual is not None and str(actual.id) == str(src.id)):
            max_retries = int(self.cfg.jump_retries)
            if self._jump_retry_index < max_retries:
                self._jump_retry_index += 1
                saved_kind, saved_src, saved_target = kind, src, target
                saved_final = self._macro_final_target_id
                saved_retry = self._jump_retry_index
                self._emit(
                    f"JUMP_RETRY_SCHEDULED kind={kind} {src.id}->{target.id} retry={saved_retry}/{max_retries} "
                    f"attempt={saved_retry + 1}/{max_retries + 1} reason={reason} world=({float(world.x):.2f},{float(world.y):.2f}) "
                    f"-> 落回起跳平台，暂不封锁路线；松键停顿{float(self.cfg.jump_retry_pause_sec):.2f}s后重试原目标"
                )
                self._clear_hold()
                self._clear_transition_fields()
                self.transition_kind = saved_kind
                self._transition_source = saved_src
                self._target_platform = saved_target
                self._macro_final_target_id = saved_final
                self._jump_retry_index = saved_retry
                self.phase = "RETRY_WAIT"
                self._jump_retry_not_before = float(now) + self.composer.sample_pause("retry_pause", float(self.cfg.jump_retry_pause_sec))
                return None, True
            if max_retries > 0:
                self._emit(
                    f"JUMP_RETRY_EXHAUSTED kind={kind} {src.id}->{target.id} attempts={self._jump_retry_index + 1}/{max_retries + 1} "
                    f"retries={self._jump_retry_index}/{max_retries} reason={reason} -> 重试用尽，封锁该路线{float(self.cfg.failed_transition_cooldown_sec):g}s"
                )
        rope = self._rope
        if rope is not None and kind in (CLIMB_UP, CLIMB_DOWN):
            self.planner.cool_rope(rope.id, now)
        if target is not None and src is not None and kind is not None:
            # 只有明确落到另一个真实平台才算该路线失败并封锁；actual unknown 不走这里（见 _resolve_landing）。
            self.planner.mark_blocked(src.id, target.id, kind, now)
        actual_id = "unknown" if actual is None else str(actual.id)
        expected = "?" if target is None else str(target.id)
        self._emit(f"TRANSITION_FAILED kind={kind} expected={expected} actual={actual_id} reason={reason}")
        self._mark_transition_invalidated()
        self._clear_hold()
        self._clear_transition_fields()
        return None, True

    def _resolve_landing(self, target: Platform, world: WorldPos | None, now: float, kind_label: str,
                         fail_reason: str, *, success_reason: str = "landed",
                         allow_climb_rope: bool = False, world_first: bool = False) -> tuple[None, bool] | None:
        """空中阶段统一落地判定；None=继续观察。

        默认等锚点 y 稳定后再判；world_first=True 时（方向键持续按住的跳跃）优先用新鲜小地图 world 脚底：
        腾空满 land_min_air_sec 后连续 land_world_confirm_samples 帧匹配真实平台即立即收尾/判落错并松方向键，
        避免落地后仍在行走使锚点 y 不稳、方向键一直按到平台外。
        - 新鲜小地图世界脚底由平台归属解析为 actual；仅 actual 就是 target 才成功收尾，不接受仅几何容差命中。
        - 锚点稳定但世界坐标在绳上/空中/缺失，匹配不到任何真实平台：先保留观察 landing_unknown_timeout_sec；
          超时按“观测无法确认”丢弃本次、释放按键、保留原平台，不封锁路线、不改平台锁。
        - 匹配到明确另一真实平台 -> 真正落错平台，才记失败并封锁 source->target。
        """
        if world_first:
            cfg = self.cfg
            started = self._land_started_at
            in_air_long_enough = started is not None and now - started + _EPS >= float(cfg.land_min_air_sec)
            pos = self._fresh_map_world(world)
            actual_now = self._match_map_platform(pos) if (pos is not None and self.has_map) else None
            source = self._transition_source
            source_id = None if source is None else str(source.id)
            descent_mm = None
            since_apex = None
            if pos is not None:
                wy = float(pos.y)
                # 轨迹最高点：上升时 world y 持续减小；松开/吸住后 y 停止下降或开始回升(增大)。
                if self._air_best_world_y is None or wy < self._air_best_world_y - 1e-9:
                    self._air_best_world_y = wy
                    self._air_apex_at = float(now)
                if self._air_apex_at is None:
                    self._air_apex_at = float(now)
                if actual_now is None or (source_id is not None and str(actual_now.id) != source_id):
                    self._air_left_source = True
                descent_mm = wy - float(self._air_best_world_y)
                since_apex = float(now) - float(self._air_apex_at)
            actual = actual_now if (in_air_long_enough and actual_now is not None) else None
            landing_ready = False
            if actual is not None and pos is not None and descent_mm is not None and since_apex is not None:
                # 源平台在“已观察离台”之前只信任起跳初段之后的帧：按键延迟/起跳初段仍贴源一律不算落地，
                # 但小地图腾空段全被遮挡(无fresh离台帧)而真实落回源时，超过最短飞行时长仍可确认失败并松键。
                early_source_contact = (
                    source_id is not None and str(actual.id) == source_id and not self._air_left_source
                    and (now - float(started)) + _EPS < float(cfg.land_source_confirm_min_sec)
                )
                # 上升途中穿过目标高度也不算，必须等 world 脚底自最高点实际回落，或在平台顶停住足够久。
                landing_ready = (not early_source_contact) and (
                    descent_mm + _EPS >= float(cfg.land_descent_confirm_mm)
                    or since_apex + _EPS >= float(cfg.land_apex_plateau_sec)
                )
            if actual is not None and landing_ready:
                self._world_land_hits += 1
                need = int(cfg.land_world_confirm_samples)
                if self._world_land_hits >= need:
                    self._world_land_hits = 0
                    air_txt = (
                        f"apex_drop={descent_mm:.2f}mm since_apex={since_apex:.2f}s "
                        f"left_source={str(self._air_left_source).lower()}"
                    )
                    # 只认小地图平台归属解析出的 actual：即使另一平台的斜坡/表面落进 target 的几何容差，
                    # actual != target 也只能按落错平台失败/重试，不能把源平台或其他平台记成已到达。
                    if str(actual.id) == str(target.id):
                        self._emit(
                            f"AIR_WORLD_LANDED kind={kind_label} target={target.id} actual={actual.id} "
                            f"world=({float(pos.x):.2f},{float(pos.y):.2f}) elapsed={now - float(started):.2f}s "
                            f"hits={need}/{need} {air_txt} -> 新鲜小地图脚底已过顶点并落真实平台，立即松方向键收尾"
                        )
                        return self._finish_macro(target, success_reason)
                    return self._fail_macro(target, pos, now, fail_reason)
            else:
                self._world_land_hits = 0
            if started is not None and now - float(started) + _EPS >= float(cfg.air_unconfirmed_timeout_sec):
                self._emit(
                    f"AIR_LANDING_TIMEOUT kind={kind_label} target={target.id} elapsed={now - float(started):.2f}s "
                    f"world_src={'None' if world is None else (str(world.source) or 'unknown')} -> 未确认落地，丢弃本次并释放按键（不封锁路线）"
                )
                self._mark_transition_invalidated()
                self._clear_hold()
                self._clear_transition_fields()
                self._platform_resync_reason = "air_timeout"
                return None, True
        if not self._landing_stable(now):
            self._land_unknown_since = None
            return None
        actual = self._match_map_platform(world) if (self.has_map and world is not None) else None
        if actual is not None and not (allow_climb_rope and self.on_rope) and str(actual.id) == str(target.id):
            return self._finish_macro(target, success_reason)
        if actual is None or (allow_climb_rope and self.on_rope):
            if self._land_unknown_since is None:
                self._land_unknown_since = now
                w_txt = "None" if world is None else f"({float(world.x):.2f},{float(world.y):.2f})"
                keep = getattr(self.current_platform, "id", "?")
                self._emit(f"LANDING_UNCERTAIN kind={kind_label} target={target.id} world={w_txt} keep={keep} -> 锚点稳定但世界脚底未匹配平台，继续观察{float(self.cfg.landing_unknown_timeout_sec):g}s")
            if now - self._land_unknown_since + _EPS < float(self.cfg.landing_unknown_timeout_sec):
                return None
            keep = getattr(self.current_platform, "id", "?")
            self._emit(f"LANDING_UNKNOWN_CENSOR kind={kind_label} target={target.id} -> 观测无法确认落点，丢弃本次并保留平台={keep}（不封锁路线）")
            self._mark_transition_invalidated()
            self._clear_hold()
            self._clear_transition_fields()
            return None, True
        return self._fail_macro(target, world, now, fail_reason)

    # ================================================================== 意外挂绳识别 / Up 自救
    def _detect_rope_hang(self, world: WorldPos | None) -> Rope | None:
        """新鲜world不匹配任何真实平台、却贴在绳心 x 与绳纵向范围内 → 疑似意外挂在绳上。"""
        pos = self._fresh_map_world(world)
        if pos is None or not self.ropes:
            return None
        if self.has_map and self._match_map_platform(pos) is not None:
            return None
        cfg = self.cfg
        wx, wy = float(pos.x), float(pos.y)
        tol = float(cfg.rope_hang_x_tol_mm)
        for rope in self.ropes:
            if abs(wx - float(rope.x)) > tol + _EPS:
                continue
            top, bottom = float(rope.top_y), float(rope.bottom_y)
            if min(top, bottom) - _EPS <= wy <= max(top, bottom) + _EPS:
                return rope
        return None

    def _advance_rope_hang_candidate(self, rope: Rope, world: WorldPos, now: float) -> bool:
        """连续观察同一绳、world_y基本不动的确认窗，过滤仅从绳旁路过的下落样本。"""
        cfg = self.cfg
        rid = str(rope.id)
        wy = float(world.y)
        stable = float(cfg.rope_hang_y_stable_mm)
        if (self._rope_hang_rope_id != rid or self._rope_hang_since is None
                or self._rope_hang_ref_y is None or abs(wy - float(self._rope_hang_ref_y)) > stable + _EPS):
            self._rope_hang_rope_id = rid
            self._rope_hang_ref_y = wy
            self._rope_hang_since = float(now)
            return False
        return float(now) - float(self._rope_hang_since) + _EPS >= float(cfg.rope_hang_confirm_sec)

    def _begin_rope_recovery(self, rope: Rope, world: WorldPos, now: float, *, context: str) -> NavCommand:
        """丢弃当前空中/地面动作，停止 MOVE：按住 Up 沿这根绳爬到最近的上层附着平台。"""
        cfg = self.cfg
        pos = self._fresh_map_world(world)
        wy = float(pos.y) if pos is not None else float(world.y)
        ends = self.rope_attachments.get(str(rope.id))
        target = None
        if ends is not None:
            target = ends[1] if ends[1] is not None else ends[0]
        if target is None and self.has_map:
            cands = [p for p in self.platforms
                     if p.contains_x(float(rope.x), tol=float(cfg.rope_attach_x_margin_mm))
                     and float(p.y_at(float(rope.x))) <= wy + _EPS]
            target = max(cands, key=lambda p: float(p.y_at(float(rope.x)))) if cands else None
        self._clear_hold()
        self._clear_transition_fields()
        self._rope = rope
        self.transition_kind = "ROPE_RECOVER"
        self._target_platform = target
        self._macro_final_target_id = None if target is None else str(target.id)
        self._transition_source = None
        self._t0 = float(now)
        self.phase = "ROPE_RECOVER"
        self._rope_recover_started_at = float(now)
        self._rope_recover_start_y = wy
        self._rope_recover_best_y = wy
        self._rope_recover_last_progress_at = float(now)
        self._rope_recover_land_hits = 0
        self._rope_hang_retry_at = None
        tl = KeyTimeline()
        tl.add(self.hcfg.key_up, 0.0, float(cfg.hold_max_sec), "rope_recover_hold_up")
        cmd = self._make_command("ROPE_RECOVER", tl, continuous=True)
        self._rope_recover_token = cmd.token
        target_txt = "?" if target is None else str(target.id)
        self._emit(
            f"UNEXPECTED_ROPE_HANG rope={rope.id} world=({float(world.x):.2f},{float(world.y):.2f}) context={context} "
            f"-> 角色未到任何平台却挂在绳列，立即停止MOVE/释放原按键，按住 Up 爬向最近上层平台 {target_txt} 后重同步"
        )
        self._emit(
            f"ROPE_RECOVER_START rope={rope.id} target={target_txt} token={cmd.token} confirm_sec={float(cfg.rope_hang_confirm_sec):.2f}s "
            f"no_progress={float(cfg.rope_recover_no_progress_sec):.2f}s timeout={float(cfg.rope_recover_timeout_sec):.2f}s"
        )
        return cmd

    def _update_rope_recovery(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool]:
        cfg = self.cfg
        rope = self._rope
        target = self._target_platform
        assert rope is not None
        started = float(self._rope_recover_started_at if self._rope_recover_started_at is not None else now)
        elapsed = float(now) - started
        pos = self._fresh_map_world(world)
        if pos is not None:
            actual = None
            if target is None:
                actual = self._match_map_platform(pos)
            else:
                wx_t, wy_t = float(pos.x), float(pos.y)
                near_y = abs(wy_t - float(target.y_at(wx_t))) <= float(cfg.rope_recover_land_y_tol_mm) + _EPS
                in_x = target.x1 - float(cfg.platform_land_x_margin_mm) <= wx_t <= target.x2 + float(cfg.platform_land_x_margin_mm)
                if near_y and in_x:
                    actual = target
            if actual is not None:
                self._rope_recover_land_hits += 1
                need = int(cfg.rope_recover_confirm_samples)
                if self._rope_recover_land_hits >= need:
                    self._emit(
                        f"ROPE_RECOVER_LANDED rope={rope.id} target={actual.id} world=({float(pos.x):.2f},{float(pos.y):.2f}) "
                        f"elapsed={elapsed:.2f}s hits={self._rope_recover_land_hits}/{need} -> 已沿绳爬到真实平台，松 Up 并重同步"
                    )
                    self._mark_transition_invalidated()
                    return self._finish_macro(actual, "rope_recovered")
            else:
                self._rope_recover_land_hits = 0
            wy = float(pos.y)
            best = self._rope_recover_best_y
            if best is None or wy < float(best) - 0.05:
                self._rope_recover_best_y = wy
                self._rope_recover_last_progress_at = float(now)
        last_progress = float(self._rope_recover_last_progress_at if self._rope_recover_last_progress_at is not None else started)
        no_progress = float(now) - last_progress
        too_long = elapsed + _EPS >= float(cfg.rope_recover_timeout_sec)
        stalled = no_progress + _EPS >= float(cfg.rope_recover_no_progress_sec)
        if too_long or stalled:
            best = self._rope_recover_best_y
            ref_y = self._rope_recover_start_y if self._rope_recover_start_y is not None else best
            best_up = 0.0 if best is None or ref_y is None else max(0.0, float(ref_y) - float(best))
            wait = float(cfg.rope_recover_retry_pause_sec)
            self._emit(
                f"ROPE_RECOVER_TIMEOUT rope={rope.id} target={getattr(target, 'id', '?')} elapsed={elapsed:.2f}s "
                f"no_progress={no_progress:.2f}s best_up={float(best_up):.2f}mm reason={'total_timeout' if too_long else 'no_up_progress'} "
                f"-> 松开 Up，暂停{wait:.2f}s后重试；期间仍不输出MOVE"
            )
            self._mark_transition_invalidated()
            self._clear_hold()
            self._clear_transition_fields()
            self._rope_hang_retry_at = float(now) + wait
            return None, True
        return None, False

    # ================================================================== 顶层 step
    def step(self, obs: Observation, decision: Decision | None, now: float, *, keep_events: bool = False) -> tuple[NavCommand | None, bool, FightIntent | None, tuple[str, ...]]:
        if not keep_events:
            self.events = []
        anchor = obs.anchor
        # 只接受有限有效锚点（main 已过滤 nameplate/last_pixel；这里再加一层数值防护）
        try:
            anchor = None if anchor is None else (float(anchor[0]), float(anchor[1]))
        except (TypeError, IndexError, ValueError):
            anchor = None
        if anchor is None or not all(math.isfinite(v) for v in anchor):
            return self._tracking_lost(now)
        ax, ay = anchor
        world = obs.world
        self._record_wx(now, world)
        if self.has_map and world is None and self.macro_active and not self.on_rope:
            self._emit("TRACKING_LOST 世界位置缺失 -> 中止当前换层宏动作并松开按键")
            cmd, rel = self._abort_macro(now)
            self._sync_platform(anchor, None, float(obs.viewport_width), now)
            return cmd, rel, None, tuple(self.events)
        self._sync_platform(anchor, world, float(obs.viewport_width), now)
        self._aborted = False
        if self.phase == "ROPE_RECOVER":
            cmd, rel = self._update_rope_recovery(obs, anchor, world, now)
            return cmd, rel, None, tuple(self.events)
        # 意外挂绳监测：主动抓绳/下降或普通地面宏不干预；空中落地阶段和空闲/临时平台状态要识别“挂在绳中段”。
        _air_watch = ("JUMP_AIR", "DROP_AIR", "CLIMB_DOWN_AIR", "CLIMB_OFF_AIR")
        if self.on_rope or (self.macro_active and self.phase not in _air_watch):
            self._rope_hang_rope_id = None
            self._rope_hang_since = None
            self._rope_hang_ref_y = None
        else:
            hang_rope = self._detect_rope_hang(world) if self.has_map else None
            if hang_rope is not None and world is not None:
                confirmed = self._advance_rope_hang_candidate(hang_rope, world, float(now))
                if not self.macro_active:
                    # 空闲/临时平台：从看到疑似挂绳起就停发 MOVE/ATTACK/PATROL，确认后只按 Up 自救。
                    released = self._clear_hold()
                    if self.phase == "HOLD":
                        self.phase = ""
                    if confirmed:
                        retry_at = self._rope_hang_retry_at
                        if retry_at is not None and float(now) + _EPS < float(retry_at):
                            return None, bool(released), None, tuple(self.events)
                        cur_id = getattr(self.current_platform, "id", "-")
                        cmd = self._begin_rope_recovery(hang_rope, world, float(now), context=f"idle_or_temp current={cur_id} phase={self.phase or '-'}")
                        return cmd, True, None, tuple(self.events)
                    return None, bool(released), None, tuple(self.events)
                if confirmed:
                    ctx = f"{self.transition_kind or '-'}:{self.phase}"
                    cmd = self._begin_rope_recovery(hang_rope, world, float(now), context=ctx)
                    return cmd, True, None, tuple(self.events)
            elif self._rope_hang_rope_id is not None:
                self._rope_hang_rope_id = None
                self._rope_hang_since = None
                self._rope_hang_ref_y = None
        # 宏观换层/爬绳进行中：空中/绳上由原频率物理闭环独占；仍在地面的助跑/走位/对准可被新决策安全抢占。
        preempt_release = False
        if self.macro_active:
            if self.on_rope and decision is not None and decision.intent == INTENT_CLIMB_OFF and decision.direction in (DIR_LEFT, DIR_RIGHT):
                return self._start_climb_off(decision, anchor, now, world)
            if self._decision_preempts_macro(decision):
                kind = self.transition_kind
                old_target = getattr(self._target_platform, "id", "?")
                self._emit(f"TRANSITION_PREEMPTED kind={kind} target={old_target} phase={self.phase} "
                           f"new_intent={decision.intent} new_target={decision.target_platform_id or '-'}")
                self._clear_hold()
                self._align_hold = None
                self._clear_transition_fields()
                preempt_release = True
            else:
                if world is not None and self._ground_macro_stalled(world, now):
                    return self._abort_stalled_macro(world, now)
                cmd, rel = self._advance_macro(obs, anchor, now)
                return cmd, rel, None, tuple(self.events)
        # 空闲/方向保持：按最新承诺的决策执行。抢占过地面宏时本帧必须向执行器报告松开旧保持键（再执行新决策命令）。
        if decision is None:
            return None, bool(self._clear_hold() or preempt_release), None, tuple(self.events)
        if self._hold is not None and self._hold[2] in ("MOVE", "PATROL"):
            self.phase = "HOLD"
        elif not self.macro_active:
            self.phase = ""
        intent = decision.intent
        if intent == INTENT_ATTACK:
            release = self._clear_hold()
            self.phase = ""
            fresh, chosen = resolve_attack_direction(obs.monsters, anchor=anchor, world=world,
                                                     current_platform=self.current_platform, platforms=self.platforms,
                                                     cfg=self.cfg, target_platform_id=decision.target_platform_id,
                                                     hint_direction=decision.direction,
                                                     eligibility=self.attack_eligibility, strict_direction=True)
            if fresh is None or chosen is None:
                # 授权方向/包络内没有最新帧合格目标：本帧不出招、不采样，等下一决策拍；禁止抓反方向或远处怪。
                return None, bool(release or preempt_release), None, tuple(self.events)
            self.facing = fresh
            # 计划偏移用本次实际通过资格复核的最新帧目标，而不是旧决策拍里的过期目标。
            origin_pid = None if self.current_platform is None else str(self.current_platform.id)
            fight = FightIntent("attack", decision.target_platform_id, fresh,
                                float(chosen.dx_px), float(chosen.dy_px),
                                score=float(decision.score), attack_reason=decision.reason, reason=decision.reason,
                                origin_platform_id=origin_pid,
                                cross_platform=bool(origin_pid is not None and decision.target_platform_id is not None
                                                    and origin_pid != str(decision.target_platform_id)))
            return None, bool(release or preempt_release), fight, tuple(self.events)
        if intent == INTENT_MOVE:
            if decision.direction not in (DIR_LEFT, DIR_RIGHT):
                return None, bool(self._clear_hold() or preempt_release), None, tuple(self.events)
            cmd = self._ensure_hold("MOVE", decision.direction, "move_to_target")
            return cmd, preempt_release, None, tuple(self.events)
        if intent == INTENT_PATROL:
            cmd, rel, fight, events = self._step_patrol(obs, anchor, world, now)
            return cmd, bool(rel or preempt_release), fight, events
        if intent == INTENT_TRANSITION:
            release = self._clear_hold()
            self.phase = ""
            if self.platform_sync_pending:
                # 当前平台归属尚未用新鲜小地图位置恢复/确认：绝不能用陈旧源平台开宏后冻结确认窗。
                return None, bool(release or preempt_release), None, tuple(self.events)
            if decision.target_platform_id is None or world is None or self.current_platform is None:
                return None, bool(release or preempt_release), None, tuple(self.events)
            target = self.planner.by_id.get(str(decision.target_platform_id))
            if target is None or str(target.id) == str(self.current_platform.id) or str(self.current_platform.id) == TEMP_PLATFORM_ID:
                return None, bool(release or preempt_release), None, tuple(self.events)
            plan = self.planner.plan(self.current_platform, float(world.x), target, now)
            if plan is None or not plan.steps:
                return None, bool(release or preempt_release), None, tuple(self.events)
            cmd, cfg_release = self._start_edge(plan.steps[0], target, anchor, world, now)
            return cmd, bool(release or cfg_release or preempt_release), None, tuple(self.events)
        # CLIMB_OFF 只在绳上合法；不在绳上保持空闲，等下一决策拍纠正。
        return None, bool(self._clear_hold() or preempt_release), None, tuple(self.events)

    def _tracking_lost(self, now: float) -> tuple[NavCommand | None, bool, FightIntent | None, tuple[str, ...]]:
        if self.macro_active:
            cmd, rel = self._abort_macro(now)
            return cmd, True, None, tuple(self.events)
        released_hold = self._hold
        released = self._clear_hold()
        if released and released_hold is not None:
            self._emit(
                f"HOLD_RELEASED reason=anchor_lost kind={released_hold[2]} token={released_hold[0]} direction={released_hold[1]} "
                f"patrol_dir={self._patrol_dir or '-'} facing={self.facing} -> 仅诊断：锚点无效导致空闲保持键释放"
            )
        return None, released, None, tuple(self.events)

    def _abort_macro(self, now: float) -> tuple[None, bool]:
        rope = self._rope
        kind = self.transition_kind
        src = self._transition_source
        target = self._target_platform
        if rope is not None and kind in (CLIMB_UP, CLIMB_DOWN):
            self.planner.cool_rope(rope.id, now)
        elif src is not None and target is not None and kind is not None and kind in (JUMP_UP, DROP_DOWN):
            # 观测丢失不是物理落点错误：不立刻封锁路线，只放弃本次尝试回退空闲。
            pass
        self._emit(f"ABORT {kind} reason=tracking_or_world_lost")
        self._mark_transition_invalidated()
        self._clear_hold()
        self._clear_transition_fields()
        self._platform_resync_reason = "loss"   # 重锁后先用新鲜小地图位置恢复真实平台，再允许新转换
        return None, True

    # ================================================================== Patrol
    # PATROL 只负责“把当前平台纳入视野”：新鲜 world.x + 名字牌屏幕 anchor_x + 视口宽度 => 可见 world x 区间；
    # 与地图平台 [x1,x2] 求交并累计带时间戳的覆盖。看全 -> 原地观察；失效帧不计覆盖、不翻向；切平台清空。
    def _patrol_reset_coverage(self, platform_id: str | None) -> None:
        self._patrol_coverage = []
        self._patrol_coverage_platform = platform_id
        self._patrol_mode = None
        self._patrol_diag_obs = None

    def _patrol_prune_coverage(self, now: float) -> None:
        ttl = float(self.cfg.patrol_coverage_ttl_sec)
        self._patrol_coverage = sorted(
            (seg for seg in self._patrol_coverage if now - float(seg[2]) <= ttl + _EPS),
            key=lambda seg: (seg[0], seg[1]),
        )

    def _patrol_refresh_coverage(self, lo: float, hi: float, now: float) -> None:
        """把本帧新见到的 [lo,hi] 记为 now 时所见；旧覆盖被它覆盖的部分刷新，两侧旧段保留原时间戳。"""
        if hi - lo <= _EPS:
            return
        kept: list[tuple[float, float, float]] = []
        for a, b, ts in self._patrol_coverage:
            if b <= lo + _EPS or a >= hi - _EPS:
                kept.append((a, b, ts))
                continue
            if a < lo - _EPS:
                kept.append((a, lo, ts))
            if b > hi + _EPS:
                kept.append((hi, b, ts))
        kept.append((float(lo), float(hi), float(now)))
        kept.sort(key=lambda seg: (seg[0], seg[1]))
        merged: list[tuple[float, float, float]] = []
        for seg in kept:
            if merged and seg[0] <= merged[-1][1] + _EPS and abs(seg[2] - merged[-1][2]) <= 1e-12:
                merged[-1] = (merged[-1][0], max(merged[-1][1], seg[1]), merged[-1][2])
            else:
                merged.append(seg)
        self._patrol_coverage = merged

    @staticmethod
    def _patrol_gaps(segments, x1: float, x2: float) -> list[tuple[float, float]]:
        """返回 [x1,x2] 中尚未见到（或已过期）的区间列表。"""
        gaps: list[tuple[float, float]] = []
        cursor = float(x1)
        for a, b, _ts in sorted(segments, key=lambda seg: (seg[0], seg[1])):
            a, b = max(float(x1), float(a)), min(float(x2), float(b))
            if b <= cursor + _EPS:
                continue
            if a > cursor + _EPS:
                gaps.append((cursor, min(a, float(x2))))
            cursor = max(cursor, b)
            if cursor >= float(x2) - _EPS:
                cursor = float(x2)
                break
        if cursor < float(x2) - _EPS:
            gaps.append((cursor, float(x2)))
        return [g for g in gaps if g[1] - g[0] > _EPS]

    @staticmethod
    def _fmt_patrol_ranges(ranges) -> str:
        return "[" + ",".join(f"{float(a):.2f}~{float(b):.2f}" for a, b, *_ in ranges) + "]"

    def _step_patrol(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool, FightIntent | None, tuple[str, ...]]:
        cfg = self.cfg
        cur = self.current_platform
        old_dir = self._patrol_dir
        old_facing = self.facing
        old_hold = self._hold
        ax = float(anchor[0])
        vw = float(obs.viewport_width)
        world_src = "None" if world is None else (str(world.source) or "unknown")
        world_xy = "None" if world is None else f"({float(world.x):.2f},{float(world.y):.2f})"
        cur_id = "-" if cur is None else str(cur.id)
        prev_hold = "none" if old_hold is None else f"token{old_hold[0]}:{old_hold[2]}:{old_hold[1]}"
        base_common = (
            f"world_src={world_src} world_xy={world_xy} anchor_x={ax:.1f} viewport_w={vw:.1f} platform={cur_id}"
        )
        real_cur = cur is not None and self.has_map and str(cur.id) != TEMP_PLATFORM_ID
        if not real_cur:
            # 临时/未知平台没有可覆盖的地图线段：不用屏幕边界猜方向，原地等待真实平台/新鲜位置。
            released = self._hold is not None
            self._clear_hold()
            self.phase = ""
            if self._patrol_coverage_platform is not None or self._patrol_mode != "PAUSE":
                self._patrol_reset_coverage(None)
                self._patrol_mode = "PAUSE"
                self._emit(f"PATROL_WAIT reason=no_real_platform {base_common} -> 无可覆盖地图平台，原地等待不发方向键")
            self._patrol_dir = None
            return None, released, None, tuple(self.events)

        pid = str(cur.id)
        x1, x2, width = float(cur.x1), float(cur.x2), float(cur.width)
        if self._patrol_coverage_platform != pid:
            prev_pid = self._patrol_coverage_platform
            self._patrol_reset_coverage(pid)
            self._patrol_dir = None
            self._emit(
                f"PATROL_COVERAGE_RESET platform={pid} x1={x1:.2f} x2={x2:.2f} width={width:.2f}mm "
                f"prev_platform={prev_pid or '-'} -> 平台切换/首次进入，重新累计视口覆盖"
            )
        plat_geom = f"x1={x1:.2f} x2={x2:.2f} width={width:.2f}mm"
        pos = self._fresh_map_world(world)
        anchor_in_view = (-_EPS <= ax <= vw + _EPS) and math.isfinite(ax) and math.isfinite(vw) and vw > 0.0
        if pos is None or not anchor_in_view:
            # 失效帧：不刷新/不清理覆盖（下次有效帧按时间戳自然过期）；不采用锚点视口边缘规则翻向。
            if self._patrol_mode == "WALK" and self._patrol_dir in (DIR_LEFT, DIR_RIGHT):
                # 已经由覆盖决定的方向只延续，不翻向；按键若仍在则 _ensure_hold 返回 None。
                direction = self._patrol_dir
                cmd = self._ensure_hold("PATROL", direction, "patrol_walk")
                obs_key = ("invalid_continue", world_src, pid, direction)
                branch = "invalid_world_continue_same_direction"
                common = f"{base_common} {plat_geom} patrol_action=WALK branch={branch}"
                if cmd is not None:
                    self._patrol_diag_obs = obs_key
                    self._emit(
                        f"PATROL_CMD token={cmd.token} dir={direction} prev_patrol_dir={old_dir or '-'} prev_facing={old_facing} prev_hold={prev_hold} "
                        f"{common} -> 仅诊断：位置失效时沿用已选方向，不翻向也不计覆盖"
                    )
                elif obs_key != self._patrol_diag_obs:
                    self._patrol_diag_obs = obs_key
                    self._emit(f"PATROL_OBS dir_kept={direction} {common} -> 仅诊断：位置失效，保持已选方向")
                return cmd, False, None, tuple(self.events)
            released = self._hold is not None
            self._clear_hold()
            self.phase = ""
            mode_before = self._patrol_mode
            if mode_before is None:
                self._patrol_mode = "PAUSE"
            obs_key = ("invalid_pause", world_src, pid, self._patrol_mode)
            if obs_key != self._patrol_diag_obs:
                self._patrol_diag_obs = obs_key
                self._emit(
                    f"PATROL_OBS dir_kept=- patrol_action={self._patrol_mode} {base_common} {plat_geom} "
                    f"reason={'invalid_world' if pos is None else 'anchor_outside_viewport'} -> 仅诊断：无新鲜覆盖依据，原地不发方向键"
                )
            return None, released, None, tuple(self.events)

        # ---- 有效新鲜帧：过期清理 -> 刷新当前可见区间 -> 看缺口 ----
        self._patrol_prune_coverage(now)
        wx = float(pos.x)
        ppx = float(cfg.px_per_mm_x)
        vis_lo = wx - ax / ppx
        vis_hi = wx + (vw - ax) / ppx
        nlo, nhi = max(x1, vis_lo), min(x2, vis_hi)
        self._patrol_refresh_coverage(nlo, nhi, now)
        gaps = self._patrol_gaps(self._patrol_coverage, x1, x2)
        full = not gaps
        seen = max(0.0, width - sum(b - a for a, b in gaps))
        cov_txt = (
            f"coverage_seen_mm={seen:.2f}/{width:.2f} coverage_full={str(full).lower()} "
            f"visible_world_x=[{vis_lo:.2f},{vis_hi:.2f}] seen_ranges={self._fmt_patrol_ranges(self._patrol_coverage)} "
            f"gaps={self._fmt_patrol_ranges(gaps)} ttl={float(cfg.patrol_coverage_ttl_sec):g}s"
        )
        if full:
            was_mode = self._patrol_mode
            self._patrol_mode = "OBSERVE"
            released = self._hold is not None
            self._clear_hold()
            self.phase = ""
            if was_mode != "OBSERVE":
                self._patrol_diag_obs = ("observe", pid)
                self._emit(
                    f"PATROL_OBSERVE platform={pid} {cov_txt} world_src={world_src} anchor_x={ax:.1f} -> 已把整个平台纳入视野，原地观察（不按方向键，仍可被更高分目标接走）"
                )
            return None, released, None, tuple(self.events)

        was_mode = self._patrol_mode
        self._patrol_mode = "WALK"
        if was_mode == "OBSERVE":
            self._emit(
                f"PATROL_COVERAGE_EXPIRED platform={pid} {cov_txt} -> 部分已见区超过有效期，恢复巡逻补看未见段"
            )
        left_unseen = any(float(a) < nlo - _EPS for a, _b in gaps)
        right_unseen = any(float(b) > nhi + _EPS for _a, b in gaps)
        preference = self._patrol_dir if self._patrol_dir in (DIR_LEFT, DIR_RIGHT) else (self.facing if self.facing in (DIR_LEFT, DIR_RIGHT) else DIR_RIGHT)
        if left_unseen and right_unseen:
            direction, branch = preference, "both_sides_unseen_keep_preference"
        elif left_unseen:
            direction, branch = DIR_LEFT, "left_unseen"
        elif right_unseen:
            direction, branch = DIR_RIGHT, "right_unseen"
        else:
            mid = (gaps[0][0] + gaps[0][1]) / 2.0
            direction, branch = (DIR_RIGHT if mid >= wx else DIR_LEFT), "nearest_unseen_gap"
        self._patrol_dir = direction
        cmd = self._ensure_hold("PATROL", direction, "patrol_walk")
        obs_key = (world_src, pid, self._patrol_mode, direction)
        common = f"{base_common} {plat_geom} patrol_action=WALK branch={branch} {cov_txt}"
        if cmd is not None:
            self._patrol_diag_obs = obs_key
            self._emit(
                f"PATROL_CMD token={cmd.token} dir={direction} prev_patrol_dir={old_dir or '-'} prev_facing={old_facing} prev_hold={prev_hold} "
                f"{common} -> 仅诊断：按未见区新建巡逻方向命令"
            )
        elif obs_key != self._patrol_diag_obs:
            self._patrol_diag_obs = obs_key
            self._emit(f"PATROL_OBS dir_kept={direction} {common} -> 同向保持，仅观测分类变化")
        return cmd, False, None, tuple(self.events)

    # ================================================================== 换层：开始
    def _decision_preempts_macro(self, decision: Decision | None) -> bool:
        if decision is None or self.phase not in self._PREEMPTIBLE_GROUND_PHASES:
            return False
        if decision.intent == INTENT_TRANSITION:
            if decision.target_platform_id is None:
                return False
            return str(decision.target_platform_id) != str(self._macro_final_target_id)
        # PATROL 只是永远存在的 0 分兜底：不得抢占任何正在执行的换层准备/对准。只有真实战斗/移动意图可抢占。
        return decision.intent in (INTENT_ATTACK, INTENT_MOVE)

    def _ground_macro_stalled(self, world: WorldPos, now: float) -> bool:
        # 只对会持续按住方向键的地面宏阶段计进度；腾空、等待松键、绳上阶段有各自超时，不在此处理。
        if self.phase not in ("JUMP_RUN", "DROP_POSITION"):
            return False
        timeout = float(self.cfg.ground_macro_stall_timeout_sec)
        min_progress = float(self.cfg.ground_macro_stall_min_progress_mm)
        if timeout <= 0.0:
            return False
        wx = float(world.x)
        if self._macro_progress_x is None or self._macro_progress_at is None:
            self._macro_progress_x, self._macro_progress_at = wx, now
            return False
        if abs(wx - self._macro_progress_x) >= min_progress - _EPS:
            self._macro_progress_x, self._macro_progress_at = wx, now
            return False
        return (now - self._macro_progress_at) + _EPS >= timeout

    def _abort_stalled_macro(self, world: WorldPos, now: float) -> tuple[NavCommand | None, bool, FightIntent | None, tuple[str, ...]]:
        kind = self.transition_kind
        src = self._transition_source
        target = self._target_platform
        stall = 0.0 if self._macro_progress_at is None else now - self._macro_progress_at
        self._emit(f"TRANSITION_FAILED kind={kind} expected={getattr(target, 'id', '?')} actual={getattr(src, 'id', '?')} "
                   f"reason=ground_no_progress phase={self.phase} stall={stall:.2f}s")
        if src is not None and target is not None and kind in (JUMP_UP, DROP_DOWN):
            # 物理上仍在地面没有离地：只封锁这条失败路线，之后可立即改打附近怪或走其它路线。
            self.planner.mark_blocked(src.id, target.id, kind, now)
        self._mark_transition_invalidated()
        self._clear_hold()
        self._align_hold = None
        self._clear_transition_fields()
        return None, True, None, tuple(self.events)

    def _start_edge(self, edge: EdgePlan, target: Platform, anchor: tuple[float, float], world: WorldPos, now: float, *,
                    preserve_jump_retry: bool = False) -> tuple[NavCommand | None, bool]:
        # 多跳路线：一次只执行下一跳，物理落地目标必须是 edge.dst_id，而不是最终锁平台 target。
        if not preserve_jump_retry:
            self._jump_retry_index = 0
            self._jump_retry_not_before = None
        hop_target = self.planner.by_id.get(str(edge.dst_id))
        src_id = self.current_platform.id if self.current_platform is not None else "?"
        if hop_target is None:
            self._target_platform = None
            self._emit(f"TRANSITION_START_FAILED {edge.kind} {src_id}->{edge.dst_id} unknown hop platform")
            return None, True
        final_id = getattr(target, "id", "?")
        self._macro_final_target_id = str(final_id)
        target = hop_target
        self._transition_source = self.current_platform
        self._target_platform = target
        self.transition_kind = edge.kind
        self._t0 = now
        self._macro_progress_x = float(world.x)
        self._macro_progress_at = now
        self._phase_token = None
        self._land_samples = []
        self._land_started_at = None
        self._land_unknown_since = None
        self._wx_hist = [(now, float(world.x))] if self._fresh_map_world(world) is not None else []
        self._patrol_dir = None
        self._emit(f"TRANSITION_START {edge.kind} {src_id}->{target.id} cost={edge.cost_px:.1f}px hop_target={target.id} final={final_id} "
                   f"evidence={edge.evidence or '-'}")
        if edge.kind == JUMP_UP:
            self._jump_dir = edge.jump_direction
            self._jump_takeoff_x = edge.point_x
            self._jump_approach_dir = edge.direction
            self._jump_settle_until = None
            # 实测上跳边：由跳跃学习器在实测区间中点候选里选臂，覆盖规划器临时取的区间端点/当前位置。
            # inferred 边没有候选臂，完全保留旧路线与旧起跳点。
            arm, source = self._choose_jump_arm(edge)
            self._jump_arm = arm
            self._jump_arm_source = source or None
            self._pending_jump_arm = None
            if arm is not None:
                self._jump_dir = arm.direction
                self._jump_takeoff_x = float(arm.x_mm)
                wx = float(world.x)
                if arm.x_mm > wx + _EPS:
                    self._jump_approach_dir = DIR_RIGHT
                elif arm.x_mm < wx - _EPS:
                    self._jump_approach_dir = DIR_LEFT
                else:
                    self._jump_approach_dir = None
                self._emit(
                    f"JUMP_ARM_PLAN target={target.id} takeoff_x={arm.x_mm:.4f} approach={str(self._jump_approach_dir or 'now').upper()} "
                    f"from_x={wx:.2f} direction={arm.direction.upper()} source={source}"
                )
            self.phase = "JUMP_RUN"
        elif edge.kind == DROP_DOWN:
            self._drop_x = edge.point_x
            self._drop_release_at = None
            wx = float(world.x)
            self.phase = "DROP_POSITION" if abs(wx - float(self._drop_x)) > float(self.cfg.drop_point_tol_mm) + _EPS else "DROP_WAIT_RELEASE"
        elif edge.kind == CLIMB_UP:
            rope = self.planner.ropes.get(str(edge.rope_id))
            if rope is None:
                return self._fail_macro(target, world, now, "rope_missing")
            self._rope = rope
            self.phase = "ROPE_ALIGN"
            self._reset_align_fields()
            self._grab_failures = 0
            self._init_climb_up_mode(rope, world, now)
        elif edge.kind == CLIMB_DOWN:
            rope = self.planner.ropes.get(str(edge.rope_id))
            if rope is None:
                return self._fail_macro(target, world, now, "rope_missing")
            self._rope = rope
            self.phase = "ROPE_ALIGN"
            self._reset_align_fields()
            self._climb_mode = "DOWN"
            self._align_target_x = self._rope_aim_x(rope)
        else:
            return self._fail_macro(target, world, now, "unknown_edge_kind")
        return self._advance_macro(Observation(now=now, anchor=anchor, world=world), anchor, now)

    def _advance_macro(self, obs: Observation, anchor: tuple[float, float], now: float) -> tuple[NavCommand | None, bool]:
        world = obs.world
        kind = self.transition_kind
        if self.phase == "RETRY_WAIT" and kind in (JUMP_UP, DROP_DOWN):
            return self._advance_jump_retry(obs, anchor, world, now)
        if kind == JUMP_UP:
            return self._update_jump_up(obs, anchor, world, now)
        if kind == DROP_DOWN:
            return self._update_drop_down(obs, anchor, world, now)
        if kind == CLIMB_UP:
            return self._update_climb_up(obs, anchor, world, now)
        if kind == CLIMB_DOWN:
            return self._update_climb_down(obs, anchor, world, now)
        return None, True

    def _advance_jump_retry(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool]:
        """跳跃落回源平台后的内部重试：先松键停顿，再从真实落点按当前路网重新接近同一目标。"""
        cfg = self.cfg
        if obs.active_token is not None:
            return None, True
        not_before = self._jump_retry_not_before
        if not_before is not None and float(now) + _EPS < float(not_before):
            return None, False
        kind = self.transition_kind
        src = self._transition_source
        target = self._target_platform
        pos = self._fresh_map_world(world)
        if kind not in (JUMP_UP, DROP_DOWN) or src is None or target is None:
            return self._fail_macro(target, pos if pos is not None else world, float(now), "retry_state_invalid")
        if pos is None:
            return None, False        # 只认新鲜小地图位置重新规划，不盲走
        plan = self.planner.plan(src, float(pos.x), target, float(now))
        max_retries = int(cfg.jump_retries)
        if plan is None or not plan.steps:
            self._jump_retry_index = max_retries    # 无法重规划：按重试用尽收尾，不再重复调度
            return self._fail_macro(target, pos, float(now), "retry_replan_failed")
        edge = plan.steps[0]
        self._jump_retry_not_before = None
        self._emit(
            f"JUMP_RETRY_RESTART kind={edge.kind} {src.id}->{target.id} retry={self._jump_retry_index}/{max_retries} "
            f"attempt={self._jump_retry_index + 1}/{max_retries + 1} world=({float(pos.x):.2f},{float(pos.y):.2f}) "
            f"evidence={edge.evidence or '-'} -> 停顿结束，从当前落点重新执行原目标"
        )
        return self._start_edge(edge, target, anchor, world, float(now), preserve_jump_retry=True)

    # ================================================================== JUMP_UP
    def _update_jump_up(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool]:
        cfg = self.cfg
        target = self._target_platform
        assert target is not None
        direction = self._jump_dir
        assert direction in (DIR_LEFT, DIR_RIGHT)
        _ax, ay = anchor
        feet = ay + float(cfg.feet_offset_y_px)
        if self.phase == "JUMP_RUN":
            wx = float(world.x) if world is not None else 0.0
            approach = self._jump_approach_dir
            planned_x = self._jump_takeoff_x
            if approach is not None and planned_x is not None:
                reached = wx >= planned_x - _EPS if approach == DIR_RIGHT else wx <= planned_x + _EPS
                if not reached:
                    cmd = self._ensure_hold("JUMP_REPOSITION", approach, "jump_reposition_hold")
                    return cmd, False
                if approach != direction:
                    pause = float(cfg.jump_reverse_pause_sec)
                    if self._jump_settle_until is None:
                        self._jump_settle_until = now + pause
                        self._clear_hold()
                        self._emit(f"JUMP_REVERSE_PAUSE target={target.id} x={wx:.2f} takeoff_x={planned_x:.2f} -> 松键{pause:.2f}s后反向{direction.upper()}+jump")
                        return None, True
                    if now + _EPS < self._jump_settle_until:
                        return None, False
            dist = (target.x1 - wx) if direction == DIR_RIGHT else (wx - target.x2)
            dist_px = dist * float(cfg.px_per_mm_x)
            if planned_x is not None or dist_px <= float(cfg.jump_band_max_px) + _EPS:
                cmd = self._make_command(JUMP_UP, self._jump_timeline(direction), continuous=True)
                self._phase_token = cmd.token
                self._hold = None
                self._pending_jump_arm = self._jump_arm      # 从这一帧起才算一次可归因的起跳尝试
                self.phase = "JUMP_AIR"
                self._land_started_at = now
                self._land_samples = [(now, feet)]
                self._start_air_world_tracking(now, world)
                self.facing = direction
                self._emit(f"JUMP_UP takeoff dir={direction.upper()} target={target.id} dist_to_edge={dist:.2f}mm({dist_px:.1f}px)")
                return cmd, False
            cmd = self._ensure_hold("JUMP_RUN", direction, "jump_run_up_hold")
            return cmd, False
        # JUMP_AIR：方向键在整个腾空期间持续按住；以新鲜 world 脚底先确认已落真实平台→立即松键收尾/判落错。
        self._push_land_sample(now, feet)
        outcome = self._resolve_landing(target, world, now, JUMP_UP, "jump_landed_off_target", world_first=True)
        return (None, False) if outcome is None else outcome

    # ================================================================== DROP_DOWN
    def _update_drop_down(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool]:
        cfg = self.cfg
        target = self._target_platform
        assert target is not None
        wx = float(world.x) if world is not None else 0.0
        _ax, ay = anchor
        feet = ay + float(cfg.feet_offset_y_px)
        if self.phase == "DROP_POSITION":
            drop_x = float(self._drop_x)
            tol = float(cfg.drop_point_tol_mm)
            if abs(wx - drop_x) <= tol + _EPS:
                self.phase = "DROP_WAIT_RELEASE"
                release = self._clear_hold()
                return None, release
            direction = DIR_RIGHT if drop_x > wx else DIR_LEFT
            cmd = self._ensure_hold("DROP_POSITION", direction, "drop_position_hold")
            return cmd, False
        if self.phase == "DROP_WAIT_RELEASE":
            if obs.active_token is not None:
                return None, True
            self._drop_release_at = now
            self.phase = "DROP_PAUSE"
            return None, False
        if self.phase == "DROP_PAUSE":
            if now - float(self._drop_release_at if self._drop_release_at is not None else now) + _EPS < float(cfg.drop_release_pause_sec):
                return None, False
            cmd = self._make_command(DROP_DOWN, self._drop_timeline(), continuous=False)
            self._phase_token = cmd.token
            self._land_started_at = now
            self._land_samples = [(now, feet)]
            self.phase = "DROP_AIR"
            self._start_air_world_tracking(now, world)
            self._emit(f"DROP_DOWN release_dir_then_down+jump at x={self._drop_x:.1f} target={target.id}")
            return cmd, False
        # DROP_AIR：时间线已自动松键但角色在目标平台静止；以新鲜 world 脚底为主立即确认落地/落错并收尾。
        self._push_land_sample(now, feet)
        outcome = self._resolve_landing(target, world, now, DROP_DOWN, "drop_landed_off_target", world_first=True)
        return (None, False) if outcome is None else outcome

    # ================================================================== 绳对齐（CLIMB_UP / CLIMB_DOWN 共用，只用地图绳）
    @staticmethod
    def _fresh_map_world(world: WorldPos | None) -> WorldPos | None:
        """只有本帧小地图黄点直接定位才可对准；hold/屏幕估算不是地图位置。"""
        if world is None or str(world.source) != "minimap_yellow_dot":
            return None
        return world

    # ------------------------------------------------------------------ 上绳模式 / 在线反校准
    def _rope_aim_x(self, rope: Rope) -> float:
        """本次运行内使用的有效绳心 x：地图 rope.x + 由已确认在绳样本得到的保守偏差。"""
        return float(rope.x) + float(self._rope_calib_bias.get(str(rope.id), 0.0))

    def _rope_low_platform(self, rope: Rope) -> Platform | None:
        ends = self.rope_attachments.get(str(rope.id))
        return None if ends is None else ends[0]

    def _init_climb_up_mode(self, rope: Rope, world: WorldPos | None, now: float) -> None:
        """按地图平台余量选上绳主策略：朝更宽一侧扫掠；余量不足才原地微调。"""
        cfg = self.cfg
        aim_x = self._rope_aim_x(rope)
        low = self._rope_low_platform(rope)
        offsets = tuple(float(v) for v in cfg.rope_inplace_offsets_mm)
        if low is None:
            self._climb_mode = "INPLACE"
            fallback_reason = "no_low_platform_attachment"
        else:
            room_left = max(0.0, float(rope.x) - float(low.x1))
            room_right = max(0.0, float(low.x2) - float(rope.x))
            landing_sign = 1 if room_right >= room_left else -1   # 朝更宽一侧跳（相等取右）
            launch_side = -landing_sign
            room_launch = room_left if launch_side < 0 else room_right
            room_landing = room_right if landing_sign > 0 else room_left
            max_off = float(cfg.rope_sweep_offset_max_mm)
            clearance = float(cfg.rope_sweep_landing_clearance_mm)
            fallback_reason = None
            if room_launch + _EPS < max_off:
                fallback_reason = f"launch_room={room_launch:.2f}mm<offset_max={max_off:.2f}mm"
            elif room_landing + _EPS < clearance:
                fallback_reason = f"landing_clearance={room_landing:.2f}mm<{clearance:.2f}mm"
            if fallback_reason is None:
                self._stage_primary_side = launch_side
                arm, source = self._choose_stage_arm(rope, now)
                if arm is None:
                    fallback_reason = "no_launch_gap_candidate"
                else:
                    self._climb_mode = "SWEEP"
                    self._apply_stage_arm(rope, arm)
                    self._stage_phase = None
                    self._stage_attempt_started_at = now
                    self._stage_pulse_count = 0
                    self._emit(
                        f"CLIMB_UP_MODE rope={rope.id} mode=SWEEP jump={self._sweep_direction.upper()} "
                        f"stand={'left' if arm.side < 0 else 'right'} offset={arm.gap_mm:.2f}mm target_x={self._align_target_x:.2f} "
                        f"room_left={room_left:.2f}mm room_right={room_right:.2f}mm gap_candidates={list(cfg.rope_sweep_gap_candidates_mm)} "
                        f"-> 宽侧优先扫掠；脉冲对准到候选离绳格，失败换档/达到阈值可换侧"
                    )
                    self._emit(
                        f"ROPE_STAGE_TARGET rope={rope.id} side={'left' if arm.side < 0 else 'right'} gap={arm.gap_mm:.2f}mm "
                        f"hold_bucket={arm.hold_bucket} target_x={self._align_target_x:.2f} source={source} attempt=1/{1 + int(cfg.rope_grab_retries)}"
                    )
                    return
        if not offsets:
            offsets = (0.0,)
        self._climb_mode = "INPLACE"
        self._sweep_direction = None
        self._sweep_launch_side = 0
        self._sweep_offset_mm = None
        self._align_target_x = aim_x + offsets[0]
        self._emit(
            f"CLIMB_UP_MODE rope={rope.id} mode=INPLACE reason={fallback_reason} offsets={list(offsets)}mm "
            f"target_x={self._align_target_x:.2f} -> 极窄边缘回退原地微调 Up+Space"
        )

    def _stage_side_gaps(self, rope: Rope, primary_side: int) -> dict[int, tuple[float, ...]]:
        """按当前平台两侧实际余量过滤候选 gap；镜像侧同样要留出落点余量。"""
        cfg = self.cfg
        low = self._rope_low_platform(rope)
        if low is None:
            return {}
        room_left = max(0.0, float(rope.x) - float(low.x1))
        room_right = max(0.0, float(low.x2) - float(rope.x))
        clearance = float(cfg.rope_sweep_landing_clearance_mm)
        out: dict[int, tuple[float, ...]] = {}
        for side in (int(primary_side), -int(primary_side)):
            room_launch = room_left if side < 0 else room_right
            room_landing = room_right if side < 0 else room_left
            if room_landing + _EPS < clearance:
                continue
            allowed = tuple(float(g) for g in cfg.rope_sweep_gap_candidates_mm if float(g) <= room_launch + _EPS)
            if allowed:
                out[int(side)] = allowed
        return out

    def _choose_stage_arm(self, rope: Rope, now: float) -> tuple[LaunchArm | None, str]:
        cfg = self.cfg
        primary = int(getattr(self, "_stage_primary_side", -1))
        side_gaps = self._stage_side_gaps(rope, primary)
        return self._rope_launch.choose(
            str(rope.id), primary, side_gaps, buckets=3,
            mirror_after=int(cfg.rope_mirror_after_failures),
            epsilon=float(cfg.rope_launch_explore_epsilon),
            preferred_gap_mm=2.0,
        )

    def _apply_stage_arm(self, rope: Rope, arm: LaunchArm) -> None:
        self._stage_arm = arm
        self._sweep_launch_side = int(arm.side)
        self._sweep_direction = DIR_RIGHT if arm.side < 0 else DIR_LEFT
        self._sweep_offset_mm = float(arm.gap_mm)
        self._align_target_x = self._rope_aim_x(rope) + float(arm.side) * float(arm.gap_mm)

    def _nearest_stage_gap(self, gap_mm: float, *, strict: bool = False) -> float | None:
        tol = float(self.cfg.rope_sweep_gap_tol_mm)
        candidates = [float(g) for g in self.cfg.rope_sweep_gap_candidates_mm]
        if not candidates:
            return None
        near = min(candidates, key=lambda g: abs(float(gap_mm) - g))
        if strict and abs(float(gap_mm) - near) > tol + _EPS:
            return None
        return near

    def _record_rope_calib(self, rope: Rope, world: WorldPos | None, now: float, tag: str) -> None:
        """成功抓住/稳定在绳时记录新鲜黄点 x 与地图 rope.x 的偏差；多样本一致后才在本次运行内生效。"""
        pos = self._fresh_map_world(world)
        if pos is None:
            return
        rid = str(rope.id)
        obs_x = float(pos.x)
        last = self._rope_calib_last_x.get(rid)
        if last is not None and abs(obs_x - last) <= 1e-9:
            return
        self._rope_calib_last_x[rid] = obs_x
        delta = obs_x - float(rope.x)
        samples = self._rope_calib_samples.setdefault(rid, [])
        samples.append(delta)
        del samples[:-32]
        self._emit(f"ROPE_CALIB_SAMPLE rope={rid} tag={tag} map_x={float(rope.x):.2f} observed_x={obs_x:.2f} delta={delta:+.3f}mm n={len(samples)}")
        cfg = self.cfg
        if len(samples) < int(cfg.rope_calib_min_samples):
            return
        recent = samples[-int(cfg.rope_calib_min_samples):]
        if max(recent) - min(recent) > float(cfg.rope_calib_max_spread_mm) + _EPS:
            return
        bias = float(statistics.median(recent))
        if abs(bias) > float(cfg.rope_calib_max_abs_mm) + _EPS:
            return
        old = float(self._rope_calib_bias.get(rid, 0.0))
        if abs(bias - old) > 1e-9:
            self._rope_calib_bias[rid] = bias
            if self._rope_store is not None:
                saved = self._persist_rope_learning("calibration_bias")
                tail = "已保存到独立 rope_learning 学习档案，不改地图JSON" if saved else "写盘失败，仅本次运行内生效，不改地图JSON"
            else:
                tail = "仅本次运行内生效（未配置学习档案），不改地图JSON"
            self._emit(f"ROPE_CALIB_UPDATED rope={rid} bias={bias:+.3f}mm effective_x={float(rope.x) + bias:.2f} -> {tail}")

    def _issue_align_hold(self, direction: str, now: float, wx: float) -> NavCommand:
        cmd = self._make_command("CLIMB_ALIGN", self._dir_timeline(direction, "rope_align_hold"))
        self._align_hold = (cmd.token, direction)
        self._align_seen_active = False
        self._align_ref_x = float(wx)       # 世界 x/mm 进度基准（不是屏幕锚点 x）
        self._align_ref_t = float(now)
        self._align_settling = False
        self._align_release_at = None
        self._align_wait_since = None
        self._align_pause_until = None
        self._wx_hist = [(float(now), float(wx))]
        self.facing = direction
        return cmd

    def _release_align_hold(self, now: float) -> bool:
        self._align_hold = None
        self._align_seen_active = False
        self._align_settling = True
        self._align_release_at = float(now)
        self._align_ref_x = None
        self._align_ref_t = None
        return True

    def _pause_align_for_world(self, now: float) -> bool:
        """地图位置不可信时立即停药；返回是否确实释放了方向键。"""
        released = self._align_hold is not None
        self._align_hold = None
        self._align_seen_active = False
        self._align_ref_x = None
        self._align_ref_t = None
        self._align_settling = False
        self._align_release_at = None
        self._wx_hist = []
        if self._align_wait_since is None:
            self._align_wait_since = float(now)
        return released

    def _fail_climb_align(self, now: float, reason: str, *, error_mm: float | None = None,
                          tol_mm: float | None = None, x: float | None = None) -> tuple[None, bool]:
        rope = self._rope
        assert rope is not None
        self.planner.cool_rope(rope.id, now)
        gap_txt = "?" if error_mm is None else f"{error_mm:+.2f}mm"
        tol_txt = "?" if tol_mm is None else f"±{tol_mm:.2f}mm"
        x_txt = "?" if x is None else f"{x:.1f}"
        prefix = f"CLIMB_ALIGN_FAILED rope={rope.id} reason={reason} gap={gap_txt} tol={tol_txt} x={x_txt}"
        if reason == "misaligned_stop":
            self._emit(f"{prefix} -> 停稳后超出地图对准带，严禁 Up+Jump，放弃并冷却")
        elif reason == "align_blocked":
            ref_txt = "" if self._align_ref_x is None else f" ref_x={float(self._align_ref_x):.2f}"   # 世界 x/mm 基准；x= 才是屏幕锚点
            self._emit(f"{prefix}{ref_txt} 连续{float(self.cfg.rope_stuck_sec):g}s水平位移<{float(self.cfg.rope_stuck_min_move_px):g}px -> 不硬顶，放弃并冷却")
        elif reason == "world_position_unavailable":
            self._emit(f"{prefix} 连续{float(self.cfg.rope_align_position_timeout_sec):g}s无新鲜小地图位置 -> 不盲走不盲抓，放弃并冷却")
        else:
            self._emit(f"{prefix} -> 放弃并冷却绳")
        self._mark_transition_invalidated()
        self._clear_hold()
        self._clear_transition_fields()
        return None, True

    # ------------------------------------------------------------------ SWEEP 站位：有限脉冲闭环
    def _issue_stage_pulse(self, direction: str, duration: float, now: float, wx: float, remaining_mm: float) -> tuple[NavCommand, bool]:
        rope = self._rope
        assert rope is not None and self._stage_arm is not None
        cfg = self.cfg
        tl = KeyTimeline()
        tl.add(self._dir_key(direction), 0.0, float(duration), "rope_stage_pulse")
        cmd = self._make_command("CLIMB_ALIGN", tl, continuous=False)
        self._align_hold = (cmd.token, direction)
        self._align_seen_active = False
        self._align_settling = False
        self._align_release_at = None
        self._align_pause_until = None
        self._stage_phase = "PULSE"
        self._stage_pulse_started_at = float(now)
        self._stage_pulse_duration = float(duration)
        self._stage_pulse_start_x = float(wx)
        self._stage_pulse_sign = 1 if direction == DIR_RIGHT else -1
        self._stage_pulse_count += 1
        self._stage_next_pulse_at = None
        self._stage_settle_started_at = None
        self._stage_settle_prev_x = None
        self._stage_settle_prev_t = None
        self.facing = direction
        gap_now = (float(wx) - float(rope.x)) * float(self._stage_arm.side)
        self._emit(
            f"ROPE_ALIGN_PULSE rope={rope.id} pulse={self._stage_pulse_count}/{int(cfg.rope_align_max_pulses)} "
            f"dir={direction.upper()} duration_ms={float(duration) * 1000:.0f} world_x={float(wx):.2f} gap_now={gap_now:+.2f}mm "
            f"target_x={float(self._align_target_x):.2f} remaining={float(remaining_mm):.2f}mm gain={self._rope_pulse.gain(self._stage_pulse_sign):.2f}mm/s"
        )
        return cmd, False

    def _stage_issue_next_pulse(self, wx: float, now: float) -> tuple[NavCommand | None, bool]:
        cfg = self.cfg
        rope = self._rope
        assert rope is not None and self._stage_arm is not None
        target_x = float(self._align_target_x)
        max_pulses = int(cfg.rope_align_max_pulses)
        started = self._stage_attempt_started_at
        timed_out = started is not None and now - float(started) + _EPS >= float(cfg.rope_align_attempt_timeout_sec)
        if self._stage_pulse_count >= max_pulses or timed_out:
            reason = "pulse_timeout" if timed_out else "misaligned_stop"
            return self._stage_align_failed(now, reason, wx=wx)
        direction = DIR_RIGHT if target_x > wx + _EPS else (DIR_LEFT if target_x < wx - _EPS else DIR_LEFT)
        sign = 1 if direction == DIR_RIGHT else -1
        remaining = abs(target_x - float(wx))
        duration = self._rope_pulse.plan_duration(
            remaining, sign, min_sec=float(cfg.rope_align_pulse_min_sec), max_sec=float(cfg.rope_align_pulse_max_sec),
            last_duration_sec=self._stage_prev_duration, last_move_mm=self._stage_prev_move_mm,
            last_direction_sign=self._stage_prev_direction_sign,
        )
        return self._issue_stage_pulse(direction, duration, now, wx, remaining)

    def _stage_align_failed(self, now: float, reason: str, *, wx: float | None = None) -> tuple[NavCommand | None, bool]:
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        arm = self._stage_arm
        error_mm = None if wx is None else float(self._align_target_x) - float(wx)
        if reason == "world_position_unavailable":
            self._emit(
                f"CLIMB_ALIGN_FAILED rope={rope.id} reason={reason} gap=? tol=±{float(cfg.rope_sweep_gap_tol_mm):.2f}mm "
                f"world_x=? -> 连续{float(cfg.rope_align_position_timeout_sec):g}s无新鲜小地图位置，不盲走，提前收尾并冷却"
            )
            return self._finish_grab_failure(now)
        # 对准失败也是一次抓绳尝试：记账、消耗同一重试预算；先不冷却，换站位/时长档继续。
        self._rope_launch.record_miss(str(rope.id), arm)
        self._persist_rope_learning("launch_miss")
        self._grab_failures += 1
        retries = int(cfg.rope_grab_retries)
        max_attempts = 1 + retries
        gap_txt = "?" if error_mm is None else f"{error_mm:+.2f}mm"
        x_txt = "?" if wx is None else f"{float(wx):.2f}"
        actual_gap = None if wx is None else (float(wx) - float(rope.x)) * float(arm.side)
        ag_txt = "?" if actual_gap is None else f"{actual_gap:+.2f}mm"
        self._emit(
            f"CLIMB_ALIGN_FAILED rope={rope.id} reason={reason} gap={gap_txt} tol=±{float(cfg.rope_sweep_gap_tol_mm):.2f}mm world_x={x_txt} "
            f"actual_gap={ag_txt} arm={arm.label()} attempts={self._grab_failures}/{max_attempts} pulses={self._stage_pulse_count} "
            f"-> 本次对准未停到候选格；不立即冷却，先换档重试"
        )
        if self._grab_failures > retries:
            self._emit(
                f"CLIMB_SWEEP_EXHAUSTED rope={rope.id} attempts={self._grab_failures} retries={retries} reason=align_and_sweep_budget_spent "
                f"last_arm={arm.label()} -> 首次+{retries}次重试均未成功，冷却并退出"
            )
            return self._finish_grab_failure(now)
        next_arm, source = self._choose_stage_arm(rope, now)
        if next_arm is None:
            return self._finish_grab_failure(now)
        self._apply_stage_arm(rope, next_arm)
        self._stage_phase = None
        self._stage_pulse_started_at = None
        self._stage_pulse_duration = None
        self._stage_pulse_start_x = None
        self._stage_pulse_sign = None
        self._stage_pulse_count = 0
        self._stage_next_pulse_at = None
        self._stage_attempt_started_at = now
        self._stage_settle_started_at = None
        self._stage_settle_prev_x = None
        self._stage_settle_prev_t = None
        self._align_hold = None
        self._align_pause_until = None
        self.phase = "ROPE_ALIGN"
        self._emit(
            f"ROPE_ALIGN_RETRY rope={rope.id} from={arm.label()} reason={reason} next={'left' if next_arm.side < 0 else 'right'}"
            f"@{next_arm.gap_mm:.2f}mm/h{next_arm.hold_bucket} source={source} attempt={self._grab_failures + 1}/{max_attempts}"
        )
        self._emit(
            f"ROPE_STAGE_TARGET rope={rope.id} side={'left' if next_arm.side < 0 else 'right'} gap={next_arm.gap_mm:.2f}mm "
            f"hold_bucket={next_arm.hold_bucket} target_x={float(self._align_target_x):.2f} source={source} attempt={self._grab_failures + 1}/{max_attempts}"
        )
        if wx is None:
            return None, False
        return self._stage_issue_next_pulse(float(wx), now)

    def _update_stage_align(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool]:
        cfg = self.cfg
        rope = self._rope
        assert rope is not None and self._stage_arm is not None
        pos = self._fresh_map_world(world)
        if pos is None:
            # 有限脉冲会自动松键；无新鲜位置时不盲发下一脉冲，等待超时。
            if self._stage_phase != "PULSE":
                if self._align_wait_since is None:
                    self._align_wait_since = float(now)
                if float(now) - float(self._align_wait_since) + _EPS >= float(cfg.rope_align_position_timeout_sec):
                    return self._stage_align_failed(float(now), "world_position_unavailable")
            return None, False
        self._align_wait_since = None
        self._record_wx(float(now), pos)
        wx = float(pos.x)
        px_per_mm = float(cfg.px_per_mm_x)
        if self._stage_phase == "GAP":
            # 两个微调脉冲之间的停键冷却：保持新鲜world观察，不提前发下一条按键，降低对齐期输入频率。
            due = self._stage_next_pulse_at
            if due is not None and float(now) + _EPS < float(due):
                return None, False
            return self._stage_issue_next_pulse(wx, float(now))
        if self._stage_phase == "PULSE":
            token = None if self._align_hold is None else int(self._align_hold[0])
            started = float(self._stage_pulse_started_at if self._stage_pulse_started_at is not None else now)
            duration = float(self._stage_pulse_duration if self._stage_pulse_duration is not None else 0.0)
            if obs.active_token is not None:
                active = token is not None and int(obs.active_token) == token
            else:
                active = (float(now) - started) + _EPS < duration
            if active:
                return None, False
            # 脉冲结束：进入停稳观察窗，不立刻凭单帧决定反向。
            if self._align_hold is not None:
                self._align_hold = None
            self._align_seen_active = False
            self._stage_phase = "SETTLE"
            self._stage_settle_started_at = float(now)
            self._stage_settle_prev_x = wx
            self._stage_settle_prev_t = float(now)
            return None, False
        if self._stage_phase == "SETTLE":
            settle_started = float(self._stage_settle_started_at if self._stage_settle_started_at is not None else now)
            elapsed_settle = float(now) - settle_started
            window = float(cfg.rope_stop_window_sec)
            stopped = False
            prev_x, prev_t = self._stage_settle_prev_x, self._stage_settle_prev_t
            if prev_x is not None and prev_t is not None and float(now) > float(prev_t) + _EPS:
                dt = float(now) - float(prev_t)
                if dt + _EPS >= float(cfg.rope_velocity_min_span_sec):
                    allowed_px = float(cfg.rope_stop_disp_px) * max(1.0, dt / max(window, 1e-6))
                    moved_px = abs(wx - float(prev_x)) * px_per_mm
                    stopped = elapsed_settle + _EPS >= window and moved_px <= allowed_px + _EPS
            self._stage_settle_prev_x = wx
            self._stage_settle_prev_t = float(now)
            if not stopped and elapsed_settle + _EPS < float(cfg.rope_settle_timeout_sec):
                return None, False
            # 已停稳（或停稳等待超时）：先更新脉冲位移模型，再量实际 gap。
            duration = self._stage_pulse_duration
            start_x = self._stage_pulse_start_x
            sign = self._stage_pulse_sign
            moved_mm = abs(wx - float(start_x)) if start_x is not None else 0.0
            if duration is not None and sign is not None and start_x is not None:
                updates_before = self._rope_pulse.updates(int(sign))
                self._rope_pulse.observe(int(sign), float(duration), moved_mm)
                if self._rope_pulse.updates(int(sign)) != updates_before:
                    self._persist_rope_learning("pulse_gain")
                self._stage_prev_duration = float(duration)
                self._stage_prev_move_mm = float(moved_mm)
                self._stage_prev_direction_sign = int(sign)
            self._stage_last_stop_x = wx
            gap = (wx - float(rope.x)) * float(self._stage_arm.side)
            tol = float(cfg.rope_sweep_gap_tol_mm)
            near = self._nearest_stage_gap(gap, strict=True) if gap > _EPS else None
            self._emit(
                f"ROPE_STAGE_STOPPED rope={rope.id} side={'left' if self._stage_arm.side < 0 else 'right'} world_x={wx:.2f} "
                f"actual_gap={gap:+.2f}mm candidate={'%.2f' % near if near is not None else '-'} tol=±{tol:.2f}mm "
                f"moved={moved_mm:.2f}mm duration_ms={(float(duration) * 1000 if duration is not None else 0):.0f} pulses={self._stage_pulse_count} "
                f"settle_timeout={str(not stopped).lower()}"
            )
            if near is not None:
                old_arm = self._stage_arm
                actual_arm = LaunchArm(int(old_arm.side), float(near), int(old_arm.hold_bucket))
                self._stage_arm = actual_arm
                self._sweep_offset_mm = float(near)
                self._align_target_x = self._rope_aim_x(rope) + float(actual_arm.side) * float(near)
                self._stage_phase = None
                self._align_hold = None
                self.phase = "ALIGN_PAUSE"
                self._align_pause_until = float(now) + self.composer.sample_pause("release_pause", float(cfg.rope_release_pause_sec))
                error_mm = float(self._align_target_x) - wx
                self._emit(
                    f"ROPE_STAGE_ALIGNED rope={rope.id} gap={error_mm:+.2f}mm actual_gap={gap:.2f}mm tol=±{tol:.2f}mm "
                    f"stand={'left' if actual_arm.side < 0 else 'right'} arm={actual_arm.label()} pulses={self._stage_pulse_count} "
                    f"-> 已停到可达候选格，短停后扫掠"
                )
                return None, False
            gap_sec = max(0.0, self.composer.sample_pause("align_gap", float(cfg.rope_align_pulse_gap_sec)))
            if gap_sec > _EPS:
                self._stage_phase = "GAP"
                self._stage_next_pulse_at = float(now) + gap_sec
                return None, False
            return self._stage_issue_next_pulse(wx, float(now))
        # 首次进入：立即发第一枚有限脉冲。
        return self._stage_issue_next_pulse(wx, float(now))

    def _update_rope_align(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool]:
        """地图对准：CLIMB_DOWN/原地微调对准绳心；CLIMB_UP 扫掠对准起跳站位带。只认本帧新鲜小地图 world.x。"""
        rope = self._rope
        assert rope is not None
        cfg = self.cfg
        ax = float(anchor[0])
        px_per_mm = float(cfg.px_per_mm_x)
        mode = self._climb_mode
        if mode == "SWEEP" and self._stage_arm is not None and self.phase == "ROPE_ALIGN":
            return self._update_stage_align(obs, anchor, world, now)
        tol_mm = float(cfg.rope_inplace_align_tol_mm) if mode == "INPLACE" else float(cfg.rope_align_tol_mm)
        goal_x = float(self._align_target_x if self._align_target_x is not None else rope.x)
        pos = self._fresh_map_world(world)
        if pos is None:
            released = self._pause_align_for_world(now)
            wait_since = float(self._align_wait_since if self._align_wait_since is not None else now)
            if now - wait_since + _EPS >= float(cfg.rope_align_position_timeout_sec):
                return self._fail_climb_align(now, "world_position_unavailable", x=ax)
            return None, released
        self._align_wait_since = None
        self._record_wx(now, pos)             # 直接调用本方法（含探针/单测）也保持世界 x 历史新鲜
        wx = float(pos.x)
        error_mm = goal_x - wx
        # A. 正按着方向键接近；进度/速度只用新鲜小地图世界 x。角色走到镜头跟随区后屏幕锚点会停住，不能再拿它判卡死。
        if self._align_hold is not None:
            token, direction = self._align_hold
            if obs.active_token == token:
                if not self._align_seen_active:
                    self._align_seen_active = True
                    self._align_ref_x = wx
                    self._align_ref_t = now
                if self._align_ref_x is not None and self._align_ref_t is not None:
                    moved_screen_px = abs(wx - self._align_ref_x) * px_per_mm
                    if moved_screen_px >= float(cfg.rope_stuck_min_move_px) - _EPS:
                        self._align_ref_x, self._align_ref_t = wx, now
                    elif now - self._align_ref_t + _EPS >= float(cfg.rope_stuck_sec):
                        return self._fail_climb_align(now, "align_blocked", error_mm=error_mm, tol_mm=tol_mm, x=ax)
            sign = 1.0 if direction == DIR_RIGHT else -1.0
            e_along_mm = sign * error_mm
            v_along_mm_s = max(0.0, sign * self._velocity_world_mm_s())
            coast_mm = v_along_mm_s * float(cfg.rope_coast_lead_sec)
            if e_along_mm - coast_mm <= tol_mm + _EPS:
                return None, self._release_align_hold(now)
            return None, False
        # B. 已松键：等惯性停稳（同样看世界 x 位移，不看屏幕锚点）
        settled_now = False
        if self._align_settling:
            released_at = float(self._align_release_at if self._align_release_at is not None else now)
            window = float(cfg.rope_stop_window_sec)
            elapsed = now - released_at
            # 停稳判定必须覆盖松键后的真实新鲜样本：实机帧间隔约0.15s，比 stop_window 0.06s 长，
            # 旧实现只看 now-window 内的样本，常只剩1帧→位移算0→滑行中误判停稳并立刻按 Down。
            # 改为比较松键后最近两份新鲜 world.x 的速度，按样本实际时间跨度线性缩放 stop_disp 容差。
            post = [(float(t), float(x)) for t, x in self._wx_hist if float(t) + _EPS >= released_at]
            recently_stopped = False
            if len(post) >= 2:
                (t_prev, x_prev), (t_last, x_last) = post[-2], post[-1]
                recent_span = t_last - t_prev
                if recent_span + _EPS >= float(cfg.rope_velocity_min_span_sec):
                    allowed_px = float(cfg.rope_stop_disp_px) * max(1.0, recent_span / window)
                    recently_stopped = abs(x_last - x_prev) * px_per_mm <= allowed_px + _EPS
            stopped = elapsed + _EPS >= window and recently_stopped
            if not stopped and elapsed + _EPS < float(cfg.rope_settle_timeout_sec):
                return None, False
            self._align_settling = False
            self._align_release_at = None
            settled_now = True
        # C1. 扫掠：验收的是起跳侧可用站位带（偏移范围 ± 一个首选容差），不是绳心点；带内停稳直接进入起跳短停。
        if mode == "SWEEP":
            side = int(self._sweep_launch_side)
            side_name = "left" if side < 0 else "right"
            signed_dist = (wx - float(rope.x)) * float(side)
            lo = max(0.0, float(cfg.rope_sweep_offset_min_mm) - tol_mm)
            hi = float(cfg.rope_sweep_offset_max_mm) + tol_mm
            if side != 0 and lo - _EPS <= signed_dist <= hi + _EPS:
                self._align_pause_until = now + self.composer.sample_pause("release_pause", float(cfg.rope_release_pause_sec))
                self.phase = "ALIGN_PAUSE"
                self._emit(
                    f"ROPE_STAGE_ALIGNED rope={rope.id} gap_to_target={error_mm:+.2f}mm stand={side_name} dist={signed_dist:.2f}mm "
                    f"band=[{lo:.2f},{hi:.2f}]mm -> 扫掠站位可用，短停后起跳"
                )
                return None, False
            if settled_now:
                self._align_corrections += 1
                max_corr = int(cfg.rope_align_max_corrections)
                if self._align_corrections > max_corr:
                    return self._fail_climb_align(now, "misaligned_stop", error_mm=error_mm, tol_mm=tol_mm, x=ax)
                self._emit(
                    f"ROPE_STAGE_CORRECT rope={rope.id} gap_to_target={error_mm:+.2f}mm stand_dist={signed_dist:+.2f}mm "
                    f"need={side_name}[{lo:.2f},{hi:.2f}]mm try={self._align_corrections}/{max_corr} -> 不在起跳站位带，补按修正"
                )
            return self._issue_align_hold(DIR_RIGHT if error_mm > 0.0 else DIR_LEFT, now, wx), False
        # C2. 中心对准（CLIMB_DOWN / 窄边原地微调）：首选带命中即接受；停稳落在首选带外但在最终带内，有界反向补按。
        final_tol = float(cfg.rope_inplace_accept_tol_mm) if mode == "INPLACE" else float(cfg.rope_align_accept_tol_mm)
        if abs(error_mm) <= tol_mm + _EPS:
            self._align_pause_until = now + self.composer.sample_pause("release_pause", float(cfg.rope_release_pause_sec))
            self.phase = "ALIGN_PAUSE"
            self._emit(f"ROPE_ALIGNED rope={rope.id} gap={error_mm:+.2f}mm<=±{tol_mm:.2f}mm -> 地图对准，短停消惯性")
            return None, False
        if settled_now and abs(error_mm) > final_tol + _EPS:
            return self._fail_climb_align(now, "misaligned_stop", error_mm=error_mm, tol_mm=tol_mm, x=ax)
        if settled_now and abs(error_mm) > tol_mm + _EPS:
            max_corr = int(cfg.rope_align_max_corrections)
            self._align_corrections += 1
            if self._align_corrections <= max_corr:
                self._emit(
                    f"ROPE_ALIGN_CORRECT rope={rope.id} gap={error_mm:+.2f}mm pref=±{tol_mm:.2f} final=±{final_tol:.2f}mm "
                    f"try={self._align_corrections}/{max_corr} -> 停稳差一格，反向轻推补一次"
                )
            else:
                self._align_pause_until = now + self.composer.sample_pause("release_pause", float(cfg.rope_release_pause_sec))
                self.phase = "ALIGN_PAUSE"
                self._emit(
                    f"ROPE_ALIGNED rope={rope.id} gap={error_mm:+.2f}mm within±{final_tol:.2f}mm "
                    f"after={max_corr} corrections -> 有界补按用完，一格量化容忍"
                )
                return None, False
        return self._issue_align_hold(DIR_RIGHT if error_mm > 0.0 else DIR_LEFT, now, wx), False

    # ================================================================== CLIMB_UP
    def _update_climb_up(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool]:
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        if self.phase == "ROPE_ALIGN":
            return self._update_rope_align(obs, anchor, world, now)
        if self.phase == "ALIGN_PAUSE":
            if self._align_pause_until is not None and now + _EPS < self._align_pause_until:
                return None, False
            if self._climb_mode == "SWEEP":
                return self._issue_sweep(anchor, now, world)
            return self._issue_inplace_grab(anchor, now, world)
        if self.phase == "RETRY_WAIT":
            if obs.active_token is not None:
                return None, True
            return self._handle_grab_retry(obs, anchor, world, now)
        if self.phase == "GRAB":
            return self._update_grab(obs, anchor, world, now)
        if self.phase == "CLIMB_DISMOUNT":
            _ax, ay = anchor
            feet = ay + float(cfg.feet_offset_y_px)
            self._push_land_sample(now, feet)
            target = self._target_platform
            assert target is not None
            # 爬到顶持续按住方向键会在目标平台上继续行走，屏幕锚点 y 随行走/镜头不再稳定；不能只等 _landing_stable。
            # 以新鲜小地图位置为主：朝目标方向实际横移离开绳列，且 world 脚底落在目标平台，连续确认即松方向键。
            pos = self._fresh_map_world(world)
            if pos is not None and self._dismount_start_x is not None and self.facing in (DIR_LEFT, DIR_RIGHT):
                moved = (float(pos.x) - self._dismount_start_x) if self.facing == DIR_RIGHT else (self._dismount_start_x - float(pos.x))
                if moved >= float(cfg.climb_dismount_min_move_mm) - _EPS and self._landed_on(target, pos):
                    self._dismount_land_hits += 1
                    if self._dismount_land_hits >= int(cfg.climb_dismount_confirm_samples):
                        self._emit(
                            f"CLIMB_DISMOUNT_LANDED rope={self._rope.id if self._rope is not None else '?'} target={target.id} "
                            f"dir={self.facing.upper()} moved={moved:.2f}mm world=({float(pos.x):.2f},{float(pos.y):.2f}) "
                            f"hits={self._dismount_land_hits}/{int(cfg.climb_dismount_confirm_samples)} -> 已横移离开绳列并落在目标平台，松方向键"
                        )
                        return self._finish_macro(target, "climb_dismount_world_landed")
                else:
                    self._dismount_land_hits = 0
            else:
                self._dismount_land_hits = 0
            outcome = self._resolve_landing(target, world, now, CLIMB_UP, "climb_dismount_missed_target",
                                            success_reason="climbed_to_top", allow_climb_rope=True)
            return (None, False) if outcome is None else outcome
        if self.phase == "CLIMB_OFF_AIR":
            return self._update_climb_off_air(anchor, world, now)
        return None, True

    def _start_grab_tracking(self, anchor: tuple[float, float], now: float, world: WorldPos | None) -> None:
        cfg = self.cfg
        ax, ay = anchor
        feet = ay + float(cfg.feet_offset_y_px)
        pos = self._fresh_map_world(world)
        start_wy = None if pos is None else float(pos.y)
        self.phase = "GRAB"
        self._align_hold = None
        self._align_seen_active = False
        self._align_settling = False
        self._align_release_at = None
        self._align_pause_until = None
        self._grab_started_at = now
        self._grab_start_y = feet
        self._grab_best_y = feet
        self._grab_last_progress_at = now
        self._grab_peak_rise = 0.0
        self._grab_rose = False
        self._grab_near_since = now
        self._grab_confirmed = False
        self._grab_start_world_y = start_wy
        self._grab_world_best_y = start_wy
        self._grab_world_last_y = start_wy
        self._grab_world_samples = 0
        self._grab_world_y_progress = 0.0

    def _issue_sweep(self, anchor: tuple[float, float], now: float, world: WorldPos | None, *, reverse: bool = False) -> tuple[NavCommand, bool]:
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        direction = self._sweep_direction
        assert direction in (DIR_LEFT, DIR_RIGHT)
        bucket = int(self._stage_arm.hold_bucket) if self._stage_arm is not None else 1
        hold_lo, hold_hi = hold_range_for_bucket(
            float(cfg.rope_sweep_dir_hold_min_sec), float(cfg.rope_sweep_dir_hold_max_sec), bucket, buckets=3)
        timeline = self.composer.plan_sweep_grab(
            0.0, direction, up_hold_sec=float(cfg.hold_max_sec),
            dir_hold_min_sec=hold_lo,
            dir_hold_max_sec=hold_hi,
        )
        cmd = self._make_command(CLIMB_UP, timeline, continuous=True)
        self._start_grab_tracking(anchor, now, world)
        self._stage_success_recorded = False
        self.facing = direction
        spans = timeline.spans(self._dir_key(direction))
        dir_hold = spans[0].duration if spans else 0.0
        pre = float(timeline.takeoff_time or 0.0)
        pos = self._fresh_map_world(world)
        stand_gap = None if pos is None else abs(float(pos.x) - float(rope.x))
        attempt = self._grab_failures + 1
        ax = float(anchor[0])
        side_name = "left" if self._sweep_launch_side < 0 else "right"
        gap_txt = f" world_x={float(pos.x):.2f} gap={stand_gap:.2f}mm" if pos is not None and stand_gap is not None else ""
        arm_txt = f" launch_gap={stand_gap:.2f}mm" if stand_gap is not None else ""
        if self._stage_arm is not None:
            arm_txt += f" hold_bucket={bucket} arm_gap={self._stage_arm.gap_mm:.2f}mm"
        label = "CLIMB_SWEEP_REVERSE" if reverse else "CLIMB_GRAB"
        self._emit(
            f"{label} rope={rope.id} mode=SWEEP attempt={attempt} direction={direction.upper()} stand={side_name}{gap_txt}{arm_txt} "
            f"anchor_x={ax:.1f} pre_up={pre * 1000:.0f}ms dir_hold={dir_hold * 1000:.0f}ms -> Up全程按住，先Up再{direction.upper()}+Jump短助跑扫掠"
        )
        return cmd, False

    def _issue_inplace_grab(self, anchor: tuple[float, float], now: float, world: WorldPos | None) -> tuple[NavCommand, bool]:
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        offsets = tuple(float(v) for v in cfg.rope_inplace_offsets_mm) or (0.0,)
        max_attempts = 1 + int(cfg.rope_grab_retries)
        idx = (int(self._grab_failures)) % len(offsets)
        timeline = self.composer.plan_jump_climb(0.0, up_hold_sec=float(cfg.hold_max_sec))
        cmd = self._make_command(CLIMB_UP, timeline, continuous=True)
        self._start_grab_tracking(anchor, now, world)
        ax = float(anchor[0])
        jump_spans = timeline.spans(self.hcfg.key_jump)
        j0 = jump_spans[0].start if jump_spans else 0.0
        self._emit(
            f"CLIMB_GRAB rope={rope.id} mode=INPLACE attempt={int(self._grab_failures) + 1}/{max_attempts} "
            f"offset={offsets[idx]:+.2f}mm anchor_x={ax:.1f} pre_up={j0 * 1000:.0f}ms "
            f"-> 先按住 Up 再点 Jump，全程保持 Up（窄边原地微调）"
        )
        return cmd, False

    def _finish_grab_failure(self, now: float) -> tuple[None, bool]:
        rope = self._rope
        if rope is not None:
            self.planner.cool_rope(rope.id, now)
        self._mark_transition_invalidated()
        self._clear_hold()
        self._clear_transition_fields()
        return None, True

    def _handle_grab_retry(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool]:
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        max_attempts = 1 + int(cfg.rope_grab_retries)
        if self._grab_failures >= max_attempts:
            return self._finish_grab_failure(now)
        if self._climb_mode == "SWEEP":
            arm = self._stage_arm
            if arm is None:
                return self._finish_grab_failure(now)
            pos = self._fresh_map_world(world)
            pos_txt = "None" if pos is None else f"({float(pos.x):.2f},{float(pos.y):.2f})"
            # 先让策略选下一组“站位侧×离绳gap×时长档”（已避开刚失败组合）。
            next_arm, source = self._choose_stage_arm(rope, now)
            if next_arm is None:
                return self._finish_grab_failure(now)
            if pos is not None:
                wx, wy = float(pos.x), float(pos.y)
                low = self._rope_low_platform(rope)
                on_low = True
                if low is not None:
                    margin_x = float(cfg.platform_land_x_margin_mm)
                    on_low = (low.contains_x(wx, tol=margin_x)
                              and abs(wy - float(low.y_at(wx))) <= float(cfg.platform_land_y_tol_mm) + _EPS)
                if not on_low:
                    self._emit(f"CLIMB_SWEEP_ABORT rope={rope.id} reason=landed_off_platform world=({wx:.2f},{wy:.2f}) -> 不盲目反向")
                    return self._finish_grab_failure(now)
                cur_side = 1 if wx > float(rope.x) + _EPS else (-1 if wx < float(rope.x) - _EPS else 0)
                landed_gap = abs(wx - float(rope.x))
                same_candidate = self._nearest_stage_gap(landed_gap, strict=True)
                # 只有策略下一档恰好就是当前落点侧/候选 gap：免对准立即扫掠。
                # r2 落点 gap≈3.96/4.96mm 等远点不在候选容差内 → RESTAGE，绝不反复从同一远点盲反向。
                if cur_side != 0 and cur_side == int(next_arm.side) and same_candidate is not None and abs(same_candidate - next_arm.gap_mm) <= 1e-6:
                    actual_arm = LaunchArm(cur_side, float(same_candidate), int(next_arm.hold_bucket))
                    self._apply_stage_arm(rope, actual_arm)
                    self._sweep_offset_mm = landed_gap
                    self._emit(
                        f"CLIMB_SWEEP_REVERSE_PLAN rope={rope.id} landed_x={wx:.2f} landing_side={'right' if cur_side > 0 else 'left'} "
                        f"landed_gap={landed_gap:.2f}mm arm={actual_arm.label()} source={source} "
                        f"-> 落点本身命中下一候选格，免对准随即 {self._sweep_direction.upper()} 第{self._grab_failures + 1}/{max_attempts}次扫掠"
                    )
                    cmd, _rel = self._issue_sweep(anchor, now, world, reverse=True)
                    return cmd, False
            # 其余情况（远落点/落回同侧/无新鲜位置/策略要换档换侧）：按策略新档重新对准。
            self._apply_stage_arm(rope, next_arm)
            self._reset_align_fields()
            self._align_wait_since = None
            self._align_pause_until = None
            self._stage_phase = None
            self._stage_pulse_started_at = None
            self._stage_pulse_duration = None
            self._stage_pulse_start_x = None
            self._stage_pulse_sign = None
            self._stage_pulse_count = 0
            self._stage_next_pulse_at = None
            self._stage_attempt_started_at = now
            self._stage_settle_started_at = None
            self._stage_settle_prev_x = None
            self._stage_settle_prev_t = None
            self._wx_hist = [(now, float(world.x))] if self._fresh_map_world(world) is not None else []
            self.phase = "ROPE_ALIGN"
            reason = "landed_off_candidate" if pos is not None else "no_fresh_world"
            self._emit(
                f"CLIMB_SWEEP_RESTAGE rope={rope.id} reason={reason} world={pos_txt} landed_gap="
                f"{abs(float(pos.x) - float(rope.x)) if pos is not None else float('nan'):.2f}mm prev={arm.label()} "
                f"-> 不从无效/远落点盲反向；改用下一档 {next_arm.label()} source={source} 进行第{self._grab_failures + 1}/{max_attempts}次尝试"
            )
            self._emit(
                f"ROPE_STAGE_TARGET rope={rope.id} side={'left' if next_arm.side < 0 else 'right'} gap={next_arm.gap_mm:.2f}mm "
                f"hold_bucket={next_arm.hold_bucket} target_x={float(self._align_target_x):.2f} source={source} attempt={self._grab_failures + 1}/{max_attempts}"
            )
            return self._update_stage_align(obs, anchor, world, now)
        if self._climb_mode == "INPLACE":
            offsets = tuple(float(v) for v in cfg.rope_inplace_offsets_mm) or (0.0,)
            idx = int(self._grab_failures) % len(offsets)
            self._align_target_x = self._rope_aim_x(rope) + offsets[idx]
            self._reset_align_fields()
            self._wx_hist = [(now, float(world.x))] if self._fresh_map_world(world) is not None else []
            self.phase = "ROPE_ALIGN"
            self._emit(
                f"CLIMB_ALIGN_NEXT rope={rope.id} offset={offsets[idx]:+.2f}mm attempt={int(self._grab_failures) + 1}/{max_attempts} "
                f"target_x={self._align_target_x:.2f} -> 上一偏移抓空，原地对准下一偏移"
            )
            return self._update_rope_align(obs, anchor, world, now)
        return self._finish_grab_failure(now)

    def _update_grab(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool]:
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        _ax, ay = anchor
        feet = ay + float(cfg.feet_offset_y_px)
        start = float(self._grab_start_y if self._grab_start_y is not None else feet)
        rise = start - feet
        self._grab_peak_rise = max(self._grab_peak_rise, rise)
        if rise >= float(cfg.rope_grab_leave_px) - _EPS:
            self._grab_rose = True
        best_y = float(self._grab_best_y if self._grab_best_y is not None else feet)
        if feet < best_y - float(cfg.rope_top_progress_eps_px) + _EPS:
            self._grab_best_y = feet
            self._grab_last_progress_at = now
        if abs(feet - start) <= float(cfg.rope_grab_near_tol_px) + _EPS:
            if self._grab_near_since is None:
                self._grab_near_since = now
        else:
            self._grab_near_since = None
        started = float(self._grab_started_at if self._grab_started_at is not None else now)
        elapsed = now - started
        last_progress = float(self._grab_last_progress_at if self._grab_last_progress_at is not None else started)
        still_sec = now - last_progress
        # 物理抓住确认：只看本帧新鲜黄点 world_y（向上爬 y 减小）持续朝绳顶推进，并越过普通跳跃弧能解释的高度。
        pos = self._fresh_map_world(world)
        if pos is not None:
            wy = float(pos.y)
            if self._grab_start_world_y is None and not self._grab_confirmed:
                self._grab_start_world_y = wy
                self._grab_world_best_y = wy
                self._grab_world_last_y = wy
            if self._grab_start_world_y is not None:
                last_wy = self._grab_world_last_y
                if last_wy is None or abs(wy - last_wy) > 1e-9:
                    self._grab_world_last_y = wy
                    self._grab_world_samples += 1
                    if self._grab_world_best_y is None or wy < self._grab_world_best_y:
                        self._grab_world_best_y = wy
                best_wy = float(self._grab_world_best_y if self._grab_world_best_y is not None else wy)
                self._grab_world_y_progress = float(self._grab_start_world_y) - best_wy
                if not self._grab_confirmed:
                    jump_limit_mm = float(cfg.jump_max_height_px) / float(cfg.px_per_mm_y)
                    in_rope_span = (float(rope.top_y) - _EPS) <= best_wy <= (float(rope.bottom_y) + _EPS)
                    if (self._grab_world_samples >= int(cfg.rope_catch_confirm_world_samples)
                            and self._grab_world_y_progress + _EPS >= jump_limit_mm
                            and in_rope_span):
                        self._grab_confirmed = True
                        arm_txt = ""
                        if self._climb_mode == "SWEEP" and self._stage_arm is not None and not self._stage_success_recorded:
                            arm = self._stage_arm
                            self._rope_launch.record_success(str(rope.id), arm)
                            self._persist_rope_learning("launch_success")
                            self._stage_success_recorded = True
                            sc, fc = self._rope_launch.stats(str(rope.id), arm)
                            arm_txt = f" arm_success={arm.label()} stats={sc}/{sc + fc}"
                        self._emit(
                            f"CLIMB_GRAB_CONFIRMED rope={rope.id} mode={self._climb_mode or 'INPLACE'} elapsed={elapsed:.2f}s "
                            f"world_y={wy:.2f} start_world_y={float(self._grab_start_world_y):.2f} progress={self._grab_world_y_progress:.2f}mm "
                            f"samples={self._grab_world_samples} > jump_limit={jump_limit_mm:.2f}mm -> world_y持续朝绳顶推进，确认已吸住，继续按住 Up{arm_txt}"
                        )
                        self._record_rope_calib(rope, world, now, "catch")
                else:
                    self._record_rope_calib(rope, world, now, "on_rope")
        # 到顶必须同时有两路证据：
        #   1) 原屏幕证据：已确认抓住、抓取够久、屏幕脚底已上升且连续 no_improve 秒没有新高；
        #   2) 新鲜世界坐标证据：本次抓取见过的小地图 world_y 最高进展已到地图绳 top_y 附近。
        # 只看屏幕会被长绳的镜头跟随欺骗（角色固定屏幕高度但 world_y 仍上升）；只看世界又受黄点量化/
        # 细小像素误差影响。因此世界侧用 rope_top_world_tol_mm 容差，且不与屏幕条件互相替代。
        best_world_y = self._grab_world_best_y
        rope_top_world_y = float(rope.top_y)
        world_tol_mm = float(cfg.rope_top_world_tol_mm)
        world_at_top = (best_world_y is not None
                        and float(best_world_y) <= rope_top_world_y + world_tol_mm + _EPS)
        if (self._grab_confirmed and elapsed + _EPS >= float(cfg.rope_top_min_elapsed_sec)
                and rise >= float(cfg.rope_top_min_rise_px) - _EPS
                and still_sec + _EPS >= float(cfg.rope_top_no_improve_sec)
                and world_at_top):
            target = self._target_platform
            assert target is not None
            wx = float(world.x) if world is not None else 0.0
            direction = self._direction_into_platform(target, wx)
            cmd = self._make_command("CLIMB_DISMOUNT", self._dir_timeline(direction, "climb_top_direction_hold"), continuous=True)
            self._phase_token = cmd.token
            self.phase = "CLIMB_DISMOUNT"
            self._land_started_at = now
            self._land_samples = [(now, feet)]
            top_pos = self._fresh_map_world(world)
            self._dismount_start_x = float(top_pos.x) if top_pos is not None else self._rope_aim_x(rope)
            self._dismount_land_hits = 0
            self.facing = direction
            self._emit(
                f"CLIMB_UP_TOP rope={rope.id} elapsed={elapsed:.2f}s net_up={rise:.1f}px "
                f"world_best_y={float(best_world_y):.2f} rope_top_y={rope_top_world_y:.2f} world_tol={world_tol_mm:.2f}mm "
                f"-> 屏幕与新鲜世界坐标均确认到顶，立即松 Up，切目标平台方向 {direction.upper()} "
                f"target={target.id} start_world_x={self._dismount_start_x:.2f}"
            )
            return cmd, True
        if not self._grab_confirmed and self._grab_rose and feet >= start - float(cfg.rope_grab_fallback_tol_px) - _EPS:
            return self._grab_missed(now, "fell_back_to_takeoff", feet)
        if not self._grab_confirmed and self._grab_near_since is not None and now - self._grab_near_since + _EPS >= float(cfg.rope_grab_still_fail_sec):
            return self._grab_missed(now, "stayed_near_takeoff", feet)
        if not self._grab_confirmed and elapsed + _EPS >= float(cfg.rope_grab_unconfirmed_timeout_sec):
            # 兜底：屏幕脚底因落到更高斜坡/名字牌偏移停在起点上方>near_tol 时，既不算回落也不在近点，旧逻辑会无限按住 Up。
            return self._grab_missed(now, "unconfirmed_timeout", feet)
        return None, False

    def _grab_missed(self, now: float, reason: str, feet: float) -> tuple[NavCommand | None, bool]:
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        self._grab_failures += 1
        started = float(self._grab_started_at if self._grab_started_at is not None else now)
        elapsed = now - started
        max_retries = int(cfg.rope_grab_retries)
        max_attempts = 1 + max_retries
        if self._climb_mode == "SWEEP":
            direction = "-" if self._sweep_direction is None else self._sweep_direction.upper()
            arm_txt = ""
            if self._stage_arm is not None:
                arm = self._stage_arm
                self._rope_launch.record_miss(str(rope.id), arm)
                self._persist_rope_learning("launch_miss")
                sc, fc = self._rope_launch.stats(str(rope.id), arm)
                arm_txt = f" arm={arm.label()} arm_stats={sc}/{sc + fc}"
            self._emit(
                f"CLIMB_SWEEP_MISS rope={rope.id} attempt={self._grab_failures}/{max_attempts} direction={direction} reason={reason} "
                f"elapsed={elapsed:.2f}s rise={self._grab_peak_rise:.1f}px world_y_progress={self._grab_world_y_progress:.2f}mm{arm_txt} -> 松开 Up 等落回地面"
            )
            if self._grab_failures <= max_retries:
                self.phase = "RETRY_WAIT"
                return None, True
            self._emit(
                f"CLIMB_SWEEP_EXHAUSTED rope={rope.id} attempts={self._grab_failures} retries={max_retries} elapsed={elapsed:.2f}s "
                f"rise={self._grab_peak_rise:.1f}px world_y_progress={self._grab_world_y_progress:.2f}mm -> 首次+{max_retries}次重试均未吸住，冷却并退出"
            )
            return self._finish_grab_failure(now)
        offsets = tuple(float(v) for v in cfg.rope_inplace_offsets_mm) or (0.0,)
        offset = offsets[(self._grab_failures - 1) % len(offsets)]
        self._emit(
            f"CLIMB_GRAB_MISS rope={rope.id} mode=INPLACE attempt={self._grab_failures}/{max_attempts} offset={offset:+.2f}mm "
            f"reason={reason} elapsed={elapsed:.2f}s rise={self._grab_peak_rise:.1f}px world_y_progress={self._grab_world_y_progress:.2f}mm -> 松开 Up"
        )
        if self._grab_failures <= max_retries:
            self.phase = "RETRY_WAIT"
            return None, True
        self._emit(
            f"CLIMB_GRAB_EXHAUSTED rope={rope.id} mode=INPLACE attempts={self._grab_failures} retries={max_retries} offsets={list(offsets)} "
            f"-> 首次+{max_retries}次重试均失败，冷却并退出"
        )
        return self._finish_grab_failure(now)

    # ================================================================== CLIMB_DOWN / ClimbOff
    def _start_climb_off(self, decision: Decision, anchor: tuple[float, float], now: float, world: WorldPos | None) -> tuple[NavCommand | None, bool, FightIntent | None, tuple[str, ...]]:
        direction = decision.direction
        assert direction in (DIR_LEFT, DIR_RIGHT)
        target = self.planner.by_id.get(str(decision.target_platform_id)) if decision.target_platform_id is not None else None
        if target is not None and self._target_platform is not None and str(target.id) == str(self._target_platform.id):
            target = self._target_platform
        elif target is None:
            target = self._target_platform
        old_rope = self._rope
        rope_txt = old_rope.id if old_rope is not None else "?"
        cmd = self._make_command("CLIMB_OFF", self._jump_timeline(direction), continuous=True)
        self._phase_token = cmd.token
        self._target_platform = target
        self.phase = "CLIMB_OFF_AIR"
        _ax, ay = anchor
        feet = ay + float(self.cfg.feet_offset_y_px)
        self._land_started_at = now
        self._land_samples = [(now, feet)]
        self.facing = direction
        self._emit(f"CLIMB_OFF rope={rope_txt} dir={direction.upper()} -> 松绳 方向+Jump 脱离，目标平台={getattr(target, 'id', '?')}")
        return cmd, True, None, tuple(self.events)

    def _update_climb_off_air(self, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool]:
        _ax, ay = anchor
        feet = ay + float(self.cfg.feet_offset_y_px)
        self._push_land_sample(now, feet)
        if not self._landing_stable(now):
            self._land_unknown_since = None
            return None, False
        target = self._target_platform
        if target is None:
            self._emit("LANDING_UNKNOWN_CENSOR kind=CLIMB_OFF target=? reason=no_target_platform -> 保留原平台")
            self._mark_transition_invalidated()
            self._clear_hold()
            self._clear_transition_fields()
            return None, True
        outcome = self._resolve_landing(target, world, now, "CLIMB_OFF", "climb_off_missed_target",
                                        success_reason="climb_off_landed")
        return (None, False) if outcome is None else outcome

    def _update_climb_down(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool]:
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        if self.phase == "ROPE_ALIGN":
            return self._update_rope_align(obs, anchor, world, now)
        if self.phase == "ALIGN_PAUSE":
            if self._align_pause_until is not None and now + _EPS < self._align_pause_until:
                return None, False
            _ax, ay = anchor
            # 松键滑行/帧间漂移复测：按 Down 前的新鲜 world.x 若已滑出最终对准带，不能盲按 Down（会原地无下降失败）。
            pos = self._fresh_map_world(world)
            goal_x = float(self._align_target_x if self._align_target_x is not None else rope.x)
            if pos is not None:
                drift = goal_x - float(pos.x)
                drift_tol = float(cfg.rope_align_accept_tol_mm)
                if abs(drift) > drift_tol + _EPS:
                    self._align_corrections += 1
                    max_corr = int(cfg.rope_align_max_corrections)
                    if self._align_corrections > max_corr:
                        return self._fail_climb_align(now, "descent_align_drift", error_mm=drift, tol_mm=drift_tol, x=float(pos.x))
                    self._emit(
                        f"CLIMB_DOWN_ALIGN_DRIFT rope={rope.id} gap={drift:+.2f}mm tol=±{drift_tol:.2f}mm world_x={float(pos.x):.2f} "
                        f"target_x={goal_x:.2f} try={self._align_corrections}/{max_corr} -> 按Down前复测已滑出绳列，不盲按，补按修正"
                    )
                    self.phase = "ROPE_ALIGN"
                    self._align_pause_until = None
                    self._align_settling = False
                    self._align_release_at = None
                    cmd = self._issue_align_hold(DIR_RIGHT if drift > 0.0 else DIR_LEFT, now, float(pos.x))
                    return cmd, False
            feet = ay + float(cfg.feet_offset_y_px)
            cmd = self._make_command(CLIMB_DOWN, self._down_timeline(), continuous=True)
            self._descent_started_at = now
            self._descent_start_y = feet
            self._descent_left = False
            self._descent_left_at = None
            self._descent_delay = None
            self.phase = "DESCEND"
            w_txt = "None" if pos is None else f"({float(pos.x):.2f},{float(pos.y):.2f})"
            self._emit(f"CLIMB_DOWN rope={rope.id} anchor_x={float(anchor[0]):.1f} world={w_txt} target_x={goal_x:.2f} -> 按住 Down 滑下")
            return cmd, False
        if self.phase == "DESCEND":
            _ax, ay = anchor
            feet = ay + float(cfg.feet_offset_y_px)
            start = float(self._descent_start_y if self._descent_start_y is not None else feet)
            moved = feet - start
            if not self._descent_left:
                if moved >= float(cfg.climb_down_leave_px) - _EPS:
                    self._descent_left = True
                    self._descent_left_at = now
                    self._descent_delay = float(self.rng.uniform(cfg.climb_down_slide_min_sec, cfg.climb_down_slide_max_sec))
                    self._emit(f"CLIMB_DOWN_SLIDING rope={rope.id} left_at={now - float(self._descent_started_at or now):.2f}s -> 计划滑行 {self._descent_delay:.2f}s 或接近目标高度时脱离")
                else:
                    started = float(self._descent_started_at if self._descent_started_at is not None else now)
                    if now - started + _EPS >= float(cfg.climb_down_grab_timeout_sec):
                        self.planner.cool_rope(rope.id, now)
                        goal_x = float(self._align_target_x if self._align_target_x is not None else rope.x)
                        w_txt = "None" if world is None else f"({float(world.x):.2f},{float(world.y):.2f}) src={world.source}"
                        self._emit(f"CLIMB_DOWN_FAILED rope={rope.id} reason=no_descent_after_{now - started:.2f}s world={w_txt} target_x={goal_x:.2f} -> 松开 Down，退出")
                        self._mark_transition_invalidated()
                        self._clear_transition_fields()
                        self._platform_resync_reason = "descent_failed"   # 不能把失败前源平台继续当真
                        return None, True
                    return None, False
            target = self._target_platform
            assert target is not None
            elapsed = now - float(self._descent_left_at if self._descent_left_at is not None else now)
            wx, wy = (float(world.x), float(world.y)) if world is not None else (target.center_x, float(target.y))
            near_target = wy >= float(target.y_at(wx)) - float(cfg.climb_down_target_tol_mm) - _EPS
            if elapsed + _EPS >= float(self._descent_delay if self._descent_delay is not None else cfg.climb_down_slide_min_sec) or near_target:
                direction = self._direction_into_platform(target, wx)
                cmd = self._make_command("CLIMB_DISMOUNT", self._jump_timeline(direction), continuous=True)
                self._phase_token = cmd.token
                self.phase = "CLIMB_DOWN_AIR"
                self._land_started_at = now
                self._land_samples = [(now, feet)]
                self._start_air_world_tracking(now, world)
                self.facing = direction
                self._emit(f"CLIMB_DOWN_DETACH rope={rope.id} slid={elapsed:.2f}s near_target={near_target} -> 松开 Down，按 {direction.upper()}+Jump 中途脱离")
                return cmd, True
            return None, False
        if self.phase == "CLIMB_DOWN_AIR":
            _ax, ay = anchor
            feet = ay + float(cfg.feet_offset_y_px)
            self._push_land_sample(now, feet)
            target = self._target_platform
            assert target is not None
            outcome = self._resolve_landing(target, world, now, CLIMB_DOWN, "down_jump_off_missed_target",
                                            success_reason="jump_off_landed", world_first=True)
            return (None, False) if outcome is None else outcome
        if self.phase == "CLIMB_OFF_AIR":
            return self._update_climb_off_air(anchor, world, now)
        return None, True
