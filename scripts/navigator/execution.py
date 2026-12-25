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
import random
import statistics

from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig, KeyTimeline, MotionComposer

from .config import NavigatorConfig
from .constants import (
    CLIMB_DOWN, CLIMB_UP, DROP_DOWN, INTENT_ATTACK, INTENT_CLIMB_OFF, INTENT_MOVE, INTENT_PATROL,
    INTENT_TRANSITION, JUMP_UP, TEMP_PLATFORM_ID, _EPS,
)
from .map_data import MapData, Platform, Rope, resolve_rope_attachments
from .observation import Decision, FightIntent, NavCommand, Observation
from .routing import EdgePlan, TravelPlanner
from .utility import MonsterCandidate, resolve_attack_direction
from .world import WorldPos


class NavigationExecutor:
    """三状态旧内核的物理执行部分保留为宏动作闭环；顶层选择完全由 UtilityDecider 驱动。"""

    def __init__(self, map_data: MapData, cfg: NavigatorConfig, *, planner: TravelPlanner,
                 hcfg: HumanlikeConfig | None = None, rng: random.Random | None = None,
                 composer: MotionComposer | None = None) -> None:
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
        # 抓上后的在线反校准样本（本次运行内保留；不改地图 JSON / 不随暂停重置）
        self._rope_calib_samples: dict[str, list[float]] = {}
        self._rope_calib_last_x: dict[str, float] = {}
        self._rope_calib_bias: dict[str, float] = {}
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
        self._local_fallback = False
        self._aborted = False
        # 平台粘性/丢失宽限 + 空中落地世界确认（无 track_id）
        self._platform_lost_since: float | None = None
        self._platform_rebind_candidate: str | None = None
        self._platform_rebind_since: float | None = None
        self._land_unknown_since: float | None = None
        self._transition_invalidations = 0
        self._platform_resync_reason: str | None = None   # ABORT/下绳失败后待用新鲜世界位置恢复真实平台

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

    def _emit(self, message: str) -> None:
        self.events.append(f"[nav] {message}")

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
        return max(0.02, float(self.composer.jitter.scale(self.hcfg.jump_tap_sec, self.rng)))

    def _jump_timeline(self, direction: str) -> KeyTimeline:
        tl = self._dir_timeline(direction, "run_jump_direction_hold")
        tl.add(self.hcfg.key_jump, 0.0, self._tap_len(), "jump_tap")
        return tl

    # 抓取时间线统一由 MotionComposer 生成：扫掠 plan_sweep_grab / 原地 plan_jump_climb（都是 Up 先于 jump）。

    def _down_timeline(self) -> KeyTimeline:
        tl = KeyTimeline()
        tl.add("down", 0.0, float(self.cfg.hold_max_sec), "hold_down_slide")
        return tl

    def _drop_timeline(self) -> KeyTimeline:
        cfg = self.cfg
        total = max(float(cfg.drop_pre_sec) + 0.10, float(self.composer.jittered_wait(cfg.drop_total_sec)))
        pre = min(float(self.composer.jittered_wait(cfg.drop_pre_sec)), total * 0.4)
        tap = max(0.03, float(self.composer.jittered_wait(self.hcfg.jump_tap_sec)))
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
        self._drop_x = None
        self._drop_release_at = None
        self._reset_align_fields()
        self._align_target_x = None
        self._climb_mode = None
        self._sweep_direction = None
        self._sweep_launch_side = 0
        self._sweep_offset_mm = None
        self._grab_failures = 0
        self._grab_confirmed = False
        self._grab_start_world_y = None
        self._grab_world_best_y = None
        self._grab_world_last_y = None
        self._grab_world_samples = 0
        self._grab_world_y_progress = 0.0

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
            self._emit(f"PLATFORM_LOST_FALLBACK last={cur.id} after={now - self._platform_lost_since:.2f}s -> local temp only")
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

    def _world_displacement_over_window(self, now: float, window: float) -> float:
        xs = [x for t, x in self._wx_hist if t >= now - window - _EPS]
        return 0.0 if len(xs) < 2 else max(xs) - min(xs)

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
        if actual is not None:
            self.current_platform = actual
            self._platform_lost_since = None
            self._platform_resync_reason = None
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
                         allow_climb_rope: bool = False) -> tuple[None, bool] | None:
        """空中阶段锚点 y 稳定后的统一落地判定；None=继续观察。

        - 世界脚底确实在目标平台 -> 成功收尾（调用方也可先自行判 landed_on）。
        - 锚点稳定但世界坐标在绳上/空中/缺失，匹配不到任何真实平台：先保留观察 landing_unknown_timeout_sec；
          超时按“观测无法确认”丢弃本次、释放按键、保留原平台，不封锁路线、不改平台锁。
        - 匹配到明确另一真实平台 -> 真正落错平台，才记失败并封锁 source->target。
        """
        if not self._landing_stable(now):
            self._land_unknown_since = None
            return None
        if world is not None and self._landed_on(target, world):
            return self._finish_macro(target, success_reason)
        actual = self._match_map_platform(world) if (self.has_map and world is not None) else None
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
            cmd, rel, fight = self._abort_macro(now)
            self._sync_platform(anchor, None, float(obs.viewport_width), now)
            return cmd, rel, fight, tuple(self.events)
        self._sync_platform(anchor, world, float(obs.viewport_width), now)
        self._aborted = False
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
            fight = FightIntent("attack", decision.target_platform_id, fresh,
                                float(chosen.dx_px), float(chosen.dy_px),
                                score=float(decision.score), attack_reason=decision.reason, reason=decision.reason)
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
        return None, self._clear_hold(), None, tuple(self.events)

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
    def _step_patrol(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool, FightIntent | None, tuple[str, ...]]:
        cfg = self.cfg
        cur = self.current_platform
        direction = self._patrol_dir or self.facing or DIR_RIGHT
        if cur is not None and self.has_map and world is not None and str(cur.id) != TEMP_PLATFORM_ID:
            wx = float(world.x)
            margin = min(float(cfg.patrol_edge_margin_mm), float(cur.width) * 0.25)
            if wx >= cur.x2 - margin - _EPS:
                direction = DIR_LEFT
            elif wx <= cur.x1 + margin + _EPS:
                direction = DIR_RIGHT
        else:
            ax = float(anchor[0])
            vw = float(obs.viewport_width)
            margin = min(float(cfg.patrol_viewport_margin_px), vw * 0.30)
            if ax >= vw - margin - _EPS:
                direction = DIR_LEFT
            elif ax <= margin + _EPS:
                direction = DIR_RIGHT
        self._patrol_dir = direction
        cmd = self._ensure_hold("PATROL", direction, "patrol_walk")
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

    def _start_edge(self, edge: EdgePlan, target: Platform, anchor: tuple[float, float], world: WorldPos, now: float) -> tuple[NavCommand | None, bool]:
        # 多跳路线：一次只执行下一跳，物理落地目标必须是 edge.dst_id，而不是最终锁平台 target。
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
        self._emit(f"TRANSITION_START {edge.kind} {src_id}->{target.id} cost={edge.cost_px:.1f}px hop_target={target.id} final={final_id}")
        if edge.kind == JUMP_UP:
            self._jump_dir = edge.jump_direction
            self._jump_takeoff_x = edge.point_x
            self._jump_approach_dir = edge.direction
            self._jump_settle_until = None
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
        if kind == JUMP_UP:
            return self._update_jump_up(obs, anchor, world, now)
        if kind == DROP_DOWN:
            return self._update_drop_down(obs, anchor, world, now)
        if kind == CLIMB_UP:
            return self._update_climb_up(obs, anchor, world, now)
        if kind == CLIMB_DOWN:
            return self._update_climb_down(obs, anchor, world, now)
        return None, True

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
                self.phase = "JUMP_AIR"
                self._land_started_at = now
                self._land_samples = [(now, feet)]
                self.facing = direction
                self._emit(f"JUMP_UP takeoff dir={direction.upper()} target={target.id} dist_to_edge={dist:.2f}mm({dist_px:.1f}px)")
                return cmd, False
            cmd = self._ensure_hold("JUMP_RUN", direction, "jump_run_up_hold")
            return cmd, False
        # JUMP_AIR：锚点稳定后还须世界脚底匹配落点；无法确认时保留观察/丢弃，不立即判失败。
        self._push_land_sample(now, feet)
        outcome = self._resolve_landing(target, world, now, JUMP_UP, "jump_landed_off_target")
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
            self._emit(f"DROP_DOWN release_dir_then_down+jump at x={self._drop_x:.1f} target={target.id}")
            return cmd, False
        # DROP_AIR：锚点稳定但世界脚底在绳上/未知时不判失败、不封锁、不丢平台。
        self._push_land_sample(now, feet)
        outcome = self._resolve_landing(target, world, now, DROP_DOWN, "drop_landed_off_target")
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
                offset = float(self.rng.uniform(float(cfg.rope_sweep_offset_min_mm), max_off))
                self._climb_mode = "SWEEP"
                self._sweep_direction = DIR_RIGHT if landing_sign > 0 else DIR_LEFT
                self._sweep_launch_side = launch_side
                self._sweep_offset_mm = offset
                self._align_target_x = aim_x + launch_side * offset
                self._emit(
                    f"CLIMB_UP_MODE rope={rope.id} mode=SWEEP jump={self._sweep_direction.upper()} "
                    f"stand={'left' if launch_side < 0 else 'right'} offset={offset:.2f}mm target_x={self._align_target_x:.2f} "
                    f"room_left={room_left:.2f}mm room_right={room_right:.2f}mm -> 朝更宽落点侧扫掠，抓空反向一次"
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
        self._rope_calib_bias[rid] = bias
        if abs(bias - old) > 1e-9:
            self._emit(f"ROPE_CALIB_UPDATED rope={rid} bias={bias:+.3f}mm effective_x={float(rope.x) + bias:.2f} -> 仅本次运行内生效，不改地图JSON")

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

    def _update_rope_align(self, obs: Observation, anchor: tuple[float, float], world: WorldPos | None, now: float) -> tuple[NavCommand | None, bool]:
        """地图对准：CLIMB_DOWN/原地微调对准绳心；CLIMB_UP 扫掠对准起跳站位带。只认本帧新鲜小地图 world.x。"""
        rope = self._rope
        assert rope is not None
        cfg = self.cfg
        ax = float(anchor[0])
        px_per_mm = float(cfg.px_per_mm_x)
        mode = self._climb_mode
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
            moved_since_release_px = self._world_displacement_over_window(now, window) * px_per_mm
            stopped = elapsed + _EPS >= window and moved_since_release_px <= float(cfg.rope_stop_disp_px) + _EPS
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
                self._align_pause_until = now + float(cfg.rope_release_pause_sec)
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
            self._align_pause_until = now + float(cfg.rope_release_pause_sec)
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
                self._align_pause_until = now + float(cfg.rope_release_pause_sec)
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
        timeline = self.composer.plan_sweep_grab(
            0.0, direction, up_hold_sec=float(cfg.hold_max_sec),
            dir_hold_min_sec=float(cfg.rope_sweep_dir_hold_min_sec),
            dir_hold_max_sec=float(cfg.rope_sweep_dir_hold_max_sec),
        )
        cmd = self._make_command(CLIMB_UP, timeline, continuous=True)
        self._start_grab_tracking(anchor, now, world)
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
        label = "CLIMB_SWEEP_REVERSE" if reverse else "CLIMB_GRAB"
        self._emit(
            f"{label} rope={rope.id} mode=SWEEP attempt={attempt} direction={direction.upper()} stand={side_name}{gap_txt} "
            f"anchor_x={ax:.1f} pre_up={pre * 1000:.0f}ms dir_hold={dir_hold * 1000:.0f}ms -> Up全程按住，先Up再{direction.upper()}+Jump短助跑扫掠"
        )
        return cmd, False

    def _issue_inplace_grab(self, anchor: tuple[float, float], now: float, world: WorldPos | None) -> tuple[NavCommand, bool]:
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        offsets = tuple(float(v) for v in cfg.rope_inplace_offsets_mm) or (0.0,)
        idx = min(int(self._grab_failures), len(offsets) - 1)
        timeline = self.composer.plan_jump_climb(0.0, up_hold_sec=float(cfg.hold_max_sec))
        cmd = self._make_command(CLIMB_UP, timeline, continuous=True)
        self._start_grab_tracking(anchor, now, world)
        ax = float(anchor[0])
        jump_spans = timeline.spans(self.hcfg.key_jump)
        j0 = jump_spans[0].start if jump_spans else 0.0
        self._emit(
            f"CLIMB_GRAB rope={rope.id} mode=INPLACE attempt={idx + 1}/{len(offsets)} offset={offsets[idx]:+.2f}mm anchor_x={ax:.1f} "
            f"pre_up={j0 * 1000:.0f}ms -> 先按住 Up 再点 Jump，全程保持 Up（窄边原地微调）"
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
        if self._climb_mode == "SWEEP":
            if self._grab_failures != 1:
                return self._finish_grab_failure(now)
            old_side = int(self._sweep_launch_side)
            pos = self._fresh_map_world(world)
            if pos is not None:
                wx, wy = float(pos.x), float(pos.y)
                cur_side = 1 if wx > float(rope.x) + _EPS else (-1 if wx < float(rope.x) - _EPS else 0)
                low = self._rope_low_platform(rope)
                on_low = True
                if low is not None:
                    margin_x = float(cfg.platform_land_x_margin_mm)
                    on_low = (low.contains_x(wx, tol=margin_x)
                              and abs(wy - float(low.y_at(wx))) <= float(cfg.platform_land_y_tol_mm) + _EPS)
                if not on_low:
                    self._emit(f"CLIMB_SWEEP_ABORT rope={rope.id} reason=landed_off_platform world=({wx:.2f},{wy:.2f}) -> 不盲目反向")
                    return self._finish_grab_failure(now)
                if cur_side != 0 and cur_side == -old_side:
                    self._sweep_launch_side = cur_side
                    self._sweep_direction = DIR_LEFT if cur_side > 0 else DIR_RIGHT
                    self._sweep_offset_mm = abs(wx - float(rope.x))
                    self._emit(
                        f"CLIMB_SWEEP_REVERSE_PLAN rope={rope.id} landed_x={wx:.2f} landing_side={'right' if cur_side > 0 else 'left'} "
                        f"-> 已落在原起跳侧对面，立即反向 {self._sweep_direction.upper()} 第二跳（不回到对准）"
                    )
                    cmd, _rel = self._issue_sweep(anchor, now, world, reverse=True)
                    return cmd, False
            # 落点不在对侧 / 没有新鲜位置：不盲反向，重新站到对侧起跳带，仍只给这唯一一次反向扫掠。
            self._sweep_launch_side = -old_side
            self._sweep_direction = DIR_RIGHT if self._sweep_launch_side < 0 else DIR_LEFT
            offset = float(self.rng.uniform(float(cfg.rope_sweep_offset_min_mm), float(cfg.rope_sweep_offset_max_mm)))
            self._sweep_offset_mm = offset
            self._align_target_x = self._rope_aim_x(rope) + self._sweep_launch_side * offset
            self._reset_align_fields()
            self._wx_hist = [(now, float(world.x))] if self._fresh_map_world(world) is not None else []
            self.phase = "ROPE_ALIGN"
            pos_txt = "None" if pos is None else f"({float(pos.x):.2f},{float(pos.y):.2f})"
            self._emit(
                f"CLIMB_SWEEP_RESTAGE rope={rope.id} reason=landing_not_on_opposite_side world={pos_txt} "
                f"-> 不盲反向；重新对准对侧站位 target_x={self._align_target_x:.2f} 后给最后一次扫掠"
            )
            return self._update_rope_align(obs, anchor, world, now)
        if self._climb_mode == "INPLACE":
            offsets = tuple(float(v) for v in cfg.rope_inplace_offsets_mm) or (0.0,)
            idx = int(self._grab_failures)
            if idx >= len(offsets):
                return self._finish_grab_failure(now)
            self._align_target_x = self._rope_aim_x(rope) + offsets[idx]
            self._reset_align_fields()
            self._wx_hist = [(now, float(world.x))] if self._fresh_map_world(world) is not None else []
            self.phase = "ROPE_ALIGN"
            self._emit(
                f"CLIMB_ALIGN_NEXT rope={rope.id} offset={offsets[idx]:+.2f}mm attempt={idx + 1}/{len(offsets)} "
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
                        self._emit(
                            f"CLIMB_GRAB_CONFIRMED rope={rope.id} mode={self._climb_mode or 'INPLACE'} elapsed={elapsed:.2f}s "
                            f"world_y={wy:.2f} start_world_y={float(self._grab_start_world_y):.2f} progress={self._grab_world_y_progress:.2f}mm "
                            f"samples={self._grab_world_samples} > jump_limit={jump_limit_mm:.2f}mm -> world_y持续朝绳顶推进，确认已吸住，继续按住 Up"
                        )
                        self._record_rope_calib(rope, world, now, "catch")
                else:
                    self._record_rope_calib(rope, world, now, "on_rope")
        if (self._grab_confirmed and elapsed + _EPS >= float(cfg.rope_top_min_elapsed_sec)
                and rise >= float(cfg.rope_top_min_rise_px) - _EPS
                and still_sec + _EPS >= float(cfg.rope_top_no_improve_sec)):
            target = self._target_platform
            assert target is not None
            wx = float(world.x) if world is not None else 0.0
            direction = self._direction_into_platform(target, wx)
            cmd = self._make_command("CLIMB_DISMOUNT", self._dir_timeline(direction, "climb_top_direction_hold"), continuous=True)
            self._phase_token = cmd.token
            self.phase = "CLIMB_DISMOUNT"
            self._land_started_at = now
            self._land_samples = [(now, feet)]
            self.facing = direction
            self._emit(f"CLIMB_UP_TOP rope={rope.id} elapsed={elapsed:.2f}s net_up={rise:.1f}px -> 立即松 Up，切目标平台方向 {direction.upper()} target={target.id}")
            return cmd, True
        if not self._grab_confirmed and self._grab_rose and feet >= start - float(cfg.rope_grab_fallback_tol_px) - _EPS:
            return self._grab_missed(now, "fell_back_to_takeoff", feet)
        if not self._grab_confirmed and self._grab_near_since is not None and now - self._grab_near_since + _EPS >= float(cfg.rope_grab_still_fail_sec):
            return self._grab_missed(now, "stayed_near_takeoff", feet)
        return None, False

    def _grab_missed(self, now: float, reason: str, feet: float) -> tuple[NavCommand | None, bool]:
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        self._grab_failures += 1
        started = float(self._grab_started_at if self._grab_started_at is not None else now)
        elapsed = now - started
        if self._climb_mode == "SWEEP":
            direction = "-" if self._sweep_direction is None else self._sweep_direction.upper()
            self._emit(
                f"CLIMB_SWEEP_MISS rope={rope.id} attempt={self._grab_failures}/2 direction={direction} reason={reason} "
                f"elapsed={elapsed:.2f}s rise={self._grab_peak_rise:.1f}px world_y_progress={self._grab_world_y_progress:.2f}mm -> 松开 Up 等落回地面"
            )
            if self._grab_failures < 2:
                self.phase = "RETRY_WAIT"
                return None, True
            self._emit(
                f"CLIMB_SWEEP_EXHAUSTED rope={rope.id} attempts={self._grab_failures} elapsed={elapsed:.2f}s "
                f"rise={self._grab_peak_rise:.1f}px world_y_progress={self._grab_world_y_progress:.2f}mm -> 正向/反向两次扫掠均未吸住，冷却并退出"
            )
            return self._finish_grab_failure(now)
        offsets = tuple(float(v) for v in cfg.rope_inplace_offsets_mm) or (0.0,)
        offset = offsets[min(self._grab_failures - 1, len(offsets) - 1)]
        self._emit(
            f"CLIMB_GRAB_MISS rope={rope.id} mode=INPLACE attempt={self._grab_failures}/{len(offsets)} offset={offset:+.2f}mm "
            f"reason={reason} elapsed={elapsed:.2f}s rise={self._grab_peak_rise:.1f}px world_y_progress={self._grab_world_y_progress:.2f}mm -> 松开 Up"
        )
        if self._grab_failures < len(offsets):
            self.phase = "RETRY_WAIT"
            return None, True
        self._emit(
            f"CLIMB_GRAB_EXHAUSTED rope={rope.id} mode=INPLACE attempts={self._grab_failures} offsets={list(offsets)} "
            f"-> 原地偏移全部失败，冷却并退出"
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
            feet = ay + float(cfg.feet_offset_y_px)
            cmd = self._make_command(CLIMB_DOWN, self._down_timeline(), continuous=True)
            self._descent_started_at = now
            self._descent_start_y = feet
            self._descent_left = False
            self._descent_left_at = None
            self._descent_delay = None
            self.phase = "DESCEND"
            self._emit(f"CLIMB_DOWN rope={rope.id} anchor_x={float(anchor[0]):.1f} -> 按住 Down 滑下")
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
                        self._emit(f"CLIMB_DOWN_FAILED rope={rope.id} reason=no_descent_after_{now - started:.2f}s -> 松开 Down，退出")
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
                                            success_reason="jump_off_landed")
            return (None, False) if outcome is None else outcome
        if self.phase == "CLIMB_OFF_AIR":
            return self._update_climb_off_air(anchor, world, now)
        return None, True
