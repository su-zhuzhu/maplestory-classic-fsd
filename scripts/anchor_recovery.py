# -*- coding: utf-8 -*-
"""anchor_recovery.py —— 名字牌丢失时的低频整轮同向随机脱困动作规划（纯逻辑，不抓屏、不直接发键）。

只生成 KeyTimeline；真正发送/释放仍由 main 的后台键盘执行器 play_async(attempt.timeline) 独占完成。
每轮 6 个单动作：先随机选横向倾向 LEFT/RIGHT，整轮只允许 [该侧移动, 该侧斜跳, 中性纯下跳]，
保底至少一个同侧移动和一个同侧斜跳，其余随机并洗牌；下一轮重新随机倾向，绝不混入反向平移/反向斜跳。
动作后仍低频：前5次静默 gap_min..gap_max，第6次后长静默 cooldown。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig, KeyTimeline, MotionComposer


BIAS_LEFT = "left"
BIAS_RIGHT = "right"
BIASES = (BIAS_LEFT, BIAS_RIGHT)

LEFT_MOVE = "left_move"
RIGHT_MOVE = "right_move"
LEFT_JUMP = "left_jump"
RIGHT_JUMP = "right_jump"
DOWN_JUMP = "down_jump"
ACTIONS = (LEFT_MOVE, RIGHT_MOVE, LEFT_JUMP, RIGHT_JUMP, DOWN_JUMP)


@dataclass(frozen=True)
class AnchorRecoveryConfig:
    """脱困动作节拍/幅度；除沿用旧值外均为未实机标定的起步默认值，集中在这里便于按日志调。"""
    initial_passive_sec: float = 0.8
    round_attempts: int = 6
    gap_min_sec: float = 0.8
    gap_max_sec: float = 1.2
    cooldown_sec: float = 8.0
    move_hold_min_sec: float = 0.24
    move_hold_max_sec: float = 0.55

    def __post_init__(self) -> None:
        ints = ("round_attempts",)
        for name in ints:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"AnchorRecoveryConfig.{name} 必须是整数，实际 {value!r}")
        if int(self.round_attempts) < 2:
            raise ValueError("AnchorRecoveryConfig.round_attempts 必须 >=2（保底一次同侧移动+一次同侧斜跳）")
        for name in ("initial_passive_sec", "gap_min_sec", "gap_max_sec", "cooldown_sec",
                     "move_hold_min_sec", "move_hold_max_sec"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"AnchorRecoveryConfig.{name} 必须是数值，实际 {value!r}")
            v = float(value)
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"AnchorRecoveryConfig.{name} 必须是非负有限数，实际 {value!r}")
        if float(self.gap_min_sec) <= 0.0:
            raise ValueError("AnchorRecoveryConfig.gap_min_sec 必须 >0")
        if float(self.gap_max_sec) + 1e-12 < float(self.gap_min_sec):
            raise ValueError("AnchorRecoveryConfig.gap_max_sec 必须 >= gap_min_sec")
        if float(self.cooldown_sec) <= 0.0:
            raise ValueError("AnchorRecoveryConfig.cooldown_sec 必须 >0")
        if float(self.move_hold_min_sec) <= 0.0:
            raise ValueError("AnchorRecoveryConfig.move_hold_min_sec 必须 >0")
        if float(self.move_hold_max_sec) + 1e-12 < float(self.move_hold_min_sec):
            raise ValueError("AnchorRecoveryConfig.move_hold_max_sec 必须 >= move_hold_min_sec")


@dataclass(frozen=True)
class RecoveryAttempt:
    round_no: int
    index: int                           # 本轮第几次，1..round_attempts
    bias: str                            # BIAS_LEFT / BIAS_RIGHT
    action: str                          # ACTIONS 之一
    planned_round_actions: tuple[str, ...]
    timeline: KeyTimeline
    duration_sec: float
    quiet_after_sec: float
    round_end: bool


class AnchorRecoveryPlanner:
    """状态化但纯离线：生成整轮动作串并构造下一次 KeyTimeline；无 I/O、无睡眠、无按键后端。"""

    def __init__(self, composer: MotionComposer, hcfg: HumanlikeConfig,
                 cfg: AnchorRecoveryConfig | None = None, rng: random.Random | None = None) -> None:
        self.composer = composer
        self.hcfg = hcfg
        self.cfg = cfg or AnchorRecoveryConfig()
        # 生产传同一个系统熵 rng 给 composer 与本 planner；显式 rng 便于离线复现整轮顺序与时长。
        self.rng = rng if rng is not None else composer.rng
        self._round_no = 0
        self._bias: str | None = None
        self._planned: tuple[str, ...] = ()
        self._remaining: list[str] = []
        self._index = 0

    @property
    def round_no(self) -> int:
        return self._round_no

    @property
    def bias(self) -> str | None:
        return self._bias

    @property
    def planned_actions(self) -> tuple[str, ...]:
        return self._planned

    @property
    def remaining_actions(self) -> tuple[str, ...]:
        return tuple(self._remaining)

    def reset(self) -> None:
        """名字牌恢复/重新丢失：丢弃本轮剩余串与倾向；下次 next_attempt 从第1轮重新随机。"""
        self._round_no = 0
        self._bias = None
        self._planned = ()
        self._remaining = []
        self._index = 0

    # ------------------------------------------------------------------ 整轮随机组合
    def _actions_for_bias(self, bias: str) -> tuple[str, str]:
        if bias == BIAS_LEFT:
            return LEFT_MOVE, LEFT_JUMP
        if bias == BIAS_RIGHT:
            return RIGHT_MOVE, RIGHT_JUMP
        raise ValueError(f"未知横向倾向：{bias!r}")

    def _start_round(self, force_bias: str | None = None) -> None:
        self._round_no += 1
        if force_bias is not None:
            if force_bias not in BIASES:
                raise ValueError(f"force_bias 必须是 {BIASES} 之一，实际 {force_bias!r}")
            bias = force_bias
        else:
            bias = self.rng.choice(BIASES)
        move, jump = self._actions_for_bias(bias)
        pool = (move, jump, DOWN_JUMP)
        # 保底：至少一次同侧移动、至少一次同侧斜跳；其余位置独立等概率随机，最后整体洗牌。
        seq = [move, jump]
        for _ in range(int(self.cfg.round_attempts) - 2):
            seq.append(self.rng.choice(pool))
        self.rng.shuffle(seq)
        self._bias = bias
        self._planned = tuple(seq)
        self._remaining = list(seq)
        self._index = 0

    # ------------------------------------------------------------------ 单动作时间线
    def _build_move(self, action: str) -> KeyTimeline:
        key = self.hcfg.key_left if action == LEFT_MOVE else self.hcfg.key_right
        dur = float(self.rng.uniform(float(self.cfg.move_hold_min_sec), float(self.cfg.move_hold_max_sec)))
        tl = KeyTimeline()
        tl.add(key, 0.0, dur, "anchor_recovery_move")
        return tl

    def _build_jump(self, action: str) -> KeyTimeline:
        direction = DIR_LEFT if action == LEFT_JUMP else DIR_RIGHT
        # 复用既有斜向拟人跳：方向键先按住并持续覆盖滞空，takeoff时短点Space；不按Up/Down、不叠攻击。
        return self.composer.plan_run_jump(0.0, direction)

    def _plan_down_jump(self) -> KeyTimeline:
        # 与正式 DROP 同口径的 Down 长按包含 Space 短点；纯下跳不带任何左右/Up方向键。
        if float(self.hcfg.humanize_strength) > 0.0:
            total = float(self.composer.sample_down_hold())
            pre = float(self.composer.sample_chord_stagger())
            tap = float(self.composer.sample_down_jump_tap())
        else:
            lo, hi = self.hcfg.down_hold_range_sec
            total = float(self.rng.uniform(float(lo), float(hi)))
            lo_s, hi_s = self.hcfg.chord_stagger_sec
            pre = float(self.rng.uniform(float(lo_s), float(hi_s)))
            tap = float(self.composer.sample_jump_tap())
        if not all(math.isfinite(v) for v in (total, pre, tap)):
            raise ValueError("下跳拟人时序采样得到非有限数")
        tap = max(1e-3, tap)
        total = max(total, tap + 1e-3)
        pre = min(max(0.0, pre), total - tap)
        tl = KeyTimeline()
        tl.add("down", 0.0, total, "anchor_recovery_down_hold")
        tl.add(self.hcfg.key_jump, pre, pre + tap, "anchor_recovery_down_jump_tap")
        return tl

    def _build(self, action: str) -> KeyTimeline:
        if action in (LEFT_MOVE, RIGHT_MOVE):
            return self._build_move(action)
        if action in (LEFT_JUMP, RIGHT_JUMP):
            return self._build_jump(action)
        if action == DOWN_JUMP:
            return self._plan_down_jump()
        raise ValueError(f"未知恢复动作：{action!r}")

    # ------------------------------------------------------------------ 下一动作
    def next_attempt(self, *, force_bias: str | None = None) -> RecoveryAttempt:
        """正常脱困不传 force_bias（每轮独立随机）；无模板校准可传 left/right 保证更快收集两侧响应。"""
        if not self._remaining:
            self._start_round(force_bias=force_bias)
        action = self._remaining.pop(0)
        self._index += 1
        bias = str(self._bias)
        planned = tuple(self._planned)
        timeline = self._build(action)
        duration = max(float(h.end) for h in timeline.holds)
        round_end = self._index >= int(self.cfg.round_attempts)
        quiet = float(self.cfg.cooldown_sec) if round_end else float(
            self.rng.uniform(float(self.cfg.gap_min_sec), float(self.cfg.gap_max_sec))
        )
        return RecoveryAttempt(
            round_no=self._round_no, index=self._index, bias=bias, action=action,
            planned_round_actions=planned, timeline=timeline, duration_sec=duration,
            quiet_after_sec=quiet, round_end=round_end,
        )


__all__ = [
    "BIAS_LEFT", "BIAS_RIGHT", "BIASES", "LEFT_MOVE", "RIGHT_MOVE", "LEFT_JUMP", "RIGHT_JUMP", "DOWN_JUMP", "ACTIONS",
    "AnchorRecoveryConfig", "RecoveryAttempt", "AnchorRecoveryPlanner",
]
