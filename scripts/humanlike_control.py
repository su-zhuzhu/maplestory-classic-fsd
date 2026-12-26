# -*- coding: utf-8 -*-
"""humanlike_control.py —— 纯离线拟人化动作时序层（只生成带抖动/抢先量的 KeyTimeline，绝不发送真实按键）。

2026-12-24 起旧“按 track_id 选怪/最短保持 StableTargetSelector”已废除；选谁由 navigator.utility 的单列表 Utility 决定。
本模块只保留两类东西：
  1. 节拍抖动：GaussianJitter 截断正态倍率，用于等待/出招间隔/起跳提前量；
  2. MotionComposer/KeyTimeline：把移动、连招、攻击脉冲、跳抓等编码为绝对时间按键保持区间，供 keyboard_executor 原样播放。
攻击动作时序（转向70ms/按键60ms/间隔0.42s/收尾跟随0.10s）是通用参数；按键与技能名由根配置 SKILL_KEY_BINDINGS 决定，本模块不持有任何技能键。
本模块纯规划、不 import ctypes/真实键盘后端、不抓屏、不发键；攻击规划接口必须由调用者显式给 attack_key。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random

from humanlike_timing import MotorTimingModel, TimingProfile, stagger_simultaneous_onsets


DIR_LEFT = "left"
DIR_RIGHT = "right"
DIRECTIONS = (DIR_LEFT, DIR_RIGHT)


# =============================================================================
# 1. 配置
# =============================================================================
@dataclass(frozen=True)
class HumanlikeConfig:
    # ---- 1) 节拍抖动 ----
    jitter_fraction: float = 0.15          # 截断范围 ±15%
    jitter_sigma_ratio: float = 0.5        # σ = fraction * ratio = 0.075（约定 2σ≈15%，再截断）

    # ---- 2) 选怪：同朝向优先 + 最短保持 ----
    ahead_weight: float = 0.70             # 前方顺路怪成本降低（优先）
    behind_weight: float = 1.60            # 身后/反向怪成本提高
    vertical_weight: float = 0.50          # 竖直高度差成本权重
    min_target_hold_sec: float = 0.75      # 最短目标保持时间，比旧M4的0.20s更长
    switch_improvement_px: float = 20.0    # 保持期满后，新目标成本至少要比当前低这么多才切

    # ---- 3)/4) 动作时序基准（秒；仅是离线默认起点，未实机标定）----
    run_up_sec: float = 0.12               # 助跑时长（方向键已按住）
    air_time_sec: float = 0.55             # 起跳到预计落地
    jump_tap_sec: float = 0.08             # 跳跃键短点时长
    preland_dir_lead_sec: float = 0.12     # 需要换落地方向时，预计落地前多久在空中预按新方向
    post_land_follow_sec: float = 0.10     # 落地/动作结束后继续保持方向键的惯性余量
    air_attack_delay_sec: float = 0.04     # 起跳后多久在空中叠第一刀（默认<跳跃键时长，jump/方向/攻击可同时按住）
    attack_pulse_sec: float = 0.06         # 单次攻击按键时长
    attack_interval_sec: float = 0.42      # 连续攻击的起始间隔（会被正态抖动）
    jump_climb_pre_up_sec: float = 0.04    # 跳抓悬空绳/梯：先按住 Up 多久再点跳
    climb_up_after_jump_sec: float = 0.60  # 跳抓时 Up 总共持续按住多久（爬升段）
    # ---- 下绳“飞身跳离”经验（用户口述真人玩法；纯时序，尚未接入当前只向上爬的巡逻）----
    rope_slide_min_sec: float = 0.15       # 刚挂上往下绳先随机下滑一小段 [0.15,0.55]
    rope_slide_max_sec: float = 0.55
    rope_jump_off_probability: float = 0.80  # 80%中途朝目标方向 左/右+跳 甩绳落地；20%继续多滑/滑到底
    rope_jump_combo_sec: float = 0.12      # 跳离时方向键与跳跃键同时按住的时长
    rope_slide_extra_min_sec: float = 0.35 # 不跳时继续下滑的额外时长范围
    rope_slide_extra_max_sec: float = 0.85

    # 导航键名：本模块只输出字符串标签，不映射/不发送；技能/攻击键不从本配置取，统一见根 config.SKILL_KEY_BINDINGS
    key_left: str = "left"
    key_right: str = "right"
    key_up: str = "up"
    key_jump: str = "space"
    # ---- 通用攻击技能拟人时序（转向70ms/按键60ms/间隔0.42s/收尾跟随0.10s；具体按哪个键由绑定/调用者显式给）----
    attack_turn_lead_sec: float = 0.07
    attack_follow_sec: float = 0.10
    # ---- 有界拟人化时序（humanize_strength=0 退回旧的对称高斯抖动；1=新默认；数值未实机标定）----
    # 用有界 Beta 分布；范围是“计划 Hold”，kbrec 实测还含几毫秒到十几毫秒松键开销，故上限略留余量。
    humanize_strength: float = 1.0
    attack_pulse_range_sec: tuple = (0.055, 0.110)     # d 计划值；实测目标约55–115ms
    attack_pulse_shape: tuple = (4.2, 3.1)             # Beta(α,β)，主体约86ms
    jump_tap_range_sec: tuple = (0.080, 0.270)         # space 放宽：不再强保105ms下限；均值约172ms、计划CV约0.24
    jump_tap_shape: tuple = (2.0, 2.15)                # 实测目标CV≥0.20，范围/抖动向人工更宽的短按靠拢
    down_hold_range_sec: tuple = (0.300, 0.800)        # down（下跳按住）放宽：旧实测CV0.067过窄；计划均值约0.46s、CV约0.22
    down_hold_shape: tuple = (1.35, 2.80)              # 右偏：主体约0.43s，少量较长按住到0.8s
    chord_stagger_sec: tuple = (0.010, 0.035)          # 组合键相邻 key_down 目标错开范围
    chord_stagger_shape: tuple = (2.2, 3.0)            # 有界右偏

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.jitter_fraction) <= 1.0) or not math.isfinite(float(self.jitter_fraction)):
            raise ValueError("jitter_fraction 必须在 0..1")
        if not math.isfinite(float(self.jitter_sigma_ratio)) or float(self.jitter_sigma_ratio) < 0.0:
            raise ValueError("jitter_sigma_ratio 必须 >=0")
        if float(self.jitter_fraction) > 0.0 and float(self.jitter_sigma_ratio) <= 0.0:
            raise ValueError("jitter_fraction>0 时 jitter_sigma_ratio 必须 >0")
        for name in ("ahead_weight", "behind_weight"):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"{name} 必须 >0")
        for name in ("vertical_weight", "min_target_hold_sec", "switch_improvement_px"):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"{name} 必须 >=0")
        for name in ("run_up_sec", "jump_tap_sec", "preland_dir_lead_sec", "post_land_follow_sec",
                     "air_attack_delay_sec", "jump_climb_pre_up_sec"):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"{name} 必须是非负有限数")
        for name in ("air_time_sec", "attack_pulse_sec", "attack_interval_sec", "climb_up_after_jump_sec"):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"{name} 必须 >0")
        for name in ("attack_turn_lead_sec", "attack_follow_sec"):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"{name} 必须 >=0")
        strength = float(self.humanize_strength)
        if not math.isfinite(strength) or not (0.0 <= strength <= 1.0):
            raise ValueError("humanize_strength 必须在0..1")
        for name in ("attack_pulse_range_sec", "jump_tap_range_sec", "down_hold_range_sec", "chord_stagger_sec"):
            rng = getattr(self, name)
            if not isinstance(rng, (tuple, list)) or len(rng) != 2:
                raise ValueError(f"{name} 必须是 (lo, hi)")
            lo, hi = float(rng[0]), float(rng[1])
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0.0 or hi <= lo:
                raise ValueError(f"{name} 必须满足 0<lo<hi 且有限")
        for name in ("attack_pulse_shape", "jump_tap_shape", "down_hold_shape", "chord_stagger_shape"):
            shape = getattr(self, name)
            if not isinstance(shape, (tuple, list)) or len(shape) != 2:
                raise ValueError(f"{name} 必须是 (alpha, beta)")
            if any(not math.isfinite(float(x)) or float(x) <= 0.0 for x in shape):
                raise ValueError(f"{name} 的 alpha/beta 必须 >0 且有限")


# =============================================================================
# 2. 高斯节拍抖动
# =============================================================================
class GaussianJitter:
    """截断正态抖动倍率：factor = clip(gauss(mean=1, sigma=fraction*ratio), 1-fraction, 1+fraction)。

    random.Random 或任何实现 gauss(mu,sigma) 的对象均可注入；无全局随机状态。
    """

    def __init__(self, fraction: float = 0.15, sigma_ratio: float = 0.5) -> None:
        f = float(fraction)
        if not math.isfinite(f) or not (0.0 <= f <= 1.0):
            raise ValueError("fraction 必须在 0..1")
        if not math.isfinite(float(sigma_ratio)) or float(sigma_ratio) < 0.0:
            raise ValueError("sigma_ratio 必须 >=0")
        if f > 0.0 and float(sigma_ratio) <= 0.0:
            raise ValueError("fraction>0 时 sigma_ratio 必须 >0")
        self.fraction = f
        self.sigma = f * float(sigma_ratio)

    @classmethod
    def from_config(cls, cfg: HumanlikeConfig) -> "GaussianJitter":
        return cls(cfg.jitter_fraction, cfg.jitter_sigma_ratio)

    def factor(self, rng) -> float:
        if self.fraction <= 0.0:
            return 1.0
        raw = float(rng.gauss(1.0, self.sigma))
        return max(1.0 - self.fraction, min(1.0 + self.fraction, raw))

    def scale(self, base_value: float, rng) -> float:
        """通用：base>=0 → base * 截断正态倍率。"""
        base = float(base_value)
        if not math.isfinite(base) or base < 0.0:
            raise ValueError("base_value 必须是非负有限数")
        if base == 0.0 or self.fraction <= 0.0:
            return base
        return base * self.factor(rng)

    # 三个语义入口（同一截断正态算法，方便调用方按用途记录）
    def wait_sec(self, base_value: float, rng) -> float:
        return self.scale(base_value, rng)

    def attack_interval(self, base_sec: float, rng) -> float:
        return self.scale(base_sec, rng)

    def jump_lead(self, base_px: float, rng) -> float:
        return self.scale(base_px, rng)


# =============================================================================
# 4. 按键时序计划（纯数据，不含真实发送）
# =============================================================================
@dataclass(frozen=True)
class KeyHold:
    key: str
    start: float
    end: float
    tag: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start

    def active_at(self, t: float) -> bool:
        return self.start <= t < self.end


@dataclass
class KeyTimeline:
    """绝对时间（秒）的按键保持区间集合。同一键可有多个区间；不同键允许任意重叠（连招/预按）。"""
    holds: list[KeyHold] = field(default_factory=list)
    takeoff_time: float | None = None
    landing_time: float | None = None

    def add(self, key: str, start: float, end: float, tag: str = "") -> KeyHold:
        k, s, e = str(key), float(start), float(end)
        if not k:
            raise ValueError("key 不能为空")
        if not (math.isfinite(s) and math.isfinite(e)) or e <= s:
            raise ValueError(f"无效按键区间 {k}: start={s} end={e}（必须 end>start）")
        hold = KeyHold(k, s, e, tag)
        self.holds.append(hold)
        return hold

    def spans(self, key: str) -> tuple[KeyHold, ...]:
        return tuple(sorted((h for h in self.holds if h.key == key), key=lambda h: (h.start, h.end)))

    def is_down(self, key: str, t: float) -> bool:
        return any(h.active_at(float(t)) for h in self.holds if h.key == key)

    def keys_down_at(self, t: float) -> tuple[str, ...]:
        return tuple(sorted({h.key for h in self.holds if h.active_at(float(t))}))

    def active_tags_at(self, t: float) -> tuple[str, ...]:
        return tuple(sorted({h.tag for h in self.holds if h.active_at(float(t)) and h.tag}))

    def covered_intervals(self, key: str) -> tuple[tuple[float, float], ...]:
        """把同一键的区间合并为连续按住段（重叠或首尾相接都合并），便于验证“中间没有松键停顿”。"""
        spans = self.spans(key)
        if not spans:
            return ()
        merged: list[list[float]] = [[spans[0].start, spans[0].end]]
        for h in spans[1:]:
            if h.start <= merged[-1][1] + 1e-12:
                merged[-1][1] = max(merged[-1][1], h.end)
            else:
                merged.append([h.start, h.end])
        return tuple((float(a), float(b)) for a, b in merged)

    def gaps(self, key: str, start: float, end: float) -> tuple[tuple[float, float], ...]:
        """[start,end) 内该键未被按住的空档，用于断言动作衔接无刻意停顿。"""
        if end <= start:
            return ()
        covered = self.covered_intervals(key)
        gaps: list[tuple[float, float]] = []
        cursor = float(start)
        for a, b in covered:
            if b <= cursor or a >= end:
                continue
            if a > cursor + 1e-12:
                gaps.append((cursor, min(a, float(end))))
            cursor = max(cursor, b)
            if cursor >= end:
                break
        if cursor < end - 1e-12:
            gaps.append((cursor, float(end)))
        return tuple(g for g in gaps if g[1] - g[0] > 1e-12)

    def overlaps(self, key_a: str, key_b: str) -> bool:
        """两类键是否存在正时长的同时按住（重叠连招/预按）。"""
        for a in self.holds:
            if a.key != key_a:
                continue
            for b in self.holds:
                if b.key == key_b and min(a.end, b.end) - max(a.start, b.start) > 1e-12:
                    return True
        return False


class MotionComposer:
    """把拟人化原则落成按键时序计划；rng 可注入 random.Random / 假对象，便于确定性测试。"""

    def __init__(self, cfg: HumanlikeConfig | None = None, rng: random.Random | None = None) -> None:
        self.cfg = cfg or HumanlikeConfig()
        self.jitter = GaussianJitter.from_config(self.cfg)
        self.rng = rng if rng is not None else random.Random()
        self.timing = MotorTimingModel(profile=self._timing_profile(self.cfg), rng=self.rng,
                                       strength=float(self.cfg.humanize_strength))

    @staticmethod
    def _timing_profile(cfg: HumanlikeConfig) -> TimingProfile:
        from humanlike_timing import BoundedBeta
        base = TimingProfile()
        return TimingProfile(
            **{**{f: getattr(base, f) for f in base.__dataclass_fields__},
               "attack_pulse": BoundedBeta(float(cfg.attack_pulse_range_sec[0]), float(cfg.attack_pulse_range_sec[1]),
                                           float(cfg.attack_pulse_shape[0]), float(cfg.attack_pulse_shape[1])),
               "jump_tap": BoundedBeta(float(cfg.jump_tap_range_sec[0]), float(cfg.jump_tap_range_sec[1]),
                                       float(cfg.jump_tap_shape[0]), float(cfg.jump_tap_shape[1])),
               "down_hold": BoundedBeta(float(cfg.down_hold_range_sec[0]), float(cfg.down_hold_range_sec[1]),
                                        float(cfg.down_hold_shape[0]), float(cfg.down_hold_shape[1])),
               "chord_stagger": BoundedBeta(float(cfg.chord_stagger_sec[0]), float(cfg.chord_stagger_sec[1]),
                                            float(cfg.chord_stagger_shape[0]), float(cfg.chord_stagger_shape[1]))})

    # ---- 有界拟人化采样入口：strength=0 时严格保留旧行为 ----
    def sample_attack_pulse(self) -> float:
        if float(self.cfg.humanize_strength) <= 0.0:
            return float(self.jitter.scale(self.cfg.attack_pulse_sec, self.rng))
        return float(self.timing.sample_attack_pulse())

    def sample_jump_tap(self) -> float:
        if float(self.cfg.humanize_strength) <= 0.0:
            return float(self.jitter.scale(self.cfg.jump_tap_sec, self.rng))
        return float(self.timing.sample_jump_tap())

    def sample_down_hold(self) -> float:
        if float(self.cfg.humanize_strength) <= 0.0:
            raise RuntimeError("legacy down hold 由 execution._drop_timeline 旧公式生成")
        return float(self.timing.sample_down_hold())

    def sample_chord_stagger(self) -> float:
        if float(self.cfg.humanize_strength) <= 0.0:
            return 0.0
        return float(self.timing.sample_chord_stagger())

    def stagger_timeline(self, timeline: KeyTimeline) -> KeyTimeline:
        """只错开同一时刻首次下发的不同键；旧模式(0)原样返回。"""
        if float(self.cfg.humanize_strength) <= 0.0:
            return timeline
        return stagger_simultaneous_onsets(timeline, self.sample_chord_stagger)

    def sample_pause(self, kind: str, base_sec: float) -> float:
        if float(self.cfg.humanize_strength) <= 0.0:
            return float(base_sec)
        return float(self.timing.sample_pause(kind, float(base_sec)))

    def _dir_key(self, direction: str) -> str:
        if direction == DIR_LEFT:
            return self.cfg.key_left
        if direction == DIR_RIGHT:
            return self.cfg.key_right
        raise ValueError(f"direction 必须是 {DIRECTIONS} 之一，实际 {direction!r}")

    def plan_run_jump(self, start: float, direction: str, *, landing_dir: str | None = None,
                      run_up_sec: float | None = None, air_time_sec: float | None = None,
                      air_attacks: int = 0, attack_key: str | None = None) -> KeyTimeline:
        """带速度助跑起跳（绝不先刹停）+ 空中预按落地方向 + 可选空中叠攻击。

        start 为开始助跑、方向键按下的时刻；takeoff=start+抖动后的助跑；landing=takeoff+抖动后的滞空。
        同一方向落地：方向键从 start 一直连续按到 landing+跟进余量，中间没有任何空档。
        换方向落地：原方向连续按到空中切换点（不晚于起跳、早于落地至少 lead 秒），随即落地方向键无缝接上并越过落地。
        jump 短点从 takeoff 开始（与方向键重叠）；空中攻击脉冲在滞空期间与方向键/jump 区间可重叠。
        """
        s = float(start)
        if not math.isfinite(s):
            raise ValueError("start 必须是有限数")
        land_dir = direction if landing_dir is None else landing_dir
        run_key = self._dir_key(direction)
        land_key = self._dir_key(land_dir)
        if not isinstance(air_attacks, int) or air_attacks < 0:
            raise ValueError("air_attacks 必须是 >=0 的整数")
        base_run_up = self.cfg.run_up_sec if run_up_sec is None else float(run_up_sec)
        base_air = self.cfg.air_time_sec if air_time_sec is None else float(air_time_sec)
        if base_run_up < 0 or base_air <= 0:
            raise ValueError("run_up_sec 必须>=0 且 air_time_sec>0")

        run_up = self.jitter.wait_sec(base_run_up, self.rng)
        air = self.jitter.scale(base_air, self.rng)
        tap = self.sample_jump_tap()
        follow = self.jitter.scale(self.cfg.post_land_follow_sec, self.rng)
        takeoff = s + run_up
        landing = takeoff + air
        t = KeyTimeline(takeoff_time=takeoff, landing_time=landing)

        # 配置允许某些基准为0（如 jump_tap_sec=0），零抖动截断也可能得到恰为0的时长：
        # 零时长段没有按下/松开的实际意义，跳过而不是让 KeyTimeline.add 抛异常。
        if land_dir == direction:
            if landing + follow > s:
                t.add(run_key, s, landing + follow, "run_jump_direction")
        else:
            lead = self.jitter.scale(self.cfg.preland_dir_lead_sec, self.rng)
            switch_at = max(takeoff, landing - min(lead, air))   # 空中提前预按；不会早于起跳
            if switch_at > s:
                t.add(run_key, s, switch_at, "run_up_direction")
            if landing + follow > switch_at:
                t.add(land_key, switch_at, landing + follow, "air_prehold_landing_direction")

        tap = min(tap, air)                                     # 跳跃键不会长过滞空
        if tap > 0.0:
            t.add(self.cfg.key_jump, takeoff, takeoff + tap, "jump_tap")

        if air_attacks > 0:
            if not isinstance(attack_key, str) or not attack_key:
                raise ValueError("air_attacks>0 时必须显式提供非空 attack_key（技能键来自绑定，不在 HumanlikeConfig）")
            atk = str(attack_key)
            delay = self.jitter.scale(self.cfg.air_attack_delay_sec, self.rng)
            delay = min(delay, air * 0.8)                       # 第一刀保持在滞空内（最早=起跳瞬间）
            cursor = takeoff + delay
            for _ in range(air_attacks):
                if cursor >= landing:
                    break
                pulse = min(self.sample_attack_pulse(), landing - cursor)
                if pulse <= 0:
                    break
                t.add(atk, cursor, cursor + pulse, "air_attack")
                cursor += self.jitter.attack_interval(self.cfg.attack_interval_sec, self.rng)
        return self.stagger_timeline(t)

    def plan_attack_burst(self, start: float, count: int, *, attack_key: str, direction: str | None = None,
                          first_delay_sec: float = 0.0, interval_sec: float | None = None,
                          pulse_sec: float | None = None,
                          follow_sec: float | None = None) -> KeyTimeline:
        """连续出招：方向键（若给定）从 start 起持续按住覆盖全部攻击与收尾；攻击脉冲按抖动后间隔叠加，无停顿。

        attack_key 必须由调用者显式提供（运行时来自根配置绑定）；本模块不持有默认技能键。
        时序使用通用攻击参数，后续可按技能扩展不同冷却/前摇参数。
        """
        if not isinstance(attack_key, str) or not attack_key:
            raise ValueError("attack_key 必须是非空字符串（显式传入绑定技能键）")
        atk = attack_key
        s = float(start)
        if not math.isfinite(s):
            raise ValueError("start 必须是有限数")
        if not isinstance(count, int) or count < 1:
            raise ValueError("count 必须是 >=1 的整数")
        move_key = self._dir_key(direction) if direction is not None else None
        base_interval = self.cfg.attack_interval_sec if interval_sec is None else float(interval_sec)
        base_pulse = self.cfg.attack_pulse_sec if pulse_sec is None else float(pulse_sec)
        if base_interval <= 0 or base_pulse <= 0 or float(first_delay_sec) < 0:
            raise ValueError("interval/pulse 必须>0，first_delay 必须>=0")
        cursor = s + (self.jitter.wait_sec(float(first_delay_sec), self.rng) if first_delay_sec > 0 else 0.0)
        if move_key is not None and float(first_delay_sec) == 0.0:
            cursor += self.sample_chord_stagger()          # 方向先按住，再错开10–35ms出第一刀；旧模式=0
        t = KeyTimeline()
        last_end = cursor
        for i in range(count):
            pulse = float(self.sample_attack_pulse()) if pulse_sec is None else float(self.jitter.scale(base_pulse, self.rng))
            t.add(atk, cursor, cursor + pulse, "attack")
            last_end = cursor + pulse
            if i < count - 1:
                gap = max(self.jitter.attack_interval(base_interval, self.rng), pulse + 1e-4)
                cursor += gap
        if move_key is not None:
            base_follow = self.cfg.post_land_follow_sec if follow_sec is None else float(follow_sec)
            if base_follow < 0:
                raise ValueError("follow_sec 必须 >=0")
            follow = self.jitter.scale(base_follow, self.rng)
            t.add(move_key, s, last_end + follow, "move_while_attack")
        return t

    def plan_jump_climb(self, start: float, *, up_hold_sec: float | None = None) -> KeyTimeline:
        """跳抓悬空绳/梯：Up 从 start 起全程按住；先 Up 一小段，再在 Up 未松时叠点 jump。"""
        s = float(start)
        if not math.isfinite(s):
            raise ValueError("start 必须是有限数")
        base_hold = self.cfg.climb_up_after_jump_sec if up_hold_sec is None else float(up_hold_sec)
        if base_hold <= 0:
            raise ValueError("up_hold_sec 必须>0")
        hold = self.jitter.scale(base_hold, self.rng)
        if float(self.cfg.humanize_strength) > 0.0:
            pre = self.sample_chord_stagger()          # Up 先下，space 随机错开10–35ms
        else:
            pre = self.jitter.scale(self.cfg.jump_climb_pre_up_sec, self.rng)
        tap = self.sample_jump_tap()
        pre = min(pre, hold * 0.5)                     # 确保先按住Up足够时间再叠跳
        jump_start = s + pre
        jump_end = min(jump_start + tap, s + hold)
        t = KeyTimeline()
        t.add(self.cfg.key_up, s, s + hold, "hold_up_for_climb")
        if jump_end > jump_start:
            t.add(self.cfg.key_jump, jump_start, jump_end, "jump_tap_while_up_held")
        return self.stagger_timeline(t)

    def plan_sweep_grab(self, start: float, direction: str, *, up_hold_sec: float,
                        dir_hold_min_sec: float, dir_hold_max_sec: float) -> KeyTimeline:
        """短助跑扫掠跳抓：Up 从 start 全程按住；预按 Up 后，朝绳方向键 + jump 同时起跳；
        方向键在 [dir_hold_min, dir_hold_max] 内随机松键，jump 为短点。纯时序，不发送按键。"""
        s = float(start)
        if not math.isfinite(s):
            raise ValueError("start 必须是有限数")
        if direction not in DIRECTIONS:
            raise ValueError(f"direction 必须是 {DIRECTIONS} 之一，实际 {direction!r}")
        hold = float(up_hold_sec)
        lo, hi = float(dir_hold_min_sec), float(dir_hold_max_sec)
        if not (math.isfinite(hold) and hold > 0.0):
            raise ValueError("up_hold_sec 必须 >0")
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi < lo:
            raise ValueError("dir_hold 范围必须是非负有限数且 max>=min")
        if float(self.cfg.humanize_strength) > 0.0:
            pre = self.sample_chord_stagger()          # Up -> 方向 key_down 随机错开10–35ms
        else:
            pre = self.jitter.scale(self.cfg.jump_climb_pre_up_sec, self.rng)
        pre = min(pre, hold * 0.5)
        tap = self.sample_jump_tap()
        dir_hold = self.rng.uniform(lo, hi) if hi > lo else lo
        dir_hold = min(dir_hold, max(0.0, hold - pre))
        takeoff = s + pre
        t = KeyTimeline(takeoff_time=takeoff)
        t.add(self.cfg.key_up, s, s + hold, "hold_up_for_sweep")
        if dir_hold > 0.0:
            t.add(self._dir_key(direction), takeoff, takeoff + dir_hold, "sweep_direction_hold")
        jump_end = min(takeoff + tap, s + hold)
        if jump_end > takeoff:
            t.add(self.cfg.key_jump, takeoff, jump_end, "jump_tap_while_up_held")
        # 方向与 space 同刻起手 -> 方向先、space 后，整段 space Hold 平移10–35ms，保持其时长。
        return self.stagger_timeline(t)

    def plan_rope_jump_off(self, start: float, *, jump_dir: str, roll: float | None = None) -> KeyTimeline:
        """下绳拟人计划（用户2026-12-21经验，纯时序未接实机）：先按住 down 随机0.15~0.55s滑一小段；
        以 rope_jump_off_probability(0.80) 概率直接朝 jump_dir(目的地一侧) 同时按 [方向,jump] 0.12s 甩绳跳落；
        否则继续按住 down 随机额外0.35~0.85s多滑一段。jump_dir 必须由调用方按目标责任区中心在玩家哪侧决定。
        """
        s = float(start)
        if not math.isfinite(s):
            raise ValueError("start 必须是有限数")
        dir_key = self._dir_key(jump_dir)
        slide = float(self.rng.uniform(self.cfg.rope_slide_min_sec, self.cfg.rope_slide_max_sec))
        t = KeyTimeline()
        t.add("down", s, s + slide, "rope_slide_down")
        draw = float(self.rng.random()) if roll is None else float(roll)
        if draw < float(self.cfg.rope_jump_off_probability):
            a = s + slide
            b = a + self.jitter.scale(self.cfg.rope_jump_combo_sec, self.rng)
            t.add(dir_key, a, b, "rope_jump_off_direction")
            t.add(self.cfg.key_jump, a, b, "rope_jump_off_jump")
        else:
            extra = float(self.rng.uniform(self.cfg.rope_slide_extra_min_sec, self.cfg.rope_slide_extra_max_sec))
            t.add("down", s + slide, s + slide + extra, "rope_slide_longer")
        return self.stagger_timeline(t)

    # 起跳提前量：供未来执行器在 step_wall 触发带内随机化实际起跳距离/时刻
    def jittered_jump_lead(self, base_px: float) -> float:
        return self.jitter.jump_lead(base_px, self.rng)

    def jittered_wait(self, base_sec: float) -> float:
        return self.jitter.wait_sec(base_sec, self.rng)

    def jittered_attack_interval(self, base_sec: float) -> float:
        return self.jitter.attack_interval(base_sec, self.rng)
