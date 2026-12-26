# -*- coding: utf-8 -*-
"""humanlike_timing.py —— 有界拟人化的纯离线时序模型（不抓屏、不读键盘、不发键、依赖真实时钟）。

设计目标是降低“固定窄带/固定档/亚毫秒同步”的机械指纹，不是让脚本模仿键盘自动连发：
  * 短按 Hold 用有界 Beta 分布：有主体、有自然尾，最终严格 clamp 到配置范围；不是整段均匀随机。
  * 每个通道有缓慢变化的 AR(1) 节奏/疲劳隐状态，只做小幅乘性调制且再次截断，不累积漂移。
  * 组合键错开器只平移整段 KeyHold，保持每个键自身按住时长；不同 key_down 依次相隔 10–35ms。
  * AttackRhythm 只决定“下一刀最早何时允许”，不绕过 HpBarSampler 的 busy 门控：busy 期间绝不发未采样 D，
    有效 HIT / 未命中只增加一段有界、混合的观察/收手停顿，打断固定采样窗+紧重装定时器形成的单一节拍峰。
  * 所有随机来自实例注入的 random.Random（生产用系统熵播种，测试可固定种子）；不读写全局随机状态。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import random
from typing import Callable, Iterable


def _check_finite_range(lo: float, hi: float, name: str) -> None:
    lo_f, hi_f = float(lo), float(hi)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)) or lo_f < 0.0 or hi_f <= lo_f:
        raise ValueError(f"{name} 必须满足 0<=lo<hi 且有限，实际 ({lo!r}, {hi!r})")


@dataclass(frozen=True)
class BoundedBeta:
    """[lo, hi] 上的 Beta(alpha, beta) 分布；alpha<beta 右偏（主体偏低、尾向上），反则左偏。"""
    lo: float
    hi: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        _check_finite_range(self.lo, self.hi, "BoundedBeta range")
        for name in ("alpha", "beta"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"BoundedBeta.{name} 必须 >0 且有限，实际 {value!r}")

    def sample(self, rng: random.Random) -> float:
        frac = float(rng.betavariate(float(self.alpha), float(self.beta)))
        value = float(self.lo) + (float(self.hi) - float(self.lo)) * frac
        return max(float(self.lo), min(float(self.hi), value))


@dataclass(frozen=True)
class TimingProfile:
    """动作时长通道。所有数值都是未标定的可调起点/硬边界，不代表游戏已验证参数。"""
    # d 技能脉冲：计划值上限留约5ms松键开销余量，真机 kbrec 实测目标约55–115ms。
    attack_pulse: BoundedBeta = BoundedBeta(0.055, 0.110, 4.2, 3.1)
    attack_pulse_tempo_gain: float = 0.06
    # space 点按：不再强保105ms下限；放宽到计划80–270ms，均值约172ms、CV约0.24，给松键开销留余量。
    # 实测目标：均值约170–180ms、SD约40ms、CV≥0.20，覆盖人手较短与较长的跳点按。
    jump_tap: BoundedBeta = BoundedBeta(0.080, 0.270, 2.0, 2.15)
    jump_tap_tempo_gain: float = 0.05
    # down 键（下跳）按住：旧值约0.38s±15%实测CV仅0.067；放宽到计划0.30–0.80s，均值约0.46s、CV约0.22。
    down_hold: BoundedBeta = BoundedBeta(0.300, 0.800, 1.35, 2.80)
    down_hold_tempo_gain: float = 0.05
    # 组合键相邻 key_down 错开：有界偏斜，约20ms附近更常见但覆盖10–35ms。
    chord_stagger: BoundedBeta = BoundedBeta(0.010, 0.035, 2.2, 3.0)
    chord_tempo_gain: float = 0.04
    # 缓慢节奏隐状态。
    tempo_rho: float = 0.82
    # 导航侧纯等待：以基准值的乘性因子表示，保持各基准的几何含义。
    align_gap_scale: BoundedBeta = BoundedBeta(0.72, 1.68, 2.2, 2.8)
    release_pause_scale: BoundedBeta = BoundedBeta(0.75, 1.80, 2.2, 2.8)
    retry_pause_scale: BoundedBeta = BoundedBeta(0.82, 1.65, 2.2, 2.8)
    # 抓绳对准脉冲时长噪声乘性因子与软上限比例（相对 max_sec）。
    align_pulse_noise: BoundedBeta = BoundedBeta(0.94, 1.22, 2.2, 2.8)
    align_soft_cap: BoundedBeta = BoundedBeta(0.78, 1.00, 2.0, 1.6)

    def __post_init__(self) -> None:
        for name in ("attack_pulse_tempo_gain", "jump_tap_tempo_gain", "down_hold_tempo_gain", "chord_tempo_gain"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"TimingProfile.{name} 必须是非负有限数")
        if not (0.0 <= float(self.tempo_rho) < 1.0):
            raise ValueError("TimingProfile.tempo_rho 必须在 [0,1)")


@dataclass(frozen=True)
class AttackRhythmConfig:
    """D 键出招节拍。rearm 从计划时刻起算；dwell 从有效试验结算时刻起算，二者取较晚者。"""
    # 重装：宽带有界、轻微右偏（Beta α<β）；比旧 0.42s×±15% 更宽，均值约0.48s，避免单一窄峰。
    rearm: BoundedBeta = BoundedBeta(0.285, 0.655, 1.20, 1.45)
    rearm_tempo_gain: float = 0.05
    # HIT 后：零膨胀——约68%几乎立即，其余加短观察/收手停顿（0.03–0.14s）。
    hit_delay_probability: float = 0.32
    hit_dwell: BoundedBeta = BoundedBeta(0.030, 0.140, 1.8, 2.6)
    hit_immediate: tuple = (0.0, 0.018)
    # 有效未命中到固定采样窗截止后：约68%加一段有界右偏停顿，其余几乎立即；延迟量封顶0.18s。
    miss_delay_probability: float = 0.68
    miss_dwell: BoundedBeta = BoundedBeta(0.025, 0.180, 1.8, 2.3)
    miss_immediate: tuple = (0.0, 0.015)

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.rearm_tempo_gain)) or float(self.rearm_tempo_gain) < 0.0:
            raise ValueError("AttackRhythmConfig.rearm_tempo_gain 必须是非负有限数")
        for name in ("hit_delay_probability", "miss_delay_probability"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not (0.0 <= value <= 1.0):
                raise ValueError(f"AttackRhythmConfig.{name} 必须在0..1")
        for name in ("hit_immediate", "miss_immediate"):
            lo, hi = getattr(self, name)
            _check_finite_range(lo, hi, f"AttackRhythmConfig.{name}")
        for name in ("hit_dwell", "miss_dwell"):
            if not isinstance(getattr(self, name), BoundedBeta):
                raise ValueError(f"AttackRhythmConfig.{name} 必须是 BoundedBeta")



class MotorTimingModel:
    """实例级、可复现的短按时长/组合键错开/导航停顿生成器。"""

    def __init__(self, profile: TimingProfile | None = None, rng: random.Random | None = None,
                 strength: float = 1.0) -> None:
        self.profile = profile or TimingProfile()
        self.rng = rng if rng is not None else random.Random()
        s = float(strength)
        if not math.isfinite(s) or not (0.0 <= s <= 1.0):
            raise ValueError("strength 必须在0..1")
        self.strength = s
        self._tempo: dict[str, float] = {}

    def _next_tempo(self, channel: str) -> float:
        """AR(1) 隐状态，截断在 [-1,1]；同一通道连续按键会略快/略慢一小段后回归。"""
        rho = float(self.profile.tempo_rho)
        innovation = math.sqrt(max(0.0, 1.0 - rho * rho))
        z = rho * self._tempo.get(channel, 0.0) + innovation * float(self.rng.gauss(0.0, 1.0))
        z = max(-1.0, min(1.0, z))
        self._tempo[channel] = z
        return z

    def _sample_channel(self, channel: str, dist: BoundedBeta, tempo_gain: float) -> float:
        raw = float(dist.lo) + (float(dist.hi) - float(dist.lo)) * float(
            self.rng.betavariate(float(dist.alpha), float(dist.beta)))
        z = self._next_tempo(channel)
        value = raw * (1.0 + float(tempo_gain) * self.strength * z)
        return max(float(dist.lo), min(float(dist.hi), value))

    def sample(self, channel: str) -> float:
        if channel == "attack_pulse":
            return self._sample_channel(channel, self.profile.attack_pulse, self.profile.attack_pulse_tempo_gain)
        if channel == "jump_tap":
            return self._sample_channel(channel, self.profile.jump_tap, self.profile.jump_tap_tempo_gain)
        if channel == "down_hold":
            return self._sample_channel(channel, self.profile.down_hold, self.profile.down_hold_tempo_gain)
        if channel == "chord_stagger":
            return self._sample_channel(channel, self.profile.chord_stagger, self.profile.chord_tempo_gain)
        raise ValueError(f"未知 TimingProfile 通道 {channel!r}")

    def sample_attack_pulse(self) -> float:
        return self.sample("attack_pulse")

    def sample_jump_tap(self) -> float:
        return self.sample("jump_tap")

    def sample_down_hold(self) -> float:
        return self.sample("down_hold")

    def sample_chord_stagger(self) -> float:
        return self.sample("chord_stagger")

    def sample_pause(self, kind: str, base_sec: float) -> float:
        """纯等待的乘性有界变化：align_gap / release_pause / retry_pause。"""
        base = float(base_sec)
        if not math.isfinite(base) or base < 0.0:
            raise ValueError("base_sec 必须是非负有限数")
        if base == 0.0:
            return 0.0
        dist = {"align_gap": self.profile.align_gap_scale, "release_pause": self.profile.release_pause_scale,
                "retry_pause": self.profile.retry_pause_scale}.get(kind)
        if dist is None:
            raise ValueError(f"未知 pause kind {kind!r}")
        factor = float(dist.lo) + (float(dist.hi) - float(dist.lo)) * float(
            self.rng.betavariate(float(dist.alpha), float(dist.beta)))
        return base * factor

    def sample_align_pulse_noise(self) -> float:
        d = self.profile.align_pulse_noise
        return float(d.lo) + (float(d.hi) - float(d.lo)) * float(self.rng.betavariate(d.alpha, d.beta))

    def sample_align_soft_cap(self) -> float:
        d = self.profile.align_soft_cap
        return float(d.lo) + (float(d.hi) - float(d.lo)) * float(self.rng.betavariate(d.alpha, d.beta))


# 同刻下发的语义优先级：先移动/方向/下蹲，再跳；未列出的键按字母序排在其后。
DEFAULT_DOWN_ORDER = ("up", "down", "left", "right", "ctrl", "shift", "alt")


def stagger_simultaneous_onsets(timeline, gap_sampler: Callable[[], float], *, window_sec: float = 0.002,
                                order: Iterable[str] = DEFAULT_DOWN_ORDER):
    """把同一时刻（间隔<=window_sec）首次按下的不同键依次错开。

    仅平移每个键的整段 KeyHold（start/end 同加 shift），因此每个键自身 duration 不变、up/down 仍配对；
    首键保持原时刻，后续键各自相对前一键增加 gap_sampler()（通常10–35ms）。返回原 timeline 便于链式调用。
    """
    holds = list(timeline.holds)
    if len(holds) < 2:
        return timeline
    first: dict[str, float] = {}
    for h in holds:
        first[h.key] = min(first.get(h.key, float("inf")), float(h.start))
    prio = {k: i for i, k in enumerate(tuple(order))}
    keys = sorted(first, key=lambda k: (first[k], prio.get(k, len(prio)), k))
    shifts: dict[str, float] = {}
    i = 0
    while i < len(keys):
        base = first[keys[i]]
        cluster = [keys[i]]
        j = i + 1
        while j < len(keys) and first[keys[j]] - base <= float(window_sec) + 1e-12:
            cluster.append(keys[j])
            j += 1
        if len(cluster) >= 2:
            cluster.sort(key=lambda k: (prio.get(k, len(prio)), k))     # 同刻：按语义顺序，不按时钟浮点尾数
            prev_target = first[cluster[0]]
            for key in cluster[1:]:
                target = max(first[key], prev_target + float(gap_sampler()))
                shifts[key] = target - first[key]
                prev_target = target
        i = j
    if not shifts:
        return timeline
    timeline.holds = [replace(h, start=float(h.start) + shifts[h.key], end=float(h.end) + shifts[h.key])
                      if h.key in shifts else h for h in holds]
    return timeline


class AttackRhythm:
    """D 键有界节拍状态：只给出最早允许出招时刻；不修改、不绕过 HpBarSampler。"""

    def __init__(self, rng: random.Random | None = None, *, strength: float = 1.0,
                 config: AttackRhythmConfig | None = None) -> None:
        s = float(strength)
        if not math.isfinite(s) or not (0.0 <= s <= 1.0):
            raise ValueError("AttackRhythm strength 必须在0..1")
        self.rng = rng if rng is not None else random.Random()
        self.strength = s
        self.config = config or AttackRhythmConfig()
        self._tempo = 0.0
        self._rearm_at = 0.0
        self._dwell_until = 0.0

    def reset(self) -> None:
        """暂停/恢复时清空上一轮的待执行停顿，避免把旧绝对时刻带到新时间线。"""
        self._tempo = 0.0
        self._rearm_at = 0.0
        self._dwell_until = 0.0

    def _next_tempo(self) -> float:
        rho = 0.82
        z = rho * self._tempo + math.sqrt(1.0 - rho * rho) * float(self.rng.gauss(0.0, 1.0))
        self._tempo = max(-1.0, min(1.0, z))
        return self._tempo

    def sample_rearm(self) -> float:
        d = self.config.rearm
        raw = float(d.lo) + (float(d.hi) - float(d.lo)) * float(self.rng.betavariate(float(d.alpha), float(d.beta)))
        factor = 1.0 + float(self.config.rearm_tempo_gain) * self.strength * self._next_tempo()
        return max(float(d.lo), min(float(d.hi), raw * factor))

    def _sample_dwell(self, hit: bool) -> float:
        c = self.config
        prob = float(c.hit_delay_probability if hit else c.miss_delay_probability)
        if float(self.rng.random()) >= prob:
            lo, hi = c.hit_immediate if hit else c.miss_immediate
            return float(self.rng.uniform(float(lo), float(hi)))
        dist = c.hit_dwell if hit else c.miss_dwell
        frac = float(self.rng.betavariate(float(dist.alpha), float(dist.beta)))
        return float(dist.lo) + (float(dist.hi) - float(dist.lo)) * frac

    def on_attack_started(self, now: float) -> float:
        """主循环真正接纳一次 ATTACK 时调用；返回下一次基线重装最早时刻。"""
        self._rearm_at = float(now) + self.sample_rearm()
        return self._rearm_at

    def note_trial_outcome(self, resolved_at: float, *, hit: bool) -> float:
        """HpBarSampler 给出有效 HIT / NO_HIT 时调用；增加从结算时刻起算的观察/收手停顿。"""
        dwell = self._sample_dwell(bool(hit))
        self._dwell_until = max(self._dwell_until, float(resolved_at) + dwell)
        return dwell

    def next_allowed_at(self) -> float:
        return max(self._rearm_at, self._dwell_until)

    def ready(self, now: float) -> bool:
        return float(now) + 1e-12 >= self.next_allowed_at()
