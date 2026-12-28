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
class BoundedBetaMixture:
    """若干有界 Beta 的凸组合；用于实测呈明显双成分/重尾、单一 Beta 拟合不足的通道（如 down_hold）。

    components: ((weight, BoundedBeta), ...)。权重必须有限且 >0，内部归一化；每次采样先按权重抽成分，
    再由该成分 rng.betavariate 采样。整体硬边界为各成分 lo 的最小值与 hi 的最大值，仍严格有界。
    """
    components: tuple

    def __post_init__(self) -> None:
        comps = tuple(self.components)
        if not comps:
            raise ValueError("BoundedBetaMixture.components 不能为空")
        total = 0.0
        norm: list[tuple[float, BoundedBeta]] = []
        for item in comps:
            try:
                weight, dist = item
            except (TypeError, ValueError):
                raise ValueError("BoundedBetaMixture.components 每项必须是 (weight, BoundedBeta)") from None
            w = float(weight)
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError(f"BoundedBetaMixture 权重必须 >0 且有限，实际 {weight!r}")
            if not isinstance(dist, BoundedBeta):
                raise ValueError("BoundedBetaMixture 的成分必须是 BoundedBeta")
            total += w
            norm.append((w, dist))
        object.__setattr__(self, "components", tuple((w / total, d) for w, d in norm))

    @property
    def lo(self) -> float:
        return min(float(d.lo) for _, d in self.components)

    @property
    def hi(self) -> float:
        return max(float(d.hi) for _, d in self.components)

    def sample(self, rng: random.Random) -> float:
        pick = float(rng.random())
        acc = 0.0
        chosen = self.components[-1][1]
        for weight, dist in self.components:
            acc += float(weight)
            if pick < acc:
                chosen = dist
                break
        return float(chosen.sample(rng))


@dataclass(frozen=True)
class TimingProfile:
    """动作时长通道。attack/jump/down 已按 data/v2/sessions 8 段真人按键钩子实测重标定。

    观测值是钩子 down→up 的真实保持，计划值给松键开销预留约 8–10 ms（整体下移，不改变形状）。
    导航停顿类尺度通道没有对应的真人阶段标注，仍是未标定的保守起点，不代表已验证参数。
    """
    # D 技能点按：真人纯点按（排除系统连发长按与 >300ms 异常）n≈2386，均值 98.4ms、SD 20.3、CV≈0.21，
    # p5/p50/p95≈72/96/133ms。旧计划 SD 仅 10ms 偏僵硬；重拟合 [55,165]ms Beta，计划端整体下移 10ms。
    attack_pulse: BoundedBeta = BoundedBeta(0.045, 0.155, 3.24, 4.94)
    attack_pulse_tempo_gain: float = 0.06
    # space 普通点按：真人 n=213，均值 150.4ms、SD 33.3、CV≈0.22，p5/p50/p95≈106/146/212ms。
    # 重拟合 [85,265]ms Beta，计划端整体下移 10ms；旧均值 172ms 偏慢。
    jump_tap: BoundedBeta = BoundedBeta(0.075, 0.255, 2.21, 3.81)
    jump_tap_tempo_gain: float = 0.05
    # down 与 space 重叠的下跳点按（down 按住时按 space）：实测 n=64 均值 123.5ms、SD 19.6，比普通跳按短。
    down_jump_tap: BoundedBeta = BoundedBeta(0.070, 0.165, 2.28, 2.69)
    down_jump_tap_tempo_gain: float = 0.04
    # down 键（下跳）按住：实测与 space 重叠 n≈60 呈明显双成分重尾：均值≈393ms、SD≈236ms、CV≈0.60。
    # 短成分约 83%：~163–480ms（中位约300ms）；长成分约 17%：~554–1524ms（中位约670ms）。
    # 单一 Beta 无法同时给出这个右尾，改用两个 BoundedBeta 的凸组合；两成分各自下移约10ms作为松键余量。
    down_hold: BoundedBetaMixture = BoundedBetaMixture((
        (0.83, BoundedBeta(0.150, 0.470, 1.70, 1.93)),
        (0.17, BoundedBeta(0.490, 1.550, 0.80, 1.80)),
    ))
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
        for name in ("attack_pulse_tempo_gain", "jump_tap_tempo_gain", "down_jump_tap_tempo_gain", "down_hold_tempo_gain", "chord_tempo_gain"):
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

    def _sample_channel(self, channel: str, dist, tempo_gain: float) -> float:
        raw = float(dist.sample(self.rng))
        if isinstance(dist, BoundedBetaMixture):
            # 各成分已有独立硬边界；乘性 tempo 后再按整体界 clamp 会越过两成分间的间隙，混合通道保持原成分值。
            return raw
        z = self._next_tempo(channel)
        value = raw * (1.0 + float(tempo_gain) * self.strength * z)
        return max(float(dist.lo), min(float(dist.hi), value))

    def sample(self, channel: str) -> float:
        if channel == "attack_pulse":
            return self._sample_channel(channel, self.profile.attack_pulse, self.profile.attack_pulse_tempo_gain)
        if channel == "jump_tap":
            return self._sample_channel(channel, self.profile.jump_tap, self.profile.jump_tap_tempo_gain)
        if channel == "down_jump_tap":
            return self._sample_channel(channel, self.profile.down_jump_tap, self.profile.down_jump_tap_tempo_gain)
        if channel == "down_hold":
            return self._sample_channel(channel, self.profile.down_hold, self.profile.down_hold_tempo_gain)
        if channel == "chord_stagger":
            return self._sample_channel(channel, self.profile.chord_stagger, self.profile.chord_tempo_gain)
        raise ValueError(f"未知 TimingProfile 通道 {channel!r}")

    def sample_attack_pulse(self) -> float:
        return self.sample("attack_pulse")

    def sample_jump_tap(self) -> float:
        return self.sample("jump_tap")

    def sample_down_jump_tap(self) -> float:
        return self.sample("down_jump_tap")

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


# =============================================================================
# 4. 非精准平地战斗微循环：真实连拍 Burst / 与移动键的重叠（data/v2/sessions 实测锚点）
# =============================================================================
@dataclass(frozen=True)
class BurstRhythmConfig:
    """实测战斗连拍与交叉键重叠参数（只服务 precision=False 的平地安全段）。

    来源：8 段真人手动按键。相邻 D 按下间隔 ≤300ms 归为同一 burst（阈值220–400ms结论稳定）：
      * 790 个 burst：1/2/3 次占 80.6%，4 次以上仍有 19.4%（最长 41 次），因此保留重尾而不硬截 3；
      * burst 内 onset-to-onset：中位 160.1ms、均值 161.9、SD 19.4、CV 0.12；
      * 71.3% 的 burst 至少有一拍在 D 按下时方向键已按住；方向键从按下到 D 按下（仅取实测较短段并封顶
        400ms 以免机器人长距离盲走）通常 60–400ms；
      * 方向键在一拍内先松、D 仍按住：重叠（D down→方向 up）中位约34ms；新方向键在 D 未松时先下：
        D 剩余按住时长中位约33.5ms、均值38ms。两者共同用 overlap_duration 建模，是负间隔重叠的来源；
      * 纯微位移：不重叠攻击的方向按住 220–300ms 实测 n=41、均值264ms、SD19ms；只约 2.4% 的 burst
        后面紧跟这种脉冲，所以 micro_move_probability 取小概率，不做“每轮必触发”。
    """
    # (burst 长度, 实测次数)；采样时归一化，长度超过 max_burst_length 的尾并入上限。
    length_counts: tuple = (
        (1, 339), (2, 133), (3, 165), (4, 47), (5, 10), (6, 5), (7, 4), (8, 22), (9, 25), (10, 11),
        (11, 2), (12, 2), (13, 3), (14, 5), (15, 1), (16, 2), (18, 1), (19, 1), (22, 2), (23, 2),
        (24, 2), (26, 1), (28, 1), (29, 2), (34, 1), (41, 1),
    )
    max_burst_length: int = 41
    # burst 内相邻两拍 D 的 down→下一次 down 间隔：均值161.9ms、SD19.4、CV0.12 的实测矩匹配。
    onset_interval: BoundedBeta = BoundedBeta(0.125, 0.215, 1.72, 2.49)
    # 同一 D 键两次按下之间必须有一次真实松开；极小间隔用下限兜底，绝不让同一键 Hold 自重叠。
    min_same_key_gap_sec: float = 0.015
    # burst 起始先按方向键（攻击时方向已按住）的概率：563/790 个 burst 至少一拍如此。
    move_while_attack_probability: float = 0.713
    # 一根方向键覆盖的连续攻击拍数（实测触碰D的方向按住：1拍469、2拍76、3拍10、4拍1、5拍及以上10）。
    move_overlap_length_counts: tuple = ((1, 469), (2, 76), (3, 10), (4, 1), (5, 10))
    # 方向先下、D后下：只取实测已按住时长的较短段并封顶400ms；均值约179ms、SD约75ms的右偏近似。
    move_lead_before_attack: BoundedBeta = BoundedBeta(0.060, 0.400, 1.30, 2.40)
    # 交叉键重叠：方向先松/D仍按住 或 D仍按住/新方向先下，两者实测同量级（均值约38ms、中位约34ms）。
    overlap_duration: BoundedBeta = BoundedBeta(0.003, 0.110, 1.30, 2.50)
    # D 松开后仍继续按住方向键的纯移动时长：实测 220–300ms、均值264ms、SD19ms。
    micro_move_hold: BoundedBeta = BoundedBeta(0.220, 0.300, 2.30, 1.90)
    micro_move_probability: float = 0.024
    # 两轮 burst 之间的最小恢复停顿（与上一轮微移/尾键叠加），给导航让位，避免退化成永不松手的连发。
    round_rest: BoundedBeta = BoundedBeta(0.300, 1.600, 1.30, 2.00)

    def __post_init__(self) -> None:
        if not isinstance(self.max_burst_length, int) or self.max_burst_length < 1:
            raise ValueError("BurstRhythmConfig.max_burst_length 必须是 >=1 的整数")
        for name in ("length_counts", "move_overlap_length_counts"):
            table = tuple(getattr(self, name))
            if not table:
                raise ValueError(f"BurstRhythmConfig.{name} 不能为空")
            for item in table:
                try:
                    length, count = item
                except (TypeError, ValueError):
                    raise ValueError(f"BurstRhythmConfig.{name} 每项必须是 (长度, 次数)") from None
                if not isinstance(length, (int, float)) or int(length) != length or int(length) < 1 \
                        or not isinstance(count, (int, float)) or int(count) != count or int(count) <= 0:
                    raise ValueError(f"BurstRhythmConfig.{name} 必须是正整数对，实际 {item!r}")
        for name in ("onset_interval", "move_lead_before_attack", "overlap_duration", "micro_move_hold", "round_rest"):
            if not isinstance(getattr(self, name), BoundedBeta):
                raise ValueError(f"BurstRhythmConfig.{name} 必须是 BoundedBeta")
        for name in ("move_while_attack_probability", "micro_move_probability"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not (0.0 <= value <= 1.0):
                raise ValueError(f"BurstRhythmConfig.{name} 必须在0..1")
        gap = float(self.min_same_key_gap_sec)
        if not math.isfinite(gap) or gap <= 0.0:
            raise ValueError("BurstRhythmConfig.min_same_key_gap_sec 必须 >0 且有限")


class BurstRhythm:
    """非精准段的实测连拍/重叠采样器：所有随机来自注入 rng，不读写全局随机状态。"""

    def __init__(self, rng: random.Random | None = None, *, strength: float = 1.0,
                 config: BurstRhythmConfig | None = None) -> None:
        s = float(strength)
        if not math.isfinite(s) or not (0.0 <= s <= 1.0):
            raise ValueError("BurstRhythm strength 必须在0..1")
        self.rng = rng if rng is not None else random.Random()
        self.strength = s
        self.config = config or BurstRhythmConfig()

    def _sample_beta(self, dist: BoundedBeta) -> float:
        frac = float(self.rng.betavariate(float(dist.alpha), float(dist.beta)))
        value = float(dist.lo) + (float(dist.hi) - float(dist.lo)) * frac
        return max(float(dist.lo), min(float(dist.hi), value))

    def _weighted_int(self, table, cap: int | None = None) -> int:
        items = []
        for length, count in table:
            n = int(length)
            if cap is not None:
                n = min(n, int(cap))
            items.append((n, int(count)))
        total = sum(c for _, c in items)
        pick = float(self.rng.random()) * total
        acc = 0.0
        for n, c in items:
            acc += c
            if pick < acc:
                return n
        return items[-1][0]

    def sample_length(self, max_length: int | None = None) -> int:
        """采样一轮 burst 的 D 按下次数：按实测频数，重尾保留到配置上限（默认41）。"""
        cap = int(self.config.max_burst_length if max_length is None else max_length)
        if cap < 1:
            raise ValueError("max_length 必须 >=1")
        return self._weighted_int(self.config.length_counts, cap)

    def sample_onset_interval(self) -> float:
        """burst 内相邻两次 D 按下的计划间隔（秒），约 125–215ms。"""
        return self._sample_beta(self.config.onset_interval)

    def sample_move_overlap_length(self, count: int) -> int:
        """已经按住方向键时，一根方向键连续覆盖多少拍攻击（1..min(5,count)）。"""
        if int(count) < 1:
            raise ValueError("count 必须 >=1")
        return self._weighted_int(self.config.move_overlap_length_counts, int(count))

    def sample_move_lead(self) -> float:
        return self._sample_beta(self.config.move_lead_before_attack)

    def sample_overlap(self) -> float:
        """负间隔/交叉重叠时长：约 3–110ms，右侧长尾。"""
        return self._sample_beta(self.config.overlap_duration)

    def sample_micro_move_hold(self) -> float:
        """D 松开之后方向键仍持续按住的纯位移时长：220–300ms。"""
        return self._sample_beta(self.config.micro_move_hold)

    def sample_round_rest(self) -> float:
        return self._sample_beta(self.config.round_rest)

    def maybe_micro_move(self) -> bool:
        return float(self.rng.random()) < float(self.config.micro_move_probability)
