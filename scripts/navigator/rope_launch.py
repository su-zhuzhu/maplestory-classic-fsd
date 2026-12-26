# -*- coding: utf-8 -*-
"""rope_launch.py —— 上绳扫掠的纯策略/运行内学习（不读画面、不发键、不写地图）。

两件事分开：
  * RopeLaunchLearner：按“站位侧 × 实测离绳 gap × 按住方向时长档”记录抓绳成败，
    宽侧优先；同一组合失败后下次先换时长档，宽侧累计失败达到阈值才允许尝试另一侧。
  * RopePulsePlanner：用有限短脉冲按“已学到的 每毫秒有效位移”靠近目标站位，替代旧的长按+猜惯性。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class LaunchArm:
    side: int                 # -1=站在绳左侧；+1=站在绳右侧
    gap_mm: float             # 期望离绳距离（配置候选格）
    hold_bucket: int = 1      # 0/1/2 = 方向键保持时长的短/中/长档

    def label(self) -> str:
        return f"{'left' if self.side < 0 else 'right'}@{self.gap_mm:.2f}mm/h{self.hold_bucket}"


def hold_range_for_bucket(lo_sec: float, hi_sec: float, bucket: int, buckets: int = 3) -> tuple[float, float]:
    """把 [lo,hi] 等分为若干互不重叠的时长档，返回该档的 [a,b]。"""
    lo, hi = float(min(lo_sec, hi_sec)), float(max(lo_sec, hi_sec))
    n = max(1, int(buckets))
    b = max(0, min(n - 1, int(bucket)))
    if hi - lo <= 1e-12:
        return lo, hi
    span = (hi - lo) / n
    return lo + span * b, lo + span * (b + 1)


class RopeLaunchLearner:
    """运行内轻量 Beta-Bernoulli 成功统计 + 宽侧优先/失败换档换侧策略。"""

    def __init__(self, rng: random.Random | None = None) -> None:
        self.rng = rng if rng is not None else random.Random()
        self._stats: dict[tuple[str, int, float, int], list[int]] = {}   # key -> [success, fail]
        self._primary_fail_streak: dict[str, int] = {}
        self._last_failed: dict[str, LaunchArm] = {}
        self._primary_side: dict[str, int] = {}
        self._mirror_proven: set[str] = set()      # 镜像侧曾成功过：之后不必等宽侧再次连败才允许使用

    def _key(self, rope_id: str, arm: LaunchArm) -> tuple[str, int, float, int]:
        return (str(rope_id), int(arm.side), round(float(arm.gap_mm), 3), int(arm.hold_bucket))

    def stats(self, rope_id: str, arm: LaunchArm) -> tuple[int, int]:
        s, f = self._stats.get(self._key(rope_id, arm), (0, 0))
        return int(s), int(f)

    def _group_counts(self, rope_id: str, side: int, gap_mm: float) -> tuple[int, int]:
        succ = fail = 0
        for (rid, sd, gp, _b), (s, f) in self._stats.items():
            if rid == str(rope_id) and sd == int(side) and abs(gp - float(gap_mm)) <= 1e-6:
                succ += int(s)
                fail += int(f)
        return succ, fail

    def primary_fail_streak(self, rope_id: str) -> int:
        return int(self._primary_fail_streak.get(str(rope_id), 0))

    def record_miss(self, rope_id: str, arm: LaunchArm) -> None:
        if arm is None:
            return
        st = self._stats.setdefault(self._key(rope_id, arm), [0, 0])
        st[1] += 1
        self._last_failed[str(rope_id)] = arm
        self._primary_fail_streak[str(rope_id)] = self.primary_fail_streak(rope_id) + 1

    def record_success(self, rope_id: str, arm: LaunchArm) -> None:
        if arm is None:
            return
        st = self._stats.setdefault(self._key(rope_id, arm), [0, 0])
        st[0] += 1
        rid = str(rope_id)
        primary = self._primary_side.get(rid)
        if primary is not None and int(arm.side) != int(primary):
            self._mirror_proven.add(rid)
        self._last_failed.pop(rid, None)
        self._primary_fail_streak[rid] = 0

    def choose(self, rope_id: str, primary_side: int, side_gaps: dict[int, tuple[float, ...]], *,
               buckets: int = 3, mirror_after: int = 2, epsilon: float = 0.15,
               preferred_gap_mm: float = 2.0) -> tuple[LaunchArm | None, str]:
        """选择下一组站位+时长档。side_gaps 只包含当前地图余量允许的候选 gap。

        返回 (arm, source)；source ∈ prior/exploit/explore（仅日志诊断）。
        """
        gaps_by_side = {int(s): tuple(float(g) for g in gs) for s, gs in (side_gaps or {}).items() if gs}
        if not gaps_by_side:
            return None, "none"
        primary = int(primary_side)
        mirror = -primary
        self._primary_side[str(rope_id)] = primary
        streak = self.primary_fail_streak(rope_id)
        allowed_sides = [primary] if primary in gaps_by_side else []
        mirror_unlocked = bool((streak >= max(1, int(mirror_after)) or str(rope_id) in self._mirror_proven)
                               and mirror in gaps_by_side)
        if mirror_unlocked:
            allowed_sides.append(mirror)
        if not allowed_sides:
            allowed_sides = sorted(gaps_by_side)
        last = self._last_failed.get(str(rope_id))
        groups: list[tuple[float, int, float, int, int, bool]] = []
        for side in allowed_sides:
            for gap in gaps_by_side[side]:
                succ, fail = self._group_counts(rope_id, side, gap)
                # 宽侧 gap≈2.0 有实机成功先验；其它组合为无信息 Beta(1,1)。镜像侧需等宽侧连续失败解锁。
                alpha = 2.0 if (side == primary and abs(gap - float(preferred_gap_mm)) <= 1e-6) else 1.0
                beta = 1.0
                mean = (alpha + succ) / (alpha + beta + succ + fail)
                if mirror_unlocked and side == mirror:
                    mean += 0.25       # 达到失败阈值后主动换侧探索，避免宽侧先验把另一侧永远压住
                is_last_group = last is not None and int(last.side) == side and abs(float(last.gap_mm) - gap) <= 1e-6
                groups.append((mean, side, gap, succ, fail, is_last_group))
        # 禁止把刚失败的站位组作为下一次首选（若存在其它组）。
        preferred = [g for g in groups if not g[5]]
        pool = preferred or groups
        if self.rng.random() < float(max(0.0, epsilon)):
            mean, side, gap, succ, fail, _ = self.rng.choice(pool)
            # 随机探索也不能精确重复上一失败时长档；组级避开由 pool 保证。
            source = "explore"
        else:
            mean, side, gap, succ, fail, _ = max(pool, key=lambda g: g[0])
            source = "exploit" if (succ + fail) > 0 and succ > 0 else ("prior" if succ + fail == 0 else "explore")
        # 组内选时长档：优先未试/成功档，避开刚失败的那一档；同分时保留小随机打破对称。
        bucket_scores: list[tuple[float, int]] = []
        same_last_group = last is not None and int(last.side) == side and abs(float(last.gap_mm) - gap) <= 1e-6
        for b in range(max(1, int(buckets))):
            if same_last_group and int(last.hold_bucket) == b:
                continue
            s, f = self.stats(rope_id, LaunchArm(side, gap, b))
            base = (1.0 + s) / (2.0 + s + f)
            bucket_scores.append((base + self.rng.uniform(0.0, 0.04), b))
        if not bucket_scores:
            bucket = (int(last.hold_bucket) + 1) % max(1, int(buckets)) if last is not None else 0
        else:
            bucket = max(bucket_scores, key=lambda x: x[0])[1]
        return LaunchArm(int(side), float(gap), int(bucket)), source


class RopePulsePlanner:
    """扫掠对准的有限脉冲规划：按方向记录“按住秒数 → 松键后最终位移mm”的有效增益。"""

    def __init__(self, initial_gain_mm_s: float = 6.5, *, rng: random.Random | None = None,
                 humanize_strength: float = 1.0) -> None:
        self.rng = rng if rng is not None else random.Random()
        g = max(0.5, float(initial_gain_mm_s))
        self._gain = {-1: g, 1: g}
        s = float(humanize_strength)
        if not math.isfinite(s) or not (0.0 <= s <= 1.0):
            raise ValueError("humanize_strength 必须在0..1")
        self.humanize_strength = s
        from humanlike_timing import TimingProfile
        self._timing_profile = TimingProfile()

    def gain(self, direction_sign: int) -> float:
        return float(self._gain.get(-1 if int(direction_sign) < 0 else 1, 6.5))

    def observe(self, direction_sign: int, duration_sec: float, moved_mm: float) -> float:
        """一次脉冲从按下前到完全停稳的实际位移；更新该方向的指数滑动增益。无位移不更新。"""
        d = float(duration_sec)
        m = float(moved_mm)
        if not (math.isfinite(d) and math.isfinite(m)) or d <= 1e-6 or m < 0.15:
            return self.gain(direction_sign)
        key = -1 if int(direction_sign) < 0 else 1
        measured = max(0.5, min(20.0, m / d))
        self._gain[key] = 0.62 * self._gain[key] + 0.38 * measured
        return self._gain[key]

    def plan_duration(self, remaining_mm: float, direction_sign: int, *, min_sec: float, max_sec: float,
                      last_duration_sec: float | None = None, last_move_mm: float | None = None,
                      last_direction_sign: int | None = None) -> float:
        lo, hi = float(min_sec), float(max_sec)
        if hi < lo:
            lo, hi = hi, lo
        lo = max(0.01, lo)
        hi = max(lo, hi)
        key = -1 if int(direction_sign) < 0 else 1
        want = abs(float(remaining_mm)) / max(0.5, self._gain[key])
        # 上一脉冲同方向却几乎没动：加长再试，避免原地重复同一短脉冲。
        if (last_duration_sec is not None and last_move_mm is not None and last_direction_sign is not None
                and int(last_direction_sign) == key and float(last_move_mm) < 0.15):
            want = max(want, float(last_duration_sec) * 1.35)
        if self.humanize_strength <= 0.0:
            want *= 1.0 + self.rng.uniform(-0.06, 0.06)      # 旧行为：±6%均匀后硬夹上限，易大量顶死350ms
            return max(lo, min(hi, float(want)))
        # 有界偏斜乘性噪声 + 每次脉冲的软上限：大位移时不再全部精确顶到同一个 max_sec 原子值。
        noise = self._timing_profile.align_pulse_noise
        n = float(noise.lo) + (float(noise.hi) - float(noise.lo)) * float(
            self.rng.betavariate(float(noise.alpha), float(noise.beta)))
        want *= n
        cap = self._timing_profile.align_soft_cap
        frac = float(cap.lo) + (float(cap.hi) - float(cap.lo)) * float(
            self.rng.betavariate(float(cap.alpha), float(cap.beta)))
        soft_hi = max(lo, hi * frac)
        return max(lo, min(soft_hi, float(want)))
