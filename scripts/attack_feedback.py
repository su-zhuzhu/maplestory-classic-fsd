# -*- coding: utf-8 -*-
"""attack_feedback.py —— D 出招的纯离线反馈归因工具（不抓屏、不加载模型、不发键）。

2026-12-22 审核后的口径（R2/R5）：
  * 血条只有“从未有到出现”或“同一条血条的绿色填充面积/几何确实减少”才算 D 按下后的新伤害证据。
    按下前就已存在、之后持续不变/只改变成无法对应形态的旧条，以及缺失基线/检测不可用的帧，一律不能算 HIT。
  * 探针距离/高度必须取 D 实际按下瞬间最近一帧的同 ID **已观测** 轨迹，而不是几十毫秒前的计划点。

本模块只提供数据结构与纯函数；抓帧、调用检测器、记账由 main.py 编排。
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class BarEvidence:
    """单条受击血条一帧内的可比较摘要（整帧屏幕坐标）。"""
    x: int
    y: int
    width: int
    height: int
    area: int
    fill_x: int
    fill_y: int
    fill_width: int
    fill_height: int

    @classmethod
    def from_bar(cls, bar) -> "BarEvidence":
        return cls(
            x=int(bar.x), y=int(bar.y), width=int(bar.width), height=int(bar.height),
            area=int(bar.area), fill_x=int(bar.fill_x), fill_y=int(bar.fill_y),
            fill_width=int(bar.fill_width), fill_height=int(bar.fill_height),
        )

    @property
    def outer(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height

    def is_decreased_from(self, baseline: "BarEvidence") -> bool:
        """同一外框的绿色填充确实减少：面积、填充宽或填充高任一严格变小。"""
        if self.outer != baseline.outer:
            return False
        return (self.area < baseline.area or self.fill_width < baseline.fill_width
                or self.fill_height < baseline.fill_height)


@dataclass(frozen=True)
class TargetEvidence:
    """某目标在某帧的受击血条证据；bars=() 表示检测器确实检查了它且当前没有血条。"""
    bars: tuple[BarEvidence, ...] = ()

    @property
    def has_bar(self) -> bool:
        return bool(self.bars)


# classify_target_evidence 的结果
EVIDENCE_NEW_BAR = "new_bar"                 # 按下前无条，按下后有 → HIT
EVIDENCE_FILL_DECREASE = "fill_decrease"     # 同一旧条填充面积/几何变小 → HIT
EVIDENCE_NO_NEW = "no_new_evidence"          # 按下前后都无条 → 目前只能继续等/到超时判MISS
EVIDENCE_OLD_UNCHANGED = "old_unchanged"     # 旧条原样持续 → 不可归因，超时CENSOR
EVIDENCE_AMBIGUOUS = "ambiguous"             # 旧条改变但非可归因减少/缺基线等 → CENSOR
HIT_EVIDENCE_KINDS = frozenset({EVIDENCE_NEW_BAR, EVIDENCE_FILL_DECREASE})


def classify_target_evidence(baseline: TargetEvidence | None, current: TargetEvidence | None) -> str:
    """比较按键前基线与按键后当前帧，返回归因分类。

    baseline=None：按下前没有可用的检测结果，不能假设“原来无条”。
    current=None：当前帧没有可用检测（目标暂未观测、超出搜索半径或检测异常），既不能记 HIT 也不能据此记 MISS。
    只有命中类结果才可记 HIT；其余由调用方保持未决或最终记 CENSOR/MISS。
    """
    if baseline is None or current is None:
        return EVIDENCE_AMBIGUOUS
    if not baseline.has_bar:
        return EVIDENCE_NEW_BAR if current.has_bar else EVIDENCE_NO_NEW
    # 按键前已有旧条：只接受同一外框的填充确实减少；新冒出的另一条/旧条消失都不足为凭。
    if any(cur.is_decreased_from(base) for cur in current.bars for base in baseline.bars):
        return EVIDENCE_FILL_DECREASE
    if current.bars == baseline.bars:
        return EVIDENCE_OLD_UNCHANGED
    return EVIDENCE_AMBIGUOUS


def evidence_from_feedback(feedback, track_id: int) -> TargetEvidence | None:
    """从 HitFeedbackDetector.detect 的结果提取指定目标的有效血条证据。

    feedback 为 None、目标不是本帧实际检查的 observed 目标（含 predicted/超出搜索半径）时返回 None。
    `searched_tracks` 含目标但 `hp_bars` 无它 → 返回空 bars，代表“检查过且当前无条”。
    """
    tid = int(track_id)
    if feedback is None or tid not in set(getattr(feedback, "searched_tracks", ())):
        return None
    bars = tuple(BarEvidence.from_bar(b) for b in tuple(getattr(feedback, "hp_bars", ())) if int(b.track_id) == tid)
    return TargetEvidence(bars=bars)


@dataclass(frozen=True)
class AttackContext:
    """计划出招时登记、D 真正按下时由执行器回调取走的上下文；有意不保存计划距离/高度。"""
    target_id: int
    exploratory: bool
    probe: bool


@dataclass(frozen=True)
class TargetObservation:
    """最近完整处理的一帧里，对同一 track_id 的已观测测量与（若已运行检测）证据基线。"""
    track_id: int
    abs_dx: float
    dy: float
    evidence: TargetEvidence | None = None


@dataclass
class AttackProbe:
    track_id: int
    abs_dx: float
    dy: float
    exploratory: bool
    probe: bool
    at: float
    deadline: float
    baseline: TargetEvidence | None = None
    indeterminate: bool = False


def bind_probe_at_key_down(context: AttackContext, observation: TargetObservation | None, at: float,
                           confirm_window_sec: float) -> AttackProbe | None:
    """D down 时用最新观测绑定探针；没有同 ID 的当前帧观测就不生成可学习探针（由调用方记 CENSOR/MISS）。"""
    if observation is None or int(observation.track_id) != int(context.target_id):
        return None
    abs_dx, dy, at, window = float(observation.abs_dx), float(observation.dy), float(at), float(confirm_window_sec)
    if not all(math.isfinite(v) for v in (abs_dx, dy, at, window)) or abs_dx < 0.0 or window <= 0.0:
        raise ValueError("绑定探针需要有限的观测距离/时间与正的确认窗")
    return AttackProbe(
        track_id=int(context.target_id), abs_dx=abs_dx, dy=dy,
        exploratory=bool(context.exploratory), probe=bool(context.probe),
        at=at, deadline=at + window, baseline=observation.evidence,
    )
