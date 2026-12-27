# -*- coding: utf-8 -*-
"""hp_bar_sampling.py —— 无 ID 的“新血条出现 / 既有血条绿色填充缩短”学习采样器（纯逻辑，不抓屏/不读像素/不发键）。

口径（2026-12-25 新增既有血条缩短）：
  * 每次当前攻击技能键真实按下只产生 1 个样本，记在被选目标（实际按下那一刻、同平台重新校验出的目标）脚下相对坐标所在格子。
  * 路径 A（按前目标附近无血条）：看“新条出现”。按下后窗口内该目标附近首次出现血条 -> HIT=1, attempts=1, reason=new_bar_near_target；
    窗口内始终无血条但目标邻域持续可观察 -> HIT=0, attempts=1, reason=window_elapsed_without_new_bar。
  * 路径 B（按前目标附近已有清晰血条）：看“绿色填充长度缩短”。以按前最近那条非模糊血条的可见绿色填充宽度 fill_width 为基线
    （SampleBar.fill_width 缺省时退回外框 width，兼容纯逻辑旧调用）；按后窗口内同一血条可见填充宽度缩短 >= bar_shrink_min_px
    -> HIT=1, attempts=1, reason=bar_length_shrunk。窗口内每帧都可清晰量到且始终未达缩短阈值 -> HIT=0, attempts=1,
    reason=window_elapsed_without_bar_shrink（不再因按前已有血条整次丢弃）。
  * 模糊框 partial=True 的绿色可见宽度可能被遮挡，不作基线也不作缩短证据；按前只有模糊条 -> 丢弃 baseline_bar_unmeasurable；
    按后目标邻域丢失/基线血条消失或只剩模糊框而无法确认 -> 整次丢弃，不记 MISS。外框 width 本身恒定，缩短看内层绿色填充。
  * 同一时间只允许一个有效试验在跑；新血条路径中其它血条（群攻/连续攻击产生的共存新条）不会给别的格子记 HIT。
  * “目标附近”只为采样服务：以按下时的目标框为起点，后续帧用同平台、空间门限内最近的当前帧怪框更新邻域，
    不产生 track_id，不进决策层。一次试验结算后，之后移动/继续缩短/消失/重现都不再影响结果。

帧输入用简单的 tuple/dict 均可：下面用 dataclass `SampleBar`、`SampleBox`，由 main 从视觉结果转换。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable, Sequence

from hit_rate_grid import HitRateGrid, bucket_of, HitRateConfig


DIR_LEFT = "left"
DIR_RIGHT = "right"


@dataclass(frozen=True)
class SampleBar:
    """一帧中检测到的一条血条（客户区像素）：x/y/width/height 为灰白外框；fill_width/fill_height/fill_area 为可见绿色填充。"""
    x: float
    y: float
    width: float
    height: float
    fill_width: float | None = None            # 可见绿色填充宽度；None=旧调用/未知，回退用外框 width 作为长度代理
    fill_height: float | None = None
    fill_area: float | None = None
    partial: bool = False                      # True=模糊残缺框：绿色可见长度可能受遮挡，不参与缩短判定

    @property
    def cx(self) -> float:
        return float(self.x) + float(self.width) / 2.0

    @property
    def cy(self) -> float:
        return float(self.y) + float(self.height) / 2.0

    @property
    def fill_length(self) -> float | None:
        """可用于比较的血条长度：优先可见绿色填充宽度；未提供时退回外框宽度；模糊框或非法值返回 None。"""
        if bool(self.partial):
            return None
        value = self.width if self.fill_width is None else self.fill_width
        try:
            v = float(value)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) and v >= 0.0 else None


@dataclass(frozen=True)
class SampleBox:
    """当前帧一只可见怪的框（无 ID；同一帧内可比较位置）。"""
    x1: float
    y1: float
    x2: float
    y2: float
    platform_id: str | None = None

    @property
    def cx(self) -> float:
        return (float(self.x1) + float(self.x2)) / 2.0

    @property
    def cy(self) -> float:
        return (float(self.y1) + float(self.y2)) / 2.0

    @property
    def w(self) -> float:
        return float(self.x2) - float(self.x1)

    @property
    def h(self) -> float:
        return float(self.y2) - float(self.y1)


@dataclass(frozen=True)
class SamplingConfig:
    """未标定起步默认值：采样窗口、目标邻域跟随门限与血条邻域判定。"""
    confirm_window_sec: float = 0.55              # 技能键按下后等待新血条出现 / 既有血条缩短的窗口
    bar_shrink_min_px: float = 2.0                 # 既有血条可见绿色填充宽度较按前基线至少缩短这么多像素才计 HIT（抗抗锯齿抖动）
    bar_near_x_pad_px: float = 36.0               # 血条中心相对目标框中心的水平容差 = 半框宽 + 此值
    bar_above_max_px: float = 120.0               # 血条底边最高可到目标框顶上方多少像素
    bar_below_tolerance_px: float = 8.0           # 血条可略低于目标框顶边（抗抖动/遮挡）
    follow_gate_x_px: float = 72.0                # 同平台最近框跟随目标邻域的水平门限(px)
    follow_gate_y_px: float = 56.0                # 垂直门限(px)
    target_lost_grace_sec: float = 0.16           # 目标框短暂漏检时仍按最后邻域找血条的宽限；超过则整次丢弃

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.confirm_window_sec)) or float(self.confirm_window_sec) <= 0.0:
            raise ValueError("confirm_window_sec 必须 >0")
        for name in ("bar_shrink_min_px", "bar_near_x_pad_px", "bar_above_max_px", "bar_below_tolerance_px", "follow_gate_x_px", "follow_gate_y_px"):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"{name} 必须是非负有限数")
        if not math.isfinite(float(self.target_lost_grace_sec)) or float(self.target_lost_grace_sec) < 0.0:
            raise ValueError("target_lost_grace_sec 必须是非负有限数")


@dataclass
class _ActiveTrial:
    target_platform_id: str | None
    direction: str | None
    box: SampleBox
    bucket: tuple[int, int]
    dx_px: float
    dy_px: float
    started_at: float
    deadline: float
    last_seen_at: float
    baseline_bar_count: int
    followed_frames: int = 0
    baseline_bar: SampleBar | None = None       # 非 None=路径 B：按前已有清晰血条，按绿色填充缩短判 HIT
    baseline_length: float | None = None        # 按前可见绿色填充宽度基线（px）
    baseline_ref_box: SampleBox | None = None   # 基线血条最近一次匹配时的目标框，用于预测其随目标移动的位置


@dataclass(frozen=True)
class SampleOutcome:
    bucket: tuple[int, int]
    hit: bool
    dx_px: float
    dy_px: float
    started_at: float
    resolved_at: float
    reason: str


@dataclass
class _Discarded:
    started_at: float
    resolved_at: float
    reason: str


def bar_near_box(bar: SampleBar, box: SampleBox, cfg: SamplingConfig) -> bool:
    """血条是否位于目标框头顶邻域：水平在框宽外扩 pad 内，竖直在头顶 ~above_max 到框顶略下之间。"""
    if not (math.isfinite(bar.cx) and math.isfinite(bar.cy) and math.isfinite(box.cx) and math.isfinite(box.y1)):
        return False
    half_w = max(0.0, box.w) / 2.0
    if abs(bar.cx - box.cx) > half_w + float(cfg.bar_near_x_pad_px) + 1e-9:
        return False
    bar_bottom = float(bar.y) + float(bar.height)
    top_limit = float(box.y1) - float(cfg.bar_above_max_px)
    bottom_limit = float(box.y1) + float(cfg.bar_below_tolerance_px)
    return top_limit - 1e-9 <= bar_bottom <= bottom_limit + 1e-9


class HpBarSampler:
    """把“当前技能键真实按下 + 按下前后帧的血条/怪框”变成严格的 (hits, attempts) 样本。"""

    def __init__(self, grid: HitRateGrid, cfg: SamplingConfig | None = None) -> None:
        self.grid = grid
        self.cfg = cfg or SamplingConfig()
        self._active: _ActiveTrial | None = None
        self._last_bars: tuple[SampleBar, ...] = ()
        self._last_boxes: tuple[SampleBox, ...] = ()
        self._last_frame_at: float | None = None
        self.discarded: list[_Discarded] = []
        self.outcomes: list[SampleOutcome] = []
        self._last_discard_reason: str | None = None

    @property
    def busy(self) -> bool:
        return self._active is not None

    @property
    def active_deadline(self) -> float | None:
        return None if self._active is None else float(self._active.deadline)

    def reset(self) -> None:
        """暂停/丢锚/切图：放弃未决试验（丢弃，不记尝试）。"""
        if self._active is not None:
            self.discarded.append(_Discarded(self._active.started_at, self._active.last_seen_at, "sampler_reset"))
        self._active = None

    # ------------------------------------------------------------------ 每帧输入
    def observe_frame(self, now: float, bars: Iterable[SampleBar], boxes: Iterable[SampleBox] = ()) -> list[SampleOutcome]:
        """按时间顺序喂入每一完整处理帧的血条和怪框；返回本帧结算出的样本。"""
        now = float(now)
        if self._active is not None and now < self._active.started_at - 1e-9:
            # 帧时间戳早于 D 按下时刻：这是按键前抓到的旧帧，不能当作按后证据推进窗口。
            return []
        self._last_bars = tuple(bars or ())
        self._last_boxes = tuple(b for b in (boxes or ()) if math.isfinite(b.x1) and math.isfinite(b.y1))
        self._last_frame_at = now
        return self._advance(now)

    # ------------------------------------------------------------------ 技能键真实按下
    def on_attack_key_down(self, now: float, *, target_platform_id: str | None, direction: str | None,
                      player_feet: tuple[float, float], hint_box: SampleBox | None = None,
                      target_filter=None, strict_direction: bool = False) -> bool:
        """执行层在攻击技能键真正按下时调用：用最新完整帧的同平台目标重新校验方向并开启采样。

        返回 True 表示本帧有合法新试验（或无效按下已被忽略？——只有真正开启有效试验才 True）。
        - 只看最近完整帧的当前可见框，没有持久 ID。
        - 同平台候选中选离玩家脚底横向最近的一只；direction 仅作提示：若该方向上有同平台候选则优先同向最近，
          否则退到全平台最近候选并用其方向覆盖提示。
        - 按前目标邻域已有血条 -> 整次丢弃；已有试验未结束 -> 本次按下不产生第二个样本。
        成功开启后返回 True；任何丢弃返回 False。
        """
        now = float(now)
        self._advance(now)
        if self._active is not None:
            return False
        c = self.cfg
        if self._last_frame_at is None or now - self._last_frame_at > max(0.30, 3.0 * c.confirm_window_sec):
            return False                                         # 没有足够新的完整帧作基线
        px, py = float(player_feet[0]), float(player_feet[1])
        if not (math.isfinite(px) and math.isfinite(py)):
            return False
        same = [b for b in self._last_boxes if b.platform_id is not None and str(b.platform_id) == str(target_platform_id)]
        if target_filter is not None:
            # 与决策/执行层同一 Attack 资格：物理包络、未知格更紧水平包络、可靠坏格；低样本格仍可试验，可靠坏格/包络外不能成为采样目标。
            same = [b for b in same if bool(target_filter(float(b.cx - px), float(b.y2 - py)))]
        if not same:
            self.discarded.append(_Discarded(now, now, "no_eligible_target_in_attack_envelope"))
            self._last_discard_reason = "no_eligible_target_in_attack_envelope"
            return False
        # 同平台：优先瞬态 direction 一侧，其次全平台最近；只按位置，无身份。
        on_hint = [b for b in same if (direction == DIR_RIGHT and b.cx > px + 1e-6) or (direction == DIR_LEFT and b.cx < px - 1e-6)]
        if strict_direction and not on_hint:
            self.discarded.append(_Discarded(now, now, "no_eligible_target_on_authorized_direction"))
            self._last_discard_reason = "no_eligible_target_on_authorized_direction"
            return False
        pool = on_hint if strict_direction else (on_hint or same)
        target = min(pool, key=lambda b: (abs(b.cx - px), abs(b.y2 - py), b.cx, b.y2, b.x1))
        if abs(target.cx - px) <= 1e-9:
            fresh_dir = direction if direction in (DIR_LEFT, DIR_RIGHT) else DIR_RIGHT
        else:
            fresh_dir = DIR_RIGHT if target.cx > px else DIR_LEFT
        if hint_box is not None:
            # hint_box 仅用于测试/诊断对照，不参与身份绑定；实际永远使用最新帧同平台最近框。
            pass
        dx = float(target.cx) - px
        dy = float(target.y2) - py
        bucket = bucket_of(dx, dy, self.grid.cfg)
        # 按前目标附近已有血条 -> 进入“既有血条绿色填充缩短”路径：只信清晰框的可见填充宽度作基线。
        baseline_bar = None
        baseline_length = None
        near_before = [bar for bar in self._last_bars if bar_near_box(bar, target, c)]
        if near_before:
            measurable = [bar for bar in near_before if bar.fill_length is not None]
            if not measurable:
                self.discarded.append(_Discarded(now, now, "baseline_bar_unmeasurable"))
                return False
            baseline_bar = min(measurable, key=lambda b: (abs(b.cx - target.cx), abs(b.cy - target.cy), b.cx, b.cy))
            baseline_length = baseline_bar.fill_length
        self._active = _ActiveTrial(
            target_platform_id=None if target_platform_id is None else str(target_platform_id),
            direction=fresh_dir, box=target, bucket=bucket, dx_px=dx, dy_px=dy,
            started_at=now, deadline=now + float(c.confirm_window_sec), last_seen_at=now,
            baseline_bar_count=len(self._last_bars), baseline_bar=baseline_bar, baseline_length=baseline_length,
            baseline_ref_box=target if baseline_bar is not None else None,
        )
        return True

    # ------------------------------------------------------------------ 推进
    def _advance(self, now: float) -> list[SampleOutcome]:
        trial = self._active
        if trial is None:
            return []
        c = self.cfg
        out: list[SampleOutcome] = []

        def finish(hit: bool | None, reason: str) -> list[SampleOutcome]:
            self._active = None
            if hit is None:
                self.discarded.append(_Discarded(trial.started_at, now, reason))
                return []
            if hit:
                self.grid.record_cell(trial.bucket[0], trial.bucket[1], hit=True)
            else:
                self.grid.record_cell(trial.bucket[0], trial.bucket[1], hit=False)
            outcome = SampleOutcome(trial.bucket, bool(hit), trial.dx_px, trial.dy_px, trial.started_at, now, reason)
            self.outcomes.append(outcome)
            out.append(outcome)
            return out

        if now < trial.started_at - 1e-9:
            return finish(None, "time_went_backwards")
        # 当前帧是否仍可观察目标邻域：只接受同平台、空间门限内的当前帧怪框（邻域短时跟随，不进决策）。
        if self._last_frame_at is not None and self._last_frame_at >= trial.started_at - 1e-9:
            candidates = [b for b in self._last_boxes
                          if (b.platform_id is not None and str(b.platform_id) == str(trial.target_platform_id))]
            gate_x = max(float(c.follow_gate_x_px), trial.box.w * 0.50)
            gate_y = max(float(c.follow_gate_y_px), trial.box.h * 0.50)
            near = [b for b in candidates
                    if abs(b.cx - trial.box.cx) <= gate_x + 1e-9 and abs(b.cy - trial.box.cy) <= gate_y + 1e-9]
            if near:
                # 选离上一邻域最近的框更新邻域位置，不分配持久 ID。
                trial.box = min(near, key=lambda b: (math.hypot(b.cx - trial.box.cx, b.cy - trial.box.cy), b.cx, b.y2))
                trial.last_seen_at = self._last_frame_at
                trial.followed_frames += 1
        # 只看当前帧当前目标邻域内的血条。路径 A：首次出现任意血条即 HIT；路径 B：既有清晰血条绿色填充变短即 HIT。
        near_bars = [bar for bar in self._last_bars if bar_near_box(bar, trial.box, c)]
        measurable_match = False
        if trial.baseline_bar is not None:
            measurable = [bar for bar in near_bars if bar.fill_length is not None]
            if measurable:
                # 按“上一帧基线血条随目标框位移”的预测位置取最近清晰条，避免邻域内其它怪血条干扰；仍无持久 ID。
                ref = trial.baseline_ref_box if trial.baseline_ref_box is not None else trial.box
                pred_cx = trial.baseline_bar.cx + (trial.box.cx - ref.cx)
                pred_cy = trial.baseline_bar.cy + (trial.box.y1 - ref.y1)
                current_bar = min(measurable, key=lambda b: (math.hypot(b.cx - pred_cx, b.cy - pred_cy), b.cx, b.cy))
                trial.baseline_bar = current_bar
                trial.baseline_ref_box = trial.box
                measurable_match = True
                current_length = current_bar.fill_length
                if current_length is not None and trial.baseline_length is not None and (trial.baseline_length - current_length) >= float(c.bar_shrink_min_px) - 1e-9:
                    return finish(True, "bar_length_shrunk")
        elif near_bars:
            return finish(True, "new_bar_near_target")
        if now - trial.last_seen_at > float(c.target_lost_grace_sec) + 1e-9:
            return finish(None, "target_vicinity_lost")
        if now + 1e-9 >= trial.deadline:
            if trial.baseline_bar is not None:
                if not measurable_match:
                    # 基线血条在窗口末帧消失/只剩模糊框：无法确认是击杀、遮挡还是漏检，按丢弃处理，不记 MISS 也不臆测 HIT。
                    return finish(None, "bar_length_unobservable")
                # 每帧都能清晰量到同一条但长度未达缩短阈值 -> 有效未命中尝试。
                return finish(False, "window_elapsed_without_bar_shrink")
            # 邻域在宽限内仍可观察（或最后一帧正是目标）且始终无新条 -> 有效未命中尝试。
            return finish(False, "window_elapsed_without_new_bar")
        return out
