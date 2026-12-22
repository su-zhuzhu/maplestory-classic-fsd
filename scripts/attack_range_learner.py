# -*- coding: utf-8 -*-
"""attack_range_learner.py —— 新攻击距离自学习内核（纯逻辑 + JSON 锁存；不抓屏、不加载模型、不发送按键）

新栈唯一距离学习器，纯逻辑、自包含。按 2026-12-22 用户确认的
“主动向外测距 + 放宽探索参数”实现，仍然只读逻辑、不直接发键：

  一、命中账本仍是按技能独立的最近 hit_window(200) 次确认命中 (|dx|, dy)，dy=怪中心y-玩家中心y。
      原始 P90 仍用 nearest-rank 计算，只用于统计展示；Miss 绝不改账本或 P90。
      R1（2026-12-22 审核）：主动模式下竖直向上/向下分别维护已证实最远确认命中下界 proven_up / proven_down：
        * None=该方向尚无确认命中（未知），不是0边界，decide_attack 不据此拒绝，让 bootstrap 继续采集；
        * 数值（含显式已证实的0.0）=下界，只增不减，不随 P90 回缩，不把 dy==0 混入任一方向证据；
        * 生效 reach_y_up/down = 已证实下界，p90_y_up/down 只展示；旧 in_progress 缺新字段时从已有 hits 按严格方向重建；
        * 旧 locked 档案不变：竖直0保留原语义并记录 load_warnings 交入口打印，只有手动 reset_skill 才重新校准。
        active_probe_enabled=False 仍保留旧兼容语义（生效三轴/竖直都是原始P90）。
  二、主动向外测距（默认开启，active_probe_enabled）：
      1. 满 min_hits_for_range(3) 次命中后，已证实的水平下界 probe_low = 历史最远确认命中 |dx|；
         它作为学习期实际交战距离 reach_x（原始 P90 另以 p90_x 持续记录/显示）。
         这样近距离样本再多，也不会把已经证实够得到的距离往下拖。
      2. 下一测距点 planned 从最远确认命中向外推：planned = low + max(probe_min_step_px, low*(probe_growth_factor-1))。
         目标在 (reach_x, planned] 内即确定性出招 mode="probe", exploratory=True, probe=True（不抽随机数）。
         确认命中就把 low 推到本次实际出招距离，再继续外推；向上/向下轴的 P90 仍来自真实命中样本。
      3. 确定性 probe 打空：只统计失败率，不改 P90、不缩 low/reach_x。单次 Miss 不立即当边界；
         连续 probe_confirm_misses(2) 次在已证实射程外打空，才把其中最近一次失败距离记为上界 high。
         high-low <= probe_tolerance_px(默认24px) → 边界收敛 probe_done=True，停止主动试探；
         否则下一 planned 取 (low+high)/2，二分逼近真实边界。若之后有确认命中超过 high，旧上界作废并恢复外推。
  三、放宽后的随机探索（只在前沿之外做机会性远射）：
      explore_probability 0.12→0.35，explore_band_upper_factor 1.12→1.30。
      学习期在 base=max(reach_x, 当前 planned) 之外、base*1.30 之内，按概率提前出招 mode="explore",
      exploratory=True, probe=False。随机探索打中：同样进账本，且可作为更远的真实命中推进 low/后续计划；
      随机探索打空：只计探索失败率，不当作边界、不影响 P90/reach_x/稳定计数；并抑制本轮继续在远带
      原地抽签空放（explore_suppressed），先走近执行确定性测距，直到新的 probe/explore 命中或边界重算解除。
  四、收敛锁定：学习期稳定计数按实际生效三轴 (reach_x, reach_y_up, reach_y_down) 与稳定段锚比较（未知竖直轴两侧均None视作无变化；
      未知→首次已证实视作变化并重置稳定锚）；
      连续 converge_stable_hits(40) 次确认命中最大变化严格 <converge_delta_px(3.0)px，
      且主动测距已完成(或已关闭主动测距) → 锁定有效三轴、原始 p90_x 一并写入 data/learned_attack_ranges.json 的 skills。
      锁定后零探索、零主动试探，日常直接用锁存 reach_x；要重新校准调用 reset_skill。
      未锁定的主动测距进度（命中窗口、low/high/planned、待确认Miss、稳定计数等）写入同一 JSON 的 in_progress，
      下次启动自动续学；它不是生效档案，只有 skills 里的 locked 项才驱动日常锁定决策。
  五、兼容：active_probe_enabled=False 时完全退回旧语义（reach_x=原始 P90，仅在 P90 外窄带随机探索，
      稳定/P90 决定锁定、仅锁定才落盘），方便离线对照与旧测试；JSON 版本升为 2，仍可读取旧 version=1 锁定文件。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import threading
import time
from typing import Any, Deque, Iterable


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_PERSIST_PATH = DEFAULT_DATA_DIR / "learned_attack_ranges.json"
PERSIST_VERSION = 2
SAVE_REPLACE_ATTEMPTS = 6                 # Windows 上目标JSON可能被杀软/索引器瞬时持有：os.replace短重试
SAVE_RETRY_BASE_DELAY_SEC = 0.01          # 10ms,20,40,80,160ms（总等待约0.31s）

STATUS_UNLEARNED = "unlearned"     # 没有任何命中样本
STATUS_COLLECTING = "collecting"   # 学习期广撒网攒命中，正式射程尚不可用
STATUS_LEARNING = "learning"       # 已可用/仍在主动测距或收敛，未锁定
STATUS_LOCKED = "locked"           # 已收敛锁定并落盘，日常零探索


@dataclass(frozen=True)
class RangeLearnConfig:
    """攻击距离学习参数。2026-12-22 用户确认：主动向外测距 + 放宽随机探索。"""
    hit_window: int = 200                       # 最近多少次可靠命中进账本
    percentile: float = 0.90                    # 原始命中距离 P90（nearest-rank）
    min_hits_for_range: int = 3                 # 3次确认命中即启动，不编造先验
    # ---- 放宽后的机会性随机探索（在前沿之外）----
    explore_probability: float = 0.35           # 0.12 → 0.35
    explore_band_upper_factor: float = 1.30     # 0.12 的 1.12 带 → 1.30 带
    # ---- 主动向外测距 ----
    active_probe_enabled: bool = True
    probe_growth_factor: float = 1.25           # 每次向外外推的计划点：low + max(min_step, low*(factor-1))
    probe_min_step_px: float = 20.0             # 近距起步时最小外推步长
    probe_tolerance_px: float = 24.0            # 上界-下界收敛容差（接近一次接近脉冲的步幅，二分窗口过窄会被步进直接跨过）
    probe_confirm_misses: int = 2               # 连续多少次确定性 probe 打空才确认上界
    # ---- 2026-12-22 用户确认：试探（确定性probe与随机explore共用）打散节拍 ----
    exploratory_cooldown_min_sec: float = 3.0   # 每次试探真正按下D后，下一次任何试探至少等待的随机冷却下限
    exploratory_cooldown_max_sec: float = 6.0   # 随机冷却上限；冷却期间仍正常打已证实射程内目标
    # ---- 收敛锁定 ----
    converge_stable_hits: int = 40              # 连续多少次命中生效三轴稳定
    converge_delta_px: float = 3.0              # 变化必须严格 < 3.0px
    persist_path: Path | None = field(default=DEFAULT_PERSIST_PATH)

    def __post_init__(self) -> None:
        if isinstance(self.hit_window, bool) or not isinstance(self.hit_window, int) or self.hit_window < 1:
            raise ValueError("hit_window 必须是 >=1 的整数")
        if not (0.0 < float(self.percentile) <= 1.0) or not math.isfinite(float(self.percentile)):
            raise ValueError("percentile 必须在 (0,1]")
        if isinstance(self.min_hits_for_range, bool) or not isinstance(self.min_hits_for_range, int) or self.min_hits_for_range < 1:
            raise ValueError("min_hits_for_range 必须是 >=1 的整数")
        if not (0.0 <= float(self.explore_probability) <= 1.0):
            raise ValueError("explore_probability 必须在 0..1")
        if not math.isfinite(float(self.explore_band_upper_factor)) or float(self.explore_band_upper_factor) < 1.0:
            raise ValueError("explore_band_upper_factor 必须 >=1.0")
        if not isinstance(self.active_probe_enabled, bool):
            raise ValueError("active_probe_enabled 必须是 bool")
        if not math.isfinite(float(self.probe_growth_factor)) or float(self.probe_growth_factor) < 1.0:
            raise ValueError("probe_growth_factor 必须 >=1.0")
        if not math.isfinite(float(self.probe_min_step_px)) or float(self.probe_min_step_px) < 0.0:
            raise ValueError("probe_min_step_px 必须 >=0")
        if not math.isfinite(float(self.probe_tolerance_px)) or float(self.probe_tolerance_px) <= 0.0:
            raise ValueError("probe_tolerance_px 必须 >0")
        if isinstance(self.probe_confirm_misses, bool) or not isinstance(self.probe_confirm_misses, int) or self.probe_confirm_misses < 1:
            raise ValueError("probe_confirm_misses 必须是 >=1 的整数")
        if not math.isfinite(float(self.exploratory_cooldown_min_sec)) or float(self.exploratory_cooldown_min_sec) < 0.0:
            raise ValueError("exploratory_cooldown_min_sec 必须是非负有限数")
        if not math.isfinite(float(self.exploratory_cooldown_max_sec)) or float(self.exploratory_cooldown_max_sec) < float(self.exploratory_cooldown_min_sec):
            raise ValueError("exploratory_cooldown_max_sec 必须是 >= min 的有限数")
        if isinstance(self.converge_stable_hits, bool) or not isinstance(self.converge_stable_hits, int) or self.converge_stable_hits < 1:
            raise ValueError("converge_stable_hits 必须是 >=1 的整数")
        if not math.isfinite(float(self.converge_delta_px)) or float(self.converge_delta_px) <= 0.0:
            raise ValueError("converge_delta_px 必须 >0")
        if self.persist_path is not None:
            object.__setattr__(self, "persist_path", Path(self.persist_path))


@dataclass(frozen=True)
class RangeEstimate:
    """某技能当前射程快照（只读）。ready=False 时三轴/原始P90为 None（未学会，不编造先验）。"""
    skill: str
    status: str
    ready: bool
    locked: bool
    reach_x: float | None            # 实际生效的水平交战距离：主动测距期=已证实最远命中下界；关闭主动时=原始P90；锁定后=锁存值
    reach_y_up: float | None         # 主动模式：已证实的向上最远确认命中下界（None=尚无该方向证据，不等于0）；旧兼容模式为P90
    reach_y_down: float | None       # 主动模式：已证实的向下最远确认命中下界（None=尚无该方向证据，不等于0）；旧兼容模式为P90
    p90_x: float | None              # 最近窗口命中 |dx| 的原始 P90（只读统计/对照，不驱动主动测距时的出招）
    p90_y_up: float | None           # 原始向上命中高度 P90（仅统计展示，不参与竖直出招门控）
    p90_y_down: float | None         # 原始向下命中高度 P90（仅统计展示，不参与竖直出招门控）
    recent_hits: int
    x_samples: int
    up_samples: int
    down_samples: int
    total_hits: int
    total_misses: int
    miss_rate: float
    explore_attempts: int            # 所有出当前射程的试探（含主动 probe 子集）
    explore_hits: int
    explore_misses: int
    explore_miss_rate: float
    stable_hits: int
    stable_hits_required: int
    stable_px_threshold: float
    # ---- 主动向外测距状态 ----
    probe_enabled: bool
    probe_low_px: float | None       # 已证实水平下界=最远确认命中
    probe_high_px: float | None      # 已确认打不到的上界（连续确认 Miss 中的最近失败距离）
    probe_planned_px: float | None   # 下一确定性测距点；done后 None
    probe_done: bool                 # 边界已收敛/无需主动测距
    probe_attempts: int
    probe_hits: int
    probe_misses: int
    max_cast_x: float | None         # 学习期理论上可能出招的最远水平距离（供命中证据搜索半径覆盖远射）
    # 2026-12-22 用户确认“竖直试探带”：主动模式学习期=由已证实下界外推的有效竖直带宽；锁定后=锁定时冻结的日常门控。
    # None 表示该方向无门控（尚未有该方向证据）。reach_y_up/down 始终保留原始已证实下界供展示/审计。
    gate_y_up: float | None = None
    gate_y_down: float | None = None


@dataclass(frozen=True)
class AttackDecision:
    """应不应该在给定怪物相对位置出招。只给决策/标记，不发送按键。"""
    skill: str
    attack: bool
    exploratory: bool                # 当前射程之外的学习性出招（主动 probe 或随机 explore）
    probe: bool                      # True=确定性主动向外测距；False=普通/机会性随机探索
    mode: str                        # collect / normal / probe / explore / locked / ...
    reason: str
    abs_dx: float
    dy: float
    roll: float | None               # 本帧若用到了随机数则记录抽样值
    estimate: RangeEstimate


@dataclass
class _SkillState:
    hits: Deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=200))
    total_hits: int = 0
    total_misses: int = 0
    explore_attempts: int = 0
    explore_hits: int = 0
    explore_misses: int = 0
    locked: bool = False
    reach_x: float | None = None
    reach_y_up: float | None = None
    reach_y_down: float | None = None
    # 主动模式的竖直已证实下界：None=未知（该方向尚无确认命中），数值（含0.0）=已证实；只增不减，不随P90回缩。
    proven_up: float | None = None
    proven_down: float | None = None
    # 主动模式锁定后的日常竖直门控（锁定时冻结的有效试探带；None=该方向无门控）。旧 locked 缺字段时加载回退为 raw reach_y。
    gate_y_up: float | None = None
    gate_y_down: float | None = None
    p90_x: float | None = None
    p90_y_up: float | None = None
    p90_y_down: float | None = None
    stable_anchor: tuple[float, float | None, float | None] | None = None
    stable_hits: int = 0
    locked_at_total_hits: int | None = None
    # 主动向外测距
    probe_low_x: float | None = None
    probe_high_x: float | None = None
    probe_planned_px: float | None = None
    probe_done: bool = False
    probe_pending_misses: list[float] = field(default_factory=list)
    explore_suppressed: bool = False             # 本轮前沿已随机远射失败过：先走近做确定性测距，别原地连续空放
    probe_attempts: int = 0
    probe_hits: int = 0
    probe_misses: int = 0
    # 试探节拍：仅当一次 probe/explore 真正按下 D 时由 note_exploratory_fired 推到 now+随机3~6s（运行时状态，不落盘）。
    exploratory_ready_at: float = 0.0


def percentile_nearest_rank(values: Iterable[float], percentile: float) -> float:
    """nearest-rank 百分位：升序排列后取 1-based 第 ceil(p*n) 个。非空有限数序列。"""
    vals = sorted(float(v) for v in values)
    if not vals:
        raise ValueError("percentile_nearest_rank 需要非空序列")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("percentile_nearest_rank 不接受 nan/inf")
    n = len(vals)
    rank = max(1, min(n, int(math.ceil(float(percentile) * n - 1e-12))))
    return float(vals[rank - 1])


def p90_nearest_rank(values: Iterable[float]) -> float:
    return percentile_nearest_rank(values, 0.90)


def compute_reach_values(hits: Iterable[tuple[float, float]]) -> tuple[float, float, float]:
    """由 (|dx|, dy) 命中集合算原始三轴 P90：(p90_x, reach_y_up, reach_y_down)。空集合抛 ValueError。"""
    records = list(hits)
    if not records:
        raise ValueError("没有命中样本，无法计算 P90")
    xs = [abs(float(adx)) for adx, _dy in records]
    ups = [-float(dy) for _adx, dy in records if float(dy) < 0.0]
    downs = [float(dy) for _adx, dy in records if float(dy) > 0.0]
    return (
        p90_nearest_rank(xs),
        p90_nearest_rank(ups) if ups else 0.0,
        p90_nearest_rank(downs) if downs else 0.0,
    )


class AttackRangeLearner:
    """按技能分账的主动测距 + P90 命中统计学习器；可选 JSON 锁存。"""

    def __init__(self, cfg: RangeLearnConfig | None = None, rng: random.Random | None = None,
                 *, learning_enabled: bool = True, auto_load: bool = True) -> None:
        self.cfg = cfg or RangeLearnConfig()
        self.learning_enabled = bool(learning_enabled)
        self._rng = rng if rng is not None else random.Random()
        self._states: dict[str, _SkillState] = {}
        self.last_save_error: str | None = None   # 最近一次save最终失败原因；下一次成功写盘清空
        self.load_warnings: list[str] = []         # 旧锁定档案竖直0不自动迁移，由入口打印提示
        if auto_load and self.cfg.persist_path is not None and Path(self.cfg.persist_path).is_file():
            self._load()

    # ------------------------------------------------------------------ 内部工具
    def _new_state(self) -> _SkillState:
        return _SkillState(hits=deque(maxlen=int(self.cfg.hit_window)))

    def _state(self, skill: str, create: bool = True) -> _SkillState | None:
        name = str(skill)
        st = self._states.get(name)
        if st is None and create:
            st = self._new_state()
            self._states[name] = st
        return st

    @staticmethod
    def _validate_offsets(abs_dx: float, dy: float) -> tuple[float, float]:
        try:
            adx, ddy = float(abs_dx), float(dy)
        except (TypeError, ValueError):
            raise ValueError("abs_dx/dy 必须是数字") from None
        if not (math.isfinite(adx) and math.isfinite(ddy)):
            raise ValueError("abs_dx/dy 必须是有限数")
        if adx < 0.0:
            raise ValueError("abs_dx 必须 >=0（传入的是 |dx|）")
        return adx, ddy

    @staticmethod
    def _miss_rate(misses: int, hits: int) -> float:
        total = misses + hits
        return float(misses) / float(total) if total > 0 else 0.0

    @staticmethod
    def _axis_from_hits(hits: Iterable[tuple[float, float]]) -> tuple[float | None, float | None]:
        """从确认命中恢复 (proven_up, proven_down)：严格按 dy 符号的方向最远值；无该方向样本为 None。"""
        up: float | None = None
        down: float | None = None
        for _x, dy in hits:
            if dy < 0.0:
                mag = -float(dy)
                up = mag if up is None else max(up, mag)
            elif dy > 0.0:
                mag = float(dy)
                down = mag if down is None else max(down, mag)
        return up, down

    def _operative(self, st: _SkillState) -> tuple[float, float | None, float | None, float, float, float]:
        """返回 (生效reach_x, 生效竖直上/下, 原始p90_x, 原始p90上, 原始p90下)。仅学习期/已就绪命中>=门槛时调用。

        主动模式：水平取 max(原始P90,已证实最远命中)；竖直取单向已证实下界（None=未知，不充当0门控）。
        关闭主动的旧兼容模式保持原语义：三轴生效值都是原始P90。
        """
        raw_x, raw_up, raw_down = compute_reach_values(st.hits)
        if self.cfg.active_probe_enabled:
            low = st.probe_low_x
            rx = max(raw_x, float(low)) if low is not None else raw_x
            return rx, st.proven_up, st.proven_down, raw_x, raw_up, raw_down
        return raw_x, raw_up, raw_down, raw_x, raw_up, raw_down

    def note_exploratory_fired(self, skill: str, now: float, *, delay_sec: float | None = None) -> float:
        """一次试探（probe或explore）真正按下D时调用：为下一次任何试探设置随机冷却，返回本次抽到的延迟秒数。

        冷却默认在 [exploratory_cooldown_min_sec, exploratory_cooldown_max_sec] 均匀抽取（默认3~6s），
        不用固定间隔；只在真正按下D时计时，因目标消失/反向而在D前取消的计划不消耗冷却。
        冷却期间只禁止学习性试探，已证实射程内 normal / vertical_trial 与锁定日常出招不受影响。
        """
        name = str(skill)
        try:
            t = float(now)
        except (TypeError, ValueError):
            raise ValueError("now 必须是有限数") from None
        if not math.isfinite(t):
            raise ValueError("now 必须是有限数")
        c = self.cfg
        if delay_sec is None:
            lo, hi = float(c.exploratory_cooldown_min_sec), float(c.exploratory_cooldown_max_sec)
            delay = lo if hi <= lo else lo + float(self._rng.random()) * (hi - lo)
        else:
            delay = float(delay_sec)
            if not math.isfinite(delay) or delay < 0.0:
                raise ValueError("delay_sec 必须是非负有限数")
        st = self._state(name)
        assert st is not None
        st.exploratory_ready_at = max(float(st.exploratory_ready_at), t + float(delay))
        return float(delay)

    def exploratory_cooldown_remaining(self, skill: str, now: float) -> float:
        """只读查询：距离下一次允许试探还剩多少秒（0=允许；未学/未知技能也0）。"""
        st = self._states.get(str(skill))
        if st is None:
            return 0.0
        try:
            return max(0.0, float(st.exploratory_ready_at) - float(now))
        except (TypeError, ValueError):
            return 0.0

    def _vertical_trial_limit(self, lower: float | None) -> float | None:
        """主动模式竖直试探带上沿：下界 lower 为已证实至少够到的距离（非真实上限）。

        用户2026-12-22确认：学习期允许范围 = lower + max(probe_min_step_px, lower*(probe_growth_factor-1))
        （默认 lower + max(20px, lower*25%)）；None=该方向未知不设门控。带内出招的确认命中会继续抬高 lower。
        """
        if lower is None:
            return None
        low = max(0.0, float(lower))
        c = self.cfg
        return low + max(float(c.probe_min_step_px), low * (float(c.probe_growth_factor) - 1.0))

    @staticmethod
    def _stable_axis_delta(cur: float | None, anchor: float | None) -> float:
        """稳定段比较：两侧都未知视作无变化；未知↔已知视为无穷变化并重置稳定锚。"""
        if cur is None and anchor is None:
            return 0.0
        if cur is None or anchor is None:
            return float("inf")
        return abs(float(cur) - float(anchor))

    def _refresh_probe_plan(self, st: _SkillState) -> None:
        """依据 low/high 重算下一测距点；上界收敛则停止主动试探（只改探索计划，从不改P90/reach_x）。"""
        c = self.cfg
        assert st.probe_low_x is not None
        low = float(st.probe_low_x)
        high = st.probe_high_x
        if high is not None:
            gap = float(high) - low
            if gap <= float(c.probe_tolerance_px) + 1e-9:
                st.probe_done = True
                st.probe_planned_px = None
            else:
                st.probe_done = False
                st.probe_planned_px = low + gap / 2.0
        else:
            st.probe_done = False
            step = max(float(c.probe_min_step_px), low * (float(c.probe_growth_factor) - 1.0))
            st.probe_planned_px = low + step

    def _init_probe(self, st: _SkillState) -> None:
        if not self.cfg.active_probe_enabled or st.probe_low_x is not None or len(st.hits) < int(self.cfg.min_hits_for_range):
            return
        st.probe_low_x = max(abs(float(x)) for x, _dy in st.hits)
        st.probe_high_x = None
        st.probe_pending_misses.clear()
        st.explore_suppressed = False
        self._refresh_probe_plan(st)

    def _on_confirmed_progress(self, st: _SkillState, adx: float, probe: bool, exploratory: bool) -> None:
        """学习期的确认命中更新已证实下界/外推计划；随机探索的命中同样算真实证据。"""
        if not self.cfg.active_probe_enabled or st.probe_low_x is None:
            return
        # 只有越出当前射程的试探命中才重置“前沿 Miss 连击/随机远射冷却”；普通近距命中不干扰边界确认。
        if probe or exploratory:
            st.probe_pending_misses.clear()
            st.explore_suppressed = False
        low = float(st.probe_low_x)
        if adx > low + 1e-9:
            st.probe_low_x = adx
            if st.probe_high_x is not None and adx >= float(st.probe_high_x) - 1e-9:
                # 真实命中到达/超过此前 Miss 上界：旧上界被反证，作废后重新向外推。
                st.probe_high_x = None
            self._refresh_probe_plan(st)

    def _effective_probe_done(self, st: _SkillState | None) -> bool:
        if not self.cfg.active_probe_enabled:
            return True
        return bool(st is not None and st.probe_done)

    def _max_cast_x(self, st: _SkillState | None, reach_x: float) -> float:
        """学习期理论上可能出招的最远水平距离；锁定/未就绪不放大。"""
        c = self.cfg
        if st is None or st.locked:
            return reach_x
        base = float(reach_x)
        if c.active_probe_enabled and not st.probe_done and st.probe_planned_px is not None:
            base = max(base, float(st.probe_planned_px))
        return base * float(c.explore_band_upper_factor)

    def _try_lock(self, st: _SkillState) -> bool:
        c = self.cfg
        if st.locked or len(st.hits) < int(c.min_hits_for_range):
            return False
        if not self._effective_probe_done(st):
            return False
        if st.stable_hits < int(c.converge_stable_hits):
            return False
        cur_x, cur_up, cur_down, raw_x, raw_up, raw_down = self._operative(st)
        st.locked = True
        st.reach_x, st.reach_y_up, st.reach_y_down = cur_x, cur_up, cur_down
        st.p90_x, st.p90_y_up, st.p90_y_down = raw_x, raw_up, raw_down
        if self.cfg.active_probe_enabled:
            # 主动模式锁定时冻结有效竖直试探带为日常门控；raw proven 仍保存在 reach_y_up/down 展示/审计。
            st.gate_y_up = self._vertical_trial_limit(cur_up)
            st.gate_y_down = self._vertical_trial_limit(cur_down)
        else:
            st.gate_y_up, st.gate_y_down = cur_up, cur_down     # 旧兼容模式仍按P90严格门控
        st.locked_at_total_hits = st.total_hits
        st.probe_done = True
        st.probe_planned_px = None
        self.save()
        return True

    def _estimate(self, skill: str, st: _SkillState | None) -> RangeEstimate:
        c = self.cfg
        enabled = bool(c.active_probe_enabled)
        if st is None:
            return RangeEstimate(skill=skill, status=STATUS_UNLEARNED, ready=False, locked=False,
                                 reach_x=None, reach_y_up=None, reach_y_down=None, p90_x=None,
                                 p90_y_up=None, p90_y_down=None, recent_hits=0,
                                 x_samples=0, up_samples=0, down_samples=0, total_hits=0, total_misses=0,
                                 miss_rate=0.0, explore_attempts=0, explore_hits=0, explore_misses=0,
                                 explore_miss_rate=0.0, stable_hits=0, stable_hits_required=c.converge_stable_hits,
                                 stable_px_threshold=float(c.converge_delta_px),
                                 probe_enabled=enabled, probe_low_px=None, probe_high_px=None, probe_planned_px=None,
                                 probe_done=not enabled, probe_attempts=0, probe_hits=0, probe_misses=0, max_cast_x=None)
        recent = list(st.hits)
        up_n = sum(1 for _a, d in recent if d < 0.0)
        down_n = sum(1 for _a, d in recent if d > 0.0)
        probe_done = self._effective_probe_done(st)
        planned = st.probe_planned_px if (enabled and not st.locked and not probe_done) else None
        gu = gd = None
        if st.locked:
            status, ready, locked = STATUS_LOCKED, True, True
            rx, ru, rd = st.reach_x, st.reach_y_up, st.reach_y_down
            # 新主动锁定：使用锁定时冻结的有效竖直带；旧锁定档案加载时 gate 回退为 raw reach_y（保持原严格语义）。
            gu, gd = st.gate_y_up, st.gate_y_down
            p90x = st.p90_x if st.p90_x is not None else rx
            p90yu = st.p90_y_up if st.p90_y_up is not None else ru
            p90yd = st.p90_y_down if st.p90_y_down is not None else rd
            stable = int(c.converge_stable_hits)
            max_cast = rx
        elif len(recent) >= int(c.min_hits_for_range):
            status, ready, locked = STATUS_LEARNING, True, False
            rx, ru, rd, p90x, p90yu, p90yd = self._operative(st)
            if enabled:
                gu, gd = self._vertical_trial_limit(ru), self._vertical_trial_limit(rd)
            else:
                gu, gd = ru, rd
            stable = st.stable_hits
            max_cast = self._max_cast_x(st, float(rx))
        elif st.total_hits > 0 or len(recent) > 0:
            status, ready, locked = STATUS_COLLECTING, False, False
            rx = ru = rd = p90x = p90yu = p90yd = None
            stable = 0
            max_cast = None
        else:
            status, ready, locked = STATUS_UNLEARNED, False, False
            rx = ru = rd = p90x = p90yu = p90yd = None
            stable = 0
            max_cast = None
        return RangeEstimate(
            skill=skill, status=status, ready=ready, locked=locked,
            reach_x=rx, reach_y_up=ru, reach_y_down=rd, p90_x=p90x, p90_y_up=p90yu, p90_y_down=p90yd,
            gate_y_up=gu, gate_y_down=gd,
            recent_hits=len(recent), x_samples=len(recent), up_samples=up_n, down_samples=down_n,
            total_hits=st.total_hits, total_misses=st.total_misses,
            miss_rate=self._miss_rate(st.total_misses, st.total_hits),
            explore_attempts=st.explore_attempts, explore_hits=st.explore_hits, explore_misses=st.explore_misses,
            explore_miss_rate=self._miss_rate(st.explore_misses, st.explore_hits),
            stable_hits=stable, stable_hits_required=int(c.converge_stable_hits),
            stable_px_threshold=float(c.converge_delta_px),
            probe_enabled=enabled,
            probe_low_px=(st.probe_low_x if enabled else None),
            probe_high_px=(st.probe_high_x if enabled else None),
            probe_planned_px=planned,
            probe_done=probe_done,
            probe_attempts=st.probe_attempts, probe_hits=st.probe_hits, probe_misses=st.probe_misses,
            max_cast_x=max_cast,
        )

    def get_estimate(self, skill: str) -> RangeEstimate:
        name = str(skill)
        return self._estimate(name, self._states.get(name))

    def recent_hits(self, skill: str) -> tuple[tuple[float, float], ...]:
        st = self._states.get(str(skill))
        return tuple(st.hits) if st is not None else ()

    def skill_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._states))

    # ------------------------------------------------------------------ 学习：命中 / 打空
    def record_confirmed_hit(self, skill: str, abs_dx: float, dy: float, *, exploratory: bool = False,
                             probe: bool = False) -> RangeEstimate:
        """记录一次可靠确认命中（真实出招瞬间距离）。probe=True 表示确定性主动测距出招；explore 随机探索也进同一账本。"""
        adx, ddy = self._validate_offsets(abs_dx, dy)
        name = str(skill)
        st = self._state(name)
        assert st is not None
        if st.locked:
            st.total_hits += 1
            return self._estimate(name, st)
        st.hits.append((adx, ddy))
        st.total_hits += 1
        if self.cfg.active_probe_enabled:
            # 竖直已证实下界只增不减：dy严格小于/大于0才分别给上/下方向证据；dy==0不冒充任何一侧的证据。
            if ddy < 0.0:
                mag = -ddy
                st.proven_up = mag if st.proven_up is None else max(st.proven_up, mag)
            elif ddy > 0.0:
                st.proven_down = ddy if st.proven_down is None else max(st.proven_down, ddy)
        if probe:
            st.probe_attempts += 1
            st.probe_hits += 1
            exploratory = True        # 主动测距出招也是当前射程外的学习性出招
        if exploratory:
            st.explore_attempts += 1
            st.explore_hits += 1
        if len(st.hits) < int(self.cfg.min_hits_for_range):
            if self.cfg.active_probe_enabled:
                self.save()              # 进行中命中进度可跨运行续学（仍不是locked）
            return self._estimate(name, st)

        self._init_probe(st)
        self._on_confirmed_progress(st, adx, probe, exploratory)
        cur_x, cur_up, cur_down = self._operative(st)[:3]
        current = (cur_x, cur_up, cur_down)
        if st.stable_anchor is None:
            st.stable_anchor = current
            st.stable_hits = 1
        else:
            max_delta = max(self._stable_axis_delta(cur, anc) for cur, anc in zip(current, st.stable_anchor))
            if max_delta < float(self.cfg.converge_delta_px):
                st.stable_hits = min(int(self.cfg.converge_stable_hits), st.stable_hits + 1)
            else:
                st.stable_anchor = current
                st.stable_hits = 1
        locked_now = self._try_lock(st)      # 真锁定→内部已save锁存三轴
        if self.cfg.active_probe_enabled and not locked_now:
            self.save()                      # 未锁定→只把进行中进度写入 in_progress，不伪装成locked
        return self._estimate(name, st)

    def record_miss(self, skill: str, *, exploratory: bool = False, probe: bool = False,
                    abs_dx: float | None = None) -> RangeEstimate:
        """记录一次打空。绝不修改命中账本/P90/reach_x/稳定命中计数，只累计失败率。

        主动测距的确定性 probe Miss 额外用于学习探索边界：需带 abs_dx=本次真实出招距离。
        第一次只累计；连续 probe_confirm_misses 次在已证实射程外打空才收紧上界并二分下一探测点。
        """
        name = str(skill)
        if probe:
            if abs_dx is None:
                raise ValueError("主动测距 probe Miss 必须提供 abs_dx")
            try:
                miss_dx = float(abs_dx)
            except (TypeError, ValueError):
                raise ValueError("abs_dx 必须是数字") from None
            if not math.isfinite(miss_dx) or miss_dx < 0.0:
                raise ValueError("abs_dx 必须是有限非负数")
            exploratory = True
        else:
            miss_dx = None
        st = self._state(name)
        assert st is not None
        st.total_misses += 1
        if exploratory:
            st.explore_attempts += 1
            st.explore_misses += 1
        if probe:
            st.probe_attempts += 1
            st.probe_misses += 1
        if st.locked or not self.cfg.active_probe_enabled:
            return self._estimate(name, st)
        if not probe:
            if exploratory:
                # 机会性远射已经打空：本轮只统计，不再原地反复抽签空放；先走近执行确定性测距。
                # 下一次确认的 probe/explore 命中或边界重算会解除抑制。
                st.explore_suppressed = True
            self.save()
            return self._estimate(name, st)
        if miss_dx is None:      # pragma: no cover - 上方已校验 probe 必须带距离
            return self._estimate(name, st)
        low = st.probe_low_x
        if low is None or miss_dx <= float(low) + 1e-9:
            # 在已证实够得到的距离内打空：可能是时机/朝向/反馈延迟，不作为“够不到”的边界证据。
            self.save()
            return self._estimate(name, st)
        st.probe_pending_misses.append(miss_dx)
        if len(st.probe_pending_misses) >= int(self.cfg.probe_confirm_misses):
            # 取最近一次连续失败里最近的距离，作为目前最紧的失败上界候选。
            cand = min(st.probe_pending_misses)
            st.probe_high_x = cand if st.probe_high_x is None else min(float(st.probe_high_x), cand)
            st.probe_pending_misses.clear()
            self._refresh_probe_plan(st)
            st.explore_suppressed = False     # 边界/计划点已更新，新前沿允许一次新的机会性远射
            locked_now = self._try_lock(st)   # 可能正好已达稳定命中次数；真锁定则内部已save
            if not locked_now:
                self.save()
        else:
            self.save()                       # 第一次前沿Miss的待确认状态也续存
        return self._estimate(name, st)

    # ------------------------------------------------------------------ 出招策略：normal / 主动 probe / 随机 explore
    @staticmethod
    def _vertical_ok(dy: float, reach_y_up: float | None, reach_y_down: float | None) -> bool:
        """按给定的允许上/下界检查 |dy|；None=该方向无门控，数值为允许的最大距离（边界含等于）。"""
        if dy < 0.0:
            return reach_y_up is None or -dy <= float(reach_y_up) + 1e-9
        if dy > 0.0:
            return reach_y_down is None or dy <= float(reach_y_down) + 1e-9
        return True

    def decide_attack(self, skill: str, abs_dx: float, dy: float = 0.0, *,
                      learning: bool | None = None, roll: float | None = None,
                      now: float | None = None) -> AttackDecision:
        """给定怪物相对位置 (|dx|,dy) 返回决策；只读、不发键。

        默认主动测距学习状态机：
          * 未满3命中 + learning → collect；
          * 竖直试探带外 → vertical_out 不出；带内但超出已证实下界的部分为 vertical_trial，可出招采集更远证据；
          * |dx| <= reach_x（主动期=已证实最远命中下界）→ 已证实竖直内 normal / 竖直试探带内 vertical_trial；
          * 学习期且主动未收敛：reach_x < |dx| <= planned → 确定性 probe（exploratory=True, probe=True）；
          * 再往外到 base*explore_band_upper_factor（base=max(reach_x,planned)）→ 以 explore_probability 抽签的远距机会探索 explore；
          * 更远 → out_of_range。
        2026-12-22 试探节拍：传入 now 且尚在 exploratory_ready_at 之前时，probe/explore 都不出招，分别返回
        probe_cooldown / explore_cooldown 让上层先靠近；已证实水平内的 normal/vertical_trial 照常。now=None 仅供
        离线纯决策/旧测试，不启用冷却（主循环 ReactiveCombat 始终传 now）。
        关闭 active_probe_enabled 时退回旧版：reach_x/竖直=原始P90严格门控，只在 P90 外随机探索带内抽签。
        """
        adx, ddy = self._validate_offsets(abs_dx, dy)
        name = str(skill)
        use_learning = self.learning_enabled if learning is None else bool(learning)
        st = self._states.get(name)
        est = self._estimate(name, st)

        def out(attack: bool, exploratory: bool, mode: str, reason: str, used_roll: float | None = None,
                probe: bool = False) -> AttackDecision:
            return AttackDecision(skill=name, attack=attack, exploratory=exploratory, probe=probe, mode=mode,
                                  reason=reason, abs_dx=adx, dy=ddy, roll=used_roll, estimate=est)

        if st is not None and st.locked:
            rx = float(st.reach_x)
            # 新主动锁定用锁定时冻结的竖直带（旧档案 gate 已回退为 raw reach_y 严格语义）；reach_y_up/down 仅展示。
            if self._vertical_ok(ddy, st.gate_y_up, st.gate_y_down) and adx <= rx + 1e-9:
                return out(True, False, "locked", "inside locked reach")
            return out(False, False, "locked_out", "outside locked reach; no exploration when locked")

        if st is None or len(st.hits) < int(self.cfg.min_hits_for_range):
            if use_learning:
                return out(True, False, "collect", "bootstrap: collect confirmed hits (wide net)")
            return out(False, False, "not_learned", "range not learned yet (need >=%d hits)" % int(self.cfg.min_hits_for_range))

        active = bool(self.cfg.active_probe_enabled)
        rx, ru, rd = float(est.reach_x), est.reach_y_up, est.reach_y_down
        # 用户2026-12-22确认：主动学习期 proven_up/down 是下界，不是硬上限；门控用向外放宽的竖直试探带。
        # 带内超出已证实下界的部分返回 vertical_trial（仍算学习期出招，命中会把 proven 继续抬高）；带外才 vertical_out。
        gu, gd = (est.gate_y_up, est.gate_y_down) if active else (ru, rd)
        trial = bool(active and not self._vertical_ok(ddy, ru, rd))
        trial_note = ""
        if trial:
            if ddy < 0.0:
                axis_txt = f"up lower={float(ru):.2f}px trial_limit={float(gu):.2f}px"
            else:
                axis_txt = f"down lower={float(rd):.2f}px trial_limit={float(gd):.2f}px"
            trial_note = f"; within vertical trial band ({axis_txt}, |dy|={abs(ddy):.2f}px)"
        if not self._vertical_ok(ddy, gu, gd):
            if active:
                reason_out = f"outside vertical trial band (gate_up={gu}, gate_down={gd}, proven_up={ru}, proven_down={rd})"
            else:
                reason_out = "outside proven vertical reach"
            return out(False, False, "vertical_out", reason_out)
        if adx <= rx + 1e-9:
            if trial:
                return out(True, False, "vertical_trial", "within learned horizontal reach" + trial_note)
            return out(True, False, "normal", "within learned reach")

        cooldown_rem = 0.0
        if active and now is not None:
            try:
                t_now = float(now)
                if math.isfinite(t_now):
                    cooldown_rem = max(0.0, float(st.exploratory_ready_at) - t_now)
            except (TypeError, ValueError):
                cooldown_rem = 0.0
        planned = st.probe_planned_px if (active and not st.probe_done) else None
        if use_learning and active and planned is not None and adx <= float(planned) + 1e-9:
            if cooldown_rem > 1e-9:
                return out(False, False, "probe_cooldown",
                           "exploratory cooldown %.2fs remaining -> hold deterministic probe, normal attacks only" % cooldown_rem)
            return out(True, True, "probe", ("planned outward probe |dx|<=planned %.1fpx" % float(planned)) + trial_note, probe=True)
        outer_base = rx
        if active and planned is not None:
            outer_base = max(rx, float(planned))
        outer_upper = outer_base * float(self.cfg.explore_band_upper_factor)
        if adx <= outer_upper + 1e-9:
            if not use_learning:
                return out(False, False, "explore_off", "exploration region but learning mode is off")
            if active and st.explore_suppressed:
                return out(False, False, "explore_suppressed", "opportunistic far shot already missed; approach to planned probe first")
            if cooldown_rem > 1e-9:
                return out(False, False, "explore_cooldown",
                           "exploratory cooldown %.2fs remaining -> no random far shot" % cooldown_rem)
            draw = float(roll) if roll is not None else float(self._rng.random())
            if draw < float(self.cfg.explore_probability):
                return out(True, True, "explore", ("opportunistic far exploration |dx|<=%.1fpx" % outer_upper) + trial_note, used_roll=draw)
            return out(False, False, "explore_declined", "exploration roll declined", used_roll=draw)
        return out(False, False, "out_of_range", "beyond learned reach and exploration region")

    # ------------------------------------------------------------------ 锁存 / 读取 / 重新学习
    def save(self) -> bool:
        """原子写 JSON（临时文件+os.replace）。skills 只放已锁定技能；主动模式另把未锁定进度放 in_progress 供续学。无路径返回 False。"""
        path = self.cfg.persist_path
        if path is None:
            return False
        path = Path(path)
        skills: dict[str, Any] = {}
        for name, st in sorted(self._states.items()):
            if not st.locked:
                continue
            skills[name] = {
                "locked": True,
                "reach_x": float(st.reach_x),
                "reach_y_up": (None if st.reach_y_up is None else float(st.reach_y_up)),
                "reach_y_down": (None if st.reach_y_down is None else float(st.reach_y_down)),
                "p90_x": float(st.p90_x if st.p90_x is not None else st.reach_x),
                "p90_y_up": (None if st.p90_y_up is None else float(st.p90_y_up)),
                "p90_y_down": (None if st.p90_y_down is None else float(st.p90_y_down)),
                "total_hits": int(st.total_hits),
                "total_misses": int(st.total_misses),
                "explore_attempts": int(st.explore_attempts),
                "explore_hits": int(st.explore_hits),
                "explore_misses": int(st.explore_misses),
                "probe_attempts": int(st.probe_attempts),
                "probe_hits": int(st.probe_hits),
                "probe_misses": int(st.probe_misses),
                "probe_low_px": (float(st.probe_low_x) if st.probe_low_x is not None else None),
                "probe_high_px": (float(st.probe_high_x) if st.probe_high_x is not None else None),
                "probe_done": True,
                "locked_at_total_hits": st.locked_at_total_hits,
            }
            if self.cfg.active_probe_enabled:
                # 新主动锁定额外保存冻结的日常竖直门控；reach_y_up/down 仍为原始已证实下界。
                skills[name]["gate_y_up"] = (None if st.gate_y_up is None else float(st.gate_y_up))
                skills[name]["gate_y_down"] = (None if st.gate_y_down is None else float(st.gate_y_down))
        payload: dict[str, Any] = {"version": PERSIST_VERSION, "skills": skills}
        if self.cfg.active_probe_enabled:
            # 主动测距的进行中进度单独放 in_progress：跨多次运行续学，不提前伪装成 locked。
            progress: dict[str, Any] = {}
            for name, st in sorted(self._states.items()):
                if st.locked or (st.total_hits == 0 and st.total_misses == 0):
                    continue
                progress[name] = {
                    "hits": [[float(x), float(dy)] for x, dy in st.hits],
                    "total_hits": int(st.total_hits),
                    "total_misses": int(st.total_misses),
                    "explore_attempts": int(st.explore_attempts),
                    "explore_hits": int(st.explore_hits),
                    "explore_misses": int(st.explore_misses),
                    "stable_anchor": ([float(st.stable_anchor[0]),
                                       (None if st.stable_anchor[1] is None else float(st.stable_anchor[1])),
                                       (None if st.stable_anchor[2] is None else float(st.stable_anchor[2]))]
                                      if st.stable_anchor is not None else None),
                    "proven_up": (None if st.proven_up is None else float(st.proven_up)),
                    "proven_down": (None if st.proven_down is None else float(st.proven_down)),
                    "stable_hits": int(st.stable_hits),
                    "probe_low_x": (float(st.probe_low_x) if st.probe_low_x is not None else None),
                    "probe_high_x": (float(st.probe_high_x) if st.probe_high_x is not None else None),
                    "probe_planned_px": (float(st.probe_planned_px) if st.probe_planned_px is not None else None),
                    "probe_done": bool(st.probe_done),
                    "probe_pending_misses": [float(v) for v in st.probe_pending_misses],
                    "explore_suppressed": bool(st.explore_suppressed),
                    "probe_attempts": int(st.probe_attempts),
                    "probe_hits": int(st.probe_hits),
                    "probe_misses": int(st.probe_misses),
                }
            payload["in_progress"] = progress
        # 唯一临时名避免多个进程/线程互踩；写入失败/替换被瞬时拒绝时返回False而非抛异常中断自动打怪。
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            last_exc: OSError | None = None
            for attempt in range(int(SAVE_REPLACE_ATTEMPTS)):
                try:
                    os.replace(tmp, path)
                    self.last_save_error = None
                    return True
                except OSError as exc:
                    last_exc = exc
                    if attempt + 1 < int(SAVE_REPLACE_ATTEMPTS):
                        time.sleep(float(SAVE_RETRY_BASE_DELAY_SEC) * (2 ** attempt))
            self.last_save_error = f"{type(last_exc).__name__}: {last_exc}"
            return False
        except OSError as exc:
            self.last_save_error = f"{type(exc).__name__}: {exc}"
            return False
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass

    def _load(self) -> None:
        path = Path(self.cfg.persist_path)  # type: ignore[arg-type]
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, ValueError) as exc:
            raise ValueError(f"读取攻击距离锁存文件失败 {path}: {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("skills", {}), dict):
            raise ValueError(f"攻击距离锁存文件格式不正确：{path}")
        for name, raw in payload.get("skills", {}).items():
            if not isinstance(raw, dict) or not raw.get("locked", False):
                continue
            try:
                rx = float(raw["reach_x"])
                if isinstance(raw["reach_x"], bool) or not math.isfinite(rx) or rx < 0.0:
                    raise ValueError("reach_x must be finite non-negative")

                def _locked_axis(field_name: str) -> float | None:
                    value = raw[field_name]           # 新主动锁定可写 null=该竖直方向仍未知；旧文件为数值
                    if value is None:
                        return None
                    if isinstance(value, bool):
                        raise ValueError(f"{field_name} must be number or null")
                    fv = float(value)
                    if not math.isfinite(fv) or fv < 0.0:
                        raise ValueError(f"{field_name} must be finite non-negative")
                    return fv

                ru = _locked_axis("reach_y_up")
                rd = _locked_axis("reach_y_down")
                # 新主动锁定带 gate_y_up/down（锁定时冻结的有效试探带，可显式为null=该方向无门控）。
                # 旧锁定档案没有这两个字段：回退为 raw reach_y_up/down，保持原严格门控且不自动迁移。
                gu = _locked_axis("gate_y_up") if "gate_y_up" in raw else ru
                gd = _locked_axis("gate_y_down") if "gate_y_down" in raw else rd
                p90x_raw = raw.get("p90_x", rx)
                p90x = float(p90x_raw)
                if not math.isfinite(p90x) or p90x < 0.0:
                    raise ValueError("p90_x must be finite non-negative")

                def _p90_axis(field_name: str, legacy_value: float | None) -> float | None:
                    value = raw.get(field_name, legacy_value)
                    if value is None:
                        return None
                    fv = float(value)
                    if not math.isfinite(fv) or fv < 0.0:
                        raise ValueError(f"{field_name} must be finite non-negative or null")
                    return fv

                p90yu = _p90_axis("p90_y_up", ru)
                p90yd = _p90_axis("p90_y_down", rd)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"锁存文件里技能 {name!r} 的三轴数值无效：{exc}") from exc
            st = self._new_state()
            st.locked = True
            st.reach_x, st.reach_y_up, st.reach_y_down = rx, ru, rd
            st.proven_up, st.proven_down = ru, rd
            st.gate_y_up, st.gate_y_down = gu, gd
            st.p90_x, st.p90_y_up, st.p90_y_down = p90x, p90yu, p90yd
            if ru == 0.0 or rd == 0.0:
                zero_axes = [nm for nm, val in (("reach_y_up", ru), ("reach_y_down", rd)) if val == 0.0]
                self.load_warnings.append(
                    f"旧锁定档案技能 {str(name)!r} 的 {'/'.join(zero_axes)}=0 可能是旧版“无样本记0”语义；"
                    "本轮不自动迁移，仍按锁定档案原值使用。如需重新学习竖直范围，请审核后手动 reset_skill 重新校准。"
                )
            st.total_hits = int(raw.get("total_hits", 0))
            st.total_misses = int(raw.get("total_misses", 0))
            st.explore_attempts = int(raw.get("explore_attempts", 0))
            st.explore_hits = int(raw.get("explore_hits", 0))
            st.explore_misses = int(raw.get("explore_misses", 0))
            st.probe_attempts = int(raw.get("probe_attempts", 0))
            st.probe_hits = int(raw.get("probe_hits", 0))
            st.probe_misses = int(raw.get("probe_misses", 0))
            low_raw = raw.get("probe_low_px")
            high_raw = raw.get("probe_high_px")
            st.probe_low_x = float(low_raw) if isinstance(low_raw, (int, float)) and math.isfinite(float(low_raw)) else rx
            st.probe_high_x = float(high_raw) if isinstance(high_raw, (int, float)) and math.isfinite(float(high_raw)) else None
            st.probe_done = True
            st.probe_planned_px = None
            lac = raw.get("locked_at_total_hits")
            st.locked_at_total_hits = int(lac) if lac is not None else None
            st.stable_hits = int(self.cfg.converge_stable_hits)
            self._states[str(name)] = st
        # 恢复主动测距的未锁定进度（若同名技能已锁定，以锁定档案为准）。
        progress_raw = payload.get("in_progress", {})
        if not self.cfg.active_probe_enabled or progress_raw is None:
            return
        if not isinstance(progress_raw, dict):
            raise ValueError(f"攻击距离锁存文件 in_progress 格式不正确：{path}")
        for name, raw in progress_raw.items():
            key = str(name)
            if key in self._states and self._states[key].locked:
                continue
            try:
                if not isinstance(raw, dict):
                    raise ValueError("progress entry must be object")
                hits_raw = raw.get("hits", [])
                if not isinstance(hits_raw, list):
                    raise ValueError("hits must be list")
                st = self._new_state()
                for pair in hits_raw:
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        raise ValueError("hit must be [abs_dx, dy]")
                    hx, hdy = float(pair[0]), float(pair[1])
                    if not (math.isfinite(hx) and math.isfinite(hdy)) or hx < 0.0:
                        raise ValueError("hit values invalid")
                    st.hits.append((hx, hdy))       # deque maxlen 自动只保留最近 hit_window 条
                def _nonneg_int(field_name: str) -> int:
                    v = raw.get(field_name, 0)
                    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                        raise ValueError(f"{field_name} must be non-negative int")
                    return int(v)
                def _opt_float(field_name: str) -> float | None:
                    v = raw.get(field_name)
                    if v is None:
                        return None
                    fv = float(v)
                    if not math.isfinite(fv) or fv < 0.0:
                        raise ValueError(f"{field_name} invalid")
                    return fv
                # 竖直已证实下界：旧版 in_progress 没有这两个字段，直接从已有 hits 按方向重建，绝不把旧0.0当边界。
                # 新版续存值只允许把下界保持/抬高（最早样本滑出窗口也不回退），无法把已有确认命中“缩没”。
                computed_up, computed_down = self._axis_from_hits(st.hits)

                def _saved_proven(field_name: str, computed: float | None) -> float | None:
                    if field_name not in raw or raw[field_name] is None:
                        return computed
                    value = raw[field_name]
                    if isinstance(value, bool):
                        raise ValueError(f"{field_name} invalid")
                    fv = float(value)
                    if not math.isfinite(fv) or fv < 0.0:
                        raise ValueError(f"{field_name} invalid")
                    return fv if computed is None else max(fv, computed)

                st.proven_up = _saved_proven("proven_up", computed_up)
                st.proven_down = _saved_proven("proven_down", computed_down)
                st.total_hits = _nonneg_int("total_hits")
                st.total_misses = _nonneg_int("total_misses")
                st.explore_attempts = _nonneg_int("explore_attempts")
                st.explore_hits = _nonneg_int("explore_hits")
                st.explore_misses = _nonneg_int("explore_misses")
                st.probe_attempts = _nonneg_int("probe_attempts")
                st.probe_hits = _nonneg_int("probe_hits")
                st.probe_misses = _nonneg_int("probe_misses")
                if st.total_hits + st.total_misses == 0 or st.total_hits < len(st.hits):
                    raise ValueError("totals inconsistent with hits")
                anc_raw = raw.get("stable_anchor")
                if anc_raw is not None:
                    if not isinstance(anc_raw, (list, tuple)) or len(anc_raw) != 3:
                        raise ValueError("stable_anchor invalid")
                    # x 必为有限数；y 两轴可为 null（未知），旧版为数值。
                    anc_x = float(anc_raw[0])
                    if isinstance(anc_raw[0], bool) or not math.isfinite(anc_x) or anc_x < 0.0:
                        raise ValueError("stable_anchor invalid")
                    anc_ys: list[float | None] = []
                    for v in anc_raw[1:]:
                        if v is None:
                            anc_ys.append(None)
                            continue
                        if isinstance(v, bool):
                            raise ValueError("stable_anchor invalid")
                        fv = float(v)
                        if not math.isfinite(fv) or fv < 0.0:
                            raise ValueError("stable_anchor invalid")
                        anc_ys.append(fv)
                    st.stable_anchor = (anc_x, anc_ys[0], anc_ys[1])
                sh = raw.get("stable_hits", 0)
                if isinstance(sh, bool) or not isinstance(sh, int) or sh < 0:
                    raise ValueError("stable_hits invalid")
                st.stable_hits = min(int(self.cfg.converge_stable_hits), int(sh))
                st.probe_low_x = _opt_float("probe_low_x")
                st.probe_high_x = _opt_float("probe_high_x")
                st.probe_planned_px = _opt_float("probe_planned_px")
                st.probe_done = bool(raw.get("probe_done", False))
                pend_raw = raw.get("probe_pending_misses", [])
                if not isinstance(pend_raw, list):
                    raise ValueError("probe_pending_misses invalid")
                st.probe_pending_misses = [float(v) for v in pend_raw]
                if not all(math.isfinite(v) and v >= 0.0 for v in st.probe_pending_misses):
                    raise ValueError("probe_pending_misses invalid")
                st.explore_suppressed = bool(raw.get("explore_suppressed", False))
                if st.probe_low_x is None and len(st.hits) >= int(self.cfg.min_hits_for_range):
                    st.probe_low_x = max(abs(x) for x, _dy in st.hits)
                if st.probe_low_x is not None and not st.probe_done and st.probe_planned_px is None:
                    self._refresh_probe_plan(st)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"读取攻击距离锁存文件进行中进度失败 {path} 技能 {name!r}: {exc}") from exc
            self._states[key] = st

    def reset_skill(self, skill: str, *, save: bool = True) -> bool:
        """忘掉某技能的学习/锁定，重新开始校准；如有锁存文件且 save=True 会同步移除。返回之前是否存在。"""
        name = str(skill)
        existed = self._states.pop(name, None) is not None
        if existed:
            self.load_warnings = [w for w in self.load_warnings if f"技能 {name!r} " not in w]
        if existed and save and self.cfg.persist_path is not None and Path(self.cfg.persist_path).is_file():
            self.save()
        return existed
