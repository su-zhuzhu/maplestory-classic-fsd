# -*- coding: utf-8 -*-
"""frame_perf.py —— 结束时分层帧率/耗时统计（纯标准库；不抓屏、不发键、不写盘、不启线程）。

口径：
  * 总循环 FPS = 活跃运行期间相邻处理帧起点形成的有效间隔数 / 累计间隔秒数；前台暂停不计入活跃时间。
  * 单层等效 FPS = 调用次数 / 累计耗时；它是该层平均吞吐，不代表与总循环同时成立。
  * 只保留每层 count/total/min/max，内存 O(层数)，不保存逐帧列表。
  * stage(..., charge=True) 是顶层同步阶段，参与“其他”残差；charge=False 是展示用子层，不重复扣残差。

用法（main 每帧）：
    perf.begin_frame()                 # 处理循环起点；前台等待时 perf.pause()
    with perf.stage("YOLO推理（含前后处理）"):
        ...
结束时：for line in perf.format_report(): log.info(line)
FRAME_PERF_ENABLED=False 时使用 NULL_PROFILER（全部无操作，不测时钟）。
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import math
import time


@dataclass
class StageStat:
    """单层累计；只存常数级聚合值。"""
    name: str
    charge: bool = True
    count: int = 0
    total_sec: float = 0.0
    max_sec: float = 0.0
    min_sec: float = math.inf

    def add(self, seconds: float) -> None:
        dt = max(0.0, float(seconds))
        self.count += 1
        self.total_sec += dt
        if dt > self.max_sec:
            self.max_sec = dt
        if dt < self.min_sec:
            self.min_sec = dt

    @property
    def avg_ms(self) -> float:
        return 0.0 if self.count <= 0 else self.total_sec * 1000.0 / float(self.count)

    @property
    def max_ms(self) -> float:
        return self.max_sec * 1000.0

    @property
    def min_ms(self) -> float:
        return 0.0 if self.count <= 0 else self.min_sec * 1000.0

    @property
    def equivalent_fps(self) -> float | None:
        return self.count / self.total_sec if self.count > 0 and self.total_sec > 0.0 else None


class FrameProfiler:
    """主线程同步阶段墙钟计时 + 活跃循环 FPS；可由确定性假 clock 驱动做离线测试。"""

    def __init__(self, clock=time.perf_counter) -> None:
        self._clock = clock
        self._stats: "OrderedDict[str, StageStat]" = OrderedDict()
        self.frames = 0
        self.intervals = 0
        self.active_sec = 0.0
        self.paused_sec = 0.0
        self._frame_begin: float | None = None
        self._paused_since: float | None = None

    # ------------------------------------------------------------------ 原始时间点
    def _now(self) -> float:
        return float(self._clock())

    @contextmanager
    def stage(self, name: str, *, charge: bool = True):
        """计时一个同步代码块；块内抛异常也累计一次并把异常原样抛回上层。"""
        key = str(name)
        if not key:
            raise ValueError("stage name 不能为空")
        stat = self._stats.get(key)
        if stat is None:
            stat = StageStat(key, bool(charge))
            self._stats[key] = stat
        elif stat.charge != bool(charge):
            raise ValueError(f"阶段 {key!r} 的 charge 分类前后不一致")
        t0 = self._now()
        try:
            yield stat
        finally:
            stat.add(self._now() - t0)

    def stages(self) -> tuple[StageStat, ...]:
        return tuple(self._stats.values())

    def stage_stat(self, name: str) -> StageStat | None:
        return self._stats.get(str(name))

    # ------------------------------------------------------------------ 帧/暂停生命周期
    def begin_frame(self, now: float | None = None) -> None:
        """每个进入实际处理的循环迭代调用；与上次起点形成活跃间隔。"""
        t = self._now() if now is None else float(now)
        if self._paused_since is not None:
            self.paused_sec += max(0.0, t - self._paused_since)
            self._paused_since = None
        if self._frame_begin is not None:
            dt = t - self._frame_begin
            if dt > 0.0:
                self.active_sec += dt
                self.intervals += 1
        self._frame_begin = t
        self.frames += 1

    def pause(self, now: float | None = None) -> None:
        """进入前台等待：清掉上次帧起点，暂停期间的钟差只进 paused_sec。"""
        t = self._now() if now is None else float(now)
        if self._paused_since is None:
            self._paused_since = t
        self._frame_begin = None

    @property
    def loop_fps(self) -> float | None:
        return self.intervals / self.active_sec if self.intervals > 0 and self.active_sec > 0.0 else None

    @property
    def avg_period_ms(self) -> float | None:
        fps = self.loop_fps
        return None if fps is None else 1000.0 / fps

    @property
    def has_data(self) -> bool:
        return self.frames > 0 or any(st.count > 0 for st in self._stats.values())

    # ------------------------------------------------------------------ 汇报
    def report(self) -> dict:
        """结构化统计（测试/上层摘要用）；纯只读。"""
        fps = self.loop_fps
        stages: list[dict] = []
        charged_total = 0.0
        for st in self._stats.values():
            if st.count <= 0:
                continue
            if st.charge:
                charged_total += st.total_sec
            eq = st.equivalent_fps
            stages.append({
                "name": st.name, "charge": st.charge, "count": st.count,
                "total_sec": st.total_sec, "avg_ms": st.avg_ms, "max_ms": st.max_ms, "min_ms": st.min_ms,
                "equivalent_fps": eq,
                "active_pct": (st.total_sec / self.active_sec * 100.0) if self.active_sec > 0.0 else None,
            })
        raw_residual = self.active_sec - charged_total
        clamped = raw_residual < 0.0
        residual = max(0.0, raw_residual)
        residual_avg_ms = (residual * 1000.0 / float(self.intervals)) if self.intervals > 0 else None
        return {
            "frames": self.frames, "intervals": self.intervals,
            "active_sec": self.active_sec, "paused_sec": self.paused_sec,
            "loop_fps": fps, "avg_period_ms": self.avg_period_ms,
            "stages": stages, "residual_sec": residual, "residual_clamped": clamped,
            "residual_avg_ms": residual_avg_ms,
            "residual_active_pct": (residual / self.active_sec * 100.0) if self.active_sec > 0.0 else None,
        }

    def format_report(self, title: str = "性能摘要") -> list[str]:
        """多行中文汇报；没有任何样本时返回空列表，调用方无需特判。"""
        if not self.has_data:
            return []
        r = self.report()
        if r["loop_fps"] is None:
            head = (f"{title}：统计帧次={r['frames']} 有效间隔={r['intervals']} 活跃计时={r['active_sec']:.2f}s "
                    f"总循环FPS=n/a 平均周期=n/a 前台暂停={r['paused_sec']:.2f}s（不计入）")
        else:
            head = (f"{title}：统计帧次={r['frames']} 有效间隔={r['intervals']} 活跃计时={r['active_sec']:.2f}s "
                    f"总循环FPS={r['loop_fps']:.2f} 平均周期={r['avg_period_ms']:.2f}ms "
                    f"前台暂停={r['paused_sec']:.2f}s（不计入）")
        lines = [head]
        for st in r["stages"]:
            eq = "n/a" if st["equivalent_fps"] is None else f"{st['equivalent_fps']:.1f}"
            pct = "n/a" if st["active_pct"] is None else f"{st['active_pct']:.1f}%"
            tag = "[子层] " if not st["charge"] else ""
            lines.append(
                f"  {tag}{st['name']}: 调用={st['count']} 平均={st['avg_ms']:.2f}ms 最大={st['max_ms']:.2f}ms "
                f"等效FPS={eq} 占活跃={pct}"
            )
        if r["frames"] > 0 or r["stages"]:
            avg_txt = "n/a" if r["residual_avg_ms"] is None else f"{r['residual_avg_ms']:.2f}ms/帧"
            pct_txt = "n/a" if r["residual_active_pct"] is None else f"{r['residual_active_pct']:.1f}%"
            approx = "（顶层阶段计时略超活跃区间，残差已钳为0，近似）" if r["residual_clamped"] else ""
            lines.append(f"  其他（调度/日志/未计时，按顶层残差）: 平均={avg_txt} 占活跃={pct_txt}{approx}")
        lines.append("  口径：总循环FPS=有效间隔数/活跃秒；单层等效FPS=调用次数/累计耗时；抓帧含等待新帧；异步键盘回放不是逐帧层，不计入。")
        return lines


class NullProfiler:
    """FRAME_PERF_ENABLED=False 时的无操作替身：不读时钟、不分配统计。"""

    frames = 0
    intervals = 0
    active_sec = 0.0
    paused_sec = 0.0
    loop_fps = None
    avg_period_ms = None
    has_data = False

    def stage(self, name: str, *, charge: bool = True):
        return nullcontext()

    def stages(self):
        return ()

    def stage_stat(self, name: str):
        return None

    def begin_frame(self, now: float | None = None) -> None:
        return None

    def pause(self, now: float | None = None) -> None:
        return None

    def report(self) -> dict:
        return {"frames": 0, "intervals": 0, "active_sec": 0.0, "paused_sec": 0.0, "loop_fps": None,
                "avg_period_ms": None, "stages": [], "residual_sec": 0.0, "residual_clamped": False,
                "residual_avg_ms": None, "residual_active_pct": None}

    def format_report(self, title: str = "性能摘要") -> list[str]:
        return []


NULL_PROFILER = NullProfiler()


__all__ = ["StageStat", "FrameProfiler", "NullProfiler", "NULL_PROFILER"]
