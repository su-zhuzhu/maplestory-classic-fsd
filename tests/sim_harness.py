# -*- coding: utf-8 -*-
"""离线仿真底座：假时钟 + 假键盘 + 把 Navigator 的 KeyTimeline 还原成真实按键状态。

不抓屏、不加载模型、不调用 SendInput。只用于测试 scripts/navigator.py 的闭环与“零残留按键”。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import navigator as nv  # noqa: E402
from reactive_combat import MonsterTrack  # noqa: E402
from humanlike_control import DIR_LEFT, DIR_RIGHT  # noqa: E402

# 常用类型转出，测试只写 from sim_harness import ...
NavigatorConfig = nv.NavigatorConfig
Observation = nv.Observation
Platform = nv.Platform
Rope = nv.Rope
MapData = nv.MapData
WorldPos = nv.WorldPos


def synthetic_config(**overrides):
    """合成物理体把 1 虚拟单位当作 1 屏幕像素：显式令 px_per_mm=1 并还原像素量级阈值。
    真实地图标定（15.73/14.08 px/mm、最近平台绳附着）由使用 nv.Navigator + 默认配置的测试覆盖。"""
    values = dict(
        px_per_mm_x=1.0, px_per_mm_y=1.0,
        same_platform_y_tol_mm=40.0, platform_end_tol_mm=6.0, scan_stall_min_progress_mm=2.0,
        monster_platform_x_margin_mm=24.0, rope_attach_tol_mm=30.0, rope_attach_x_margin_mm=24.0,
        platform_land_y_tol_mm=24.0, platform_land_x_margin_mm=24.0, drop_point_tol_mm=6.0,
        climb_down_target_tol_mm=12.0,
    )
    values.update(overrides)
    return NavigatorConfig(**values)


def Navigator(*args, **kwargs):
    if kwargs.get("config") is None:
        kwargs["config"] = synthetic_config()
    return nv.Navigator(*args, **kwargs)


@dataclass
class KeyEvent:
    t: float
    key: str
    down: bool
    kind: str
    token: int
    why: str = ""


@dataclass
class ActiveCommand:
    cmd: nv.NavCommand
    start: float
    pending: list[tuple[float, float, str, bool]] = field(default_factory=list)
    down_keys: set[str] = field(default_factory=set)
    finished: bool = False


class SimRuntime:
    """模拟 main 对 Navigator 指令的执行：release 先取消当前动作，command 再启动新动作。"""

    def __init__(self, dt: float = 1.0 / 60.0) -> None:
        self.dt = float(dt)
        self.t = 0.0
        self.active: ActiveCommand | None = None
        self.held: set[str] = set()
        self.events: list[KeyEvent] = []
        self.commands: list[tuple[float, nv.NavCommand]] = []
        self.releases: list[float] = []

    # ------------------------------------------------------------------ 时间线 -> 绝对按键事件
    def _schedule(self, cmd: nv.NavCommand, start: float) -> ActiveCommand:
        holds = list(cmd.timeline.holds)
        if not holds:
            return ActiveCommand(cmd, start, finished=True)
        origin = min(float(h.start) for h in holds)
        pending: list[tuple[float, float, str, bool]] = []
        for h in holds:
            pending.append((start + float(h.start) - origin, float(h.start) - origin, str(h.key), True))
            pending.append((start + float(h.end) - origin, float(h.end) - origin, str(h.key), False))
        # 同一时刻先松后按；同一键重复区间不需要（navigator 不产生重叠同键）
        pending.sort(key=lambda e: (e[0], 0 if not e[3] else 1, e[2]))
        return ActiveCommand(cmd, start, pending)

    def _fire_due(self) -> None:
        now = self.t
        active = self.active
        if active is None:
            return
        while active.pending and active.pending[0][0] <= now + 1e-9:
            _at, offset, key, down = active.pending.pop(0)
            if down:
                self.held.add(key)
                active.down_keys.add(key)
            else:
                self.held.discard(key)
                active.down_keys.discard(key)
            self.events.append(KeyEvent(now, key, down, active.cmd.kind, active.cmd.token, f"offset={offset:.4f}"))
        if not active.pending and not active.down_keys:
            active.finished = True
            if self.active is active:
                self.active = None

    def advance(self, dt: float) -> None:
        self.t = round(self.t + float(dt), 9)
        self._fire_due()

    def _cancel_active(self, why: str) -> None:
        active = self.active
        if active is None:
            return
        for key in sorted(active.down_keys):
            self.held.discard(key)
            self.events.append(KeyEvent(self.t, key, False, active.cmd.kind, active.cmd.token, why))
        active.down_keys.clear()
        active.pending.clear()
        active.finished = True
        self.active = None

    @property
    def active_token(self) -> int | None:
        return self.active.cmd.token if self.active is not None else None

    @property
    def active_kind(self) -> str | None:
        return self.active.cmd.kind if self.active is not None else None

    def apply(self, step: nv.NavStep) -> None:
        if step.release:
            self.releases.append(self.t)
            self._cancel_active("nav_release")
        if step.command is not None:
            if self.active is not None:
                self._cancel_active("superseded")
            active = self._schedule(step.command, self.t)
            self.active = active
            self.commands.append((self.t, step.command))
            self._fire_due()

    def shutdown(self) -> None:
        self._cancel_active("shutdown")


def make_track(tid: int, cx: float, cy: float, w: float = 60.0, h: float = 60.0, *, now: float = 0.0,
               observed: bool = True, hits: int = 8, age: float = 1.0) -> MonsterTrack:
    """构造已确认的 observed 怪物轨迹（中心 cx,cy；底边 y2=cy+h/2）。"""
    return MonsterTrack(track_id=int(tid), x1=cx - w / 2.0, y1=cy - h / 2.0, x2=cx + w / 2.0, y2=cy + h / 2.0,
                        last_seen=now, observed=observed, conf=0.9, hits=hits, det_index=0, first_seen=now - age)


@dataclass(frozen=True)
class RopeBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0


def rope_box(center_x: float, width: float, top: float = 100.0, bottom: float = 500.0) -> RopeBox:
    return RopeBox(center_x - width / 2.0, top, center_x + width / 2.0, bottom)


class FakeLearner:
    """只实现 Navigator 用到的 decide_attack，返回可控 AttackDecision 形状。"""

    def __init__(self, reach_x: float = 100.0, ready: bool = True) -> None:
        self.reach_x = float(reach_x)
        self.ready = bool(ready)
        self.calls: list[tuple[str, float, float, float]] = []

    def decide_attack(self, skill: str, abs_dx: float, dy: float, now: float = 0.0):
        from types import SimpleNamespace
        self.calls.append((skill, float(abs_dx), float(dy), float(now)))
        attack = bool(self.ready and abs_dx <= self.reach_x)
        if self.ready:
            mode = "normal" if attack else "approach"
        else:
            mode = "collect"
        return SimpleNamespace(
            estimate=SimpleNamespace(ready=self.ready),
            mode=mode,
            attack=bool(attack) if self.ready else True,   # 未 ready 的 collect 由 Navigator 用临时交战距离120决定是否出招
            exploratory=False, probe=False, reason=mode,
        )


class Sim:
    """把一步跑成 tick：推进时钟 -> 键盘事件生效 -> 物理体更新 -> Navigator 观测/决策 -> 执行指令。"""

    def __init__(self, nav: nv.Navigator, body, dt: float = 1.0 / 60.0) -> None:
        self.nav = nav
        self.body = body
        self.dt = float(dt)
        self.rt = SimRuntime(self.dt)
        self.steps: list[tuple[float, nv.NavStep]] = []
        self.log: list[str] = []

    def tick(self) -> nv.NavStep:
        self.rt.advance(self.dt)
        self.body.update(self.rt.dt if self.rt.t > 0 else 0.0, self.rt, self.rt.t)
        obs = self.body.observe(self.rt.t, self.rt.active_token)
        step = self.nav.update(obs)
        self.steps.append((self.rt.t, step))
        self.log.extend(step.events)
        self.rt.apply(step)
        return step

    def run(self, ticks: int) -> None:
        for _ in range(int(ticks)):
            self.tick()
