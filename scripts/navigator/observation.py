# -*- coding: utf-8 -*-
"""导航输入/输出契约（无持久 track_id、无注意力框、无历史轨迹；仅短时遮挡目标记忆使用本次运行内的瞬态 id）。

Observation.monsters 只需是当前帧真实检测框序列（含 x1/y1/x2/y2，可选 conf）；每帧都是全新的瞬态候选。
Decision 是降频决策层输出：intent + target_platform_id（唯一持久目标键）+ 瞬态 direction 提示。
NavCommand 是执行层交给键盘执行器的按键时间线。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from humanlike_control import KeyTimeline

from .world import WorldPos


@dataclass(frozen=True)
class Observation:
    """main 每帧喂给 Navigator 的只读观测；active_token 是执行器当前真正在播放的导航动作 token。"""
    now: float
    anchor: tuple[float, float] | None = None
    world: WorldPos | None = None
    monsters: Sequence[Any] = ()
    active_token: int | None = None
    viewport_width: float = 1366.0
    # 仅遮挡目标记忆诊断用：vision 在阈值/NMS 前留下的原始 monster 候选；不参与正式检测/关联/出招
    raw_monster_candidates: Sequence[Any] = ()


@dataclass(frozen=True)
class ScoreItem:
    """单一决策列表里的一项（诊断/日志用）。kind: monster / climb_off / patrol_platform / patrol。"""
    kind: str
    score: float
    target_platform_id: str | None = None
    direction: str | None = None
    dx_px: float | None = None            # 目标脚底 - 玩家脚底（有符号水平）
    dy_px: float | None = None            # 目标脚底 - 玩家脚底（有符号竖直）
    walk_cost: float = 0.0
    p_mean: float | None = None
    p_ucb: float | None = None
    cell: tuple[int, int] | None = None
    reliable: bool = False
    attempts: int = 0
    detail: str = ""
    # 目标怪脚底世界坐标(mm)：仅 debug 路线示意/诊断用；无地图世界坐标时为 None
    target_world_x: float | None = None
    target_world_y: float | None = None
    track_id: int | None = None           # 本次运行内瞬态目标记忆 id（仅诊断/承诺保护，不持久化）


@dataclass(frozen=True)
class Decision:
    """决策层输出。target_platform_id 是唯一持久目标键；direction 仅为瞬态提示。"""
    intent: str
    target_platform_id: str | None
    direction: str | None
    score: float
    reason: str = ""
    decided_at: float = 0.0
    scores: tuple[ScoreItem, ...] = ()
    locked_platform_id: str | None = None
    winner_kind: str = ""
    target_track_id: int | None = None    # 本次承诺赢家怪的瞬态 track_id；非怪物/无记忆时 None
    memory_hold: bool = False             # True=目标被短时遮挡且本拍无可见怪胜出，仅保留原承诺，不对隐身目标出招

    @property
    def key(self) -> tuple[str, str | None]:
        return (str(self.intent), None if self.target_platform_id is None else str(self.target_platform_id))


@dataclass(frozen=True)
class FightIntent:
    """ATTACK 决策交给执行层的出招意图。direction 只是计划提示，main 在 D 真实按下时重新校验/覆盖。"""
    action: str                    # 仅 "attack"
    target_platform_id: str | None
    direction: str
    dx_px: float                   # 计划时相对脚底偏移，仅诊断
    dy_px: float
    score: float = 0.0
    attack_reason: str = ""
    reason: str = ""
    origin_platform_id: str | None = None  # 出招时玩家所在平台（目标平台可能不同=跨平台近距攻击）
    cross_platform: bool = False


@dataclass(frozen=True)
class NavCommand:
    """一次按键动作。timeline 的偏移相对动作启动时刻；continuous=True 由 Navigator 闭环请求释放。"""
    token: int
    kind: str
    keys: tuple[str, ...]
    timeline: KeyTimeline
    continuous: bool = True


@dataclass(frozen=True)
class NavStep:
    """每帧执行层输出：最新承诺的 decision + 本帧要播放/释放的键盘命令或出招意图。"""
    decision: Decision | None = None
    command: NavCommand | None = None
    release: bool = False
    fight: FightIntent | None = None
    events: tuple[str, ...] = ()
    phase: str = ""
    intent: str = ""

    @property
    def state(self) -> str:
        return self.intent or (self.decision.intent if self.decision is not None else "")
