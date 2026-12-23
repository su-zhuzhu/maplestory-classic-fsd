# -*- coding: utf-8 -*-
"""世界坐标数据与全局位置提供器接口。"""
from __future__ import annotations

from dataclasses import dataclass
import math

@dataclass(frozen=True)
class WorldPos:
    """玩家脚底的世界坐标。source 仅用于诊断（minimap_yellow_dot / screen_local / test 等）。"""
    x: float
    y: float
    source: str = ""

    def __post_init__(self) -> None:
        if not (math.isfinite(float(self.x)) and math.isfinite(float(self.y))):
            raise ValueError("WorldPos 必须是有限坐标")
        object.__setattr__(self, "x", float(self.x))
        object.__setattr__(self, "y", float(self.y))


class WorldPositionProvider:
    """全局坐标接口。动作逻辑只依赖 get_world_pos()；返回 None 表示本帧无全局位置。"""
    def get_world_pos(self, frame, now: float) -> WorldPos | None:  # pragma: no cover - 接口
        raise NotImplementedError
