# -*- coding: utf-8 -*-
"""导航内核共享常量：五种决策意图、四种物理换层类型、连通图版本与内部哨兵。"""
from __future__ import annotations

# ---- 决策层意图（顶层 Utility 选择结果；执行层据此执行宏动作）----
INTENT_ATTACK = "ATTACK"
INTENT_MOVE = "MOVE_TO"
INTENT_TRANSITION = "TRANSITION"
INTENT_CLIMB_OFF = "CLIMB_OFF"
INTENT_PATROL = "PATROL"
DECISION_INTENTS = (INTENT_ATTACK, INTENT_MOVE, INTENT_TRANSITION, INTENT_CLIMB_OFF, INTENT_PATROL)

# ---- 地图换层类型（静态连通图/执行层宏动作共用）----
JUMP_UP = "JUMP_UP"
DROP_DOWN = "DROP_DOWN"
CLIMB_UP = "CLIMB_UP"
CLIMB_DOWN = "CLIMB_DOWN"
CONNECTIVITY_VERSION = 1

TEMP_PLATFORM_ID = "__temp__"
FULL_SCREEN = "full_screen"
_EPS = 1e-9
