# -*- coding: utf-8 -*-
"""navigator 包 —— 无 track_id 的“单列表 Utility 决策层 + 原频率执行层”导航内核。

对外接口：
    Navigator(map_data, grid=HitRateGrid(...), config=NavigatorConfig(...)) -> update(Observation) -> NavStep
    Observation(now, anchor, world, monsters=当前帧检测框, active_token, viewport_width)；攀爬绳只来自地图 JSON
    NavStep.decision  : Decision(intent, target_platform_id, direction?, score, scores...)
    NavStep.command   : NavCommand(KeyTimeline)；NavStep.fight : FightIntent（仅 ATTACK）
    Decide 层降频（decision_period_sec）+ 滞回；执行层仍是每帧闭环。

分层：
    constants/config               常量与未标定配置
    map_data/connectivity          地图数据、JSON 解析、离线连通图
    world/minimap                  WorldPos、小地图黄点位置提供器（感知适配器）
    observation                    Observation/Decision/NavCommand/NavStep 契约（无 ID）
    routing.py                     TravelPlanner：从当前帧算到目标平台的可到达代价/下一跳
    utility.py                     UtilityDecider：单一列表打分、平台锁、UCB、降频滞回
    execution.py                   NavigationExecutor：移动/巡逻/跳/落/爬绳物理闭环
    route_preview.py               只读路线示意（debug 用；世界坐标折线，不参与决策/执行）
    core.py                        Navigator 组装
学习（Beta-Binomial 二维命中率）在顶层 scripts/hit_rate_grid.py；采样在 hp_bar_sampling.py；血条像素检测在 hit_feedback.py。
旧的 track_id 跟踪选怪、注意力框、FIGHT/PATROL/TRANSITION 三状态决策、逐目标命中归因/P90/探针均已删除。
"""

from __future__ import annotations

from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig, KeyTimeline, MotionComposer

from .config import NavigatorConfig
from .connectivity import (
    _static_drop_ranges,
    _static_jump_takeoff_ranges,
    _true_x_intervals,
    compute_platform_connectivity,
)
from .constants import (
    CLIMB_DOWN,
    CLIMB_UP,
    CONNECTIVITY_VERSION,
    DECISION_INTENTS,
    DROP_DOWN,
    FULL_SCREEN,
    INTENT_ATTACK,
    INTENT_CLIMB_OFF,
    INTENT_MOVE,
    INTENT_PATROL,
    INTENT_TRANSITION,
    JUMP_UP,
    TEMP_PLATFORM_ID,
    _EPS,
)
from .core import Navigator
from .execution import NavigationExecutor
from .map_data import (
    MapData,
    Platform,
    Rope,
    _monster_platform,
    _parse_x_ranges,
    load_map,
    canonicalize_map,
    map_data_from_document,
    resolve_rope_attachments,
)
from .minimap import MinimapCalibration, MinimapYellowDotProvider, locate_minimap_roi
from .observation import Decision, FightIntent, NavCommand, NavStep, Observation, ScoreItem
from .route_preview import RoutePreview, RouteSegment, build_patrol_route_preview, build_route_preview, chosen_monster_item, chosen_patrol_item, highest_monster_item
from .rope_learning import RopeLearningData, RopeLearningStore, map_rope_fingerprint, rope_profile_path
from .jump_learning import (
    JUMP_LEARNING_KIND,
    JUMP_LEARNING_VERSION,
    JumpArm,
    JumpArmLearner,
    JumpLearningData,
    JumpLearningStore,
    jump_arm_candidates,
    jump_profile_path,
    map_jump_fingerprint,
)
from .routing import EdgePlan, RoutePlan, TravelPlanner
from .target_memory import OccludedTarget, TargetMemory
from .utility import MonsterCandidate, UtilityDecider, classify_monsters, resolve_attack_direction
from .world import WorldPos, WorldPositionProvider
