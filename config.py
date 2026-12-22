# -*- coding: utf-8 -*-
"""config.py —— 项目根目录的运行配置（唯一配置来源）

只保留新栈实际读取的窗口/抓屏/视觉/名字牌锚点/受击证据参数，以及项目标准目录定位。
键名沿用当前模块已经使用的名字，数值与此前实机验证的配置一致；需要调整时只改这一个文件。
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets"          # 运行时静态素材（名字牌模板等）
DATA_DIR = PROJECT_ROOT / "data"              # 运行期学习/持久化数据
MODELS_DIR = PROJECT_ROOT / "models"          # ONNX 模型

# -----------------------------------------------------------------------------
# 1. 窗口与屏幕采集
# -----------------------------------------------------------------------------
WINDOW_TITLE_KEYWORD = "冒险岛怀旧服"
EXPECTED_CLIENT_SIZE = (1366, 768)
CAPTURE_BACKEND = "auto"                 # auto / dxcam / mss；auto 优先 dxcam，失败回退 mss
CAPTURE_OUTPUT_INDEX = 0                 # 游戏所在显示器编号
CAPTURE_FRAME_TIMEOUT_SEC = 0.2          # 等待 dxcam 新画面的最长时间
CAPTURE_POLL_SEC = 0.0005
CAPTURE_REQUIRE_FOREGROUND = True        # 游戏严格前台时才抓屏
CAPTURE_FOCUS_WAIT_SEC = 5.0

# -----------------------------------------------------------------------------
# 2. v2 单模型推理（models/mc_vision_v2.onnx）
# -----------------------------------------------------------------------------
ORT_PROVIDERS = ["DmlExecutionProvider", "CPUExecutionProvider"]
YOLO_INPUT_SIZE = 640
INFER_ROI = (0, 0, 1366, 700)
YOLO_CONF_THRESHOLD = 0.40
ROPE_CONF_THRESHOLD = 0.35
YOLO_NMS_IOU_THRESHOLD = 0.30
YOLO_MAX_DETECTIONS = 30
ROPE_MAX_DETECTIONS = 10
YOLO_END2END_MAX_ROWS = 1000

# -----------------------------------------------------------------------------
# 3. 名字牌像素锚点 / 渐进搜索
# -----------------------------------------------------------------------------
PLAYER_CENTER_FALLBACK = (683.0, 434.0)
NAMEPLATE_TEMPLATE_PATH = ASSETS_DIR / "nameplate.png"
NAMEPLATE_SEARCH_ROI = (0, 0, 1366, 768)
NAMEPLATE_MATCH_THRESHOLD = 0.80
NAMEPLATE_TRACK_GATE_PX = 40.0
NAMEPLATE_TRACK_GATE_Y_PX = 80.0
NAMEPLATE_MAX_CANDIDATES = 8
ATK_RANGE_USE_NAMEPLATE_ANCHOR = True
ATK_RANGE_ANCHOR_OFFSET_X_PX = 0.0
ATK_RANGE_ANCHOR_OFFSET_Y_PX = -28.0
ATK_RANGE_ANCHOR_STALE_SEC = 0.75

# -----------------------------------------------------------------------------
# 4. debug.py 绘制
# -----------------------------------------------------------------------------
DRAW_BOX_THICKNESS = 2

# -----------------------------------------------------------------------------
# 5. 只读受击证据 HitFeedbackDetector（monster HP 条 / 数字）
# -----------------------------------------------------------------------------
COMBAT_HIT_FEEDBACK_ENABLED = True
COMBAT_NUMBER_REQUIRES_NO_OTHER_PLAYERS = True
MONSTER_HPBAR_SEARCH_DISTANCE_FACTOR = 1.5
MONSTER_OVERHEAD_PAD_X_RATIO = 0.35
MONSTER_OVERHEAD_HEIGHT_PX = 96.0
MONSTER_HPBAR_ABOVE_GAP_PX = 1.0

# HP 条外框 / 内槽严格匹配
MONSTER_HPBAR_FRAME_MIN_WIDTH_PX = 28
MONSTER_HPBAR_FRAME_MAX_WIDTH_PX = 112
MONSTER_HPBAR_FRAME_MIN_HEIGHT_PX = 5
MONSTER_HPBAR_FRAME_MAX_HEIGHT_PX = 16
MONSTER_HPBAR_BORDER_MIN_VAL = 180
MONSTER_HPBAR_BORDER_MAX_CHROMA = 28
MONSTER_HPBAR_BORDER_MIN_RIGHT_COVERAGE = 0.4
MONSTER_HPBAR_BORDER_MIN_TOP_COVERAGE = 0.3
MONSTER_HPBAR_INTERIOR_MAX_VAL = 24
MONSTER_HPBAR_INTERIOR_MIN_DARK_OR_GREEN_RATIO = 0.82
MONSTER_HPBAR_GREEN_HUE_RANGES = ((42, 75),)
MONSTER_HPBAR_GREEN_MIN_SAT = 170
MONSTER_HPBAR_GREEN_MIN_VAL = 160

# 被遮挡/残缺条模糊兜底
MONSTER_HPBAR_FUZZY_ENABLED = True
MONSTER_HPBAR_FUZZY_MIN_WIDTH_PX = 12
MONSTER_HPBAR_FUZZY_MIN_ASPECT = 1.25
MONSTER_HPBAR_FUZZY_BORDER_GAP_PX = 2
MONSTER_HPBAR_FUZZY_SIDE_MIN_COVERAGE = 0.3
MONSTER_HPBAR_FUZZY_MIN_TWO_SIDES_COVERAGE = 1.25

# 数字伤害证据（当前默认不启用，仅保留原阈值供检测器分支使用）
MONSTER_DAMAGE_NUMBER_ENABLED = False
MONSTER_DAMAGE_HUE_RANGES = ((3, 38), (170, 179))
MONSTER_DAMAGE_MIN_SAT = 100
MONSTER_DAMAGE_MIN_VAL = 170
MONSTER_DAMAGE_GLYPH_MIN_W_PX = 1
MONSTER_DAMAGE_GLYPH_MAX_W_PX = 30
MONSTER_DAMAGE_GLYPH_MIN_H_PX = 6
MONSTER_DAMAGE_GLYPH_MAX_H_PX = 44
MONSTER_DAMAGE_GLYPH_MIN_AREA_PX = 5
MONSTER_DAMAGE_GLYPH_MAX_ASPECT = 2.6
MONSTER_DAMAGE_MIN_GLYPHS = 2
MONSTER_DAMAGE_MAX_GLYPH_GAP_PX = 12
MONSTER_DAMAGE_MAX_CLUSTER_WIDTH_PX = 96
MONSTER_DAMAGE_CLUSTER_MAX_DY_PX = 14

# -----------------------------------------------------------------------------
# 6. 选怪优先级 / 目标防抖（2026-12-22 用户规则）
# -----------------------------------------------------------------------------
# 同层判定：abs(怪物框底边y2 - 玩家脚底y) <= 此容差。玩家脚底 = 名字牌锚点y + PLAYER_FEET_OFFSET_Y_PX。
SAME_LAYER_Y_TOLERANCE = 40.0             # 用户建议先设 35~45px；默认取中间 40px
PLAYER_FEET_OFFSET_Y_PX = 22.0            # 名字牌锚点中心→脚底线（main / debug / navigator 同口径）
# 上一帧目标仍存在且仍在同优先级时，新目标必须比它近至少这么多像素才允许切换（防等距怪来回抽搐）。
TARGET_SWITCH_MIN_IMPROVEMENT_PX = 30.0

# -----------------------------------------------------------------------------
# 7. 执行层 navigator.py（三状态闭环 FIGHT_ON_PLATFORM / PATROL / TRANSITION）
# -----------------------------------------------------------------------------
PLATFORM_MAP_PATH = DATA_DIR / "platforms.json"   # 旧版固定路径（main 现默认按小地图地图名加载 data/maps/<地图名>.json；仅保留兼容）
# 全局位置提供器默认 MinimapYellowDotProvider（只读小地图黄点）；其 ROI/HSV/世界标定在 navigator.MinimapCalibration。
# 动作阈值集中在 navigator.NavigatorConfig；本节只放 main 注入的少量接线值。
