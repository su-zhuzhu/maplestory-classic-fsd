# -*- coding: utf-8 -*-
"""config.py —— 项目根目录的运行配置（唯一配置来源）

只保留新栈实际读取的窗口/抓屏/视觉/名字牌锚点/受击证据参数，以及项目标准目录定位。
键名沿用当前模块已经使用的名字，数值与此前实机验证的配置一致；需要调整时只改这一个文件。

约定：
  * 坐标/尺寸默认是游戏客户区像素（客户区 1366×768），ROI 一律为 (左上x, 左上y, 宽, 高)。
  * 标注为 OpenCV HSV 的阈值：色相 H 取 0~179，饱和度 S / 明度 V 取 0~255。
  * 注释说明各参数在当前代码里的实际含义、单位和生效位置；改值前先看对应模块的使用方式。
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent  # 本文件所在目录=项目根目录；其余目录都相对它定位
ASSETS_DIR = PROJECT_ROOT / "assets"          # 运行时静态素材目录（名字牌模板 nameplate.png 等）
DATA_DIR = PROJECT_ROOT / "data"              # 运行期学习/持久化数据（data/maps 地图、学习账本等）
MODELS_DIR = PROJECT_ROOT / "models"          # ONNX 模型目录（视觉模型 models/mc_vision_v3s_fp16.onnx）
SKILLS_DIR = DATA_DIR / "skills"             # 每个技能独立命中率档案：<技能名>.json 与同名 <技能名>.jpg
ROPE_LEARNING_DIR = DATA_DIR / "rope_learning"  # 每张地图独立的爬绳学习档案：<地图名>.json（运行期生成，不改地图JSON）
JUMP_LEARNING_DIR = DATA_DIR / "jump_learning"  # 每张地图独立的跳跃起跳位置学习档案：<地图名>.json（运行期生成，不改地图JSON）

# -----------------------------------------------------------------------------
# 0. 技能键盘绑定（scripts/skill_bindings.py 校验；main / debug / 预览共用）
# -----------------------------------------------------------------------------
# 每项恰为 {"key": 按键名, "skill": 技能名, "ratio": 0..100 整数使用比例}；全部 ratio 之和必须=100。
# ratio=0 表示该绑定本期禁用。当前为单技能阶段：运行时按列表顺序仅使用第一个 ratio>0 的技能；
# 每个技能拥有独立档案 data/skills/<技能名>.json/.jpg，多技能按比例混合出招留待后续。
SKILL_KEY_BINDINGS = [
    {"key": "d", "skill": "魔法双击", "ratio": 100},
]

# -----------------------------------------------------------------------------
# 1. 窗口与屏幕采集（scripts/screen_capture.py；debug/main/record_map 等入口共用）
# -----------------------------------------------------------------------------
WINDOW_TITLE_KEYWORD = "冒险岛怀旧服"    # 游戏窗口标题关键字：ScreenCapturer 按“标题包含该串”查窗口；debug.py 要求标题完全相等
EXPECTED_CLIENT_SIZE = (1366, 768)       # 期望的游戏客户区像素 (宽, 高)；抓屏启动时严格校验，实际不符直接报错
CAPTURE_BACKEND = "auto"                 # 抓屏后端：auto / dxcam / mss；auto 优先 dxcam（DXGI），dxcam 初始化失败时回退 mss
CAPTURE_OUTPUT_INDEX = 0                 # dxcam 使用的显示器输出编号：0=主显示器；多屏时填游戏所在显示器的索引
CAPTURE_FRAME_TIMEOUT_SEC = 0.2          # dxcam 单次 grab 未拿到新帧时，最多继续轮询等待的秒数；超时抛错
CAPTURE_POLL_SEC = 0.0005                # 上述等待新帧期间的轮询间隔（秒）；仅 dxcam 路径使用
CAPTURE_REQUIRE_FOREGROUND = True        # True=每次抓帧前要求游戏窗口在前台（否则等待/报错）；False=不检查前台，允许被遮挡时抓屏（不推荐）
CAPTURE_FOCUS_WAIT_SEC = 5.0             # 抓帧时若游戏不在前台，等待用户点击切回游戏的最长秒数；超时抛错。仅 CAPTURE_REQUIRE_FOREGROUND=True 时生效

# -----------------------------------------------------------------------------
# 2. v3s 单模型推理（models/mc_vision_v3s_fp16.onnx，图内 fp16、对外 float32；阈值由 scripts/vision.py 读取）
# -----------------------------------------------------------------------------
ORT_PROVIDERS = ["DmlExecutionProvider"]  # ONNX Runtime 执行提供者优先级：优先 DirectML GPU，其次 CPU
YOLO_INPUT_SIZE = 640                    # 模型输入为动态尺寸时回退的方形边长；mc_vision_v3s_fp16 固定 [1,3,608,1152]（高608×宽1152），正常从模型输入 shape 读取
INFER_ROI = (0, 0, 1366, 700)            # 送模型的推理活动带 (x, y, 宽, 高)：整宽、顶部 700 行；底部约 68 行不推理
YOLO_CONF_THRESHOLD = 0.50               # monster 类检测框置信度门槛：低于此分的候选丢弃
YOLO_NMS_IOU_THRESHOLD = 0.50            # 同类检测框 NMS 的 IoU 阈值；只在同一类别内抑制
YOLO_MAX_DETECTIONS = 30                 # 每帧 monster 类经阈值过滤/NMS 后最多保留的检测框数量
YOLO_END2END_MAX_ROWS = 1000             # 输出格式判别：输出列为 6 且行数≤此值时按端到端 [N,6] 解析；否则按 [4+类别数,N] 自行过滤+NMS
TARGET_MEMORY_DIAG_ENABLED = True        # 遮挡目标记忆诊断埋点：只额外读取阈值/NMS前的原始 monster 分数写现有日志，不改变正式检测/决策阈值
TARGET_MEMORY_DIAG_MIN_CONF = 0.01       # 诊断原始候选最低分：只用于观察遮挡期是否还有低分框，不参与目标记忆、恢复或出招
FRAME_PERF_ENABLED = True                # 运行结束时输出 [perf] 分层帧率/耗时摘要（仅内存聚合，无逐帧日志/新文件；False=全部无操作旁路）

# -----------------------------------------------------------------------------
# 2b. 名字牌丢失脱困（scripts/anchor_recovery.py；仅生成时间线，由现有键盘执行器异步播放）
# 每轮先随机横向倾向，整轮只做该侧左/右移、该侧左上/右上斜跳与中性纯下跳；下一轮重新随机倾向。
# -----------------------------------------------------------------------------
ANCHOR_RECOVERY_INITIAL_PASSIVE_SEC = 0.8   # 丢失后先静默只被动扩搜的秒数
ANCHOR_RECOVERY_ROUND_ATTEMPTS = 6          # 每轮单动作次数；完成后进入下方长静默
ANCHOR_RECOVERY_GAP_MIN_SEC = 0.8           # 轮内动作完成后静默随机下限（秒）
ANCHOR_RECOVERY_GAP_MAX_SEC = 1.2           # 轮内动作完成后静默随机上限（秒）
ANCHOR_RECOVERY_COOLDOWN_SEC = 8.0          # 一轮6次用完后的长静默秒数（只被动搜索）
ANCHOR_RECOVERY_MOVE_HOLD_MIN_SEC = 0.24    # 左移/右移单次按住方向键随机时长下限（秒；未实机标定起点）
ANCHOR_RECOVERY_MOVE_HOLD_MAX_SEC = 0.55    # 左移/右移单次按住方向键随机时长上限（秒；未实机标定起点）

# -----------------------------------------------------------------------------
# 2c. 平地非精准战斗微循环（scripts/humanlike_control.plan_combat_burst / main；仅 humanize_strength>0）
# 实测锚点见 humanlike_timing.BurstRhythmConfig：约160ms一拍的真实重尾连拍、方向/攻击交叉键重叠、
# 小概率 220–300ms 纯位移。仅当地图已加载、当前在真实且平坦的平台上（不是临时平台/绳上/换层宏/斜坡）启用；
# 该模式不产生 HpBarSampler 单刀命中样本（不写命中率网格），非平地或关闭开关时仍走原精准 play_attack 路径。
# -----------------------------------------------------------------------------
HUMANLIKE_COMBAT_BURST_ENABLED = True    # 总开关；False=完全退回原精准单刀 + AttackRhythm 路径
HUMANLIKE_BURST_FLAT_Y_TOL = 1.0         # 平台折线 y 最大值-最小值 <= 此值(世界坐标px)才算平地；超出视为斜坡，不走连拍

# -----------------------------------------------------------------------------
# 3. 名字牌像素锚点 / 渐进搜索（scripts/nameplate_matcher.py、scripts/progressive_anchor.py）
# -----------------------------------------------------------------------------
PLAYER_CENTER_FALLBACK = (683.0, 434.0)  # 玩家像素锚点兜底位置 (客户区x, y)：名字牌锚点不可用、首帧未锁定或丢失超时(estimate_fallback)时返回
NAMEPLATE_TEMPLATE_PATH = ASSETS_DIR / "nameplate.png"  # 名字牌模板图：须原始像素彩色无损裁剪、勿缩放；缺失/纯色/过小会初始化失败
NAMEPLATE_SEARCH_ROI = (0, 0, 1366, 768) # 首次锁定及跟丢后全局重搜的 ROI (x, y, 宽, 高)；默认覆盖整个客户区
NAMEPLATE_MATCH_THRESHOLD = 0.80         # 归一化相关匹配(TM_CCOEFF_NORMED)阈值：完整模板与底部被遮挡时的顶部部分模板共用同一门槛
NAMEPLATE_TRACK_GATE_PX = 40.0           # 水平跟踪门限（px）：已锁定时只接受中心距上一位置 |dx|≤此值的候选；局部搜索窗半宽=此值+模板宽/2
NAMEPLATE_TRACK_GATE_Y_PX = 80.0         # 垂直跟踪门限（px）：只接受 |dy|≤此值的候选；局部搜索窗半高=此值+模板高/2，也是渐进重定位的基准半径
NAMEPLATE_MAX_CANDIDATES = 8             # 每次模板匹配最多输出的候选峰数量（每个峰周围做非极大值抑制，防止一个名字占满候选）
ATK_RANGE_USE_NAMEPLATE_ANCHOR = True    # True=ProgressiveNameplateAnchor 自动加载 NameplateMatcher 作为像素锚点；False=不自动加载（无外部注入则锚点不可用）
ATK_RANGE_ANCHOR_OFFSET_X_PX = 0.0       # 输出锚点 x 偏移（px）：输出 x = 名字牌匹配框中心 x + 此偏移
ATK_RANGE_ANCHOR_OFFSET_Y_PX = -28.0     # 输出锚点 y 偏移（px）：输出 y = 名字牌匹配框上边 y1 + 此偏移（-28 即相对框顶向上 28px）
ATK_RANGE_ANCHOR_STALE_SEC = 0.75        # 匹配丢失后的宽限秒数：不超过此值时沿用最后真实位置(source=last_pixel)，超过则退回兜底位置(estimate_fallback)

# ---- 名字牌初始化（仅 scripts/init.py 独立进程使用；全部为未实机标定的保守起点）----
# main.py/debug.py 只检查模板是否可用：缺失/损坏直接报错退出，绝不在正常游玩进程里自动识取或发校准探针。
# 换角色/名字牌边框后旧模板仍可读但匹配不上时，运行 python scripts/init.py --force 重新识取（成功后才备份并替换）。
NAMEPLATE_ACQUIRE_MAX_SECONDS = 180.0    # init.py 单次识取上限；超时不写模板，旧模板保持原样
NAMEPLATE_ACQUIRE_VALIDATION_THRESHOLD = 0.86  # 学到的 crop 在独立留出帧上用生产 NCC 的每帧最低门槛（高于正式匹配0.80留余量）
NAMEPLATE_ACQUIRE_VALIDATION_MIN_SCORE = 0.82  # 留出帧最低分下限（逐帧仍需满足 validation_threshold）
NAMEPLATE_ACQUIRE_BACKUP = True          # 替换旧模板前保留 assets/nameplate.previous.png 一份备份

# -----------------------------------------------------------------------------
# 4. debug.py 绘制
# -----------------------------------------------------------------------------
DRAW_BOX_THICKNESS = 2                   # debug 只读叠加层线宽（px）：supervision 普通怪物圆角框、手绘玩家框使用

# -----------------------------------------------------------------------------
# 5. 只读受击证据 HitFeedbackDetector（scripts/hit_feedback.py；main 命中确认 / debug 人工复核）
# -----------------------------------------------------------------------------
# ---- 总开关、证据资格与搜索范围 ----
COMBAT_HIT_FEEDBACK_ENABLED = True       # 受击证据总开关：False 时 detect() 直接返回空证据，不搜索血条也不看数字
COMBAT_NUMBER_REQUIRES_NO_OTHER_PLAYERS = True  # True 时仅当画面内 other_player_count==0 才允许数字飘字证据(numbers_allowed)；血条证据不受此项影响
MONSTER_HPBAR_SEARCH_DISTANCE_FACTOR = 1.5      # 血条搜索半径 = 当前最大攻击距离 × 此系数（px）：只检查距玩家像素锚点此欧氏距离内的真实(非预测)怪框；缺锚点/射程/距离≤0 时不搜、不退回全屏
# ---- 由怪物框推导头顶搜索 ROI 的几何参数 ----
MONSTER_OVERHEAD_PAD_X_RATIO = 0.35      # 头顶 ROI 左右外扩比例：每侧外扩 = 怪物检测框宽 × 此比例（px）
MONSTER_OVERHEAD_HEIGHT_PX = 96.0        # 头顶 ROI 的高度（px）：从 ROI 下沿向上取这么多行作为搜血条的裁剪区
MONSTER_HPBAR_ABOVE_GAP_PX = 1.0         # 头顶 ROI 下沿与怪物框顶边的间隙（px）：ROI 下沿 = 怪物框上边 y_top - 此值

# ---- 完整血条严格匹配：灰白矩形外框 + 近黑内槽（绿色填充可选；满绿/残绿/空血都算受击） ----
MONSTER_HPBAR_FRAME_MIN_WIDTH_PX = 28    # 血条外框允许的最小宽度（px）：完整连续底边像素长度须落在此范围内
MONSTER_HPBAR_FRAME_MAX_WIDTH_PX = 112   # 血条外框允许的最大宽度（px）；模糊兜底的宽/高/位置也复用此上限
MONSTER_HPBAR_FRAME_MIN_HEIGHT_PX = 5    # 血条外框允许的最小高度（px）：左侧连续竖边像素数须落在此范围内
MONSTER_HPBAR_FRAME_MAX_HEIGHT_PX = 16   # 血条外框允许的最大高度（px）
MONSTER_HPBAR_BORDER_MIN_VAL = 180       # 灰白边框像素判定：RGB 三通道最小值 ≥ 此值（足够亮）
MONSTER_HPBAR_BORDER_MAX_CHROMA = 28     # 灰白边框像素判定：RGB 三通道 max-min ≤ 此值（低彩度，排除彩色块）
MONSTER_HPBAR_BORDER_MIN_RIGHT_COVERAGE = 0.4  # 外框右侧竖边（含角）灰白像素最低覆盖率：伤害数字可能遮住右上角，允许仅部分可见
MONSTER_HPBAR_BORDER_MIN_TOP_COVERAGE = 0.3    # 外框顶边灰白像素最低覆盖率：顶边右侧可能被伤害数字遮挡，允许仅部分可见
MONSTER_HPBAR_INTERIOR_MAX_VAL = 24      # 内槽近黑底像素判定：RGB 三通道最大值 ≤ 此值
MONSTER_HPBAR_INTERIOR_MIN_DARK_OR_GREEN_RATIO = 0.82  # 内槽(去掉外框)中“近黑底 或 亮绿填充”像素占比下限：满绿/残绿/空血都通过，灰底空心框/红填充框被拒
MONSTER_HPBAR_GREEN_HUE_RANGES = ((42, 75),)   # 绿色填充的 OpenCV HSV 色相 H 闭区间列表（0~179）：默认 42≤H≤75
MONSTER_HPBAR_GREEN_MIN_SAT = 170        # 绿色填充的 HSV 饱和度 S 下限（0~255）
MONSTER_HPBAR_GREEN_MIN_VAL = 160        # 绿色填充的 HSV 明度 V 下限（0~255）；只用来量取可见 fill_*，绿填充为空(空血)时外框仍有效

# ---- 被遮挡/残缺条模糊兜底：仅严格规则一条完整条都没找到时启用；不降低内槽纯度，只认仍可见的真实证据 ----
MONSTER_HPBAR_FUZZY_ENABLED = True       # 是否启用残缺模糊兜底：False 时严格匹配找不到就直接当没有血条
MONSTER_HPBAR_FUZZY_MIN_WIDTH_PX = 12    # 残缺估计框最小宽度下限（px）：最终候选校验取 max(此值, 完整框最小宽//2)=14px，避免把几个像素误认成条
MONSTER_HPBAR_FUZZY_MIN_ASPECT = 1.25    # 残缺估计框最小宽高比 w/h：低于此值视为横条而非血条
MONSTER_HPBAR_FUZZY_BORDER_GAP_PX = 2    # 从灰白边框掩码提取可见线段时允许桥接的最大缺口（px）：相邻可见像素之间缺失的像素数≤此值就合并为同一段（抗锯齿/遮挡造成的碎裂）
MONSTER_HPBAR_FUZZY_SIDE_MIN_COVERAGE = 0.3    # 单边强可见门限：顶/底/左/右任一条边灰白像素覆盖率≥此值才算一条“强边”
MONSTER_HPBAR_FUZZY_MIN_TWO_SIDES_COVERAGE = 1.25  # 残缺框至少要有 2 条强边，且覆盖率最高的两条边覆盖率之和≥此值，否则不成立

# ---- 数字伤害飘字证据（实验性分支，当前默认不启用，不参与生产命中确认） ----
MONSTER_DAMAGE_NUMBER_ENABLED = False    # 数字飘字总开关：False 时 _has_damage_number() 立即返回 False，生产只用血条证据
MONSTER_DAMAGE_HUE_RANGES = ((3, 38), (170, 179))  # 暖色/红色飘字前景的 OpenCV HSV 色相 H 闭区间（0~179）：两段覆盖暖色与红色跨界
MONSTER_DAMAGE_MIN_SAT = 100             # 飘字前景 HSV 饱和度 S 下限（0~255）
MONSTER_DAMAGE_MIN_VAL = 170             # 飘字前景 HSV 明度 V 下限（0~255）
MONSTER_DAMAGE_GLYPH_MIN_W_PX = 1        # 单个候选笔画连通域的最小外接框宽（px）
MONSTER_DAMAGE_GLYPH_MAX_W_PX = 30       # 单个候选笔画连通域的最大外接框宽（px）
MONSTER_DAMAGE_GLYPH_MIN_H_PX = 6        # 单个候选笔画连通域的最小外接框高（px）
MONSTER_DAMAGE_GLYPH_MAX_H_PX = 44       # 单个候选笔画连通域的最大外接框高（px）
MONSTER_DAMAGE_GLYPH_MIN_AREA_PX = 5     # 单个候选笔画连通域的最小像素面积（px²）
MONSTER_DAMAGE_GLYPH_MAX_ASPECT = 2.6    # 候选笔画最大宽高比 w/h：超过则偏横条（如血条），不像竖直数字笔画，剔除
MONSTER_DAMAGE_MIN_GLYPHS = 2            # 至少需要的候选笔画数：总数不足直接判无数字；成组聚类也至少攒够这么多笔画才算一组
MONSTER_DAMAGE_MAX_GLYPH_GAP_PX = 12     # 按 x 排序后相邻笔画框最大水平间隙（px）：当前笔画左边 - 上一笔画右边 > 此值则断开，不再归入同簇
MONSTER_DAMAGE_MAX_CLUSTER_WIDTH_PX = 96 # 单个数字簇最大总宽度（px）：当前笔画右边 - 簇首笔画左边 超过此值即停止扩展
MONSTER_DAMAGE_CLUSTER_MAX_DY_PX = 14    # 同簇笔画中心 y 相对簇首笔画中心 y 的最大垂直偏差（px）：允许飘字彼此略高低不齐

# -----------------------------------------------------------------------------
# 6. 选怪优先级 / 目标防抖（2026-12-22 用户规则）
# -----------------------------------------------------------------------------
# 同层判定：abs(怪物框底边y2 - 玩家脚底y) <= 此容差。玩家脚底 = 名字牌锚点y + PLAYER_FEET_OFFSET_Y_PX。
SAME_LAYER_Y_TOLERANCE = 40.0             # 同层纵向容差（px）：用户建议先设 35~45px；默认取中间 40px
PLAYER_FEET_OFFSET_Y_PX = 22.0            # 名字牌锚点y → 玩家脚底线的纵向偏移（px）；main / debug / navigator 同口径
# 上一帧目标仍存在且仍在同优先级时，新目标必须比它近至少这么多像素才允许切换（防等距怪来回抽搐）。
TARGET_SWITCH_MIN_IMPROVEMENT_PX = 30.0   # 换怪防抖最小改进量（px）：新目标距离须比当前目标近至少 30px 才切换

# -----------------------------------------------------------------------------
# 7. 执行层 navigator.py（三状态闭环 FIGHT_ON_PLATFORM / PATROL / TRANSITION）
# -----------------------------------------------------------------------------
PLATFORM_MAP_PATH = DATA_DIR / "platforms.json"   # 旧版固定路径（main 现默认按小地图地图名加载 data/maps/<地图名>.json；仅保留兼容）
# 全局位置提供器默认 MinimapYellowDotProvider（只读小地图黄点）；其 ROI/HSV/世界标定在 navigator.MinimapCalibration。
# 动作阈值集中在 navigator.NavigatorConfig；本节只放 main 注入的少量接线值。

# -----------------------------------------------------------------------------
# 8. 谎言探测仪停机保护 / 人工接管鸣笛（scripts/lie_detector.py、takeover_alarm.py、main.py）
# -----------------------------------------------------------------------------
# 实机录像离线标定：客户端1366x768；弹窗标题栏模板位于(461,190)，91个可见帧最低相关0.984，全录像非事件帧最高0.433。
LIE_DETECTOR_ENABLED = True               # True=main 抓帧后最先运行保护检测；命中立即锁存停机、松键、循环鸣笛待人工确认
LIE_DETECTOR_TEMPLATE_PATHS = (ASSETS_DIR / "lie_detector" / "title_full_med.png",)
LIE_DETECTOR_SEARCH_ROI = (381, 110, 604, 184)  # 在客户端帧里的搜索窗 (x,y,w,h)：允许标题栏在标定位置附近±80px
LIE_DETECTOR_THRESHOLD = 0.80             # 灰度归一化相关阈值；实测阴性最高0.433/阳性最低0.984，取0.80留足双侧安全余量
LIE_DETECTOR_TEMPLATE_GRAY = True         # True=模板与搜索窗转灰度做 TM_CCOEFF_NORMED，抗亮度/对比度变化
TAKEOVER_ALARM_AUDIO = ASSETS_DIR / "sound1.mp3"  # 用户提供的鸣笛音频，已复制进项目assets（不依赖Downloads）
FFPLAY_PATH = r"C:\Program Files\ffmpeg\bin\ffplay.exe"  # MP3循环播放器；main 启动时预检
TAKEOVER_ALARM_VOLUME = 100               # ffplay 音量0..100
TAKEOVER_ACK_POLL_SEC = 0.03              # 等待人工按F12/控制台回车时的轮询间隔
