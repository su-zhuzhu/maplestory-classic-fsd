# DEV.md — MapleStory Classic FSD 架构与文件地图

> 分析基线：2026-12-27，`master` 的 `aa549aa` + 当前工作区（当时仅 `DEV.md` 为未跟踪文件）。
> 本文按**实际代码**梳理，不按 README 的历史描述推断。静态统计：52 个脚本模块（`scripts/` 33 个 + `scripts/navigator/` 19 个）、根 `config.py`、35 个测试模块；生产脚本约 2.16 万行，测试约 1.26 万行。

## 目录

1. [核心结论](#1-核心结论)
2. [系统全景与主数据流](#2-系统全景与主数据流)
3. [核心契约与坐标/控制口径](#3-核心契约与坐标控制口径)
4. [逻辑分层与逐文件职责](#4-逻辑分层与逐文件职责)
5. [关键闭环：从一帧画面到下一次学习](#5-关键闭环从一帧画面到下一次学习)
6. [分层耦合分析](#6-分层耦合分析)
7. [工程资产、运行数据与测试](#7-工程资产运行数据与测试)
8. [文档漂移、风险与演进建议](#8-文档漂移风险与演进建议)

---

## 1. 核心结论

这是一个**面向 Windows 单机游戏画面的实时闭环控制器**，不是 Web 服务、库或分布式系统。主体由三部分构成：

1. **在线自动驾驶（`main.py`）**：抓取游戏客户区 → 视觉检测怪物、名字牌锚点、小地图黄点、血条 → `Navigator.update()` 做决策与执行状态机 → 键盘时间线经 `SendInput` 发给前台游戏；血条反馈再写回命中率模型。
2. **在线学习**：技能命中率 `HitRateGrid`（二维位置格 Beta-Binomial/UCB，由 `main` 驱动采样与落盘）、爬绳 `rope_learning` 与跳跃 `jump_learning`（由 `Navigator.executor` 内部驱动并落盘）。三类档案互相独立，按技能名或地图名分文件。
3. **离线工具链**：`record_map.py` 只读录制位置/按键轨迹 → `build_map.py` 推断折线平台、攀爬绳、有向连通图 → `data/maps/*.json` 是运行时唯一地图输入；另有名字牌模板初始化、只读调试叠加层、命中率/学习报告渲染。

**架构风格**：入口层“组装根 + 大循环”式过程式编排；`navigator` 包内部是“纯逻辑打分层 + 有状态物理执行器 + 学习策略/档案”的领域内核；外围是可替换的捕获/推理/输入/展示适配器。逻辑分层明显，但**不是严格的分层架构或干净六边形**：存在主循环泛化、执行器上帝类、配置碎片化、展示/持久化反向接入领域、对具体类和私有成员的依赖。详见第 6 节。

**必须记住的当前口径**（旧 README/旧注释常与此冲突）：

- 生产视觉模型是 `models/mc_vision_v3s.onnx`，只解码 `monster`；攀爬绳完全来自地图 JSON 与玩家轨迹，不再由视觉输出 `rope`。
- 决策不是旧的三状态 FIGHT/PATROL/TRANSITION 顶层切换，而是 **Utility 单一候选列表**；执行器内部仍保留宏动作状态机。
- 运行时怪物**没有跨帧持久 `track_id`**；`TargetMemory` 的临时 id 只服务短时遮挡承诺保护与诊断。
- 当前单技能阶段生效绑定由根 `config.SKILL_KEY_BINDINGS` 第一个 `ratio>0` 项决定，现值为 `d / 魔法双击 / 100`；不是旧文档/测试里的 `a / 普通攻击`。

---

## 2. 系统全景与主数据流

### 2.1 在线实时闭环

```mermaid
flowchart LR
    subgraph OS["Windows / 游戏进程（外部）"]
        G["游戏客户区 1366x768"]
        K["真实前台键盘"]
    end

    subgraph SENSE["感知与状态估计"]
        CAP["screen_capture\nScreenCapturer"] --> VIS["vision\nYoloOnnxModel v3s"]
        CAP --> OCR["minimap_name\nRapidOCR"]
        CAP --> LIE["lie_detector\n测谎仪守门"]
        CAP --> HIT["hit_feedback\n血条像素检测"]
        CAP --> NA["nameplate_matcher + progressive_anchor\n角色屏幕锚点"]
        CAP --> MM["navigator.minimap\n黄点 → WorldPos"]
    end

    subgraph BRAIN["navigator 导航内核"]
        OBS["Observation"] --> CORE["core.Navigator\n降频决策 + 每帧执行"]
        MAP["map_data\nMapData/Platform/Rope"] --> ROUTE["routing.TravelPlanner\nDijkstra 下一跳/代价"]
        ROUTE --> DEC["utility.UtilityDecider\n单列表打分 + 滞回"]
        GRID["hit_rate_grid\nBeta-Binomial/UCB"] --> DEC
        MEM["target_memory\n仅遮挡保护"] --> DEC
        DEC -->|"Decision"| EXE["execution.NavigationExecutor\n原频率宏动作闭环"]
        ROUTE --> EXE
        EXE --> STEP["NavStep\nNavCommand / FightIntent / release"]
    end

    subgraph ACT["执行与安全"]
        HLC["humanlike_control + humanlike_timing\nKeyTimeline/MotionComposer/AttackRhythm"] --> KEX["keyboard_executor\n调度/前台/F12/焦停松键"]
        KEX --> WIN["win32_input\nSendInput 扫描码"]
    end

    subgraph LEARN["反馈学习"]
        SAMP["hp_bar_sampling.HpBarSampler"] --> GRID
        GRID -.->|"save JSON/JPG/HTML"| FILESKILL["data/skills/*"]
        EXE -.->|"rope/jump store"| FILERJ["data/rope_learning/*\ndata/jump_learning/*"]
    end

    G --> CAP
    VIS -->|"当前帧 Detection"| CORE
    OCR -->|"地图名 → data/maps/*.json"| MAP
    NA -->|"anchor + world"| CORE
    MM --> OBS
    LIE -->|"命中 → 锁存停机"| KEX
    HIT --> SAMP
    CORE --> STEP
    STEP -->|"NavCommand.timeline"| KEX
    STEP -->|"FightIntent.attack"| KEX
    KEX -->|"技能键真实 down 回调"| SAMP
    KEX --> WIN --> K
```

`main.py` 是唯一把这些具体实现接在一起的地方；`navigator` 不导入抓屏、ONNX、OpenCV 怪物推理、Win32 键盘或血条像素模块。`keyboard_executor` 不知道导航/怪物/地图，只播放按键时间线与专门的攻击脉冲。

### 2.2 离线地图与实验数据链

```mermaid
flowchart LR
    A["record_map.py\n只读抓帧/名字牌/黄点/pynput 键态"] -->|"追加 data/recordings/<图>.jsonl"| B["build_map.py\n帧动作分类 → GROUND 拟合平台 → 观测绳/跳 → 连通图"]
    T["map_preview_template.html\n__MAP_TITLE__ / __MAP_DATA__"] --> B
    B --> C["data/maps/<图>.json\nplatforms / ropes / connectivity"]
    B --> D["data/maps/<图>_preview.html\n只读审查"]
    A -.->|"同次录制可选子进程"| L["live_map_preview.py\nTk 只读实时预览"]
    L -->|"复用 parse/infer_map"| B
    C --> E["navigator.load_map\n运行时只读；不再现场算图"]
```

`data/v2/sessions/*` 与 `models/gru_run/*` 是工作区中的模仿学习/训练实验资产；当前仓库脚本既不生产也不消费它们，与在线闭环和上述地图链没有代码接线。

---

## 3. 核心契约与坐标/控制口径

### 3.1 输入输出数据类（`scripts/navigator/observation.py`、`world.py`）

| 类型 | 关键字段 | 语义 |
|---|---|---|
| `WorldPos` | `x,y` 有限值；`source` 仅诊断 | 玩家在小地图上的全局坐标。默认 `MinimapCalibration(scale=1, origin=0)` 下就是黄点在客户区的像素；地图 JSON 的 `coord_space="minimap"` 与之对应。业务/注释常把这一单位称 `mm`，`NavigatorConfig.px_per_mm_x/y` 将其换算回客户区像素。`source=minimap_yellow_dot_hold` 是短时沿用值；绳对准等只认可新鲜直接定位。 |
| `Observation` | `now, anchor, world, monsters, active_token, viewport_width, raw_monster_candidates` | `main` 每帧喂入。`anchor` 是名字牌得到的角色屏幕锚点（约在名字牌上沿），脚底为 `anchor_y + feet_offset_y_px`；`monsters` 是当前帧检测框，**无持久身份**；`raw_monster_candidates` 只给遮挡诊断，绝不进入正式候选/出招。 |
| `ScoreItem` | `kind, score, target_platform_id, direction, dx_px, dy_px, walk_cost, p_mean, p_ucb, cell, detail, target_world_x/y, track_id?` | 单一候选列表的一条可解释评分记录。`kind ∈ monster / patrol_platform / climb_off / patrol / monster_unreachable`；用于日志、HUD、路线示意。 |
| `Decision` | `intent, target_platform_id, direction, score, reason, scores, winner_kind, target_track_id?, memory_hold` | 降频决策输出。`(intent, platform_id)` 是承诺键；`direction` 是瞬态提示。`memory_hold=True` 仅保留被遮挡旧承诺，不得据此出招。 |
| `FightIntent` | `action="attack", target_platform_id, direction, dx_px, dy_px, score, origin_platform_id, cross_platform,...` | 仅 `ATTACK` 生成。方向是计划提示，执行层和真正按键前都会用最新快照重新复核/覆盖。 |
| `NavCommand` | `token, kind, keys, timeline: KeyTimeline, continuous` | 一次有编号的导航按键命令；`continue` 表示按住由后续闭环决定松，不是固定时长。`token` 用于命令替换/取消关联。 |
| `NavStep` | `decision, command?, release, fight?, events, phase, intent` | `Navigator.update()` 每帧返回：最新决策 + 本帧要播放/释放的动作 + 结构化事件/执行阶段。 |

### 3.2 五种决策意图与四种物理换层

- `ATTACK`：当前二维命中包络与后验/未知格门槛允许原地出招；目标平台只描述怪站在哪。支持近距跨平台原地打（`cross_platform_attack_enabled=True`）。
- `MOVE_TO`：同真实平台但不够出招条件，持续按住朝向目标的水平键。
- `TRANSITION`：目标平台不同且不能原地打（或探索空平台）；执行器按静态路网逐跳完成 `JUMP_UP / DROP_DOWN / CLIMB_UP / CLIMB_DOWN`，最终目标与“本跳落点”分离，支持多跳。
- `CLIMB_OFF`：仅绳上合法，与其它项同列打分，但挑战当前动作要额外 `climb_off_switch_margin`；执行脱绳跳落并等落地。
- `PATROL`：永远存在的 0 分保底项；有地图时巡逻覆盖当前平台“尚未进入视口/已过期”的区间，看不见的区间才需要走过去，已看全则原地观察；不再是旧文档的两端往返。

### 3.3 频率、反馈与并发

- **顶层决策降频**：默认 `decision_period_sec=0.20s`；切换承诺要领先 `decision_switch_margin` 并持续 `decision_switch_confirm_sec`。`ATTACK` 授权失效立即撤销，不靠滞回续命；同目标从 `TRANSITION` 变为可原地 `ATTACK` 有快速通道。
- **执行不降频**：`NavigationExecutor.step()` 每帧用最新 `Observation` 闭环平台归属、按键保持、跳跃/下落/爬绳落地确认；`main` 以最新命令为准，可取消正在播放的不同 token 导航命令。
- **单一动作所有权**：`main` 的 `job_kind ∈ nav/attack/recovery` 同时只有一个后台播放作业；`latest_snapshot` 与 `aim_state` 在 `threading.Lock` 内更新。技能键真实按下回调发生在键盘播放线程，直接在锁内开启血条采样。
- **出招三重复核**：Utility 资格（命中包络/后验/未知格冷却）→ 执行器用当前帧再生成 `FightIntent` → `keyboard_executor.play_attack` 在技能键真正 down 前调用 `resolve_direction` 用最新完整感知快照再次验证，无合格目标则不按技能键并取消。采样器在真实 down 回调里还做平台/资格/方向校验。
- **安全**：真实键盘执行器要求管理员、严格前台标题+绑定 HWND、F12 轮询、异常/取消/失焦 finally 有限重试松键；`main` 失焦暂停并重置瞬态，退出 finally 关闭执行器并保存进度；测谎仪命中锁存停机、鸣笛、等待人工确认，不自动恢复。

---

## 4. 逻辑分层与逐文件职责

> 这是**逻辑职责分层**，不是目录即分层。典型证据：`navigator/minimap.py` 物理上在导航包内，却是视觉适配器；`connectivity.py` 在包内，却只供离线 `build_map`；`jump_report.py/rope_report.py` 是展示层却被持久化模块导入；`keyboard_recored_logger.py` 是横切观测。一个文件承担多个横切职责时在下表按主职责归档并注明。

| 逻辑层 | 作用 | 主要文件 |
|---|---|---|
| L0 配置/工程基础 | 路径、设备/安全参数、日志、性能、提权、技能绑定 | `config.py`、`logger.py`、`frame_perf.py`、`run_logging.py`、`elevation.py`、`skill_bindings.py` |
| L1 感知与设备输入 | 把屏幕变结构化状态 | `screen_capture.py`、`vision.py`、`nameplate_matcher.py`、`progressive_anchor.py`、`minimap_name.py`、`hit_feedback.py`、`navigator/minimap.py` |
| L2 导航领域内核 | 地图模型、路网、决策、执行、核心契约 | `scripts/navigator/*` 的 `constants/config/observation/world/map_data/connectivity/routing/utility/target_memory/execution/core/__init__` |
| L3 控制时序与安全输出 | 拟人时间线、键盘调度、脱困、停机保护 | `humanlike_timing.py`、`humanlike_control.py`、`keyboard_executor.py`、`win32_input.py`、`anchor_recovery.py`、`lie_detector.py`、`takeover_alarm.py` |
| L4 学习与策略持久化 | 技能命中、爬绳、跳跃；档案/报告 | `hit_rate_grid.py`、`hp_bar_sampling.py`、`hit_rate_preview.py`、`hit_rate_report.py`、`navigator/rope_launch.py`、`rope_learning.py`、`jump_learning.py`、`rope_report.py`、`jump_report.py` |
| L5 只读呈现与观测 | 叠加层、路线、键盘统计 | `debug_overlay.py`、`transparent_overlay.py`、`navigator/route_preview.py`、`keyboard_recored_logger.py` |
| L6 入口、校准与离线工具 | 组装、预览、模板初始化、录制/构模、工具 CLI | `main.py`、`debug.py`、`init.py`、`init_nameplate.py`、`verify_keyboard_executor.py`、`record_map.py`、`build_map.py`、`map_preview_template.html`、`live_map_preview.py` |

### 4.1 L0 配置、基础设施与横切能力

| 文件 | 做什么 | 依赖/边界 |
|---|---|---|
| `config.py`（180 行） | 根目录模块级配置。定义标准目录；技能绑定；窗口标题/客户区/抓屏后端；DirectML/输入 ROI/阈值/NMS；目标遮挡诊断与性能开关；锚点恢复节拍；名字牌模板/阈值/渐进跟踪/初始化；血条与（默认关闭的）伤害数字像素阈值；测谎仪模板/阈值；ffplay 鸣笛。当前 101 个模块级名字，静态扫描 94 个在 `scripts/` 被直接引用。 | 被 17 个生产模块直接 `import config`。它不是唯一配置：`NavigatorConfig`、`HumanlikeConfig/TimingProfile`、`HitRateConfig`、`SamplingConfig`、`BuildConfig`、`AnchorRecoveryConfig`、`MinimapCalibration`、`CausalInitConfig` 等另有领域默认值；`main` 仅把其中少数根值注入。`TARGET_SWITCH_MIN_IMPROVEMENT_PX`、`PLATFORM_MAP_PATH` 等旧规则仍留而未用。 |
| `scripts/skill_bindings.py` | 纯逻辑校验/解析技能按键：`SkillBinding(key, skill, ratio)`；键名、技能名唯一，ratio 为 0..100 整数且总和 100；`active_skill_binding` 取首个启用项；`skill_paths` 把技能名映射到 `data/skills/<技能>.json/.jpg`；校验技能名可安全作 Windows 文件名。 | 只依赖根 `config`（默认参数处）。不写文件、不建模、不发键。被 `main/debug/hit_rate_preview/verify_keyboard_executor` 使用。 |
| `scripts/logger.py` | 自研轻量日志：`[本地日期时间.微秒][DEBUG/INFO/WARN/ERROR][模块] 消息`；线程安全、逐条 flush；可选只给级别/已知参数名上色（交互终端才启用，支持 NO_COLOR/FORCE_COLOR/Windows VT）；`format_log_line` 供 Navigator 预格式化事件，`write_preformatted` 避免重复前缀。 | 纯标准库，无内部依赖；被最多模块依赖的基础设施。`run_logging` 是在 stdout/stderr 外层做文件镜像，不替换本 Logger。 |
| `scripts/run_logging.py` | `RunLogSession`：实际运行 `main._run_logged` 时，在根 `logs/` 独占创建本地 `YYYY-MM-DD_HH-MM-SS.log`（同秒 `_2...`），`_TeeStream` 镜像 stdout/stderr，写 UTF-8 并剥 ANSI，flush；创建/写入失败降级终端，不阻断主流程。 | 仅被 `main` 使用，依赖标准库；`--help` 和 UAC 父进程不创建。 |
| `scripts/frame_perf.py` | 内存内性能统计：`FrameProfiler.stage(name, charge)`、`begin_frame/pause`，结束时打印总活跃循环 FPS、各层 count/avg/min/max/等效 FPS、未计量的残差“其他”；`NullProfiler` 在 `FRAME_PERF_ENABLED=False` 时无操作。 | 纯标准库、O(层数) 内存；`main` 顶层计时，`Navigator` 用 `charge=False` 只读展示决策/遮挡/执行子阶段，`main` 注入，未注入时行为不变。 |
| `scripts/elevation.py` | `relaunch_elevated(script, args)`：ShellExecuteW `runas` 用当前解释器重开管理员控制台，追加 `--pause-on-exit`，返回成功/错误文本，不抛异常。 | 被 `main/debug/record_map/init_nameplate/verify_keyboard_executor` 复用；只提权，不发键。 |

### 4.2 L1 感知与设备输入适配器

| 文件 | 做什么 | 依赖/边界 |
|---|---|---|
| `scripts/screen_capture.py` | `ScreenCapturer`：Win32 找窗口/客户区、DPI 感知、前台等待；`auto` 优先 dxcam（DXGI Desktop Duplication），初始化失败回退 mss；返回客户区 BGR `uint8` 约 1366×768；`close` 释放。 | 依赖 `config/logger`、dxcam/mss/numpy/ctypes；`main/debug/record_map` 和 `init_nameplate` 使用。只读屏幕，不导入推理或导航。 |
| `scripts/vision.py` | `YoloOnnxModel`：固定生产模型 `MODEL_PATH=models/mc_vision_v3s.onnx`；运行时从 ONNX 读输入尺寸（v3s 为高 608×宽 1152），按 `INFER_ROI=(0,0,1366,700)` 裁剪、letterbox、DirectML 推理、阈值 0.5、解码、按类 NMS/上限 30、映射回客户区坐标；兼容普通 `[1,4+C,N]` 与端到端 `[1,N,6]` 输出；只输出 `monster`。`Detection(cls_name,conf,x1,y1,x2,y2)`；`detect_with_raw` 同一次推理额外给 `RawMonsterCandidate` 仅诊断。 | 依赖 `config/logger`、cv2/numpy/onnxruntime，不抓屏、不画图、不发键。`main/debug` 共用；`debug_overlay` 只借用 `Detection` 类型。 |
| `scripts/nameplate_matcher.py` | `NameplateMatcher`：读取生产名字牌模板 `assets/nameplate.png`；Sobel 梯度/相关匹配模板，完整块 0.80；底部被环境遮挡时用仍可见的顶部行（覆盖 80/60/50/40%，至少 3 行）同一阈值模糊匹配并还原完整框。首次全局取最高，之后以上一位置 gate 局部跟踪；返回 `NameplateCandidate(x1,y1,x2,y2,score,matched_rows,coverage)`。 | 依赖 `config`、cv2/numpy；被 `progressive_anchor` 使用。只做屏幕像素匹配，不认怪/绳/世界位置。 |
| `scripts/progressive_anchor.py` | `ProgressiveNameplateAnchor`：正常局部跟踪；丢失后先沿用最后位置到 `stale_sec`（默认 0.75s，source=`last_pixel`），同时逐级放大搜索 ROI（base→×1.6→…→全屏）；命中重锁并收回局部。source=`nameplate` 新鲜、`last_pixel` 短暂沿用、`estimate_fallback` 超时兜底；对外提供 searching/stage/relock 等诊断。 | 包装 matcher，依赖根 config。`main` 只把 `nameplate/last_pixel` 当有效锚点；模板缺失/损坏直接启动失败，先运行 `init.py`。不抓屏、不发键。 |
| `scripts/minimap_name.py` | `MinimapNameReader`：RapidOCR 只读小地图标题区，取底部地图名行并规范化；罗马数字后缀 Ⅰ..Ⅻ 统一，检测行尾未识别字形残留时多尺度/灰度/Otsu/锐化 rec-only 投票恢复；`sanitize_map_name` 清文件名非法字符；`resolve_existing_map` 精确匹配，否则仅在唯一前缀匹配时补全尾数字。 | 可选 RapidOCR/cv2，被 `main`（自动选图）与 `record_map/build_map`（命名）使用。OCR 不可用时 `main` 重试 5 次后退化临时平台。 |
| `scripts/hit_feedback.py` | `detect_hp_bars(frame_bgr, boxes)`：对每个当前帧怪框头顶 ROI 做只读像素检测；严格规则找灰白矩形外框 + 近黑暗槽，量亮绿填充；严格全失败才启用残缺模糊兜底（`partial=True`）。返回整帧坐标 `BarBox`（外框、fill_width/height、area）。还留默认关闭的飘字实验 `_has_damage_number`。 | 依赖根 config/logger/cv2/numpy；无状态、无 ID、不归因；`main/debug` 使用。被 `hp_bar_sampling` 的上游，但它本身不导入采样器。直接运行仅打印诊断说明。 |
| `scripts/navigator/minimap.py` | 感知适配器在领域包内。`locate_minimap_roi(frame)` 逐帧按白边/蓝灰分隔线量实际小地图内框（不同地图宽高不同）；`MinimapYellowDotProvider` HSV 生成候选、亮黄核心重塑、面积/圆度/填充/颜色质量评分、按住移动时识别静态黄色装饰黑名单、最大跳转门控、时间连续性择优。`get_world_pos` 经 `MinimapCalibration` 转 `WorldPos`，直接丢失时最多沿用 0.3s 并标 hold。`last_debug` 供录制诊断。 | 实现 `WorldPositionProvider`；依赖 `.world/.constants`，延迟导入 cv2/numpy。被 `main/debug/record_map` 直接用，也由 `navigator/__init__` 导出。这是“感知→领域”的边界反向放进包内的例子。 |

### 4.3 L2 `navigator` 导航领域内核

`scripts/navigator/__init__.py` 是包门面：集中导出 `Navigator`、配置、地图、黄点适配器、决策/执行类型、路线预览、学习 API、connectivity。注意它是**急切导入**：任何 `from navigator import ...` 都会执行 `__init__`，连带加载 core/execution/reports 等整套模块。以下按内部分层说明。

#### 4.3.1 常量、配置、契约

| 文件 | 做什么 | 依赖/耦合 |
|---|---|---|
| `navigator/constants.py` | 五种 `INTENT_*`、四种物理 `JUMP_UP/DROP_DOWN/CLIMB_UP/CLIMB_DOWN`、`CONNECTIVITY_VERSION=1`、`TEMP_PLATFORM_ID="__temp__"`、`FULL_SCREEN`、`_EPS` 等字面量。 | 无依赖，纯常量。 |
| `navigator/config.py` | 冻结 dataclass `NavigatorConfig`，约 100+ 参数及严格校验。分组：像素/mm 标定与脚底偏移；平台/跳跃带/绳附着/落地容差；决策拍、切换滞回、方向最小保持与反向 margin；攻击包络、未知格冷却与探索；平台探索收益/停留/冷却/奖励恢复；群怪奖励权重/封顶；四类换层成本与失败冷却；大量执行层落地、跳跃/下跳、绳扫掠/脉冲对准/抓空重试/顶部脱绳/意外挂绳自救参数；目标记忆 TTL/IoU/速度平滑/诊断带；跳位/抓绳学习探索 epsilon；巡逻覆盖 TTL。`__post_init__` 验证非负、有限、区间/单调性/枚举关系。 | 只标准库。被所有内核子模块读取；根 `config` 的少量值由 `main` 覆盖传入。默认值多为实机迭代中的起点，不能视为通用最优值。 |
| `navigator/observation.py` | 冻结数据契约 `Observation/Decision/ScoreItem/FightIntent/NavCommand/NavStep`，详见第 3 节。 | 依赖 `humanlike_control.KeyTimeline` 与 `.world.WorldPos`；无 I/O。 |
| `navigator/world.py` | `WorldPos` 校验并冻结；`WorldPositionProvider.get_world_pos(frame, now)` 是全局定位端口。 | 只标准库；除黄点外测试/debug 可给任意实现。 |

#### 4.3.2 地图模型与路网

| 文件 | 做什么 | 依赖/耦合 |
|---|---|---|
| `navigator/map_data.py` | 领域模型：`Platform(id,x1,x2,y,points)` 支持平地/折线坡面，`y_at(x)` 线性插值；`Rope(id,x,top_y,bottom_y,attach_top_y/bottom_y,low/high_platform_id)`；`MapData(platforms,ropes,connectivity,platform_aliases,raw_platforms)`。`load_map` 读 `build_map` JSON，空/缺文件得空地图；`map_data_from_document` 严格解析/校验；`resolve_rope_attachments` 确定绳上下端；`_monster_platform` 以世界脚底把怪归属到真实平台；`canonicalize_map` 保守合并被同一长表面完全覆盖的重复碎片，仅在内存保留别名/原始平台，不改 JSON。 | 依赖 `.config/.constants` 和 `humanlike_control.DIR_LEFT/RIGHT`（仅方向字符串）；纯数据/几何，无 cv2。是地图 JSON 与运行时的反序列化边界。 |
| `navigator/connectivity.py` | **离线构模专用**：`compute_platform_connectivity(map_data, cfg, observed_edges)` 生成 `{version,params,edges}`。有向边类型 JUMP_UP/DROP_DOWN/CLIMB_UP/CLIMB_DOWN；绳按附着形成双向 CLIMB（evidence=`observed_traversal`）；跳跃/下跳按几何高度、坡度、落点/遮挡与 `jump_band` 推断（`inferred`）；`build_map` 传入实测跳跃时 `observed_jump` 优先，并裁剪同源同范围的几何推断。 | 被 `build_map` 经包门面调用；**不在实时 planner 中计算**，运行时只消费固化边。导入 humanlike_control 的方向常量、.config/.map_data。 |
| `navigator/routing.py` | `TravelPlanner`：只读 `MapData.connectivity`，建立按平台对的边；同一 `(src,dst,kind)` 有实测边时优先只留实测。`plan(cur, wx, target, now)` 对每条边上：走到绳/下跳点/起跳点的步行距离+基础换层代价+方向/回跳转身惩罚，多步 Dijkstra 得到 `RoutePlan(cost_px, steps=[EdgePlan...])`，`cost` 为标量便捷查询。边选择为具体下一跳计算候选起跳/下跳位置，下跳避开绳列禁带。实例内记忆失败封锁 `mark_blocked/is_blocked` 与绳冷却 `cool_rope/rope_blocked`（带过期秒数）。 | 依赖 `.map_data/.config/.constants` 与 motor 方向常量。被 `UtilityDecider`、`NavigationExecutor`、`route_preview` 共享。图不可达/无世界坐标则无路线。 |

#### 4.3.3 决策与执行

| 文件 | 做什么 | 依赖/耦合 |
|---|---|---|
| `navigator/utility.py` | 单列表 Utility 核心，纯逻辑但直接调用具体 `HitRateGrid`。`classify_monsters` 把当前帧框归属平台并算脚底相对 dx/dy；`MonsterCandidate` 帧内瞬态。`UtilityDecider`：① 每只可见怪取 `grid.estimate(dx,dy)` 的均值/UCB；评分主体 `attack_reward_px * ucb - walk_cost - turn_penalty + movement_trend_bonus + continuity + group_bonus`。② 若在硬包络（abs(dx)≤360、未知格≤240、上方≤100、下方≤80 等）+后验均值≥0.5+未知格冷却满足，则 `ATTACK`；同平台不满足则 `MOVE_TO`；异平台不满足则查路网，`walk=route.cost+落点后走到怪的步行`，意图 `TRANSITION`。③ 每平台额外可见怪按 `(0.5,0.25,0.125)` 递减奖励、300px 封顶，只加成跨平台以偏好群怪/跨层，不重复计最佳怪。④ 探索项 `patrol_platform`：未访问/未完成给更高值，已有效访问在离场冷却后线性恢复，探索路程成本打折，不打折怪物成本；在真实平台新鲜接地累计停留≥阈值才算 completed；已覆盖平台（有可见怪）不加探索分。⑤ 绳上加入 `climb_off`；总有 `patrol` 保底。⑥ 同平台 MOVE 反向有最小保持时间+反向 margin 的方向滞回；⑦ 换 `(intent,platform)` 要 margin+confirm，ATTACK 授权不符立即撤销，同目标跨台可打快速化；绳上离绳挑战有额外高门槛。⑧ `observe_presence/observe_absence` 记探索停留；`invalidate_commitment` 保留学习/访问/冷却只清瞬态承诺；`preview` 在状态副本上只读跑同一 decide。`resolve_attack_direction` 给执行器/采样按最新帧目标做资格与方向复核，支持严格方向；`execution_attack_eligible` 是不改状态的资格回调。 | 依赖 `HitRateGrid`（非抽象）、`.routing.TravelPlanner`、`.map_data`、`.observation`、humanlike 方向常量。自己不抓屏、不发键、不写盘；被 `core` 组装，也被 `execution` 直接导入复核函数，`main` 直接使用 `classify_monsters/execution_attack_eligible`。 |
| `navigator/target_memory.py` | `TargetMemory`：仅对已经过正式确认门槛的怪框按相对锚点位置/速度/IoU/中心距离关联为短时 `_Track`（运行内临时 id）；消失后最多 `target_memory_ttl_sec=0.8s` 给 `OccludedTarget`。occluded 只让 Utility 在“旧承诺是怪、当前无可见怪胜出”时 `memory_hold`，永不进入候选池/ATTACK/血条采样。同时累计遮挡段 START/END、原始低分候选带分布等诊断，经 `drain_logs/summary` 给 main 的 `target` 日志；reset（锚点丢失/平台重绑/换层失效/退出）清空，全内存。 | 依赖 `.config`，不依赖视觉模型；`core` 调用 update/note_hold/reset，`main` 输出摘要。这是旧 track_id 体系的唯一残留，但只做保护/诊断，不是跟踪选怪器。 |
| `navigator/execution.py`（2704 行，`NavigationExecutor` 105 个方法、约 131 个不同 `self` 属性赋值） | 有状态原频率物理执行器，是项目最重的类。**平台同步**：`_sync_platform` 以新鲜 world 脚底匹配真实平台，粘性保持、另一平台连续确认、短暂失配宽限，不因单帧未知降级 `TEMP_PLATFORM_ID`；无地图时建同脚底高度临时平面。**动作分派** `step`：ATTACK 复核后出 `FightIntent`；MOVE/PATROL 持续按键；TRANSITION 调 planner 取下一跳；CLIMB_OFF 仅绳上合法。**宏闭环**：`JUMP_RUN→JUMP_AIR`（实测边学习起跳臂、滞空/回落/最高点/落台 world 证据、落回源可重试、失败封锁）；`DROP_POSITION→DROP_WAIT_RELEASE→DROP_PAUSE→DROP_AIR`（避绳下跳点）；`CLIMB_UP` 的 `ROPE_ALIGN`（SWEEP 短助跑扫掠或 INPLACE 原地偏移）、`GRAB`（world_y 推进确认、抓空重试/转向、成功后本次运行反校准绳心）、`CLIMB_DISMOUNT`；`CLIMB_DOWN` 的 `ALIGN`/`DESCEND`/`CLIMB_DOWN_AIR`；统一 `_resolve_landing`、`_finish_macro/_fail_macro/_abort_macro`；意外挂绳 `ROPE_RECOVER`（只按 Up 爬回最近上平台，无进展/超时重试）；地面宏卡死/空中确认超时保护；锚点丢失释放键/中断宏并 `_mark_transition_invalidated` 让上层立即重决策。**巡逻**：`_step_patrol` 用 `world.x + anchor_x/视口宽` 求可见 world x 区间，与平台求交并维护带 TTL 的覆盖段；未见则走向缺口，看全原地观察。**学习接线**：持有 `RopeLaunchLearner/RopePulsePlanner/JumpArmLearner`，构造时从 `RopeLearningStore/JumpLearningStore` 恢复，尝试结算时捕获并原子保存；阈值/路径为空则纯内存。**输出**：只用 `MotionComposer` 生成 `KeyTimeline` 包装成 `NavCommand`；不抓屏、不读像素、不发键。 | 依赖面很宽：`.map_data/.routing/.config/.constants/.observation/.world`、`humanlike_control`、`logger`、`.rope_launch/.rope_learning/.jump_learning`；为出招复核又导入 `.utility` 的 `MonsterCandidate/resolve_attack_direction`。`core` 通过构造/注入共享 planner、rng、composer、`attack_eligibility` 回调并直接调私有 `_sync_platform` 等；`main` 读 `navigator.executor._rope_store/_jump_store` 打摘要。物理状态、决策复核、学习持久化和诊断高度集中。 |
| `navigator/core.py` | 组合根/门面 `Navigator`。构造 `MotionComposer`、`TravelPlanner`、`UtilityDecider`、`TargetMemory`、`NavigationExecutor`，把 `decider.execution_attack_eligible` 注入执行器。`update(obs)`：清洗锚点；每帧先 `executor._sync_platform`；若平台重绑失效则清承诺/目标记忆；更新目标记忆；根据新鲜接地平台喂探索 presence/absence；维护短窗锚点移动趋势；到决策拍才 `_decide_now`（调用 decider，记录 memory hold/去重事件）；随后每帧 `executor.step`；执行器报告 transition invalidation 时当帧作废旧承诺并立即重决策。锚点缺失直接让执行器 tracking-lost 并清承诺/记忆。`preview_update` 只同步归属并降频在 decider 副本上 `preview`，不调 `executor.step`、命令恒空，供 debug。`reset` 清瞬态保留学习；只读属性向 main/overlay 暴露 phase/facing/target/lock 等。 | 依赖很广但职责清晰是“组装+编排”；仍直接访问执行器私有成员和具体实现，不通过抽象接口。`main` 只依赖 `Navigator` 公共面 + `decider/planner/executor` 若干内部面。 |

### 4.4 L3 拟人动作、键盘执行与安全保护

| 文件 | 做什么 | 依赖/边界 |
|---|---|---|
| `scripts/humanlike_timing.py` | 纯时序随机模型：`BoundedBeta` 有界短按时长分布；`TimingProfile` 可调通道；`MotorTimingModel` 每通道 AR(1) 节奏隐状态+有界乘性调制，样本实例 RNG；`stagger_simultaneous_onsets` 只平移同刻不同键的整段保持 10–35ms 量级；`AttackRhythm` 根据计划重装+有效 HIT/MISS 后观察停顿决定下一次最早允许出招时刻，不绕过采样 busy。`strength=0` 可回滚固定时序。 | 纯标准库、不抓屏/不发键/不读真实时钟；被 `humanlike_control` 直接使用，`main` 用 `AttackRhythm`，`RopePulsePlanner` 在构造里延迟导入 `TimingProfile` 作为随机化参考。 |
| `scripts/humanlike_control.py` | 纯动作计划：`HumanlikeConfig(jitter_fraction, attack_pulse..., key_left='left' 等)`；`GaussianJitter` 截断正态倍率；`KeyHold(key,start,end,tag)`、`KeyTimeline` 绝对时间保持区间，可同键多段/异键重叠，提供 spans/is_down/covered_intervals/gaps/overlaps；`MotionComposer` 生成助跑跳、空中预按落地方向/攻击、攻击连发、跳抓、扫掠抓（Up 全程+方向短按+jump 点）、旧下绳甩跳等计划，所有随机可注入 RNG，技能键必须显式参数。 | 依赖 `humanlike_timing` + 标准库；不持有技能键、不导入 Win32。被 `navigator` 多数模块（部分只为方向常量）、`keyboard_executor`、`anchor_recovery`、`main/debug/init/verify` 使用。 |
| `scripts/keyboard_executor.py` | 抽象时间线到真实键盘的调度与守卫。`timeline_to_events` 合并同键重叠/相邻按住段成 down/up，规范化相对最早 start，同刻先 up 后 down；`KeyboardTimelineExecutor` 注入 backend/clock/sleep/emergency/foreground，支持同步 `play`、异步 `play_async`、专用 `play_attack(_async)`。等待期间高频查取消/F12/前台，最后自旋；持锁单播放；`finally` 有限重试释放所有 held，残留进 `held_keys/last_release_errors` 与异常；异常类型 `NotElevatedError/EmergencyStopError/ForegroundLostError/ExecutorBusyError/PlaybackCancelledError`。`play_attack` 发技能键前回调 `resolve_direction`，方向需换则先松旧方向、等待、再复核，返回 None 不按技能。`on_event` 在真实按下/松开回调 `ExecutedKeyEvent`，供 main 采样和记录。 | 依赖 `win32_input`、`humanlike_control`、根 `config/logger`；不依赖 navigator。被 `main` 真实使用，`debug/init/record_map/verify` 也用于前台/安全或按键基建。 |
| `scripts/win32_input.py` | 最薄 Win32 原语：键名→虚拟键/Set-1 扫描码（含扩展键）；`Win32KeyboardBackend.send(key, down)` 构造 `INPUT/KEYBDINPUT` 调 SendInput，只键盘；`on_send` 仅在系统确认成功后回调自动记录器；`close` 兜底。 | 只标准库 ctypes，被 `keyboard_executor` 独占导入；不决策、不轮询急停（在 executor）。是唯一真实发键出口。 |
| `scripts/anchor_recovery.py` | 纯规划 `AnchorRecoveryConfig/RecoveryAttempt/AnchorRecoveryPlanner`。锚点丢失先静默被动搜索，之后每轮随机横向倾向，整轮只做该侧移动/该侧斜跳+中性纯下跳（至少各一移动一斜跳，洗牌），前 5 次间隔 0.8–1.2s，轮末静默 8s；下一轮重新随机；只产 KeyTimeline。 | 依赖 `humanlike_control`；`main` 在锚点丢失且无作业时用 executor 播放 `recovery` job，恢复清 `reset`。不抓屏不直接发键。 |
| `scripts/lie_detector.py` | 只读测谎仪弹窗保护：启动加载 `assets/lie_detector/title_full_med.png` 等模板，灰度 `TM_CCOEFF_NORMED` 在 ROI `(381,110,604,184)` 搜索，默认阈值 0.80，一帧过阈即 `LieDetectResult(detected,score,bbox...)`；资源坏启动抛 ValueError，短帧安全未命中。无锁存状态。 | 依赖 cv2/numpy；由 `main` 构造，抓帧后最先检测；锁存停机在 main 的 `ManualTakeoverRequired`。 |
| `scripts/takeover_alarm.py` | `TakeoverAlarm`：预检音频/ffplay；`start` 非阻塞启动 ffplay `-nodisp -autoexit -loop 0` 循环鸣笛；`wait_for_acknowledgement` 等人工 F12（先见松开再认新按）或控制台回车；`stop` terminate→2s→kill。 | 依赖根 config 默认值，仅 `main` 测谎仪接管路径；不发送按键到游戏。 |

### 4.5 L4 学习模型、反馈采样与档案

| 文件 | 做什么 | 依赖/边界 |
|---|---|---|
| `scripts/hit_rate_grid.py` | 每技能一个 `HitRateGrid`，无 ID 的二维命中统计。`HitRateConfig`：默认格 20×20px、Beta(1,1)、UCB 权重 0.5、可靠 `attempts>=8`、持久路径。`bucket_of` 以玩家脚底为原点，`ix=floor(abs(dx)/w)` 左右对称共享，`iy=floor(dy/h)` 上下分离有符号。只存 `hits/attempts`（失败=attempts-hits）；`estimate` 后验 mean=(α0+h)/(α0+β0+n)，ucb=mean+κ*sqrt(mean(1-mean)/(α0+β0+n+1))。`save` 原子写 JSON，成功后再用同一快照原子渲染同名 JPG 热力图与中文 HTML 报告（派生失败不回滚 JSON、记 `last_save_error`）；`persist_path=None` 纯内存。 | 核心类仅标准库；渲染导入是函数内延迟。被 `utility/core/main/hp_bar_sampling` 使用，是决策奖励直接输入。也被 debug/hp_bar_sampling 导入。 |
| `scripts/hp_bar_sampling.py` | 无 ID 的命中归因状态机。`SampleBar`（含 partial/fill 几何）、`SampleBox`（带 platform_id）、`SamplingConfig`、`SampleOutcome/_Discarded`、`HpBarSampler`。同一时刻仅一个 `_ActiveTrial`；`busy` 阻止新 D。`on_attack_key_down` 在技能键真 down 时从最新帧同平台候选按方向提示复核目标，开启试验或丢弃；按前目标头顶有清晰血条→路径 B 以 `fill_width` 为基线，看后窗可见绿色填充缩短≥阈值；按前无血条→路径 A 看后窗目标附近首次出现新血条；明确未出现/未缩短才记 attempts；基线模糊/后续不可测/目标丢失等丢弃不记 MISS。`observe_frame` 按帧推进试验、返回已结算 `SampleOutcome`，群攻多条不会污染别的格。 | 依赖 `hit_rate_grid` 的类型/分桶，不读像素（由 main 转 `BarBox→SampleBar`）、不发键。被 `main` 驱动；纯逻辑可离线测。 |
| `scripts/hit_rate_preview.py` | 读取命中率 `to_document()` 快照画 JPG 热力图：横轴代表 abs(dx) px，纵轴有符号 dy 上下分离，颜色为 Beta 后验均值（红低→中性→蓝高），格内写原始 `hits/attempts`，可靠格粗深框；纯只读原子渲染。也可 CLI：`python scripts/hit_rate_preview.py [技能名或JSON] [--out]` 从已落盘 JSON 重画，缺省取根配置当前生效技能。 | 依赖 matplotlib/numpy/根 config/skill_bindings（CLI 内延迟导入）；由 `hit_rate_grid.save` 延迟调用。展示层但被学习持久化流程同步依赖。 |
| `scripts/hit_rate_report.py` | 纯标准库从已落盘技能 JSON 构建 `HitReportModel` 并渲染自包含中文 2D 热力图 HTML（列/行像素距离、原始命中率、可靠标记、范围摘要、切换/点选交互、无时间序列声明）；`write_hit_report` 原子写同名 HTML。 | 只标准库；由 `hit_rate_grid.save` 延迟调用，可独立测试。 |
| `navigator/rope_launch.py` | 纯策略/运行内学习，无 I/O。`LaunchArm(side,gap_mm,hold_bucket)`；`RopeLaunchLearner` 对 `(rope_id,side,gap,bucket)` 记 Beta-Bernoulli 成败，宽侧优先、失败先换时长档、连续失败经 mirror 阈值才试另一侧、小 epsilon 探索；可 `export/restore_state` 长期计数。`RopePulsePlanner` 按方向学“按住秒数→松键停稳后最终位移”的有效增益 mm/s，有限脉冲规划靠近扫掠站位；可选人的节拍噪声，不读屏/不发键。 | 仅依赖标准库；`RopePulsePlanner` 构造时延迟导入 `humanlike_timing`。被 `execution` 驱动，被 `rope_learning` 持久化。 |
| `navigator/rope_learning.py` | 爬绳档案 schema/校验/原子存储。`RopeLearningData(launch,pulse,bias_mm)` 只包括长期 arms 成败、镜像成功证明、左右脉冲增益/更新次数、保守的本次运行绳心偏差；不持久化 streak/last_failed。`map_rope_fingerprint` 只哈希绳 id/几何/附着锚点；`rope_profile_path` 返回 `data/rope_learning/<地图>.json`（默认延迟读根 config 目录）；`load_document` 任何坏文件回退空数据+warning 不抛；`save_document` 临时文件 fsync 原子替换；`RopeLearningStore` 绑定内存学习者捕获/恢复/保存，并在保存成功时写同名 HTML 报告。 | 依赖 `.config/.rope_launch/.rope_report` 与根 config（默认目录时）；被 `execution` 在成功/失败结算时持久化，`main` 只读摘要。 |
| `navigator/jump_learning.py` | 运行时实测上跳起跳位置学习+独立档案。`JumpArm(src,dst,kind,direction,x_mm)` 只从 planner 已过滤 `evidence=observed_jump` 的 JUMP_UP 边生成，每实测 `takeoff_range` 取中点一个候选；不学 inferred/down+jump/按键时长。`JumpArmLearner` 以 Beta 平滑成功率、刚失败避让、小 epsilon 探索选臂；`record_success/fail`。`map_jump_fingerprint` 只覆盖相关平台几何+实测上跳区间；`JumpLearningData/load_document/save_document/JumpLearningStore` 每地图 JSON 原子写，坏档案回退空，持久化同时写 HTML。 | 依赖 `.config/.constants/.jump_report`、humanlike 方向常量，默认目录延迟读根 config。被 `execution` 持有：`_choose_jump_arm` 绑定尝试，落地 `_settle_pending_jump` 结算并保存。 |
| `navigator/rope_report.py` | 把 rope_learning 即将落盘的同份文档渲染自包含中文 HTML：按绳展示左右侧×gap×短/中/长按的整数成败、精确百分比、样本可信阈值 8、稳健组合总结、脉冲增益/绳心偏差，无时间序列不伪造近期率；`build_report_model/render_rope_report/write_rope_report` 原子写。 | 纯标准库展示；被 `rope_learning` 反向导入，`jump_report` 复用其 `format_percent` 做一致百分数。 |
| `navigator/jump_report.py` | 把 jump_learning 文档按起点+落点+方向聚合成 `JumpRoute/TakeoffPoint/JumpReportModel`，按 x_mm 排起跳点，渲染自包含中文 HTML（各边成功失败次数/成功率、高频标记、类别筛选、无时间序列说明），写同目录同名 `.html`。 | 纯标准库展示；依赖 `rope_report.format_percent`；被 `jump_learning` 导入。 |

### 4.6 L5 只读呈现与观测

| 文件 | 做什么 | 依赖/边界 |
|---|---|---|
| `scripts/transparent_overlay.py` | Win32 分层窗口：无边框、置顶、逐像素透明、点击穿透、不抢焦点，覆盖客户区；`update(bgra)` 用 UpdateLayeredWindow 推图层；设置 `WDA_EXCLUDEFROMCAPTURE` 避免被抓回。`hide/show/close`。 | 标准库 ctypes + numpy；由 `debug` 和 `main --overlay` 使用。其模块 docstring 仍写“main 不导入”，与现状不符；只是显示窗口，不做感知/决策。 |
| `scripts/debug_overlay.py` | 只读呈现器/绘制函数：`render_overlay_layer` 用 supervision 画怪物圆角框和“置信度·分数”、玩家锚点、血条原始框、选中攻击粗绿框、路线、平台标签/探索分/封锁冷却；`project_route` 把世界 mm 路线投到客户区；`compose_snapshot/save_snapshot_png` 合成截图。`LiveOverlayPresenter` 供 `main --overlay`：分数取 decider 最近原始项，而 ATTACK/SEEK/EXEC/PATROL 提示严格取实际已提交 `NavStep/Decision` 和 executor 正在执行的宏；区分“想打谁”和“正在收尾哪个宏”。 | 依赖根 config、`vision.Detection`、`navigator` 的类型/planner/decider 原始项，cv2/numpy/supervision。只读但**强读领域内部状态**。`main` 顶层无条件导入它，所以即使不加 `--overlay` 也会加载 supervision。 |
| `navigator/route_preview.py` | debug 路线示意数据：把所选怪/探索平台的 `ScoreItem` 与当前世界脚底交给同一个 `TravelPlanner.plan`，生成 `RoutePreview(target_platform_id,target_world_x/y,total_cost_px,hops,segments)`；步行沿平台真实折线/坡面采样，JUMP_UP 用二次贝塞尔示意弧，DROP 直线，CLIMB 沿绳；`build_patrol_route_preview` 画本层巡逻方向；`highest_monster_item/chosen_monster_item/chosen_patrol_item` 只选展示对象。 | 依赖 `.routing/.map_data/.observation/.world/.config/.constants`，不反向影响决策/执行/学习；被 debug_overlay 消费。 |
| `scripts/keyboard_recored_logger.py` | 只读或出口观测键事件并统计 Hold/KPS。`KeyboardRecoredLogger(source=auto/manual)` 用 `perf_counter_ns`；自动侧由 Win32Backend `on_send` 打点、人工侧 `ManualKeyboardListener` 包 pynput；键名归一化（控制字符还原物理键等）、同键未 up 又 down 标 `auto_repeat` 不重置 Hold、忽略 pynput injected 人工事件；`snapshot/report/print_report` 输出全局/逐键 down-down、up-down、hold、KPS、分位数、自动连发比例；未闭合 down 只计数不进 Hold。 | 依赖 logger/pynput（人工监听延迟导入）。`main` 在自动出口记录、退出汇总；`debug` 记录人工键作对照。不参与决策、不注入键；文件名历史拼写 `recored` 保持不改。 |

### 4.7 L6 入口、组装根、校准与离线工具

| 文件 | 做什么 | 依赖/边界 |
|---|---|---|
| `scripts/main.py`（992 行，`_run_live_impl` 约 170–944 行） | 唯一生产自动驾驶入口与组装根。`main()` 解析 `--map/--overlay/--no-elevate/--pause-on-exit`，非管理员 UAC 重启；实际运行经 `_run_logged` 开 RunLogSession。初始化顺序见第 5 节；逐帧循环见第 5 节。集成技能绑定、测谎仪/鸣笛、DirectML 模型、名字牌模板存在性、技能网格、地图自动 OCR、黄点、Navigator、键盘后端、自动键盘记录、锚点丢失恢复、可选实时叠加层、退出保存/统计。 | 内部直接导入约 23 个模块。它既是 composition root，又含调度策略/反馈编排/异常恢复，耦合最高；对 navigator 的 `decider/planner/executor` 内部状态有直接读取。 |
| `scripts/debug.py`（420 行） | 人工审核只读预览：同样提权/抓屏/模型/锚点/黄点，调用 `Navigator.preview_update`（不执行宏、不提交承诺/冷却、不发键、不写学习）；叠加层显示框/分数/行动提示/路线/平台标签；`--snapshot` 存合成 PNG 到 `tmp/`；可人工只读键盘统计；不录制地图、不启动实时预览子进程，默认不写学习。 | 导入感知/呈现/navigator；不调用任何真实发送 API，不启动 main 的 attack/nav 作业。`debug.py`/`debug_overlay.py` 旧式框/绳注释有残留，实际视觉只 monster、绳拓扑来自地图。 |
| `scripts/init.py` | 29 行门面：为脚本/项目根加 `sys.path`，转发 `init_nameplate.main`，导出公开符号供 import；`python scripts/init.py [--force] [--max-seconds N] [--clean-reference PATH]`。 | 仅依赖 `init_nameplate`。 |
| `scripts/init_nameplate.py`（1549 行） | 名字牌模板的实机主动初始化器，独立校准程序，不在 main/debug 运行期自动执行。流程：校验无遮挡参考图（默认 `assets/clean_reference.webp` 对应角色名）→受前台/F12/时限约束抓帧，OCR HUD 真名匹配候选 →局部字形对比掩膜可见性门控（LK/运动仅辅助定位/对齐），也保留对应探测函数 →取抓帧中真实文字裁剪 →验证/备份/原子保存 `assets/nameplate.png`，写诊断到 `tmp/nameplate_init_*`。包含 `CausalInitConfig/ProbeFrame/MotionField/...`、RapidOCR 包装、字形/运动/可见性函数、`run_init/main`。历史上“因果运动验证”的部分函数仍在但不是当前门控主条件。 | 依赖 cv2/numpy/RapidOCR、`config/screen_capture/progressive_anchor/keyboard_executor/humanlike_control/elevation/logger`。资源/校准失败不生产新模板。 |
| `scripts/verify_keyboard_executor.py` | 真实键盘冒烟工具：普通权限先 UAC；等严格标题游戏前台最多 30s；从当前生效绑定取技能键，`play_attack_async` 单次约 60ms±15% 最短脉冲，不按方向/不移动、不写学习档案；F12/Ctrl+C/异常松键。 | 依赖 `keyboard_executor/humanlike_control/skill_bindings/elevation/logger/config`，不加载感知或导航。 |
| `scripts/record_map.py`（546 行） | 只读地图录制。复用 ScreenCapturer、ProgressiveNameplateAnchor、MinimapYellowDotProvider.detect_dot；不加载视觉模型、不识别绳；pynput `KeyState` 只读 left/right/up/down/jump；每拍原样写一行 `{"t","mx","my","ax","ay","keys"}`，空闲仅在确认后降到 2–5Hz 并写 `idle_skipped=N`（推断时可展开）；失焦暂停不采样。`MapRecordingWriter` 同名文件追加不覆盖，本次 t 偏移到已有 max(t)+1s；`IdleWriteGate` 管压缩；OCR 得图名；`--no-live-map` 可关默认实时预览子进程；只读键盘钩子通常需与游戏同权限故默认提权。 | 依赖感知/根 config/logger、`live_map_preview` 启动器；导入 keyboard_executor 只是控件/前台工具。不调用发键 API，不写地图/学习。 |
| `scripts/build_map.py`（1192 行） | 离线地图编译器，见第 2.2 与下方算法摘要。读取 `data/recordings/*.jsonl`（默认批量全部）→`parse_recording_lines/load_frames` 展开 idle、丢弃坏/缺黄点 →`detect_rope_runs/merge_rope_runs` 从 Up/Down 稳态速度识别真实攀爬段 →`annotate_frame_actions` 标 `GROUND/AIR_JUMP/ROPE/被动坠飞/无输入自移` → 仅 GROUND 分连续轨迹、按 x 分箱中位 y+平滑成折线、按实际 y(x)/局部斜率鲁棒聚类合并成平地/坡面平台 →`build_ropes` 只输出爬前爬后都吸附真实平台的已走绳及 attach 点 →`extract_observed_jumps` 从跨平台跳提取实测起跳/落点 →`compute_platform_connectivity` 固化有向图 →写 `data/maps/<图>.json` 与自包含 `<图>_preview.html`（失败仅告警不阻止 JSON）。`map_preview_template.html` 提供真实空间叠加、邻接矩阵、分层拓扑有向图、几何骨架的前端模板；`render_preview` 用最终文档替换 `__MAP_TITLE__/__MAP_DATA__`（`</` 转义防脚本截断）。 | 依赖根 config/logger、`minimap_name`、navigator 包的 `NavigatorConfig/map_data_from_document/compute_platform_connectivity`；模板文件是运行必需资源。离线专用，不被在线 main 导入。 |
| `scripts/live_map_preview.py`（560 行） | 录制时的只读 Tk 子进程。`RecordingTail` 按 `baseline_bytes` 分界增量读完整新行；`LiveMapModel` 基线全量推断旧录制（蓝粗实线，不显示旧点），本次新增只取最近 `geometry_window_frames=1500` 滑动窗复用 `build_map` 推断（洋红虚线），原始新点全量累计画灰点+当前大黄点白环；`PreviewSnapshot/RenderPlan/ViewTransform` 纯渲染计划可离线测。`launch_live_map_preview` 由录制父进程启动，失败不抛只返回 error；父进程退出子进程检测关闭。 | 依赖 `build_map` 的 parse/infer、logger、PIL（离屏点层）与 Tk（仅子进程 main 绘图）；不写地图/学习/不发键。长录制有界刷新是 2026-12-27 性能修复点。 |
| `scripts/map_preview_template.html`（30651 字节） | `build_map.render_preview` 的 HTML/CSS/JS 模板，无外部资源；注入最终地图 JSON 后展示平台/绳/连通边多种视图、过滤与告警。 | 由 `build_map.py` 文本读取替换；不被 Python import。是离线产物的展示资源，不属于在线感知。 |

> `scripts/hit_feedback.py` 与 `scripts/hit_rate_preview.py` 虽有 `if __name__ == "__main__"`，主职责仍是感知/报告；前者无参只打印说明，后者可离线重画 JPG。真正独立的顶层运行入口为：`main.py`、`debug.py`、`init.py`(或 `init_nameplate.py`)、`verify_keyboard_executor.py`、`record_map.py`、`build_map.py`、`live_map_preview.py`。

---

## 5. 关键闭环：从一帧画面到下一次学习

### 5.1 `main.py` 启动装配顺序

1. **先校验纯配置**：`load_skill_bindings(cfg.SKILL_KEY_BINDINGS)` / `active_skill_binding`，坏绑定在加载模型、学习档案和发键前返回 1。
2. **安全资源预检**：`LIE_DETECTOR_ENABLED` 时构造 `LieDetector` + `TakeoverAlarm`；模板/音频/ffplay 任一不可用就拒绝进入发键流程。
3. **模型/锚点资源**：检查 `models/mc_vision_v3s.onnx`，加载 `YoloOnnxModel`；`ProgressiveNameplateAnchor` 缺模板或不可用直接报错并提示运行 `scripts/init.py`。
4. **动作与学习对象**：`HumanlikeConfig/MotionComposer`、`AnchorRecoveryPlanner`、`AttackRhythm`、`NavigatorConfig`（仅注入根里的脚底偏移/同层容差）；由当前技能名定位 `data/skills/<技能>.json/.jpg`，`HitRateGrid` 载入（坏档案只 warning），`HpBarSampler(grid)`；`FrameProfiler`。
5. **地图资产**：`--map` 指定则 `load_map` 并派生绳/跳档案路径；默认 `MapData()` 为空，运行后由小地图 OCR 选图，首次识别成功后重建 `Navigator` 并恢复该地图档案。OCR 连续 5 次失败则本次退化临时平台。
6. **导航/定位**：`Navigator(map_data, grid=..., ...)`；`MinimapYellowDotProvider()`。构造真实 `Win32KeyboardBackend(on_send=自动记录钩子)` 和 `KeyboardTimelineExecutor(target_hwnd=精确标题窗口)`。
7. 创建可选 `TransparentOverlay + LiveOverlayPresenter`（失败只禁用显示）；底层进入 `try/finally` 主循环。

### 5.2 每个主循环迭代

1. `perf.begin_frame()`；先查 F12 物理急停；前台门控失败则 `perf.pause()`、释放/取消动作、重置锚点/Navigator 瞬态/sampler/节奏/overlay，只睡 0.05s 等回前台。
2. `ScreenCapturer.grab()` 得帧。**第一优先**用测谎仪模板检测；命中立即置 `job_cancel`（让执行器线程松键）并抛 `ManualTakeoverRequired`，跳到锁存停机/鸣笛。
3. 待选图时第一帧跑 `MinimapNameReader.read`，`resolve_existing_map` 找已存在地图，`load_map` 后重建 Navigator/恢复档案；找不到 JSON 仍是空地图，不现场推断。
4. `YoloOnnxModel.detect_with_raw(frame)` 得正式 `monster` 框与仅诊断原始候选；`ProgressiveNameplateAnchor.locate` 得锚点/来源；`MinimapYellowDotProvider.get_world_pos` 得世界坐标。只有 `anchor_src ∈ nameplate/last_pixel` 才算 `player_center` 有效。
5. 锚点丢失/恢复只记事件和时间；`main` 的静默+脱困动作只会在后面“无锚点且当前无作业/待发导航”时启动。
6. `hit_feedback.detect_hp_bars(frame, raw_boxes)` 把原始框转为 `SampleBar`（可异常容错为空）。
7. 构造 `Observation(now, anchor, world_pos, monster_dets 或空, active_token, viewport_width, raw_monster_candidates)`，调用 `navigator.update(obs)`；输出 `step.events` 到 `[nav]`，`drain_target_memory_logs` 到 `[target]`。
8. 在 `lock` 内用同一帧做 `classify_monsters` 形成 `SampleBox` 更新 `latest_snapshot`，并 `sampler.observe_frame(frame_at, bars, boxes)` 推进已有出血条试验；本帧结算的 `outcomes` 更新 `AttackRhythm.note_trial_outcome`、计数、打 `[learn]` 日志，有样本则 `grid.save()`（可能写 JSON/JPG/HTML）。
9. **动作调度**：
   - `step.release`：取消当前导航作业并清 `pending_nav`。
   - `step.command`：覆盖 `pending_nav`；若正在播不同 token 的 nav 作业则取消，旧作业在后台线程松键；当前空闲时 `executor.play_async(cmd.timeline, cancel_event)` 作为唯一 nav job。导航持续按键（MOVE/PATROL/HOLD）不靠固定结束时刻，而由后续每帧 `release`/新命令闭环。
   - `step.fight.action=="attack"` 且无 nav/attack/recovery 作业、`pending_nav is None`、`now>=next_attack_at`、`AttackRhythm.ready`、`not sampler.busy`：写 `aim_state` 目标/方向，`play_attack_async(active_binding.key, resolve_direction, turn_lead/pulse/follow 抖动时序)`。`resolve_direction` 在锁内取最新快照调用 `resolve_attack_direction(strict_direction=True, eligibility=...)`，合法则更新最终方向，否则返回 None 取消按 D。
   - 若仍无锚点且空闲且已过 `anchor_recovery_next_at`：`recovery_planner.next_attempt().timeline` 直接交同一 executor 播 `recovery` 作业，不带 cancel，下一次时间由动作时长+quiet 决定。
10. 可选 `--overlay` 用 `LiveOverlayPresenter.render` 在同一帧上绘只读图层；任何显示异常只关闭叠加层，不影响感知/决策/发键。
11. 退出（F12/Ctrl+C/异常/测谎仪）进入 `finally`：关闭 overlay、置 cancel 并 `executor.close(wait=True)` 兜底松键、关 capturer、`sampler.reset`、`grid.save()`、输出 FrameProfiler；打印技能/爬绳/跳跃学习摘要与错误、遮挡诊断、残留按键、键盘报告；测谎仪接管时阻塞等人工确认（F12 或控制台回车），之后停笛退出码 3，不自动恢复。

### 5.3 技能命中率学习闭环

```text
HitRateGrid 后验 mean/ucb ──► UtilityDecider 给怪物格估值/出招资格
        ▲                                      │ ATTACK / FightIntent
        │                                      ▼
main HpBarSampler ◄── 最新帧怪框 + 血条 ◄── 技能键真实 down（出口成功回调）
        │  按前有清晰条：fill_width 基线，按后缩短≥阈值 → HIT
        │  按前无条：按后目标头顶附近首次新条 → HIT；明确无变化 → NO_HIT；不可观测 → 丢弃
        └── SampleOutcome → grid.record_cell → grid.save → JSON + JPG + HTML
```

闭环不是“训练神经网络”，而是**在线局部统计学习**：每个技能一份格子表，用真实按键与可观测血条变化因果更新；跨平台近距可打仍把样本记到实际目标所在格，执行前方向复核防止用旧决策方向误采样。丢弃不计 attempts，避免把遮挡/模糊误当 MISS。

### 5.4 爬绳与跳跃学习闭环

- **爬绳**：`execution` 的扫掠抓绳阶段从 `RopeLaunchLearner` 选 `(side,gap,hold_bucket)`；扫掠成功/抓空改变计数，失败优先换时长档、宽侧失败到阈值才镜像；脉冲对准用 `RopePulsePlanner` 的方向增益/有限脉冲靠近目标 gap；抓住并稳定后样本够一致才更新本次运行绳心偏差。长期部分由 `RopeLearningStore` 捕获到每地图 JSON，指纹只随绳索几何变化失效；报告由同一文档生成。重启同地图由 main 构造 Navigator→executor 恢复，实现跨运行学习。
- **跳跃**：只对地图中带实测 `takeoff_ranges` 的 `observed_jump` 上跳有向边建立候选臂（每段中点）。`execution._choose_jump_arm` 选臂（成功率平滑+刚失败避让+epsilon 探索），真正起跳后待定，落稳结算成功/失败并立即保存；落回源/落错平台在有其它候选时先换臂；地图重建若相关平台/实测区间不变，旧学习仍有效。

### 5.5 离线构模的边界

`build_map` 是批处理编译器，不参与实时导航；输出 JSON 既含平台折线/绳，也含已算好的 `connectivity.edges`。在线 `TravelPlanner` 只读这些边、算当前位置的代价/下一跳，并在本次运行内记忆失败/冷却，不改地图 JSON。录制数据若只有部分平台/绳，构出的图也只代表“实际走到/看到”的范围，未知边不可达；`_preview.html` 是人工审查入口。

---

## 6. 分层耦合分析

### 6.1 静态依赖总览

对全部生产模块做 AST import 分析（含函数内延迟导入），主要内部依赖边如下（省略纯常量/类型边）：

```text
入口/编排
  main ──► config, vision, screen_capture, progressive_anchor, minimap_name, hit_feedback,
           hit_rate_grid, hp_bar_sampling, skill_bindings, humanlike_control, humanlike_timing,
           lie_detector, takeover_alarm, anchor_recovery, keyboard_executor, keyboard_recored_logger,
           debug_overlay, transparent_overlay, run_logging, frame_perf, elevation, logger, navigator
  debug ─► 上述感知 + navigator + debug_overlay/transparent_overlay/keyboard_recored_logger/...
  record_map ─► screen_capture, progressive_anchor, navigator(minimap), minimap_name, live_map_preview, ...
  build_map ──► navigator(map_data/connectivity/config), minimap_name, config, logger

导航包 navigator（门面导出几乎全部）
  core ─► utility, execution, routing, map_data, target_memory, observation, config/constants,
          humanlike_control, logger, hit_rate_grid
  utility ─► routing, map_data, observation, world, config, humanlike_control, hit_rate_grid
  execution ─► routing, map_data, observation, utility, rope_launch, rope_learning, jump_learning,
               humanlike_control, logger, config
  routing ─► map_data, config, humanlike_control
  map_data ─► config, humanlike_control
  rope_learning ─► rope_launch, rope_report, config
  jump_learning ─► jump_report, config, humanlike_control；jump_report ─► rope_report
  route_preview ─► routing, map_data, observation；core 组装后供 debug_overlay

学习/输出
  hp_bar_sampling ─► hit_rate_grid；hit_rate_grid -.延迟.-> hit_rate_preview(matplotlib), hit_rate_report
  keyboard_executor ─► win32_input, humanlike_control, config, logger
  anchor_recovery ─► humanlike_control；init_nameplate ─► screen_capture, progressive_anchor,
                    keyboard_executor, humanlike_control, ...
```

**没有发现模块级直接 import 回环**；问题主要不是 Python 循环导入，而是**职责/状态/构建期的反向依赖与过宽依赖**。包 `navigator/__init__.py` 的急切再导出把许多本来可独立导入的纯逻辑捆成一个加载单元。

### 6.2 耦合关系分级

| 关系 | 类型 | 证据 | 评价/影响 |
|---|---|---|---|
| `main` → 约 23 个具体模块 | 入口强扇出 | 顶层直接 import；`_run_live_impl` 记 774 行量级，含初始化、循环、线程协调、采样、恢复、清理 | 作为 composition root 扇出合理，但把策略/流程也塞进入口导致难单测、改动波及广；测试只能大量 patch/fake。 |
| `main` ↔ `Navigator.decider/planner/executor` | 破坏封装的运行时耦合 | main 直接用 `navigator.decider.execution_attack_eligible`、`navigator.planner`、`navigator.executor` 的 `_rope_store/_jump_store` 等私有字段，finally 还通过 `getattr` 读学习摘要 | 公共门面不足以支撑采样/摘要，内部重构易破坏 main。 |
| `Navigator(core)` ↔ `NavigationExecutor` | 双向对象依赖/信息泄露 | core 构造并注入 executor、直接 `executor._sync_platform`/`_target_platform`/`edge`；executor 产出 events/phase/fight，再触发 core 重决策；core 把 `attack_eligibility` 回调指向 decider | 决策与执行并非可独立替换的上下层；共享同一可变状态非常紧。 |
| `execution` → `utility`、`rope_*`、`jump_*`、`routing` | 上帝类跨职责 | 105 方法/131 属性；既做物理宏、平台同步、出招方向复核，又调学习器并写档案 | 本项最高重构优先级：物理状态机、对准策略、学习持久化、诊断揉在一个类。 |
| `Navigator`/`HitRateGrid`/`HpBarSampler`/`main` | 具体模型耦合而非端口 | 构造时 new 具体 `HitRateGrid`；Utility 类型标注直接依赖它；main 既驱动采样又写盘 | 目前只有一个技能统计模型，简单直接；若换模型/加多技能需同时改多层。`hit_rate_grid` 纯逻辑但保存带渲染副作用。 |
| `hit_rate_grid → hit_rate_preview/report`；`rope_learning → rope_report`；`jump_learning → jump_report → rope_report` | 持久化反向依赖展示 | 保存成功后同步生成 JPG/HTML；失败被隔离为 warning/False | 派生报告与事实源总是一致是优点，但核心保存依赖 matplotlib 等重库/展示结构；展示无法独立演进。 |
| `navigator` 多模块 → `humanlike_control/humanlike_timing` | 领域依赖运动时序层 | `observation` 用具体 `KeyTimeline`；`execution/core/routing` 用 `MotionComposer`；`map_data/connectivity/routing/utility/jump_learning` 仅为 `DIR_LEFT/DIR_RIGHT` 等导入 | 方向常量放置不中性；纯地图估算也被迫加载运动模块。好在 humanlike 本身是纯标准库，无系统副作用。 |
| 全部运行模块 → 根 `config` 与各领域配置 | 全局配置耦合/碎片化 | 17 模块直接读根 config；另有多套 dataclass/硬编码默认；main 只注入少量 | 参数不在一处，测试/换分辨率/换角色需查很多文件；但多数 dataclass 可注入、可冻结校验是缓解。 |
| `debug_overlay` → Navigator/planner 内部项、vision 类型 | 只读展示紧耦合领域 | 读 `step/decision/scores/navigator.decider/planner`，投影/匹配重复导航口径；main 无条件 import | 只读不反馈是明确优点；内部结构一变 HUD/测试易坏。另外“可选展示”并非真正可选依赖：supervision 在 main 导入时即加载。 |
| `build_map` / `record_map` / `debug` → `navigator` 包 | 离线/诊断依赖在线领域 | 共用 `NavigatorConfig`、地图解析、连通算法、planner、preview | 共享算法/单位是优点；build_map 只为若干纯函数也触发包 eager import。离线算法变化可能影响在线装载 schema。 |
| `keyboard_executor` ↔ backend/事件回调；main 回调采样器 | 端口+回调，较松 | backend/clock/sleep/emergency 可注入；`on_event` 回调仅在真实成功发送后；采样器不依赖键盘类 | 这是较干净的适配器边界；但原子 Down 回调在播放线程执行、用 main 锁串行化，是隐式时序耦合，改动需保持线程安全。 |
| `record_map` → `live_map_preview` 子进程 | 进程/文件松耦合 | 仅通过 recording 路径 + `baseline_bytes` 读追加文件，启动失败不阻断录制 | 隔离好；共享 `build_map` 推断函数。 |
| 数据契约耦合 | 隐式但关键 | 地图 JSON、技能名→档案路径、小地图坐标、根 config 默认技能键、文件名规范化 | 不体现在 import 图却决定上下游能否对接；测试大量依赖真实 `data/maps`/录制快照，资产演进会打破硬编码期望。 |

### 6.3 做得好的解耦点

- **感知/输出适配器边界清楚**：`screen_capture/vision/nameplate/hit_feedback` 不导入 Navigator；`win32_input` 只被 `keyboard_executor` 导入；导航内核不直接抓屏/发键。因此 `debug` 可以复用生产感知但只预览，测试可以完全离线假时钟/假后端。
- **纯函数/纯逻辑占比高**：Utility 打分、routing 代价、MapData、humanlike timing/planning、HpBarSampler、HitRateGrid、报告、Jump/Rope 策略均可合成数据测试；随机源、时钟、后端多数可注入，避免全局状态（除根 config 默认读取）。
- **无持久怪物 ID 贯穿**：依赖当前帧框和平台/格子统计，比旧 tracker/逐目标归因简单；短时记忆仅保护/诊断，不让遮挡目标进入出招与采样。这降低了视觉 ID 切换错误对学习的污染。
- **档案隔离**：每技能、每地图独立 JSON；rope 指纹只看绳几何、jump 只看相关平台与实测上跳边；坏文件回退不阻断；原子写/临时文件避免半写。地图 JSON（静态几何）与学习统计（机器相关可变）分开。
- **Safety-in-depth**：UAC、严格标题+HWND、前台检查、F12、取消事件、有限重试松键、出招三重校验、资源预检、测谎仪锁存、告警附件故障隔离，横跨入口/执行/硬件后端但边界基本清晰。

### 6.4 总体评价

- **内聚**：外围适配器与纯学习数学模型内聚高；`execution.py`、`main._run_live_impl`、`init_nameplate.py` 是三个明显的大单元，其中前两者耦合影响在线演进，后者相对独立可单独重构。
- **稳定性方向**：依赖总体从入口向领域/基础单向流动，没有模块循环导入；但对象层面有 core↔executor 双向、持久化→展示、main→私有状态的旁路。把它称为“分层单体（modular monolith）但边界有泄漏”比“严格分层架构”更准确。
- **变更影响半径**：改 `NavigatorConfig` 默认/根 config 技能键会影响测试、日志、档案路径；改地图 schema/连通边会影响 build→load→planner→executor→debug/tests；改 executor 内部字段会碰 core/main/overlay/tests；改纯报告/随机模型影响相对局部。

---

## 7. 工程资产、运行数据与测试

### 7.1 根目录与工程元数据

| 路径 | 作用 / 现状 |
|---|---|
| `.gitignore` | 忽略 `.venv/`、`__pycache__/`、`*.py[cod]`、pytest/egg/pip 缓存、`data/*.tmp`、`*.tmp`、`logs/`、`tmp/`、IDE、`.claude/settings.local.json`、系统杂物；忽略 `data/*`、`models/*`（仅保留 `.gitkeep` 例外）及生成物 `assets/nameplate.png`。所以工作区许多数据/模型是本地资产，不在普通 git 跟踪里。 |
| `.python-version` | `3.12`；实际 `.venv` 为 Python 3.12.16，`pyproject.toml` 要求 `>=3.11`；README/requirements 注释仍写 3.11.8 验证环境，属于版本说明漂移。 |
| `pyproject.toml` | 项目名 `maplestory-classic-fsd`、版本 0.1.0、作者、`requires-python>=3.11`、uv_build；声明 dxcam/mss/onnxruntime-directml/numpy/opencv/pyclipper/pynput/pyyaml/shapely/supervision/matplotlib 等依赖；`[project.scripts] maplestory_classic_fsd:main` 指向不存在的包入口，当前实际靠 `python scripts/...py` 与脚本插入 `sys.path` 运行，不是已打通的安装包。 |
| `requirements.txt` | pip 安装清单及注释：DirectML 不能与 CPU onnxruntime 混装；RapidOCR 需单独 `--no-deps rapidocr-onnxruntime==1.4.4` 防覆盖 DirectML。与 pyproject 有重叠但非单一来源。 |
| `uv.lock` | uv 锁定 pyproject 依赖解析结果（约 325KB）；未声明可选 RapidOCR，后者按 README/requirements 注释手工安装。 |
| `README.md` | 项目介绍、安装、快速开始、许可证与历史文件列表。仍有使用价值，但架构/文件/测试计数/模型/默认键位多处过期，见第 8 节；本 DEV.md 取代其架构说明，不改 README。 |
| `DEV.md` | 本文件：当前代码快照的架构、文件职责、耦合与基线。 |
| `.venv/`、`__pycache__/`、`scripts/navigator/__pycache__/`、`tests/__pycache__/` | 本机环境/解释器缓存，不是源码；不计入架构。 |

### 7.2 静态资产 `assets/`

| 路径 | 作用 | 谁消费 |
|---|---|---|
| `assets/nameplate.png` | 当前角色名字牌的无损像素模板（1363 字节量级小图，工作区实际存在、被 git 忽略）。 | `NameplateMatcher` 运行必需；由 `init_nameplate` 生成/备份替换，缺失时 main/debug 报错退出。 |
| `assets/clean_reference.webp` | 用户提供的无遮挡、同字体名字牌裁剪参考（对应角色名“SU猪猪”），用于初始化时判断候选文字可见性，不直接当运行时匹配模板。 | `init_nameplate.load_clean_reference`；换角色需 `--clean-reference`。已跟踪。 |
| `assets/full.png` | 1366×768 真实客户区回归截图，含小地图及角色画面。 | 名字牌/小地图标题 OCR/坐标标定等离线测试素材；可能含游戏画面文字，公开需评估脱敏。 |
| `assets/minimap_magic_forest_north.png` | 魔法密林北郊小地图黄点回归截图。 | `test_yellow_dot` 等；验证动态/固定 ROI 检测。 |
| `assets/lie_detector/title_full_med.png` | 实机标定的测谎仪弹窗标题栏灰度/紧致模板。 | `LieDetector` 启动必需（配置可多个模板，目前一个）。 |
| `assets/sound1.mp3` | 人工接管循环鸣笛音频。 | `TakeoverAlarm` 通过 ffplay 循环；资源缺失使保护初始化失败并拒绝自动发键。 |

### 7.3 模型 `models/`

| 路径 | 作用 / 接线 |
|---|---|
| `models/.gitkeep` | 保留被忽略目录的占位。 |
| `models/mc_vision_v3s.onnx` | **生产模型**，`vision.MODEL_PATH` 固定加载；ONNX Runtime DirectML，输入高608×宽1152，只输出 monster 的检测框；当前工作区存在，被 git 忽略。 |
| `models/mc_vision_v2.onnx` | 旧 README 所称“640 输入、rope 输出被忽略”的合并模型；当前生产代码不引用，属历史/备用。 |
| `models/mc_vision_v3.onnx` | 工作区中的中间版本权重；当前代码没有任何引用，具体用途不可仅凭文件名确定，属历史/备用实验资产。 |
| `models/gru_run/gru_bc_best.pt` | GRU 行为克隆训练检查点（PyTorch checkpoint；当前仓库无加载它的生产/训练脚本）。 |
| `models/gru_run/metrics.json` | 上述 GRU 训练实验指标汇总。 |
| `models/gru_run/training_history.csv` | 按训练轮次记录的损失/准确率等历史。 |
| `models/gru_run/training_curve.png` | 训练曲线图。 |
| `models/gru_run/val_predictions_rollout.csv`、`val_predictions_segments.csv` | 验证集自回归 rollout / 分段（可能 teacher forcing）预测明细。 |

`gru_run` 是离线模仿学习实验产物，与 `data/v2` 数据集相呼应，但**不在 main/navigator 运行路径**，也没有训练/推理入口被当前仓库脚本导入。

### 7.4 运行期与实验数据 `data/`

所有 `data/` 内容除 `.gitkeep` 外被忽略；以下是当前工作区实际快照。

| 路径 | 格式/作用 |
|---|---|
| `data/.gitkeep` | 占位。 |
| `data/maps/魔法密林北郊.json`、`data/maps/东部岩山Ⅱ.json` | `build_map` 生成、`load_map` 消费的静态地图。字段：`map_name, coord_space="minimap", platforms[]{id,x1,x2,y_min,y_max,is_slope,points[],y?...}, ropes[]{id,mx/x,top_y/bottom_y/climb_*,attach_top_y/bottom_y,low_platform_id,high_platform_id}, connectivity{version,params,edges[]}`。当前北郊 12 平台/3 绳、东部岩山Ⅱ 8 平台/4 绳；边含 `observed_jump`/`inferred`/`observed_traversal` 等证据。 |
| `data/maps/*_preview.html`（两份） | `build_map.render_preview` 生成的自包含审查页面；输入是最终地图文档+模板，不是运行时输入。 |
| `data/recordings/魔法密林北郊.jsonl`、`data/recordings/东部岩山Ⅱ.jsonl` | `record_map` 追加的原始数值轨迹，每行至少 `t,mx,my,ax,ay,keys`，可选 `idle_skipped`；无截图、无视觉绳标签。是 `build_map` 的唯一原始输入；可多次录制追加，`build_map` 按 t 排序/过滤。 |
| `data/rope_learning/魔法密林北郊.json`、`东部岩山Ⅱ.json` | 每地图爬绳长期档案：`version/kind/map_name/map_fingerprint/updated_at/launch{arms[],mirror_proven[]}/pulse{gains_mm_s,updates}/calibration{bias_mm}`；由 `RopeLearningStore` 恢复/保存。 |
| `data/rope_learning/*.html`（同名两份） | `rope_report` 从落盘同份文档渲染的爬绳学习可视化，非运行时输入。 |
| `data/jump_learning/魔法密林北郊.json`、`东部岩山Ⅱ.json` | 每地图实测上跳起跳臂长期成败计数：`version/kind/map_name/map_fingerprint/updated_at/arms[]{from,to,kind,direction,x_mm,success,fail}`；由 `JumpLearningStore` 恢复/保存。 |
| `data/jump_learning/*.html`（同名两份） | `jump_report` 渲染的跳跃学习可视化，非运行时输入。 |
| `data/skills/魔法双击.json` | 当前生效技能的命中率格表：`version, skill, params{cell_width_px,cell_height_px,alpha0,beta0,ucb_weight,reliable_min_attempts}, cells[]{ix,iy,hits,attempts}`；由 HitRateGrid 原子读写。旧 `data/learned_attack_ranges.json` 已不在当前数据中。 |
| `data/skills/魔法双击.jpg` | 同一 JSON 快照渲染的技能范围后验热力图（matplotlib）。 |
| `data/skills/魔法双击.html` | 同一 JSON 渲染的中文实测命中率交互报告。 |
| `data/v2/sessions.zip` | 约 23MB 的离线会话数据打包副本。 |
| `data/v2/sessions/<session_id>/`（8 个会话：`20261227_120039_8635`、`20261227_140742_482b`、`20261227_141331_70cd`、`20261227_144123_5aa4` 为魔法密林北郊；`20261227_153726_0b15`、`20261227_154624_68f1`、`20261227_164417_1abb`、`20261227_190609_0a0d` 为东部岩山Ⅱ） | `manifest.json` 标明 `kind="v2_imitation_dataset_session"`，每会话约 162–345 秒、状态 completed、Ctrl+C 结束。每会话 7 个文件：见下。 |

`data/v2` 每个会话目录的文件契约（来自实际 manifest 与 JSONL 首行，不是在线 no-ID 运行时格式）：

- `manifest.json`：schema/kind/session_id/map_id/map_name/创建结束时间/退出原因/各文件行数/文件角色/采集与感知配置/状态估计器/离线 tracker 配置/时钟/linkage/计数/active intervals/可能的 offline_derived_replays 审计。
- `frames.jsonl`：每捕获帧一行索引，`frame_id,timestamp,t,mono_ns,foreground,monster_alive/disappeared,player_observed,world_observed,vision_ms,tick_ms` 等。
- `player.jsonl`：每帧玩家状态：锚点/名字牌框/派生 detection_box/脚底/世界坐标/速度/朝向/动作/接地/平台/绳/各置信度等；当前数据是离线用规范地图重放估计后的版本，manifest 记录了修正原因。
- `monsters.jsonl`：每帧每离线 track 一行，包含 `track_id,status(alive/disappeared),box,center,foot_contact,size,confidence,velocity,missed_frames,hits,age,...world`；该 track_id 属离线数据集，不是生产 Utility 的输入。
- `key_state.jsonl`：每帧当前按键集合/组合键/游戏语义动作等。
- `key_events.jsonl`：按键回调事件流：真实回调时刻 `mono_ns/timestamp/t`、键、down/up、auto_repeat、source、frame_id 最近已捕获帧，供模仿学习对齐动作。
- `maps.jsonl`：会话地图结构快照/来源路径/SHA256/bounds/小地图内框等引用。

这些数据看起来用于后续行为克隆/状态估计研究，当前仅有数据集、GRU 检查点和临时实验产物；**没有训练/评测脚本进入版本化源码，也无单元测试依赖它们**。不要把 `monsters.jsonl` 的 track_id 误认为当前在线核心有跟踪器。

### 7.5 `logs/` 与 `tmp/`

- `logs/`：`main._run_logged` 每次实际运行生成的本地时间戳完整终端日志（当前工作区 8 个 `.log`，时间跨 2026-12-26～12-27）。忽略不入库，是诊断产物，不被代码回读为逻辑输入。
- `tmp/`：被忽略的开发草稿/诊断输出。现有约 148 个文件：`--snapshot`/调试日志 `a2.log,b2.log`；名字牌裁剪图；两个 `nameplate_init_20261226_*` 初始化诊断目录（基线/参考/逐探针 PNG、候选字形遮罩、manifest 等）；GRU 实验 `gru_v2_exp2/`、`gru_v2_opt_smoke/`（pt/metrics/curve/csv）及 zip/log；`train_v2_exp2.log`、`v2_dataset_audit.json`、`v2_debug_shadow*.json(l)` 数据审计/影子回放。它们不是生产依赖，也不应当作架构稳定接口；本次分析临时测试日志已清理。

### 7.6 测试地图（35 个模块，静态收集 485 个 `test_*`）

测试总体以离线合成/假对象为主，不抓真实屏幕、不加载真实生产 ONNX、不发真实键；少数直接读取工作区真实素材/录制/地图，因此对资产快照敏感。

| 测试文件 | 数量 | 覆盖职责 |
|---|---:|---|
| `test_anchor_recovery.py` | 12 | 名字牌丢失整轮同向动作串、五种原子动作时间线、低频节拍、配置校验/main 接线。 |
| `test_build_map.py` | 34 | record/build 离线流程；含真实录制快照验收：动作分类、平台数/折线 schema、rope-free 字段、GROUND/空中/爬绳划分。 |
| `test_build_map_layers.py` | 6 | 世界坐标跌落、弱瞬态轨迹、鲁棒合并、陡坡兜底等分层推断合成回归。 |
| `test_execution_duration.py` | 6 | main 运行时长 s/m/h/d 进位、999 边界、各退出路径打印。 |
| `test_exploration_freshness.py` | 9 | 探索陈旧度、有效访问停留、离场冷却/奖励恢复、探索路程折算。 |
| `test_frame_perf.py` | 13 | 假时钟 FPS/耗时数学、前台暂停不计、子层不重复扣残差、异常也计时、Navigator 实际埋点/NullProfiler。 |
| `test_hit_rate_grid.py` | 8 | 二维分桶对称/上下、Beta-Binomial+UCB、仅 hits/attempts、无 track_id/MISS。 |
| `test_hit_rate_report.py` | 14 | 技能 HTML 报告动态像素换算、原始计数、颜色/可靠边框、切换/点选。 |
| `test_hp_bar_sampling.py` | 16 | 新条/既有条缩短、一次真按一试验、多血条/群攻隔离、模糊与丢失丢弃不记 MISS。 |
| `test_humanlike_timing.py` | 12 | Beta/AR(1) 边界/形状、组合键错开、AttackRhythm 去聚类、脉冲软化、strength=0 回滚。 |
| `test_init_nameplate.py` | 5 | init 门面、默认参考资产、字形可见性、真名匹配判定、模板落盘。 |
| `test_jump_learning.py` | 21 | 候选臂、平滑/避让/探索策略、执行器按次归因、JSON 原子持久化/指纹/坏文件、生产接线。 |
| `test_keyboard_recored_logger.py` | 19 | 单调时钟、键名归一化、自动连发剔除、未闭合丢弃、人工回调忽略注入、SendInput 出口打点、报告统计。 |
| `test_learning_reports.py` | 10 | 爬绳/跳跃 HTML 精确百分比、未知维度扩展、可信颜色阈值、筛选、无时间序列声明、落盘接线。 |
| `test_live_map_preview.py` | 17 | 尾部增量读取、基线分界、滑动窗有界刷新、渲染计划，不创建真实 Tk。 |
| `test_live_overlay.py` | 8 | main 内置 HUD 语义：分数来自实际原始项、动作来自实际提交/执行状态、失败换层重决策等。 |
| `test_logger.py` | 4 | 统一日志格式/级别/参数着色等。 |
| `test_main_runtime.py` | 13 | 真实 `main.run_live` 主循环 + 假抓屏/模型/锚点/执行器，默认绑定/技能档案保存/攻击/急停/退出等接线。 |
| `test_map_canonicalization.py` | 5 | 重复表面碎片 canonical 合并/别名、未访问探索、可解释负分；部分硬编码真实地图。 |
| `test_map_recording_fixes.py` | 6 | 罗马数字地图名 OCR/文件名规范化、长录制实时预览有界刷新。 |
| `test_minimap_name.py` | 3 | 小地图标题 OCR、罗马后缀规范化/唯一前缀匹配，读取真实素材。 |
| `test_monster_group_bonus.py` | 5 | 跨平台群怪递减加权/封顶、只加成跨台、可影响 vs 下行探索的选择。 |
| `test_navigator_runtime.py` | 12 | 降频/滞回、执行每帧持续、D 前动态方向、无 ID 同平台重选。 |
| `test_platform_stability.py` | 23 | 平台粘性/重绑、多跳执行、下跳避绳、world-first 落地确认，来源为实机日志回归场景。 |
| `test_rope_launch_policy.py` | 10 | 扫掠抓绳成功率学习/宽侧/换档镜像、脉冲位移规划纯离线。 |
| `test_rope_learning_persistence.py` | 12 | 爬绳 JSON 往返、run2 恢复、瞬态不落盘、指纹/坏文件/原子写、生产接线。 |
| `test_rope_recovery.py` | 6 | 意外挂在绳中段识别、停发 MOVE、按 Up 到最近上平台并重同步。 |
| `test_rope_sweep_grab.py` | 68 | 最大测试文件：短助跑扫掠、原地微调回退、兜底巡逻不抢占、丢观测重同步、实测边优先等。部分用真实地图。 |
| `test_route_preview.py` | 25 | 原始最高怪→世界坐标路线（坡面步行/跳弧/下跳/绳/落地步行）→屏幕投影绘制。 |
| `test_skill_bindings.py` | 7 | 绑定格式/跨键/技能唯一/比例校验、每技能档案路径、显式攻击键。 |
| `test_takeover_guard.py` | 13 | 测谎仪模板/检测、循环鸣笛进程管理、F12/回车确认、main 锁存停机释放不发新键。 |
| `test_target_memory.py` | 16 | 确认框短时关联、occluded 仅保护/诊断不进候选、TTL/reset/原始低分带统计。 |
| `test_utility_decider.py` | 27 | 单列表可到达距离打分、UCB、软平台连续、方向/意图滞回、无持久 ID、未知格/冷却等。 |
| `test_vision.py` | 14 | 单输出 monster 解码、普通/端到端输出、ROI/缩放/NMS、旧多类 rope 被忽略、固定 v3s 路径。 |
| `test_yellow_dot.py` | 6 | 面积/形状质量优先、动态 ROI、遮挡保持不瞬移、静态装饰识别，读真实素材。 |

**本次实测基线（2026-12-27，`.venv/Scripts/python.exe -m unittest discover -s tests`）**：运行 485 项、约 33 秒，结果 `FAILED (failures=17, errors=1)`，并非全绿。失败集中在：

- `test_skill_bindings` / `test_main_runtime`：仍断言默认 `a/普通攻击`，实际根配置已是 `d/魔法双击`。
- `test_build_map`、`test_map_canonicalization`、`test_rope_sweep_grab` 多例：硬编码真实录制/地图的旧平台数、p 编号、绳拓扑或实测边；工作区录制与 `data/maps` 已重新生成/规范化后与快照期望不一致，其中一例抛 `AttributeError`。
- `test_live_overlay` 一例：失败换层后期望紧接 `ATTACK(pB)`，实际得到 `TRANSITION(pB)`，可能涉及行为/场景漂移，未在本次纯文档任务中改码诊断。

所以 DEV.md 区分“架构职责”与“当前测试健康度”；测试数量 485 由 AST 收集，以实际运行器的 `Ran 485 tests` 为准。

---

## 8. 文档漂移、风险与演进建议

### 8.1 已确认的文档/代码漂移

| 来源 | 旧描述 | 当前代码事实 |
|---|---|---|
| `README.md` 特性/目录/测试 | 只有 `mc_vision_v2.onnx`；`navigator.py`、`reactive_combat.py`、`attack_range_learner.py`、`attack_feedback.py`、`sim_harness.py` 等文件；7 测试模块 83 项；`data/learned_attack_ranges.json`；推荐 `main.py --map ...` 小范围 | 生产 `mc_vision_v3s.onnx`；决策/执行在 `navigator/` 包，旧模块不存在；35 模块收集 485 项；学习档案按技能/地图分文件；默认 OCR 自动选图、`--map` 是可选手动覆盖；快速开始代码块围栏也不完整。 |
| `config.py` 顶部注释 | “只保留新栈实际读取的参数”“唯一配置来源” | 根 config 仍含旧选怪/数字伤害/固定平台路径等未直接引用键；决策/动作/学习参数另有多个 dataclass 默认，根并非唯一。 |
| `vision.py` / `main.py` 模型说明 | README 仍 rope | 这两处已更新为 v3s 只 monster、绳来自地图；以它们为准。 |
| `navigator/execution.py` 顶部 docstring | PATROL “在当前平台边缘间往返”等旧描述 | 实际 `_step_patrol` 是视口覆盖区间 + TTL，已看全原地观察；类本质保留物理宏但顶层已非三状态 Utility 之前的内核。 |
| `debug.py` 旧注释/`debug_overlay` 部分词句 | 绳黄框/旧注意力等残留措辞 | 现行模型不输出绳；HUD 绳/冷却/平台要素来自地图/planner；能力以函数实现与 `LiveOverlayPresenter` 为准。 |
| `transparent_overlay.py` docstring | “自动化入口 main.py 不导入本模块” | `main.py` 顶层导入 `debug_overlay`，`--overlay` 直接用 `TransparentOverlay`；默认不加该开关不创建显示窗口。 |
| `verify_keyboard_executor.py` docstring | 默认 a/普通攻击所以按一次 A | 默认绑定现为 d/魔法双击；实现动态读绑定，文档示例过期。 |
| `keyboard_executor` 异常 docstring | “例如爬绳看门狗确认已回落起点”旧用途 | 现在 `main` 广泛用于新导航命令替换、攻击重规划、退出关闭取消。 |
| README/注释中的测试命令示例 | `test_navigator_states.py` 等不存在 | 用 `unittest discover -s tests` 或现有 35 文件。 |

### 8.2 主要架构风险（按影响排序，未实施修改）

1. **`NavigationExecutor` 是最高风险的上帝类**：105 方法/131 状态属性、2704 行，平台估计、跳跃/下落/攀爬宏、扫掠自学习、脉冲对准、出招复核、档案写盘相互可见。一个局部 bug 可能跨越物理动作与持久化；难以隔离测试和维护不变式。建议沿接缝拆成纯策略/平台跟踪器/JumpMacro/DropMacro/RopeMacro/学习的协作者，保留 `execution.NavigationExecutor` 薄编排门面；先以现有测试作特征测试再渐进搬迁。
2. **`main` 过程式编排过重**：组合根与业务策略混合，23 个具体依赖、约 774 行的单函数，含线程、采样、调度、锚点恢复与清理；修改需要理解全过程。可提取“帧感知结果/动作作业调度器/退出清理”小对象，注入依赖，降低对 `navigator.decider/planner/executor._store` 的访问。
3. **配置碎片与隐式全局**：根 config + 多套 dataclass/硬编码；默认键、阈值、目录分散，测试已出现默认绑定漂移。建议给运行配置一个只读聚合/显式 settings，生产只注入不直接读全局；清理旧键并在各配置 docstring 标明唯一 owner。
4. **持久化与展示耦合**：HitRateGrid.save 同步触发 matplotlib/JPG/HTML；rope/jump store 同步触发报告并用 `print_report` 类展示。若在实时结算线程保存，派生渲染耗时/失败会拖慢或复杂化反馈路径。可保留“同快照”，但把渲染改成可失败、可延迟的后置订阅/任务，领域包只依赖渲染端口。
5. **导航领域依赖 motor 具体类型和方向常量**：`KeyTimeline` 作为 `NavCommand` 契约合理但使契约与动作计划层绑定；更明显的是 `map_data/routing/connectivity/utility` 为 `DIR_LEFT/DIR_RIGHT` 仅导入 `humanlike_control`。应把中性方向/单位常量下沉到独立无依赖模块；输出端口用协议边界更清晰。
6. **可选诊断并非真正可选**：`main` 顶层导入 `debug_overlay` 拉入 supervision/cv2，即使不用 `--overlay`；`navigator` eager exports 让离线工具也加载全部运行时模块；`hit_rate_grid` 仅保存时才拉 matplotlib。按需懒加载或分拆包门面可降低部署/启动耦合。
7. **真实资产/快照测试脆弱**：硬编码旧平台/边/默认绑定导致 17 failures+1 error；这既掩盖新回归，也说明数据资产、算法与测试基线需一起版本化。应为真实录制验收夹具明确版本/期望生成方式，把策略单元测试与资产快照验收分层；定位 `test_live_overlay` 行为差异后再决定改期望还是修实现。
8. **打包/环境说明不统一**：pyproject 的 console script 指向不存在模块、uv.lock 与 requirements 手装 RapidOCR 分离、Python 版本说明 3.11/3.12 混用。当前只适合从根目录脚本运行；若要可安装包需统一布局与依赖声明（尤其是 DirectML 与 RapidOCR 的 --no-deps 约束）。

### 8.3 阅读/修改入口速查

| 想改什么 | 首看文件 | 连带需要理解 |
|---|---|---|
| 调整出招/探索权重、新增候选类型 | `navigator/utility.py` + `navigator/config.py` | `hit_rate_grid` 估值、`routing` 代价、core 降频/滞回、debug 分数显示、test_utility_decider。 |
| 改平台分配/换层/爬绳物理 | `navigator/execution.py` + `navigator/config.py` | `routing` 下一跳、`map_data` 容差、core resync/invalidation、main job token、平台/绳索测试。 |
| 改模型/输入尺寸/检测输出 | `scripts/vision.py` + 根 `config.py` | main/debug 感知、debug_overlay Detection、hp bar boxes、名字牌/黄点不受影响；test_vision。 |
| 改技能/键位/技能档案 | 根 `config.SKILL_KEY_BINDINGS` + `skill_bindings.py` | Ctrl main 出招/采样/日志、verify/debug、hit_rate_grid 路径与报告、相关测试。 |
| 改命中学习/血条证据 | `hit_feedback.py` → `hp_bar_sampling.py` → `hit_rate_grid.py` | main 回调/保存、utility 奖励/资格、JPG/HTML、test_hp_bar_sampling/grid/report。 |
| 改地图推断/录制格式 | `record_map.py` → `build_map.py` + `map_preview_template.html` | `map_data.load_map`、`connectivity`/routing schema、`live_map_preview`、debug、地图/录制测试、现有 data 资产需重建。 |
| 改爬绳/跳跃学习 | `navigator/rope_launch.py`/`jump_learning.py` + `*_learning.py` | execution 调用的时机与结算、config 阈值、档案指纹/恢复、报告、main 摘要。 |
| 改安全/键时序 | `humanlike_timing.py`/`humanlike_control.py` → `keyboard_executor.py` → `win32_input.py` | main AttackRhythm/sampler busy/取消与退出、real-key verify、takeover guard、timing/executor 测试。 |
| 改 HUD/调试图 | `debug_overlay.py`、`transparent_overlay.py`、`route_preview.py`、`debug.py` | Navigator 公共/内部状态、planner、vision 类型、可离线测 render；不要引入发键/写状态副作用。 |

---

*本文件只描述与分析当前实现；除新增本文件外未改动任何源码、测试或运行数据。*
