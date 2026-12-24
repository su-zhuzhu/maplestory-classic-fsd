# MapleStory Classic FSD

冒险岛领域的 Tesla FSD：只读游戏画面，用 ONNX 模型实时推理 **怪物 / 绳子**，由 `Navigator` 的三状态闭环（`FIGHT_ON_PLATFORM` / `PATROL` / `TRANSITION`）做打怪、巡逻、跳台、下跳、爬绳决策，并发送真实按键。

> **仅用于计算机视觉、状态机与控制逻辑的学习与研究。** 自动化脚本几乎必然违反网络游戏用户协议，可能导致账号被处罚或封禁；请自行评估风险，建议仅在测试账号/离线环境使用，本项目不对任何账号或数据损失负责。请遵守所在地区法律与游戏服务条款，不要用于商业代练或破坏他人游戏体验。

## 特性

- **单模型视觉感知**：`models/mc_vision_v2.onnx`（输入 640；新版仅 `monster`，旧模型的 `rope` 输出也会被忽略），`onnxruntime-directml` 推理，`dxcam` 抓屏、`mss` 兜底。攀爬与地图采集只依据地图 JSON 和玩家轨迹。
- **角色与全局定位**：名字牌模板锚点（整块相关匹配，底部被遮挡时用可见顶部行模糊匹配）+ 小地图黄点全局坐标（逐帧动态定位小地图内框）。
- **三状态闭环决策**：同层压制战斗、平台巡逻、跨层 `JUMP_UP` / `DROP_DOWN` / `CLIMB_UP` / `CLIMB_DOWN`；同层最近优先并带切换防抖，异层最近可达优先。
- **技能射程自学习**：主动向外试探、命中/未命中归因（只认血条新出现或同条填充确实减少）、`data/learned_attack_ranges.json` 持久化。
- **拟人化与安全执行**：随机化按键时序与输入限频；切出游戏自动隐藏或暂停；`main.py` 普通权限启动时自动请求 UAC 提权。
- **只读可视化审查**：`scripts/debug.py` 用透明置顶点击穿透叠加层显示检测框、注意力框、玩家框与 HUD。
- **离线地图工具链**：`record_map.py` 录制视角与按键轨迹，`build_map.py` 离线拟合平地/斜坡折线平台与绳子附着关系，自动生成 `data/maps/<地图名>.json` 与预览图。

## 环境要求

- Windows 10/11 x64（代码依赖 Win32 API、UAC、DXGI Desktop Duplication）。
- Python 3.10+，本项目在 **Python 3.11.8** 下验证。
- 已校准的游戏窗口：标题严格等于 `config.WINDOW_TITLE_KEYWORD`（默认 `冒险岛怀旧服`），客户区默认按 `1366x768` 处理。换分辨率、系统缩放或窗口标题前需自行检查 `config.py` 与相关标定。
- 真实发键需要管理员权限；测试模式不需要游戏、不需要管理员，也不会抓屏或发键。

## 安装

```powershell
git clone <你的仓库地址> maplestory-classic-fsd
cd maplestory-classic-fsd
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# OCR 运行时必须加 --no-deps，避免它把 DirectML 版 onnxruntime 替换成 CPU 版
.venv\Scripts\python.exe -m pip install --no-deps rapidocr-onnxruntime==1.4.4
```

- 必须使用 `onnxruntime-directml`，不要与 CPU 版 `onnxruntime` 或 `onnxruntime-gpu` 混装。
- `dxcam` 安装失败时会自动退回较慢的 `mss` 抓屏；OCR 依赖缺失时地图名识别失败并退回临时平台预览，不会直接崩溃。

## 快速开始

在项目根目录执行：

````powershell
# 只读实时预览：不读键盘、不发键、不写学习账本（推荐先跑这个确认检测/锚点/地图识别正常）
.venv\Scripts\python.exe scripts\debug.py

# 实际自动打怪：自动请求 UAC；持续运行不限时；F12 / Ctrl+C 急停并松键
.venv\Scripts\python.exe scripts\main.py

**运行期注意**：`main.py` 每次实际运行都会在 `logs/` 写一份本地时间戳的完整终端日志（`--help` 与 UAC 父进程不写），日志目录已忽略不入库。运行中角色会真实移动和攻击，请把游戏窗口切到前台并停在安全位置。若异常退出时终端提示仍有按键未被确认松开，请先人工确认游戏/桌面的按键状态。

## 录制与构建地图

```powershell
# 只读录制：自动识别小地图名 -> data\recordings\<地图名>.jsonl；游戏不在前台自动暂停采样；Ctrl+C 保存
.venv\Scripts\python.exe scripts\record_map.py

# 离线批量：处理 data\recordings 顶层全部 *.jsonl -> data\maps\<地图名>.json + 自包含的 <地图名>_preview.html（真实空间叠加、邻接矩阵、分层拓扑有向图、纯平台/绳骨架；不再生成 PNG）
.venv\Scripts\python.exe scripts\build_map.py

- 录制内容为每帧的锚点/黄点/按住键/绳框数值，不保存游戏截图；`record_map.py` 只读键盘钩子，不注入按键。
- `build_map.py` 会尝试剔除跳跃、爬绳、受击击飞、走落等非地面帧，再把地面轨迹聚类并拟合为有序折线平台 `points`；预测结果仅供参考，新地图务必结合 `_preview.png` 人工检查。

## 目录结构

```text
.
├── config.py                      # 唯一运行配置：窗口/抓屏/推理阈值/锚点/受击证据/同层容差
├── requirements.txt               # Python 依赖及安装注意事项
├── LICENSE                        # MIT 许可证
├── .gitignore / .gitattributes    # 忽略本机环境与运行期输出；标记二进制素材
├── assets/
│   ├── nameplate.png              # 名字牌模板（运行时锚点匹配）
│   ├── full.png                   # 1366x768 回归截图：小地图标题 OCR / 名字牌锚点测试素材
│   └── minimap_magic_forest_north.png  # 小地图黄点回归素材
├── data/
│   ├── learned_attack_ranges.json # D 技能射程学习进度（运行期自动读写；仓库附当前快照）
│   ├── maps/
│   │   ├── 魔法密林北郊.json       # build_map 输出的平台折线/绳子拓扑
│   │   └── 魔法密林北郊_preview.html
│   └── recordings/
│       └── 魔法密林北郊.jsonl      # record_map 原始录制（约 5000 帧数值轨迹）
├── models/
│   └── mc_vision_v2.onnx          # 唯一视觉模型（新版仅 monster）
├── scripts/
│   ├── main.py                    # 自动打怪总控（UAC、真实键盘、日志）
│   ├── debug.py                   # 只读叠加预览；--snapshot 定时存带框合成图到 tmp/
│   ├── verify_keyboard_executor.py# 真实键盘执行器单次 D 冒烟
│   ├── record_map.py / build_map.py  # 地图录制 / 离线地图推断
│   ├── vision.py             # ONNX 推理、NMS、Detection
│   ├── screen_capture.py          # dxcam 优先、mss 兜底的客户区抓屏
│   ├── progressive_anchor.py      # 名字牌渐进扩搜锚点
│   ├── nameplate_matcher.py       # 名字牌模板/遮挡模糊匹配
│   ├── minimap_name.py            # 小地图地名 OCR 与文件名规范化
│   ├── hit_feedback.py            # 血条等只读受击证据检测
│   ├── navigator.py               # 三状态决策内核 + 地图/绳子拓扑 + 注意力框
│   ├── humanlike_control.py       # 动作时序、拟人抖动、随机化
│   ├── reactive_combat.py         # 怪物跟踪轨迹与反应式选怪基础类型
│   ├── attack_range_learner.py    # 射程学习/主动测距/命中统计/JSON 持久化
│   ├── attack_feedback.py         # 探针绑定与命中归因纯逻辑
│   ├── keyboard_executor.py       # 按键时间线调度、前台门控、F12/异常松键
│   ├── win32_input.py             # SendInput 扫描码后端与键位映射
│   ├── elevation.py               # UAC 提权重启
│   ├── run_logging.py             # main 运行日志双写
│   └── transparent_overlay.py     # debug 专用透明叠加层（排除抓屏）
├── tests/                         # 7 个离线测试模块 + sim_harness.py 仿真夹具（83 项）
├── logs/                          # 运行期日志（自动生成，不纳入版本控制）
├── tmp/                           # --snapshot 输出目录（自动生成，不纳入版本控制）
└── .venv/                         # 本机虚拟环境（不纳入版本控制）
````

## 测试

```powershell
# 在项目根目录运行全部离线测试（当前 83 项通过）
.venv\Scripts\python.exe -m unittest discover -s tests

# 单独运行某个测试文件，例如
.venv\Scripts\python.exe tests\test_navigator_states.py -v
```

测试只使用假时钟、假后端、假抓屏/假执行器与合成轨迹；不会抓取真实屏幕、加载真实模型、发送真实键盘输入或修改 `data/` 下的进度文件，日志测试也使用临时目录。少数测试会读取仓库里的回归截图和 `data/maps/魔法密林北郊.json` 验证真实素材上的标定/拓扑行为。

## 配置与数据说明

- 改参数先看 `config.py`：窗口标题、期望客户区尺寸、抓屏后端、置信度阈值、名字牌阈值、受击证据阈值、同层容差与目标切换改善量都在这里；决策层动作阈值集中在 `navigator.NavigatorConfig`。
- `data/learned_attack_ranges.json` 是运行期学习状态，`main.py` 实机会更新它；仓库附带的是一份已探测过的快照，想从空白开始可自行备份后删除（程序会重新创建）。测试不会改它。
- 新增地图的推荐流程：`record_map.py` 录制 → `build_map.py` 生成并检查 `_preview.html` → `debug.py` 只读确认选怪/换层 → `main.py --map ...` 小范围试跑。不同地图的小地图面板尺寸可能不同，黄点 ROI 为逐帧动态测量。
- 回归素材 `assets/full.png`、`assets/minimap_magic_forest_north.png` 是游戏内截图，包含游戏角色/NPC 名称等画面内容；若公开仓库前需要脱敏，请同步评估依赖像素的回归测试。

## License

[MIT](LICENSE) © 2026 zhouyu。游戏画面、商标及其他第三方内容的权利仍归各自权利人所有。
