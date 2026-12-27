# -*- coding: utf-8 -*-
"""scripts/debug.py —— 人工审核只读预览（不发键、不录制地图、不写学习网格）。

只读复用生产感知与新的无 ID Utility 决策：
  * 抓帧 -> ONNX(仅 monster) -> 名字牌锚点/小地图黄点 -> 当前帧无 ID 怪框 -> Navigator.update 只读预演；
  * 透明叠加层只画：supervision 圆角怪物框（框上方标出当前帧检测置信度与最近预览拍单列表里的 Utility 分数，格式 `置信度 · 分数` 如 `0.93 · 906.5`；无有效置信度时只显示分数 `906.5`）、绳细黄框、玩家粉色锚点框、
    检测到的原始血条框（洋红，无 track_id/HIT 标签）、当前预览决策的行动提示，以及画面内可见平台在可见部分水平中点处的
    黑底白字小标签 `PLAT #<id>`（p3 显示为 PLAT #3，随地图/玩家位置移动）；不再有攻击距离框或顶部信息框/HUD；
  * 行动提示严格跟随预览决策的实际胜者（不是简单取原始最高分），且两者互斥：
      - ATTACK：只把实际目标怪的圆角框改成更粗亮绿框（不加任何额外文字），表示当下去打；不画寻怪路线；
      - MOVE / TRANSITION 且胜者是有世界坐标的高分怪：只画“我脚下 -> 该怪脚下”的路线并标 SEEK，表示去寻这只怪；无攻击提示；
      - PATROL（本层沿平台坡面到折返点）或探索空平台（patrol_platform 的跨层路线）：画青色/换层颜色路线并标 PATROL，带方向箭头；
        不显示攻击提示，也不冒充 SEEK 怪目标。
    路线同/异平台地面步行青色沿坡面曲线，JUMP_UP 橙色示意弧、DROP_DOWN 紫红映射线、CLIMB_UP/DOWN 绿色沿绳竖线；
    异平台来自与执行层同一 TravelPlanner.plan（含失败封锁），仅 debug 示意，不参与决策/执行/学习。
  * 终端在决策变化时打印 intent/target_platform_id/direction/score；不再有注意力框、旧三状态、旧学习器/命中归因；
  * debug 只做只读预览、不发送任何按键、不录制地图、不启动实时地图子进程；人工键盘通过 keyboard_recored_logger 的
    pynput 只读事件回调记录（不拦截/不注入，长按自动连发标 auto_repeat 不计新按键），退出时打印 KEYBOARD_REPORT；录制地图请使用 record_map.py。
  * 默认像 main.py / record_map.py 一样：普通权限启动时先请求 UAC 提权并在新管理员窗口运行，保证只读键盘钩子与提权游戏同权限；
    --no-elevate 仅诊断用（可能只记录到普通权限终端按键、收不到提权游戏的人工按键）；--pause-on-exit 供提权子进程退出时保留窗口。
  * --snapshot 定期存合成 PNG 到 tmp/。游戏不在前台自动隐藏暂停；Ctrl+C 结束。
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import supervision as sv

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (ROOT_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import config as cfg  # noqa: E402
from elevation import relaunch_elevated  # noqa: E402
from screen_capture import ScreenCapturer  # noqa: E402
from transparent_overlay import TransparentOverlay  # noqa: E402
from progressive_anchor import ProgressiveNameplateAnchor as PlayerPixelAnchor  # noqa: E402
from vision import (  # noqa: E402,F401
    MODEL_PATH, INFER_ROI, MONSTER_CONF_THRESHOLD,
    NMS_IOU_THRESHOLD, MAX_DETECTIONS, Detection, YoloOnnxModel,
)
from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
from skill_bindings import active_skill_binding, format_binding, load_skill_bindings, skill_paths  # noqa: E402
from hp_bar_sampling import SampleBox  # noqa: E402
from hit_feedback import detect_hp_bars  # noqa: E402
from humanlike_control import HumanlikeConfig  # noqa: E402
from navigator import (  # noqa: E402
    INTENT_ATTACK, INTENT_PATROL, Navigator, NavigatorConfig, Observation, MapData, load_map, MinimapYellowDotProvider,
    RoutePreview, build_patrol_route_preview, build_route_preview, chosen_monster_item, chosen_patrol_item,
)
from minimap_name import MinimapNameReader, resolve_existing_map  # noqa: E402
from logger import enable_console_ansi, get_logger  # noqa: E402
import keyboard_executor as ke  # noqa: E402
import keyboard_recored_logger as kbrec  # noqa: E402

SNAPSHOT_DIR = ROOT_DIR / "tmp"
SNAPSHOT_INTERVAL_SEC = 5.0
PLAYER_ANCHOR_VALID_SOURCES = ("nameplate", "last_pixel")
FONT_FACE = cv2.FONT_HERSHEY_SIMPLEX
TEXT_OUTLINE_BGRA = (0, 0, 0, 235)
log = get_logger("debug")


# 纯绘制/投影在 debug_overlay.py，独立 debug 预览与 main.py --overlay 共用同一套样式与函数。
from debug_overlay import (  # noqa: E402,F401
    _clip_segment_to_rect, _clamp_box, _draw_platform_labels, _draw_rope_cooldowns, _format_platform_label, _make_text_panel,
    _match_target_detection, _monster_score_map, _monster_item_map, _paste_opaque_panel, _put_label, _visible_platform_centers,
    _world_to_screen, compose_snapshot, project_route, render_overlay_layer, save_snapshot_png,
    PLAYER_BOX_WIDTH, PLAYER_BOX_HEIGHT, PLAYER_BOX_THICKNESS, BAR_COLOR,
    PLAYER_COLOR, TEXT_COLOR, SCORE_MATCH_TOL_PX, MONSTER_BOX_COLOR, ATTACK_HINT_COLOR, MONSTER_BGR,
    ATTACK_HINT_BGR, MONSTER_BOX_THICKNESS, ATTACK_HINT_THICKNESS, MONSTER_BOX_ANNOTATOR,
    ATTACK_BOX_ANNOTATOR, MONSTER_LABEL_ANNOTATOR, ROUTE_WALK_COLOR, ROUTE_JUMP_COLOR, ROUTE_DROP_COLOR,
    ROUTE_CLIMB_COLOR, ROUTE_COLORS, FONT_FACE, TEXT_OUTLINE_BGRA,
)

def _format_decision(nav_step, nav: Navigator) -> str:
    dec = getattr(nav_step, "decision", None)
    if dec is None:
        txt = "DECISION -"
    else:
        txt = f"{dec.intent} target={dec.target_platform_id or '-'} dir={dec.direction or '-'} score={dec.score:.1f}"
    # debug 只读打分预览：不驱动有状态执行器，因此不显示宏阶段/理想命令，避免被误读为实际发键。
    return f"{txt} | preview_only (no executor)"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="debug.py 只读审核预览（默认自动请求UAC提权；不录制地图/不发键；只读回调记录人工按键）")
    parser.add_argument("--snapshot", action="store_true", help=f"每 {SNAPSHOT_INTERVAL_SEC:g} 秒保存带框合成 PNG 到 {SNAPSHOT_DIR}")
    parser.add_argument("--no-elevate", action="store_true", help="诊断用：不提权（可能只记录到普通权限终端按键，收不到提权游戏的人工按键）")
    # relaunch_elevated 会给管理员子进程追加 --pause-on-exit，让结束/报错信息留在新窗口；必须显式接收。
    parser.add_argument("--pause-on-exit", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _pause_on_exit() -> None:
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            input("\n" + log.format("INFO", "按回车键退出..."))
    except (EOFError, KeyboardInterrupt):
        pass


def _run_debug(args: argparse.Namespace) -> int:
    rx, ry, rw, rh = INFER_ROI
    log.info("只读 Utility 预演（不发送任何按键/鼠标、不录制地图、不写技能命中率档案）；地图录制请使用 record_map.py")
    try:
        bindings = load_skill_bindings(cfg.SKILL_KEY_BINDINGS)
        active_binding = active_skill_binding(bindings)
        skill_json_path, _skill_jpg_path = skill_paths(active_binding.skill, cfg.SKILLS_DIR)
    except Exception as exc:
        log.error(f"启动失败：技能按键绑定配置无效：{exc}")
        return 1
    log.info(f"只读预演当前生效技能：{format_binding(active_binding)}；档案只读路径={skill_json_path}")
    log.info(f"推理活动带 ROI=(x={rx}, y={ry}, w={rw}, h={rh})；只画无 ID 框：怪物红/玩家粉/原始血条洋红；绳只画地图数据；决策只打印终端")
    log.info("怪物标签=置信度 · UtilityAI总分 · 攻击距离分（三个数字；攻击距离分是该怪计入 Utility 的距离成本 walk_cost：同平台=abs(dx)px，跨平台=路网+落点后步行成本）")
    if not MODEL_PATH.is_file():
        log.error(f"启动失败：找不到合并视觉模型：{MODEL_PATH}")
        return 1
    try:
        model = YoloOnnxModel(
            MODEL_PATH, display_name=MODEL_PATH.stem,
            conf_thresholds={"monster": MONSTER_CONF_THRESHOLD},
            max_detections={"monster": MAX_DETECTIONS["monster"]},
            nms_iou=NMS_IOU_THRESHOLD,
        )
    except Exception as exc:
        log.error(f"启动失败，模型加载失败：{type(exc).__name__}: {exc}")
        return 1
    try:
        player_anchor = PlayerPixelAnchor()
    except Exception as exc:
        log.error(f"启动失败：名字牌锚点初始化异常（{type(exc).__name__}: {exc}）；请先运行 python scripts/init.py 初始化名字牌。")
        return 1
    if not player_anchor.available:
        log.error(f"启动失败：玩家名字牌锚点不可用（{player_anchor.error}）；请先运行 python scripts/init.py 初始化名字牌。")
        return 1

    hcfg = HumanlikeConfig()
    nav_cfg = NavigatorConfig(feet_offset_y_px=float(cfg.PLAYER_FEET_OFFSET_Y_PX),
                              same_layer_y_tol_px=float(cfg.SAME_LAYER_Y_TOLERANCE))
    # 只读加载当前生效技能的档案；persist_path=None 复制到内存后不再保存/写盘。
    try:
        loaded_grid = HitRateGrid(HitRateConfig(persist_path=skill_json_path), skill_name=active_binding.skill)
        for w in loaded_grid.load_warnings:
            log.warning(w)
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False, skill_name=active_binding.skill)
        grid._cells = {k: list(v) for k, v in loaded_grid._cells.items()}
    except Exception as exc:
        log.warning(f"只读技能命中率档案加载失败（{exc}）；预演用空档案。")
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False, skill_name=active_binding.skill)
    world_provider = MinimapYellowDotProvider()
    map_reader = MinimapNameReader()
    map_pending = True
    map_ocr_fails = 0
    map_data = MapData()
    navigator = Navigator(map_data, grid=grid, hcfg=hcfg, config=nav_cfg, rng=__import__("random").Random())

    snapshot_enabled = bool(args.snapshot)
    snap_seq = 0
    last_snapshot_t = float("-inf")
    if snapshot_enabled:
        try:
            SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            log.warning(f"--snapshot 无法创建目录 {SNAPSHOT_DIR}（{exc}），本次不存图。")
            snapshot_enabled = False

    game_title = str(cfg.WINDOW_TITLE_KEYWORD)
    capturer: ScreenCapturer | None = None
    overlay: TransparentOverlay | None = None
    paused = False
    frames = 0
    nav_step = None
    last_nav_log = None
    window_t = time.perf_counter()
    # 人工侧键盘记录：pynput 只读事件回调（on_press/on_release）-> KeyboardRecoredLogger；不拦截/不注入/不回放。
    manual_key_recorder = kbrec.KeyboardRecoredLogger(source=kbrec.SOURCE_MANUAL)
    manual_key_listener = kbrec.ManualKeyboardListener(manual_key_recorder)
    try:
        capturer = ScreenCapturer()
        game_hwnd = ke.find_visible_windows_exact_title(game_title)
        if not game_hwnd:
            log.error(f"启动失败：没有找到标题正好为“{game_title}”的可见游戏窗口。")
            return 2
        capturer._hwnd = game_hwnd[0]
        region = capturer.locate_client()
        overlay = TransparentOverlay(region["left"], region["top"], region["width"], region["height"])
        if not overlay.capture_excluded:
            log.warning("系统拒绝了叠加层抓屏排除设置，若出现框套框请告诉我。")
        if manual_key_listener.start():
            log.info("人工键盘记录已启动：只读事件回调，不拦截/不注入；长按自动连发标 auto_repeat 不计新按键，退出时打印 KEYBOARD_REPORT。")
            if not ke.is_process_elevated():
                log.info("提示：当前终端非管理员；若游戏以管理员运行且记录不到人工按键，请用管理员终端启动 debug.py。")
        else:
            log.warning(f"人工键盘监听启动失败：{manual_key_listener.error} -> 预览继续，但本次不记录人工按键。")
        log.info("只读预览已启动：透明置顶点击穿透；切出游戏自动隐藏暂停，Ctrl+C结束。")
        while True:
            if not ke.game_is_foreground(game_title, game_hwnd[0]):
                if not paused:
                    overlay.hide()
                    if player_anchor is not None:
                        player_anchor.reset()
                    navigator.reset()
                    nav_step = None
                    last_nav_log = None
                    log.info("游戏不在前台，已隐藏叠加层并暂停；切回游戏后自动继续。")
                    paused = True
                time.sleep(0.03)
                continue
            try:
                frame = capturer.grab()
                region = capturer.locate_client()
                now = time.perf_counter()
                if map_pending:
                    detected_name = map_reader.read(frame)
                    if detected_name:
                        _name, map_file = resolve_existing_map(cfg.DATA_DIR / "maps", detected_name)
                        if map_file is None:
                            # 多个同基础罗马后缀候选无法可靠消歧：保持不确定，不加载任一猜测地图。
                            map_ocr_fails += 1
                            if map_ocr_fails == 1:
                                log.warning(f"小地图地图名OCR=「{detected_name}」存在多个同基础地名的罗马后缀候选，无法可靠消歧 -> 保持不确定，不加载猜测地图")
                            if map_ocr_fails >= 5:
                                map_pending = False
                                log.warning("小地图地图名无法可靠消歧 -> 仅用临时平台预览；debug 不录制地图，可用 --map 指定明确地图。")
                            time.sleep(0.01)
                            continue
                        if _name and _name != detected_name:
                            log.info(f"小地图地图名OCR=「{detected_name}」-> 地图库规范名=「{_name}」")
                        map_data = load_map(map_file)
                        navigator = Navigator(map_data, grid=grid, hcfg=hcfg, config=nav_cfg, rng=__import__("random").Random())
                        map_pending = False
                        last_nav_log = None
                        log.info(f"小地图地图名=「{detected_name}」 -> {map_file} | 平台={len(map_data.platforms)} 绳子={len(map_data.ropes)}")
                    else:
                        map_ocr_fails += 1
                        if map_ocr_fails >= 5:
                            map_pending = False
                            log.warning("小地图地图名OCR失败 -> 仅用临时平台预览；debug 不录制地图，需要录制请使用 record_map.py。")
                        time.sleep(0.01)
                        continue
                detections: list[Detection] = []
                for _m in (model,):
                    detections.extend(_m.detect(frame))
                player_center: tuple[float, float] | None = None
                if player_anchor is not None and player_anchor.available:
                    ax, ay, anchor_source = player_anchor.locate(frame, now, tuple(cfg.PLAYER_CENTER_FALLBACK))
                    if anchor_source in PLAYER_ANCHOR_VALID_SOURCES:
                        player_center = (float(ax), float(ay))
                world_pos = world_provider.get_world_pos(frame, now, anchor=player_center)
                monster_dets = [d for d in detections if d.cls_name == "monster"]
                # 只读预览：只做平台同步与降频 Utility 打分；不调用有状态执行器 step，不推进/锁存任何宏动作。
                nav_step = navigator.preview_update(Observation(
                    now=now, anchor=player_center, world=world_pos,
                    monsters=tuple(monster_dets) if player_center is not None else (),
                    active_token=None, viewport_width=float(region["width"]),
                ))
                txt = _format_decision(nav_step, navigator)
                if txt != last_nav_log:
                    last_nav_log = txt
                    log.info(f"{time.strftime('%H:%M:%S')} {txt}")
                bars = ()
                if getattr(frame, "ndim", 0) == 3:
                    boxes = tuple(SampleBox(float(d.x1), float(d.y1), float(d.x2), float(d.y2)) for d in monster_dets)
                    try:
                        bars = detect_hp_bars(frame, boxes)
                    except Exception:
                        bars = ()
            except Exception as exc:
                if not paused:
                    overlay.hide()
                    if player_anchor is not None:
                        player_anchor.reset()
                    navigator.reset()
                    nav_step = None
                    last_nav_log = None
                    log.error(f"已暂停：{type(exc).__name__}: {exc}")
                    paused = True
                time.sleep(0.25)
                continue
            if paused:
                overlay.show()
                paused = False
                window_t = time.perf_counter()
                frames = 0
                log.info("已恢复显示。")
            overlay.x, overlay.y = region["left"], region["top"]
            # 行动提示严格跟随预览决策的实际胜者：ATTACK=仅边框变粗绿（不附加文字）；MOVE/TRANSITION 接近高分怪=只画寻怪路线；
            # PATROL/探索空平台不画怪路线也不显示攻击提示。两种提示互斥，避免“给攻击目标又画寻路”的语义冲突。
            route_preview = None
            route_screen: tuple = ()
            route_label = None
            attack_hint = None
            decision = nav_step.decision if nav_step is not None else None
            try:
                chosen_item = chosen_monster_item(decision)
                real_here = (player_center is not None and world_pos is not None
                             and navigator.current_platform is not None and str(navigator.current_platform.id) != "__temp__")
                if chosen_item is not None and player_center is not None and world_pos is not None:
                    if decision.intent == INTENT_ATTACK:
                        # 只给决策选中的那只怪发攻击提示；若它刚好移出当前帧/匹配不上，本帧宁可不标也不抓别只。
                        hit_idx = _match_target_detection(detections, chosen_item, player_center, world_pos, nav_cfg)
                        if hit_idx is not None:
                            attack_hint = (hit_idx, float(chosen_item.score))
                    elif real_here:
                        # 去寻怪：仅当胜者确实是 routable 的目标怪时画路线；与执行层共用 TravelPlanner 路网。
                        route_preview = build_route_preview(navigator.planner, navigator.current_platform, world_pos,
                                                            chosen_item, now, nav_cfg)
                        route_screen = project_route(route_preview, player_center, world_pos, nav_cfg)
                        if route_preview is not None and route_screen:
                            route_label = (f"SEEK -> {route_preview.target_platform_id} score={route_preview.target_score:.1f} "
                                           f"cost={route_preview.total_cost_px:.1f}px hops={route_preview.hops}"
                                           + (" (same platform)" if route_preview.same_platform else ""))
                        else:
                            route_preview, route_screen, route_label = None, (), None
                elif decision is not None and decision.intent == INTENT_PATROL and real_here:
                    # 原始预览未驱动执行器：用 facing 作为预览方向；真实方向由 main 的 presenter 从执行器保持键读取。
                    direction = decision.direction or navigator.facing
                    route_preview = build_patrol_route_preview(navigator.planner, navigator.current_platform,
                                                               world_pos, direction, nav_cfg)
                    route_screen = project_route(route_preview, player_center, world_pos, nav_cfg)
                    if route_preview is not None and route_screen:
                        route_label = f"PATROL {navigator.current_platform.id} -> {str(direction).upper()}"
                    else:
                        route_preview, route_screen, route_label = None, (), None
                elif decision is not None and real_here:
                    patrol_item = chosen_patrol_item(decision)
                    if patrol_item is not None:
                        route_preview = build_route_preview(navigator.planner, navigator.current_platform, world_pos,
                                                            patrol_item, now, nav_cfg)
                        route_screen = project_route(route_preview, player_center, world_pos, nav_cfg)
                        if route_preview is not None and route_screen:
                            route_label = (f"PATROL -> {route_preview.target_platform_id} score={route_preview.target_score:.1f} "
                                           f"cost={route_preview.total_cost_px:.1f}px hops={route_preview.hops}")
                        else:
                            route_preview, route_screen, route_label = None, (), None
            except Exception:
                route_preview, route_screen, route_label, attack_hint = None, (), None, None
            # 所有可见怪细框的 UtilityAI 总分 + 攻击距离分：取最近预览拍原始单列表 monster 项，按世界脚底投影与怪框最近唯一匹配（无 track_id）。
            try:
                item_by_det = _monster_item_map(detections, decision.scores if decision is not None else (), player_center, world_pos, navigator.cfg)
                monster_scores = {idx: float(it.score) for idx, it in item_by_det.items()}
                attack_distance_scores = {
                    idx: float(it.walk_cost) for idx, it in item_by_det.items()
                    if getattr(it, "walk_cost", None) is not None and math.isfinite(float(it.walk_cost))
                }
            except Exception:
                monster_scores = {}
                attack_distance_scores = {}
            layer = render_overlay_layer(int(region["width"]), int(region["height"]), detections, player_center, bars,
                                         route_screen=route_screen, route_label=route_label, monster_scores=monster_scores,
                                         attack_hint=attack_hint,
                                         route_arrow=bool(route_label and route_label.startswith("PATROL")),
                                         attack_distance_scores=attack_distance_scores)
            # 可见平台 ID 标签：黑底白字实心小牌，位于平台可见部分的水平中点（随世界坐标投影移动，不是顶部信息框）。
            _draw_platform_labels(layer, navigator, player_center, world_pos,
                                  score_items=(decision.scores if decision is not None else ()), now=now)
            _draw_rope_cooldowns(layer, navigator, player_center, world_pos, now=now)
            try:
                overlay.update(layer)
            except Exception as exc:
                if not paused:
                    overlay.hide()
                    log.error(f"叠加层更新失败，已隐藏并暂停：{type(exc).__name__}: {exc}")
                    paused = True
                time.sleep(0.25)
                continue
            if snapshot_enabled and now - last_snapshot_t >= SNAPSHOT_INTERVAL_SEC and getattr(frame, "ndim", 0) == 3:
                last_snapshot_t = now
                try:
                    shot = compose_snapshot(frame, layer)
                    out_path = SNAPSHOT_DIR / f"debug_{time.strftime('%Y%m%d_%H%M%S')}_{snap_seq:04d}.png"
                    save_snapshot_png(out_path, shot)
                    snap_seq += 1
                    log.info(f"snapshot #{snap_seq} -> {out_path}")
                except Exception as exc:
                    log.warning(f"snapshot 保存失败：{type(exc).__name__}: {exc}")
            frames += 1
            if now - window_t >= 1.0:
                counts = {"monster": 0}
                for det in detections:
                    counts[det.cls_name] = counts.get(det.cls_name, 0) + 1
                route_txt = route_label or "ROUTE -"
                log.info(f"{frames / max(1e-6, now - window_t):4.1f} FPS | monster {counts['monster']} 个 | "
                         f"{_format_decision(nav_step, navigator) if nav_step is not None else 'DECISION -'} | {route_txt} | bars={len(bars)} | preview only, no map record, no keys sent")
                frames = 0
                window_t = now
    except KeyboardInterrupt:
        log.info("Ctrl+C，已停止显示。")
    finally:
        if overlay is not None:
            try:
                overlay.close()
            except Exception:
                pass
        if capturer is not None:
            try:
                capturer.close()
            except Exception:
                pass
        try:
            manual_key_listener.stop()
        except Exception:
            pass
        try:
            manual_key_recorder.print_report()      # 退出/Ctrl+C/异常都汇总；未闭合 down 只计数并丢弃，不进 Hold 统计
        except Exception as exc:
            log.warning(f"人工键盘记录汇总输出失败：{type(exc).__name__}: {exc}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    enable_console_ansi()
    if not args.no_elevate and not ke.is_process_elevated():
        log.info("当前非管理员：debug.py 只读预览/人工键盘钩子需与提权游戏同权限，即将请求 UAC 提权（只读监听，不发送任何按键）。")
        ok, err = relaunch_elevated(__file__, list(sys.argv[1:] if argv is None else argv))
        if not ok:
            log.error(f"提权启动失败：{err}")
            if args.pause_on_exit:
                _pause_on_exit()
            return 2
        log.info("已请求管理员权限并在新管理员窗口启动；请到新管理员窗口查看只读预览与 KEYBOARD_REPORT，并切到游戏窗口。本窗口可关闭。")
        return 0
    rc = _run_debug(args)
    if args.pause_on_exit:
        _pause_on_exit()
    return rc


if __name__ == "__main__":
    sys.exit(main())
