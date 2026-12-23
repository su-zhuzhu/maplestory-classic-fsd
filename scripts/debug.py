# -*- coding: utf-8 -*-
"""scripts/debug.py —— 人工审核只读预览 + 被动地图录制（不发键/不写学习网格）。

只读复用生产感知与新的无 ID Utility 决策：
  * 抓帧 -> v2 ONNX(monster/rope) -> 名字牌锚点/小地图黄点 -> 当前帧无 ID 怪框 -> Navigator.update 只读预演；
  * 透明叠加层只画：supervision 圆角怪物框（框上方标出该怪在最近预览拍单列表里的 Utility 分数与检测置信度，
    格式 `906.5 · 0.93`，即“分数 · 置信度”）、绳细黄框、玩家粉色锚点框、
    检测到的原始血条框（洋红，无 track_id/HIT 标签）、当前预览决策的行动提示，以及画面内可见平台在可见部分水平中点处的
    黑底白字小标签 `PLATFORM ID #<id>`（p3 显示为 #3，随地图/玩家位置移动）；不再有攻击距离框或顶部信息框/HUD；
  * 行动提示严格跟随预览决策的实际胜者（不是简单取原始最高分），且两者互斥：
      - ATTACK：只把实际目标怪的圆角框改成更粗亮绿框（不加任何额外文字），表示当下去打；不画寻怪路线；
      - MOVE / TRANSITION 且胜者是有世界坐标的高分怪：只画“我脚下 -> 该怪脚下”的路线并标 SEEK，表示去寻这只怪；无攻击提示；
      - PATROL（本层沿平台坡面到折返点）或探索空平台（patrol_platform 的跨层路线）：画青色/换层颜色路线并标 PATROL，带方向箭头；
        不显示攻击提示，也不冒充 SEEK 怪目标。
    路线同/异平台地面步行青色沿坡面曲线，JUMP_UP 橙色示意弧、DROP_DOWN 紫红映射线、CLIMB_UP/DOWN 绿色沿绳竖线；
    异平台来自与执行层同一 TravelPlanner.plan（含失败封锁），仅 debug 示意，不参与决策/执行/学习。
  * 终端在决策变化时打印 intent/target_platform_id/direction/score；不再有注意力框、旧三状态、旧学习器/命中归因；
  * 默认复用 record_map 被动录制行走地图（只读旁听按键，--no-record 关闭且不提权）；--snapshot 定期存合成 PNG 到 tmp/。
游戏不在前台自动隐藏暂停；Ctrl+C 结束。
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
from screen_capture import ScreenCapturer  # noqa: E402
from transparent_overlay import TransparentOverlay  # noqa: E402
from progressive_anchor import ProgressiveNameplateAnchor as PlayerPixelAnchor  # noqa: E402
from vision_core import (  # noqa: E402,F401
    MODEL_PATH, INFER_ROI, MONSTER_CONF_THRESHOLD, ROPE_CONF_THRESHOLD,
    NMS_IOU_THRESHOLD, MAX_DETECTIONS, Detection, YoloOnnxModel,
)
from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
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
from elevation import relaunch_elevated  # noqa: E402
from record_map import KeyState, MapRecordingWriter, ropes_from_detections  # noqa: E402

SNAPSHOT_DIR = ROOT_DIR / "tmp"
SNAPSHOT_INTERVAL_SEC = 5.0
PLAYER_ANCHOR_VALID_SOURCES = ("nameplate", "last_pixel")
FONT_FACE = cv2.FONT_HERSHEY_SIMPLEX
TEXT_OUTLINE_BGRA = (0, 0, 0, 235)
log = get_logger("debug")


# 纯绘制/投影在 debug_overlay.py，独立 debug 预览与 main.py --overlay 共用同一套样式与函数。
from debug_overlay import (  # noqa: E402,F401
    _clip_segment_to_rect, _clamp_box, _draw_platform_labels, _format_platform_label, _make_text_panel,
    _match_target_detection, _monster_score_map, _paste_opaque_panel, _put_label, _visible_platform_centers,
    _world_to_screen, compose_snapshot, project_route, render_overlay_layer, save_snapshot_png,
    ROPE_BOX_THICKNESS, PLAYER_BOX_WIDTH, PLAYER_BOX_HEIGHT, PLAYER_BOX_THICKNESS, ROPE_COLOR, BAR_COLOR,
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
    parser = argparse.ArgumentParser(description="debug.py 只读审核预览 + 被动地图录制（不发键/不写学习网格）")
    parser.add_argument("--snapshot", action="store_true", help=f"每 {SNAPSHOT_INTERVAL_SEC:g} 秒保存带框合成 PNG 到 {SNAPSHOT_DIR}")
    parser.add_argument("--no-record", action="store_true", help="关闭被动地图录制，同时不请求提权")
    parser.add_argument("--no-elevate", action="store_true", help="诊断用：不请求 UAC 提权")
    parser.add_argument("--pause-on-exit", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _pause_on_exit() -> None:
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            input("\n[debug] 按回车键退出...")
    except (EOFError, KeyboardInterrupt):
        pass


def _run_debug(args: argparse.Namespace) -> int:
    rx, ry, rw, rh = INFER_ROI
    log.info("只读 Utility 预演 + 被动地图录制（不发送任何按键/鼠标、不写命中率网格）")
    log.info(f"推理活动带 ROI=(x={rx}, y={ry}, w={rw}, h={rh})；只画无 ID 框：怪物红/绳黄/玩家粉/原始血条洋红；决策只打印终端")
    if not MODEL_PATH.is_file():
        log.error(f"启动失败：找不到合并视觉模型：{MODEL_PATH}")
        return 1
    try:
        model = YoloOnnxModel(
            MODEL_PATH, display_name="mc_vision_v2",
            conf_thresholds={"monster": MONSTER_CONF_THRESHOLD, "rope": ROPE_CONF_THRESHOLD},
            max_detections={"monster": MAX_DETECTIONS["monster"], "rope": MAX_DETECTIONS["rope"]},
            nms_iou=NMS_IOU_THRESHOLD,
        )
    except Exception as exc:
        log.error(f"启动失败，模型加载失败：{type(exc).__name__}: {exc}")
        return 1
    player_anchor = None
    try:
        player_anchor = PlayerPixelAnchor()
        if not player_anchor.available:
            log.warning(f"玩家名字牌锚点不可用（{player_anchor.error}）；不画玩家粉框。")
            player_anchor = None
    except Exception as exc:
        log.warning(f"名字牌锚点初始化失败（{type(exc).__name__}: {exc}）；不画玩家框。")

    hcfg = HumanlikeConfig()
    nav_cfg = NavigatorConfig(feet_offset_y_px=float(cfg.PLAYER_FEET_OFFSET_Y_PX),
                              same_layer_y_tol_px=float(cfg.SAME_LAYER_Y_TOLERANCE))
    # 只读加载已持久化命中率网格用于预演；persist_path=None 复制到内存后不再保存/写盘。
    try:
        loaded_grid = HitRateGrid(HitRateConfig())
        for w in loaded_grid.load_warnings:
            log.warning(w)
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        grid._cells = {k: list(v) for k, v in loaded_grid._cells.items()}
    except Exception as exc:
        log.warning(f"只读命中率网格加载失败（{exc}）；预演用空网格。")
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
    world_provider = MinimapYellowDotProvider()
    map_reader = MinimapNameReader()
    map_pending = True
    map_ocr_fails = 0
    map_data = MapData()
    navigator = Navigator(map_data, grid=grid, hcfg=hcfg, config=nav_cfg, rng=__import__("random").Random())

    record_enabled = not bool(args.no_record)
    record_keys: KeyState | None = None
    recorder: MapRecordingWriter | None = None
    record_t0 = 0.0
    record_stopped = False
    if record_enabled:
        if not ke.is_process_elevated():
            log.warning("当前非管理员且已禁用提权：只读键盘监听可能读不到提权游戏按键，录制数据可能不完整。")
        record_keys = KeyState()
        if not record_keys.start():
            log.warning(f"只读键盘监听启动失败（{record_keys.error}）-> 本次 debug 不录制地图，其余预览照常。")
            record_keys = None
            record_enabled = False
        else:
            log.info("地图录制：只读键盘旁听已就绪，等待识别小地图地图名后追加/新建 data/recordings/<地图名>.jsonl。")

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
                        map_data = load_map(map_file)
                        navigator = Navigator(map_data, grid=grid, hcfg=hcfg, config=nav_cfg, rng=__import__("random").Random())
                        map_pending = False
                        last_nav_log = None
                        log.info(f"小地图地图名=「{detected_name}」 -> {map_file} | 平台={len(map_data.platforms)} 绳子={len(map_data.ropes)}")
                        if record_enabled and record_keys is not None and recorder is None and not record_stopped:
                            record_path = cfg.DATA_DIR / "recordings" / f"{_name or detected_name}.jsonl"
                            try:
                                recorder = MapRecordingWriter(record_path)
                                record_t0 = now
                                log.info(f"地图录制：{'追加' if recorder.existed else '新建'} -> {recorder.path}")
                            except Exception as exc:
                                record_stopped = True
                                recorder = None
                                log.error(f"地图录制文件打开失败：{record_path}（{type(exc).__name__}: {exc}）-> 本次只预览不录制。")
                    else:
                        map_ocr_fails += 1
                        if map_ocr_fails >= 5:
                            map_pending = False
                            log.warning("小地图地图名OCR失败 -> 仅用临时平台预览；无法确定地图名，本次也不录制行走地图。")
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
                held_now = record_keys.snapshot() if record_keys is not None else []
                world_pos = world_provider.get_world_pos(frame, now, anchor=player_center, held_keys=held_now)
                monster_dets = [d for d in detections if d.cls_name == "monster"]
                rope_dets = [d for d in detections if d.cls_name == "rope"]
                # 只读预览：只做平台同步与降频 Utility 打分；不调用有状态执行器 step，不推进/锁存任何宏动作。
                nav_step = navigator.preview_update(Observation(
                    now=now, anchor=player_center, world=world_pos,
                    monsters=tuple(monster_dets) if player_center is not None else (), ropes=rope_dets,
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
                if recorder is not None:
                    try:
                        raw_dot = (float(world_pos.x), float(world_pos.y)) if world_pos is not None and world_pos.source == "minimap_yellow_dot" else None
                        recorder.write(elapsed=max(0.0, now - record_t0), dot=raw_dot, anchor_xy=player_center,
                                       keys=held_now, ropes=ropes_from_detections(detections))
                    except Exception as exc:
                        failed = recorder.path
                        try:
                            recorder.close()
                        except Exception:
                            pass
                        recorder = None
                        record_stopped = True
                        log.error(f"地图录制写入失败：{type(exc).__name__}: {exc} -> 已停止录制（{failed}），预览继续。")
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
            # 所有可见怪细框的 Utility score：取最近预览拍原始单列表 monster 项，按世界脚底投影与怪框最近唯一匹配（无 track_id）。
            try:
                monster_scores = _monster_score_map(detections, decision.scores if decision is not None else (), player_center, world_pos, navigator.cfg)
            except Exception:
                monster_scores = {}
            layer = render_overlay_layer(int(region["width"]), int(region["height"]), detections, player_center, bars,
                                         route_screen=route_screen, route_label=route_label, monster_scores=monster_scores,
                                         attack_hint=attack_hint,
                                         route_arrow=bool(route_label and route_label.startswith("PATROL")))
            # 可见平台 ID 标签：黑底白字实心小牌，位于平台可见部分的水平中点（随世界坐标投影移动，不是顶部信息框）。
            _draw_platform_labels(layer, navigator, player_center, world_pos)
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
                counts = {"monster": 0, "rope": 0}
                for det in detections:
                    counts[det.cls_name] = counts.get(det.cls_name, 0) + 1
                rec_txt = "off"
                if recorder is not None:
                    rec_txt = f"{recorder.lines_written}行 -> {recorder.path}"
                elif record_enabled and not record_stopped:
                    rec_txt = "waiting-map-name"
                route_txt = route_label or "ROUTE -"
                log.info(f"{frames / max(1e-6, now - window_t):4.1f} FPS | monster {counts['monster']} 个 | rope {counts['rope']} 个 | "
                         f"{_format_decision(nav_step, navigator) if nav_step is not None else 'DECISION -'} | {route_txt} | bars={len(bars)} | record={rec_txt} (preview only, no keys sent)")
                frames = 0
                window_t = now
    except KeyboardInterrupt:
        log.info("Ctrl+C，已停止显示。")
    finally:
        if recorder is not None:
            done_writer = recorder
            recorder = None
            try:
                done_writer.close()
                log.info(f"地图录制已保存：本次写入 {done_writer.lines_written} 条 -> {done_writer.path}")
            except Exception as exc:
                log.warning(f"地图录制收尾关闭失败：{type(exc).__name__}: {exc}")
        if record_keys is not None:
            try:
                record_keys.stop()
            except Exception:
                pass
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
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    enable_console_ansi()
    if not args.no_record and not args.no_elevate and not ke.is_process_elevated():
        log.info("当前非管理员：默认地图录制需要只读键盘旁听提权游戏的按键（不发送任何键），即将请求 UAC 提权重启 debug。")
        extra_args = sys.argv[1:] if argv is None else list(argv)
        ok, err = relaunch_elevated(__file__, extra_args)
        if not ok:
            log.error(f"提权启动失败：{err}")
            if args.pause_on_exit:
                _pause_on_exit()
            return 2
        log.info("已请求管理员权限并在新窗口启动 debug。")
        if args.pause_on_exit:
            _pause_on_exit()
        return 0
    rc = _run_debug(args)
    if args.pause_on_exit:
        _pause_on_exit()
    return rc


if __name__ == "__main__":
    sys.exit(main())
