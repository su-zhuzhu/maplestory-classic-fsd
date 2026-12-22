# -*- coding: utf-8 -*-
"""scripts/main.py —— 极简三状态闭环执行层（navigator.py）+ 原有稳定底层模块

运行（普通权限启动自动请求 UAC 提权；持续运行不限时，F12/Ctrl+C/异常收尾并松键）：
    .venv\\Scripts\\python.exe scripts\\main.py [--map path\\to\\platforms.json]

保留不动：dxcam + mc_vision_v2.onnx(DirectML) 感知、名字牌锚点与失锁静默/低频轻推恢复、skill_d 攻击档案与
R1~R5 在线射程学习/命中归因、安全键盘执行器（R3 失败保留重试、零残留、F12/Ctrl+C、切出前台自动暂停松键）。

替换掉：旧无地图视觉巡逻内核、爬绳会话调度与旧战斗状态切换全部退出生产路径。
现在只有 navigator.Navigator 的三个状态：FIGHT_ON_PLATFORM / PATROL / TRANSITION(target_platform)。
main.py 只做：抓帧->推理->锚点/世界位置->跟踪->喂 Observation->执行 NavCommand(D 出招/命中探针仍在本地)。
控制逻辑与视觉解码均只处理模型的两类输出：monster 与 rope。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import threading
import time

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (SCRIPTS_DIR, PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import vision_core as vc  # noqa: E402
import config as cfg  # noqa: E402
from elevation import relaunch_elevated  # noqa: E402
from run_logging import RunLogSession  # noqa: E402
import attack_feedback as af  # noqa: E402
from progressive_anchor import ProgressiveNameplateAnchor as PlayerPixelAnchor  # noqa: E402
from screen_capture import ScreenCapturer  # noqa: E402
import keyboard_executor as ke  # noqa: E402
from attack_range_learner import AttackRangeLearner, RangeLearnConfig  # noqa: E402
from hit_feedback import HitFeedbackDetector  # noqa: E402
from humanlike_control import HumanlikeConfig, KeyTimeline, MotionComposer, DIR_LEFT, DIR_RIGHT  # noqa: E402
from reactive_combat import MonsterTrackTracker, ReactiveConfig  # noqa: E402
from navigator import (  # noqa: E402
    Navigator, NavigatorConfig, Observation, NavCommand, MinimapYellowDotProvider, MapData, load_map,
)
from minimap_name import MinimapNameReader, resolve_existing_map  # noqa: E402

# 攻击档案：A=普通攻击（保留键位但绝不自动使用）；D=唯一允许自动释放的单体方向技能。
BASIC_ATTACK_KEY = "a"
ACTIVE_SKILL_NAME = "skill_d"
ACTIVE_ATTACK_KEY = "d"
HIT_CONFIRM_WINDOW_SEC = 0.90

# 名字牌锚点恢复（原样保留）：先静默0.8s只被动扩搜；之后低频轻推约1次/秒、6次封顶、再长静默8s。
MOVE_PULSE_SEC = 0.16
ANCHOR_VALID_SOURCES = ("nameplate", "last_pixel")
ANCHOR_RECOVERY_INITIAL_PASSIVE_SEC = 0.8
ANCHOR_RECOVERY_PULSE_SEC = 0.16
ANCHOR_RECOVERY_INTERVAL_MIN_SEC = 0.8
ANCHOR_RECOVERY_INTERVAL_MAX_SEC = 1.2
ANCHOR_RECOVERY_MAX_CONSECUTIVE = 6
ANCHOR_RECOVERY_COOLDOWN_SEC = 8.0


def _find_game_window_exact(title: str) -> int:
    found = ke.find_visible_windows_exact_title(title)
    return found[0] if found else 0


class StopRun(Exception):
    def __init__(self, reason: str, code: int = 0) -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code


class _MonsterView:
    """只读 HitFeedbackDetector 需要的怪物框属性适配器（原样保留）。"""
    def __init__(self, tr) -> None:
        self.track_id = int(tr.track_id)
        self.cx, self.cy, self.w, self.h = float(tr.cx), float(tr.cy), float(tr.w), float(tr.h)
        self.is_predicted = not bool(tr.observed)


def _is_elevated() -> bool:
    return ke.is_process_elevated()


def _new_patrol_rng():
    """导航随机源（系统熵）：冷却/待机窗口/起跳点按抖动。离线测试可注入 random.Random(seed)。"""
    return random.Random()


def _dir_key(hcfg: HumanlikeConfig, direction: str) -> str:
    return hcfg.key_left if direction == DIR_LEFT else hcfg.key_right


def _plan_move(composer: MotionComposer, hcfg: HumanlikeConfig, direction: str, pulse_sec: float = MOVE_PULSE_SEC) -> KeyTimeline:
    """锚点丢失恢复沿用的短方向轻推时间线（带原拟人抖动）。"""
    dur = max(0.04, composer.jittered_wait(pulse_sec))
    tl = KeyTimeline()
    tl.add(_dir_key(hcfg, direction), 0.0, dur, "anchor_recovery_pulse")
    return tl


def _print_pause() -> None:
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            input("\n[main] 按回车键退出...")
    except (EOFError, KeyboardInterrupt):
        pass


def run_live(map_path: str | Path | None = None) -> int:
    print("[main] 启动三状态闭环执行层（navigator.py）；持续运行不限时；只读画面+真实键盘；F12/Ctrl+C急停；不喝药/BUFF；不发送A", flush=True)
    if not vc.MODEL_PATH.is_file():
        print(f"[main] 启动失败：找不到 {vc.MODEL_PATH}")
        return 1
    models: list[vc.YoloOnnxModel] = []
    try:
        models.append(vc.YoloOnnxModel(
            vc.MODEL_PATH, display_name="mc_vision_v2",
            conf_thresholds={"monster": vc.MONSTER_CONF_THRESHOLD, "rope": vc.ROPE_CONF_THRESHOLD},
            max_detections={"monster": vc.MAX_DETECTIONS["monster"], "rope": vc.MAX_DETECTIONS["rope"]},
            nms_iou=vc.NMS_IOU_THRESHOLD,
        ))
    except Exception as exc:
        print(f"[main] 模型加载失败：{type(exc).__name__}: {exc}")
        return 1
    try:
        anchor = PlayerPixelAnchor()
    except Exception as exc:
        print(f"[main] 名字牌锚点初始化失败：{exc}")
        return 1
    if not anchor.available:
        print(f"[main] 名字牌锚点不可用（{anchor.error}），无法可靠定位角色，停止。")
        return 1

    hcfg = HumanlikeConfig()
    composer = MotionComposer(hcfg)
    rcfg = ReactiveConfig(
        attack_skill_name=ACTIVE_SKILL_NAME,
        same_layer_y_tolerance_px=float(cfg.SAME_LAYER_Y_TOLERANCE),
        player_feet_offset_y_px=float(cfg.PLAYER_FEET_OFFSET_Y_PX),
        target_switch_min_improvement_px=round(float(cfg.TARGET_SWITCH_MIN_IMPROVEMENT_PX), 6),
    )
    tracker = MonsterTrackTracker(rcfg)
    try:
        learner = AttackRangeLearner(RangeLearnConfig(), learning_enabled=True)
    except Exception as exc:
        print(f"[main] 攻击距离学习器初始化失败：{exc}")
        return 1
    if ACTIVE_ATTACK_KEY != hcfg.key_skill_d or BASIC_ATTACK_KEY != hcfg.key_attack:
        print("[main] 配置不一致：当前自动技能应为 D，A 仅普通攻击不自动发送。")
        return 1
    hit_detector = HitFeedbackDetector()

    # ---------------- 新执行层：唯一决策内核 ----------------
    # 默认不指定地图：首帧在前台时 OCR 小地图地图名 -> data/maps/<地图名>.json；--map 仅保留为可选覆盖。
    auto_map = map_path is None
    effective_map = None if auto_map else Path(map_path)
    try:
        map_data = MapData() if auto_map else load_map(effective_map)
    except Exception as exc:
        print(f"[main] 平台地图加载失败：{type(exc).__name__}: {exc}")
        return 1
    nav_cfg = NavigatorConfig(
        feet_offset_y_px=float(cfg.PLAYER_FEET_OFFSET_Y_PX),
        same_layer_y_tol_px=float(rcfg.same_layer_y_tolerance_px),
        attack_skill_name=str(rcfg.attack_skill_name),
        provisional_range_px=float(rcfg.provisional_range_px),
        confirm_hits=int(rcfg.target_confirm_hits),
        confirm_age_sec=float(rcfg.target_confirm_age_sec),
    )
    navigator = Navigator(map_data, learner=learner, hcfg=hcfg, config=nav_cfg, rng=_new_patrol_rng())
    world_provider = MinimapYellowDotProvider()      # 全局坐标只从 get_world_pos() 要；动作逻辑不碰小地图像素

    # ---------------- R2/R5 命中归因与 D 出招状态（逻辑原样保留） ----------------
    lock = threading.Lock()
    probes: list[af.AttackProbe] = []
    attack_ctx: dict = {"value": None}
    live_observations: dict[int, af.TargetObservation] = {}
    down_censor_notices: list[tuple[af.AttackContext, float]] = []
    counters = {"attack_plans": 0, "attack_down_events": 0, "hits_confirmed": 0, "misses_recorded": 0, "censored": 0}
    attack_fired_flag: dict = {"value": False}

    def on_key_event(e: ke.ExecutedKeyEvent) -> None:
        # 只有当前自动技能 D 的按下才登记命中探针；A 绝不发送也不会计入。
        if e.key == ACTIVE_ATTACK_KEY and e.down:
            now_perf = time.perf_counter()
            with lock:
                counters["attack_down_events"] += 1
                attack_fired_flag["value"] = True
                ctx = attack_ctx.get("value")
                attack_ctx["value"] = None
                if ctx is not None and bool(ctx.exploratory):
                    try:
                        learner.note_exploratory_fired(rcfg.attack_skill_name, now_perf)
                    except Exception:
                        pass
                if ctx is not None:
                    # R5：只取 D 真正按下前最近完整帧里同 track_id 的 observed 测量。
                    obs = live_observations.get(int(ctx.target_id))
                    probe = None
                    if obs is not None:
                        try:
                            probe = af.bind_probe_at_key_down(ctx, obs, now_perf, HIT_CONFIRM_WINDOW_SEC)
                        except ValueError:
                            probe = None
                    if probe is not None:
                        probes.append(probe)
                    else:
                        down_censor_notices.append((ctx, now_perf))

    save_warn_state: dict = {"last": None}

    def report_learner_save(tag: str) -> None:
        err = getattr(learner, "last_save_error", None)
        if err:
            if save_warn_state["last"] != err:
                save_warn_state["last"] = err
                print(f"[main] WARN 学习进度写盘暂时失败（{tag}）：{err} -> 保留内存中的进度继续；下次保存会重试，旧JSON未被破坏", flush=True)
        else:
            save_warn_state["last"] = None

    # ---------------- 执行器作业模型：同一时刻只有一个动作在播放 ----------------
    executor: ke.KeyboardTimelineExecutor | None = None
    capturer = None
    job_kind: str | None = None            # "nav" / "attack" / "recovery"
    job_future = None
    job_cancel: threading.Event | None = None
    job_cmd: NavCommand | None = None
    active_nav_token: int | None = None
    pending_nav: NavCommand | None = None
    attack_meta: dict = {}

    def _reap_job(now: float) -> None:
        """回收已结束的作业：正常结束/被取消都已在执行器 finally 里有限重试松键。"""
        nonlocal job_kind, job_future, job_cancel, job_cmd, active_nav_token, attack_meta
        if job_future is None or not job_future.done():
            return
        kind, cmd, meta = job_kind, job_cmd, (dict(attack_meta) if job_kind == "attack" else {})
        reason = "completed"
        try:
            job_future.result()
        except ke.ForegroundLostError:
            reason = "foreground_lost"
        except ke.EmergencyStopError as exc:
            raise StopRun(f"F12 急停：{exc}")
        except ke.PlaybackCancelledError:
            reason = "cancelled"
        except Exception as exc:
            raise StopRun(f"真实键盘动作异常：{type(exc).__name__}: {exc}", 1)
        if kind == "nav" and cmd is not None:
            print(f"[keys] END kind={cmd.kind} keys={'+'.join(cmd.keys)} token={cmd.token} reason={reason}", flush=True)
            if active_nav_token == cmd.token:
                active_nav_token = None
        elif kind == "attack":
            if reason == "cancelled" and meta.get("cancel_reason") and not attack_fired_flag["value"]:
                with lock:
                    attack_ctx["value"] = None
                print(f"[main] ATTACK_CANCELLED #{meta.get('target_id')} {meta.get('direction')} reason={meta.get('cancel_reason')} -> D按下前复核失败，已松键取消本次出招（D未按下，不计试探）", flush=True)
            attack_fired_flag["value"] = False
        job_kind = None
        job_future = None
        job_cancel = None
        job_cmd = None
        attack_meta = {}

    def _start_nav(cmd: NavCommand) -> None:
        nonlocal job_kind, job_future, job_cancel, job_cmd, active_nav_token
        ev = threading.Event()
        fut = executor.play_async(cmd.timeline, cancel_event=ev)
        job_kind, job_future, job_cancel, job_cmd, active_nav_token = "nav", fut, ev, cmd, cmd.token
        print(f"[keys] START kind={cmd.kind} keys={'+'.join(cmd.keys)} token={cmd.token}", flush=True)

    rc = 0   # finally 中的结束摘要与返回值共用；提前 return 的分支也必须先赋值
    try:
        capturer = ScreenCapturer()
        game_title = str(cfg.WINDOW_TITLE_KEYWORD)
        game_hwnd = _find_game_window_exact(game_title)
        if not game_hwnd:
            print(f"[main] 找不到标题严格为“{game_title}”的游戏窗口")
            rc = 2
            return rc
        capturer._hwnd = game_hwnd
        region = capturer.locate_client()
        try:
            executor = ke.KeyboardTimelineExecutor(on_event=on_key_event, target_hwnd=game_hwnd)
        except Exception as exc:
            print(f"[main] 键盘执行器初始化失败：{exc}")
            rc = 1
            return rc

        est0 = learner.get_estimate(rcfg.attack_skill_name)
        lc = learner.cfg
        map_pending = auto_map
        map_ocr = MinimapNameReader() if auto_map else None
        map_ocr_fails = 0
        if map_pending:
            print(f"[main] 地图：等待从游戏小地图OCR读取地图名 -> {cfg.DATA_DIR / 'maps' / '<地图名>.json'}", flush=True)
        elif map_data.platforms:
            print(f"[main] 地图：{len(map_data.platforms)} 个平台 / {len(map_data.ropes)} 根粗绳 <- {effective_map}", flush=True)
        else:
            print(f"[main] 地图：未找到平台JSON（{effective_map}）-> 退化为当前脚底高度的临时平台（仅层内战斗/屏幕范围巡逻）", flush=True)
        print(f"[main] 状态机：FIGHT_ON_PLATFORM / PATROL / TRANSITION(JUMP_UP/DROP_DOWN/CLIMB_UP/CLIMB_DOWN) | 只用 monster+rope | 全局位置={type(world_provider).__name__}.get_world_pos()", flush=True)
        print(f"[main] 攻击档案：唯一自动技能 D（key={ACTIVE_ATTACK_KEY!r}, 账本={rcfg.attack_skill_name!r}）；普通攻击 A 禁用不发送", flush=True)
        print(f"[main] 距离学习[{rcfg.attack_skill_name}] 初始状态={est0.status} | 启动门槛={lc.min_hits_for_range}次确认命中 | 持久化={lc.persist_path} | 临时交战距离={rcfg.provisional_range_px:g}px | 同层底边差≤{rcfg.same_layer_y_tolerance_px:g}px", flush=True)
        for warning in learner.load_warnings:
            print(f"[main] WARN {warning}", flush=True)
        print(f"[main] 测距策略：主动向外={lc.active_probe_enabled} 外推={lc.probe_growth_factor:g} 最小步长={lc.probe_min_step_px:g} 容差={lc.probe_tolerance_px:g} 连续Miss={lc.probe_confirm_misses} | 探索概率={lc.explore_probability:.0%} 外带×{lc.explore_band_upper_factor:g} | 锁定稳定={lc.converge_stable_hits}次", flush=True)
        print(f"[main] 竖直射程：reach_y=({est0.reach_y_up},{est0.reach_y_down}) p90_y=({est0.p90_y_up},{est0.p90_y_down})；命中归因(R2/R4/R5)不变：仅新血条/同条填充确实减少才HIT，消失/旧条/不可用一律CENSOR", flush=True)
        print("[main] 切到游戏窗口保持前台即开始；离开前台自动中止当前动作松键并暂停。", flush=True)

        start_wall = time.perf_counter()
        next_action_at = 0.0
        paused = False
        emergency = ke._DefaultEmergencyPoll()
        anchor_lost_since: float | None = None
        last_good_anchor: tuple[float, float] | None = None
        anchor_recovery_dir = DIR_RIGHT
        anchor_recovery_attempts = 0
        anchor_recovery_round_attempts = 0
        anchor_recovery_next_at = 0.0
        last_anchor_search_stage: int | None = None

        while True:
            now = time.perf_counter()
            if emergency():
                raise StopRun("F12 物理急停")

            # ---------------- 前台门控：离开前台自动暂停并松开一切按键 ----------------
            if not ke.game_is_foreground(game_title, game_hwnd):
                if not paused:
                    paused = True
                    print(f"[main] t={now - start_wall:5.1f}s 游戏不在前台：暂停且松键，回前台后恢复。", flush=True)
                    anchor.reset()
                    tracker.reset()
                    navigator.reset()
                    pending_nav = None
                    with lock:
                        for p in probes:
                            counters["censored"] += 1
                            print(f"[main] CENSOR #{p.track_id} -> 暂停期间未决探针不计命中/Miss", flush=True)
                        probes.clear()
                        attack_ctx["value"] = None
                        counters["censored"] += len(down_censor_notices)
                        live_observations.clear()
                        down_censor_notices.clear()
                if job_future is not None and job_future.done():
                    try:
                        _reap_job(time.perf_counter())
                    except StopRun:
                        raise
                    except Exception as exc:
                        raise StopRun(f"动作异常终止：{type(exc).__name__}: {exc}", 1)
                time.sleep(0.05)
                continue
            if paused:
                paused = False
                next_action_at = 0.0
                print("[main] 游戏回到前台：恢复运行。", flush=True)

            # ---------------- 抓帧 / v2 推理（DirectML 原样） / 名字牌锚点 / 跟踪 ----------------
            try:
                frame = capturer.grab()
                region = capturer.locate_client()
                if map_pending:
                    detected_name = map_ocr.read(frame)
                    if detected_name:
                        map_name, map_file = resolve_existing_map(cfg.DATA_DIR / "maps", detected_name)
                        loaded = load_map(map_file)
                        map_data = loaded
                        effective_map = map_file
                        navigator = Navigator(map_data, learner=learner, hcfg=hcfg, config=nav_cfg, rng=_new_patrol_rng())
                        map_pending = False
                        print(f"[main] 小地图地图名=「{detected_name}」 -> {map_file}", flush=True)
                        if loaded.platforms:
                            print(f"[main] 地图：{len(loaded.platforms)} 个平台 / {len(loaded.ropes)} 根粗绳 <- {map_file}", flush=True)
                        else:
                            print(f"[main] WARN 尚无该地图JSON（{map_file}）-> 退化为当前脚底高度的临时平台（仅层内战斗/屏幕范围巡逻）", flush=True)
                    else:
                        map_ocr_fails += 1
                        if map_ocr_fails == 1:
                            print("[main] 正在识别小地图地图名（保持游戏在前台）...", flush=True)
                        if map_ocr_fails >= 5:
                            map_pending = False
                            err = map_ocr.last_error or map_ocr.error
                            print(f"[main] WARN 小地图地图名OCR连续{map_ocr_fails}次失败{('：' + err) if err else ''} -> 本次退化为临时平台（仅层内战斗/屏幕范围巡逻）；可用 --map 覆盖", flush=True)
                        else:
                            continue
                detections: list[vc.Detection] = []
                for m in models:
                    detections.extend(m.detect(frame))
                raw_now = time.perf_counter()
                ax, ay, anchor_src = anchor.locate(frame, raw_now, tuple(cfg.PLAYER_CENTER_FALLBACK))
                player_center = (ax, ay) if anchor_src in ANCHOR_VALID_SOURCES else None
                world_pos = world_provider.get_world_pos(frame, raw_now, anchor=player_center,
                                                         held_keys=executor.held_keys if executor is not None else ())
                # 名字牌渐进搜索诊断：与重构前完全相同的锚点状态机与日志。
                if getattr(anchor, "searching", False):
                    st = int(getattr(anchor, "search_stage", -1))
                    if st != last_anchor_search_stage:
                        last_anchor_search_stage = st
                        hw, hh = getattr(anchor, "last_search_half", (None, None))
                        roi = getattr(anchor, "last_search_roi", None)
                        print(f"[main] ANCHOR_SEARCH stage={st} half=({hw:.1f},{hh:.1f})px roi={roi} attempts={getattr(anchor, 'search_attempts', 0)} src={anchor_src} -> 从上次位置逐级扩大，不立即全局", flush=True)
                elif last_anchor_search_stage is not None:
                    if anchor_src == "nameplate":
                        print(f"[main] ANCHOR_RELOCKED src=nameplate anchor=({ax:.1f},{ay:.1f}) at_stage={getattr(anchor, 'last_relock_stage', None)} attempts={getattr(anchor, 'search_attempts', 0)}", flush=True)
                    last_anchor_search_stage = None
                if player_center is not None:
                    last_good_anchor = player_center
                    if anchor_lost_since is not None:
                        print(f"[main] ANCHOR_RECOVERED src={anchor_src} anchor=({ax:.1f},{ay:.1f}) lost_for={raw_now - anchor_lost_since:.2f}s recovery_attempts={anchor_recovery_attempts}", flush=True)
                        anchor_lost_since = None
                        anchor_recovery_attempts = 0
                        anchor_recovery_round_attempts = 0
                        anchor_recovery_next_at = 0.0
                else:
                    if anchor_lost_since is None:
                        anchor_lost_since = raw_now
                        anchor_recovery_attempts = 0
                        anchor_recovery_round_attempts = 0
                        anchor_recovery_next_at = raw_now + float(ANCHOR_RECOVERY_INITIAL_PASSIVE_SEC)
                        lg = "None" if last_good_anchor is None else f"({last_good_anchor[0]:.1f},{last_good_anchor[1]:.1f})"
                        print(f"[main] ANCHOR_LOST src={anchor_src} fallback_xy=({ax:.1f},{ay:.1f}) last_good={lg} -> 暂停决策/攻击并先静默被动搜索{ANCHOR_RECOVERY_INITIAL_PASSIVE_SEC:g}s；仍未重锁才低频轻推恢复（约1次/秒，连续{ANCHOR_RECOVERY_MAX_CONSECUTIVE}次后长静默{ANCHOR_RECOVERY_COOLDOWN_SEC:g}s）", flush=True)
                monster_dets = [d for d in detections if d.cls_name == "monster"]
                rope_dets = [d for d in detections if d.cls_name == "rope"]
                tracks = tracker.update(monster_dets, raw_now)
            except StopRun:
                raise
            except ke.KeyboardExecutionError:
                raise
            except Exception as exc:
                raise StopRun(f"感知失败：{type(exc).__name__}: {exc}", 1)

            now = time.perf_counter()
            if job_future is not None and job_future.done():
                _reap_job(now)

            # ---------------- 命中确认（R2 独立归因 / R4 消失不算击杀 / R5 按下时重测）：原样保留 ----------------
            with lock:
                have_probes = bool(probes)
                snapshot_probes = list(probes)
                armed_ctx = attack_ctx.get("value")
                down_notices = list(down_censor_notices)
                down_censor_notices.clear()
            for ctx0, at0 in down_notices:
                counters["censored"] += 1
                print(f"[main] CENSOR #{ctx0.target_id} at={at0:.3f} -> D按下时没有同ID最新已观测轨迹，无有效距离样本，不生成可学习探针（不计HIT/MISS）", flush=True)
            observed_ids = {int(t.track_id) for t in tracks if t.observed}
            alive_ids = {int(t.track_id) for t in tracks}
            est = learner.get_estimate(rcfg.attack_skill_name)
            fb = None
            if player_center is not None and observed_ids and (have_probes or armed_ctx is not None):
                max_attack = float(est.max_cast_x) if (est.ready and est.max_cast_x and est.max_cast_x > 0) else float(rcfg.provisional_range_px)
                views = [_MonsterView(t) for t in tracks if t.observed]
                try:
                    fb = hit_detector.detect(frame, views, other_player_count=0, player_center=player_center, max_attack_distance_px=max_attack)
                except Exception:
                    fb = None
            evidence_now: dict[int, af.TargetEvidence] = {}
            if fb is not None:
                for tid in observed_ids:
                    ev = af.evidence_from_feedback(fb, tid)
                    if ev is not None:
                        evidence_now[tid] = ev
            # 每次完整处理完一帧才发布 live_observations；执行器线程在 D down 瞬间原子读取。
            with lock:
                live_observations.clear()
                if player_center is not None:
                    for tr in tracks:
                        if tr.observed:
                            tid = int(tr.track_id)
                            live_observations[tid] = af.TargetObservation(
                                track_id=tid, abs_dx=abs(float(tr.cx) - ax), dy=float(tr.cy) - ay,
                                evidence=evidence_now.get(tid),
                            )
            if snapshot_probes:
                keep: list[af.AttackProbe] = []
                for p in snapshot_probes:
                    ev_now = evidence_now.get(p.track_id)
                    kind = af.classify_target_evidence(p.baseline, ev_now) if ev_now is not None else af.EVIDENCE_AMBIGUOUS
                    if ev_now is None and p.track_id in observed_ids:
                        p.indeterminate = True
                    if kind in af.HIT_EVIDENCE_KINDS:
                        learner.record_confirmed_hit(rcfg.attack_skill_name, p.abs_dx, p.dy, exploratory=p.exploratory, probe=p.probe)
                        report_learner_save(f"HIT #{p.track_id}")
                        counters["hits_confirmed"] += 1
                        print(f"[main] HIT  #{p.track_id} abs_dx={p.abs_dx:.1f} dy={p.dy:.1f} exploratory={p.exploratory} probe={p.probe} evidence={kind} measured_at_down -> 新伤害证据", flush=True)
                    elif p.track_id not in alive_ids and (now - p.at) >= 0.05:
                        counters["censored"] += 1
                        print(f"[main] CENSOR #{p.track_id} abs_dx={p.abs_dx:.1f} dy={p.dy:.1f} exploratory={p.exploratory} probe={p.probe} dt={now - p.at:.2f}s -> 目标消失/漏跟踪，不判击杀命中，不计HIT/MISS", flush=True)
                    elif now > p.deadline:
                        if player_center is None:
                            counters["censored"] += 1
                            print(f"[main] CENSOR #{p.track_id} abs_dx={p.abs_dx:.1f} -> 确认窗内锚点不可用，不计命中/Miss", flush=True)
                        elif p.baseline is None:
                            counters["censored"] += 1
                            print(f"[main] CENSOR #{p.track_id} abs_dx={p.abs_dx:.1f} -> D按下前没有可用血条基线，无法区分新旧证据，不计命中/Miss", flush=True)
                        elif p.baseline.has_bar:
                            counters["censored"] += 1
                            print(f"[main] CENSOR #{p.track_id} abs_dx={p.abs_dx:.1f} dy={p.dy:.1f} exploratory={p.exploratory} probe={p.probe} evidence={kind} -> 按下前已有旧血条且无可归因的新伤害减少，旧条持续/无法区分，不计命中/Miss", flush=True)
                        elif p.indeterminate:
                            counters["censored"] += 1
                            print(f"[main] CENSOR #{p.track_id} abs_dx={p.abs_dx:.1f} -> 确认窗内部分帧证据检测不可用，无法区分，不计命中/Miss", flush=True)
                        elif p.track_id not in observed_ids:
                            counters["censored"] += 1
                            print(f"[main] CENSOR #{p.track_id} abs_dx={p.abs_dx:.1f} -> 到确认窗截止时目标已不在本帧observed轨迹（可能消失/漏检），不能确认存活，不计命中/Miss", flush=True)
                        else:
                            learner.record_miss(rcfg.attack_skill_name, exploratory=p.exploratory, probe=p.probe,
                                                abs_dx=p.abs_dx if p.probe else None)
                            report_learner_save(f"MISS #{p.track_id}")
                            counters["misses_recorded"] += 1
                            print(f"[main] MISS #{p.track_id} abs_dx={p.abs_dx:.1f} dy={p.dy:.1f} exploratory={p.exploratory} probe={p.probe} dt={now - p.at:.2f}s -> 目标仍存活，按下前无条且之后无新增/减少证据", flush=True)
                    else:
                        if kind == af.EVIDENCE_AMBIGUOUS:
                            p.indeterminate = True
                        keep.append(p)
                with lock:
                    processed = {id(p) for p in snapshot_probes}
                    newer = [p for p in probes if id(p) not in processed]
                    probes[:] = keep + newer

            # ---------------- Navigator：唯一决策 ----------------
            active_token = active_nav_token if (job_kind == "nav" and job_future is not None and not job_future.done()) else None
            viewport_width = float(frame.shape[1]) if getattr(frame, "ndim", 0) >= 2 else 1366.0
            obs = Observation(
                now=now, anchor=player_center, world=world_pos,
                monsters=tracks if player_center is not None else (), ropes=rope_dets,
                active_token=active_token, viewport_width=viewport_width,
            )
            step = navigator.update(obs)
            for line in step.events:
                print(line, flush=True)

            # ---------------- 执行 Navigator 指令：release 先取消当前导航动作，新 command 排队/启动 ----------------
            if step.release:
                if job_kind == "nav" and job_future is not None and not job_future.done() and job_cancel is not None:
                    job_cancel.set()
                pending_nav = None
            if step.command is not None:
                pending_nav = step.command
                if job_kind == "nav" and active_nav_token != step.command.token and job_cancel is not None:
                    job_cancel.set()          # 方向/阶段变化：立即松开旧保持，再由下一拍启动新时间线
            if job_kind is None and pending_nav is not None:
                cmd_to_start, pending_nav = pending_nav, None
                _start_nav(cmd_to_start)

            # ---------------- D 出招：D 尚未按下前逐帧复核同ID observed/同层/同侧（原逻辑保留） ----------------
            if (job_kind == "attack" and job_future is not None and not job_future.done()
                    and job_cancel is not None and not attack_fired_flag["value"] and not attack_meta.get("cancel_reason")):
                tid_chk = int(attack_meta.get("target_id", -1))
                want_dir = attack_meta.get("direction")
                cur_tr = next((tr for tr in tracks if tr.observed and int(tr.track_id) == tid_chk), None)
                cancel_reason = None
                if player_center is None:
                    cancel_reason = "anchor_unavailable"
                elif cur_tr is None:
                    cancel_reason = "target_not_observed_same_id"
                else:
                    signed_dx_now = float(cur_tr.cx) - float(ax)
                    feet_now = float(ay) + float(rcfg.player_feet_offset_y_px)
                    bottom_dy_now = float(cur_tr.y2) - feet_now
                    if abs(bottom_dy_now) > float(rcfg.same_layer_y_tolerance_px) + 1e-9:
                        cancel_reason = "target_left_same_layer"
                    elif (want_dir == DIR_RIGHT and signed_dx_now <= 0.0) or (want_dir == DIR_LEFT and signed_dx_now >= 0.0):
                        cancel_reason = "target_crossed_to_opposite_side"
                if cancel_reason is not None:
                    attack_meta["cancel_reason"] = cancel_reason
                    job_cancel.set()

            # ---------------- 状态1的攻击意图 -> 用原 MotionComposer/命中归因/学习器登记并出招 ----------------
            est = learner.get_estimate(rcfg.attack_skill_name)
            with lock:
                pending_target_ids = {p.track_id for p in probes}
            if (player_center is not None and step.fight is not None and step.fight.action == "attack"
                    and job_kind is None and pending_nav is None and now >= next_action_at):
                intent = step.fight
                tid = int(intent.target_id)
                if tid in pending_target_ids:
                    attack_ctx["value"] = None
                    next_action_at = now + 0.03
                else:
                    plan = composer.plan_attack_burst(
                        0.0, count=1, direction=intent.direction,
                        first_delay_sec=hcfg.skill_d_turn_lead_sec,
                        pulse_sec=hcfg.skill_d_pulse_sec,
                        follow_sec=hcfg.skill_d_follow_sec,
                        attack_key=ACTIVE_ATTACK_KEY,
                    )
                    ctx = af.AttackContext(tid, bool(intent.exploratory), bool(intent.probe))
                    base_ev = evidence_now.get(tid)
                    if base_ev is None and player_center is not None:
                        max_attack = float(est.max_cast_x) if (est.ready and est.max_cast_x and est.max_cast_x > 0) else float(rcfg.provisional_range_px)
                        base_views = [_MonsterView(t) for t in tracks if t.observed]
                        try:
                            fb_base = hit_detector.detect(frame, base_views, other_player_count=0, player_center=player_center, max_attack_distance_px=max_attack)
                            base_ev = af.evidence_from_feedback(fb_base, tid)
                        except Exception:
                            base_ev = None
                    with lock:
                        obs0 = live_observations.get(tid)
                        if obs0 is not None and base_ev is not None:
                            live_observations[tid] = af.TargetObservation(tid, obs0.abs_dx, obs0.dy, base_ev)
                        attack_ctx["value"] = ctx
                    attack_fired_flag["value"] = False
                    ev = threading.Event()
                    fut = executor.play_async(plan, cancel_event=ev)
                    job_kind, job_future, job_cancel, job_cmd, active_nav_token = "attack", fut, ev, None, None
                    attack_meta = {"target_id": tid, "direction": intent.direction, "started_at": now, "cancel_reason": None}
                    counters["attack_plans"] += 1
                    next_action_at = now + max(0.2, composer.jittered_attack_interval(hcfg.skill_d_interval_sec))
                    print(f"[main] ACTION ATTACK(D) #{tid} {intent.direction} plan_abs_dx={intent.abs_dx:.1f} plan_dy={intent.dy:.1f} exploratory={intent.exploratory} probe={intent.probe} ({intent.attack_reason})", flush=True)

            # ---------------- 锚点丢失恢复：静默->低频轻推（原逻辑与计数原样保留） ----------------
            if (player_center is None and job_kind is None and pending_nav is None
                    and now >= anchor_recovery_next_at and anchor_recovery_round_attempts < int(ANCHOR_RECOVERY_MAX_CONSECUTIVE)):
                direction = anchor_recovery_dir
                plan = _plan_move(composer, hcfg, direction, pulse_sec=ANCHOR_RECOVERY_PULSE_SEC)
                pulse_dur = float(plan.holds[0].duration)
                attack_ctx["value"] = None
                job_future = executor.play_async(plan)
                job_kind = "recovery"
                job_cancel = None
                job_cmd = None
                active_nav_token = None
                anchor_recovery_dir = DIR_LEFT if direction == DIR_RIGHT else DIR_RIGHT
                anchor_recovery_attempts += 1
                anchor_recovery_round_attempts += 1
                if anchor_recovery_round_attempts >= int(ANCHOR_RECOVERY_MAX_CONSECUTIVE):
                    anchor_recovery_round_attempts = 0
                    anchor_recovery_next_at = now + pulse_dur + float(ANCHOR_RECOVERY_COOLDOWN_SEC)
                    tail_txt = f"本轮已连续{ANCHOR_RECOVERY_MAX_CONSECUTIVE}次仍未恢复 -> 随后停发按键长静默{ANCHOR_RECOVERY_COOLDOWN_SEC:g}s，只被动搜索"
                else:
                    gap = float(composer.rng.uniform(float(ANCHOR_RECOVERY_INTERVAL_MIN_SEC), float(ANCHOR_RECOVERY_INTERVAL_MAX_SEC)))
                    anchor_recovery_next_at = now + pulse_dur + gap
                    tail_txt = f"后静默约{gap:.2f}s（本轮{anchor_recovery_round_attempts}/{ANCHOR_RECOVERY_MAX_CONSECUTIVE}）"
                print(f"[main] ACTION ANCHOR_RECOVER #{anchor_recovery_attempts} src={anchor_src} -> 低频轻推 {direction} ({pulse_dur * 1000:.0f}ms) {tail_txt}；等待重新匹配名字牌", flush=True)

    except StopRun as exc:
        print(f"[main] 停止：{exc.reason}", flush=True)
        rc = exc.code
    except KeyboardInterrupt:
        print("\n[main] Ctrl+C：立即停止并释放按键。", flush=True)
        rc = 130
    except ke.KeyboardExecutionError as exc:
        print(f"[main] 真实键盘执行器错误：{type(exc).__name__}: {exc}", flush=True)
        rc = 1
        rel_exc = tuple(getattr(exc, "release_errors", ()) or ())
        if rel_exc:
            print(f"[main] WARN 异常路径仍有未释放按键：{rel_exc}", flush=True)
    except Exception as exc:
        print(f"[main] 运行异常：{type(exc).__name__}: {exc}", flush=True)
        rc = 1
    finally:
        with lock:
            counters["censored"] += len(down_censor_notices)
            down_censor_notices.clear()
        if executor is not None:
            try:
                if job_cancel is not None:
                    try:
                        job_cancel.set()
                    except Exception:
                        pass
                executor.close(wait=True)
            except Exception as exc:
                print(f"[main] 关闭执行器异常：{type(exc).__name__}: {exc}", flush=True)
        if capturer is not None:
            try:
                capturer.close()
            except Exception:
                pass
        try:
            est = learner.get_estimate(rcfg.attack_skill_name)
            print(f"[main] 结束摘要：实际按D次数={counters['attack_down_events']} 计划={counters['attack_plans']} 确认命中={counters['hits_confirmed']} 记录Miss={counters['misses_recorded']} 不计={counters['censored']} | "
                  f"学习状态={est.status} locked={est.locked} reach=({est.reach_x},{est.reach_y_up},{est.reach_y_down}) p90_x={est.p90_x} p90_y=({est.p90_y_up},{est.p90_y_down}) hits={est.total_hits} misses={est.total_misses} | "
                  f"主动测距 enabled={est.probe_enabled} done={est.probe_done} low={est.probe_low_px} high={est.probe_high_px} planned={est.probe_planned_px} probe_hits/attempts={est.probe_hits}/{est.probe_attempts} | explore_attempts={est.explore_attempts} explore_hits={est.explore_hits} | 保存路径={learner.cfg.persist_path}", flush=True)
        except Exception:
            pass
        if getattr(learner, "last_save_error", None):
            print(f"[main] WARN 结束时尚有学习进度未能写盘：{learner.last_save_error} -> 内存摘要可能比磁盘JSON新；旧JSON保持有效", flush=True)
        held_txt = executor.held_keys if executor is not None else "n/a"
        rel_txt = getattr(executor, "last_release_errors", ()) if executor is not None else ()
        print(f"[main] 残留按键={held_txt}；释放失败详情={list(rel_txt)}；退出码={rc}", flush=True)
        if held_txt not in ("n/a", ()):
            print("[main] WARN 仍有按键未被后端确认松开；请勿继续自动流程，先人工确认游戏/桌面的按键状态。", flush=True)
    return rc


def _run_logged(map_path: str | Path | None = None) -> int:
    """每次实际自动运行创建一个新时间戳日志；初始化失败不阻断流程，回退为仅终端输出。"""
    try:
        session = RunLogSession()
    except OSError as exc:
        print(f"[main] WARN 日志文件初始化失败（{type(exc).__name__}: {exc}）-> 本次仅终端输出，不写日志。", flush=True)
        return run_live(map_path)
    with session:
        rc = run_live(map_path)
    if session.error:
        print(f"[main] WARN 日志写入失败（{session.error}）-> 终端输出继续，日志可能不完整。", flush=True)
    return rc


def main() -> int:
    parser = argparse.ArgumentParser(description="三状态闭环自动打怪（持续运行不限时；F12/Ctrl+C急停）")
    parser.add_argument("--map", dest="map_path", default=None, help="可选覆盖；默认OCR小地图地图名并加载 data/maps/<地图名>.json")
    parser.add_argument("--no-elevate", action="store_true", help="诊断用：不提权（非管理员会被执行器拒绝）")
    parser.add_argument("--pause-on-exit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.no_elevate and not _is_elevated():
        print("=" * 86, flush=True)
        print("[main] 当前非管理员，即将请求 UAC 提权并在新管理员窗口启动。", flush=True)
        print("[main] 只发送方向键/上/下/空格/技能键 D（不发送普通攻击 A）；不喝药、不BUFF。点“否/取消”则不会启动、不会发送任何按键。", flush=True)
        ok, err = relaunch_elevated(__file__, sys.argv[1:])
        if not ok:
            print(f"[main] 提权启动失败：{err}")
            return 2
        print("[main] 已请求管理员权限并在新窗口启动；请到新管理员窗口看日志，并切到游戏前台保持。本窗口可关闭。", flush=True)
        if args.pause_on_exit:
            _print_pause()
        return 0
    rc = _run_logged(args.map_path)
    if args.pause_on_exit:
        _print_pause()
    return rc


if __name__ == "__main__":
    sys.exit(main())
