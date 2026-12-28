# -*- coding: utf-8 -*-
"""scripts/main.py —— 感知/执行编排 + 无 ID 学习采样；决策只由 navigator 的 Utility 层负责。

运行（普通权限启动自动请求 UAC 提权；持续运行不限时，F12/Ctrl+C/异常收尾并松键）：
    .venv\\Scripts\\python.exe scripts/main.py [--map path\\to\\platforms.json]

职责：
  * 感知（只读）：抓帧 -> mc_vision_v3s_fp16 ONNX(DirectML) 仅 monster -> 名字牌锚点/小地图 WorldPos -> 当前帧无 ID 怪框；绳位姿只读地图。
  * 决策：navigator.Navigator 内部 UtilityDecider 降频打分（单列表、平台锁、UCB），执行层原频率产出 NavCommand/FightIntent。
  * 执行：NavCommand 交 keyboard_executor 原样播放；精准段 ATTACK 用 play_attack_async，在配置绑定的技能键真正按下前一刻
    用最新帧同平台目标重新校验/覆盖方向。
  * 学习（无命中归因/无 track_id）：当前生效技能键真实按下时 HpBarSampler 绑定被选目标格子；按后窗口内目标附近首次出现新血条，
    或按前已有清晰血条而其可见绿色填充长度缩短 = HIT；明确未出现/未缩短只加 attempts，观测丢失/模糊不可量则丢弃。
    当前单技能阶段按根配置取首个 ratio>0 绑定；HitRateGrid 独立写 data/skills/<技能名>.json，并刷新同名 .jpg 预览。
旧 AttackRangeLearner/P90/探针、MonsterTrackTracker、attack_feedback、HitFeedbackDetector(track_id) 全部退出生产路径。
"""

from __future__ import annotations

import argparse
import math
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

import vision as vc  # noqa: E402
import config as cfg  # noqa: E402
from elevation import relaunch_elevated  # noqa: E402
from run_logging import RunLogSession  # noqa: E402
from frame_perf import FrameProfiler, NULL_PROFILER  # noqa: E402
from anchor_recovery import AnchorRecoveryConfig, AnchorRecoveryPlanner  # noqa: E402
from progressive_anchor import ProgressiveNameplateAnchor as PlayerPixelAnchor  # noqa: E402
from screen_capture import ScreenCapturer  # noqa: E402
from transparent_overlay import TransparentOverlay  # noqa: E402
from debug_overlay import LiveOverlayPresenter  # noqa: E402
import keyboard_executor as ke  # noqa: E402
import keyboard_recored_logger as kbrec  # noqa: E402
from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
from hp_bar_sampling import HpBarSampler, SampleBar, SampleBox, SamplingConfig  # noqa: E402
from skill_bindings import active_skill_binding, format_binding, format_bindings, load_skill_bindings, skill_paths  # noqa: E402
from hit_feedback import detect_hp_bars  # noqa: E402
from humanlike_control import HumanlikeConfig, MotionComposer, DIR_LEFT, DIR_RIGHT  # noqa: E402
from humanlike_timing import AttackRhythm  # noqa: E402
from lie_detector import LieDetector, LieDetectorConfig  # noqa: E402
from takeover_alarm import TakeoverAlarm  # noqa: E402
from logger import get_logger  # noqa: E402
from navigator import (  # noqa: E402
    Navigator, NavigatorConfig, Observation, NavCommand, MinimapYellowDotProvider, MapData, load_map,
    classify_monsters, resolve_attack_direction, TEMP_PLATFORM_ID, rope_profile_path, jump_profile_path,
)
from minimap_name import MinimapNameReader, resolve_existing_map  # noqa: E402

log = get_logger("main")
keys_log = get_logger("keys")
sample_log = get_logger("sample")
learn_log = get_logger("learn")
nav_log = get_logger("nav")
target_log = get_logger("target")
perf_log = get_logger("perf")

# 名字牌锚点恢复：先静默被动扩搜；之后由 AnchorRecoveryPlanner 生成整轮同向的低频随机脱困动作串
# （节拍/幅度配置在根 config.ANCHOR_RECOVERY_*；这里仅保留锚点来源判定）。
ANCHOR_VALID_SOURCES = ("nameplate", "last_pixel")


def _find_game_window_exact(title: str) -> int:
    found = ke.find_visible_windows_exact_title(title)
    return found[0] if found else 0


class StopRun(Exception):
    def __init__(self, reason: str, code: int = 0) -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code


TAKEOVER_EXIT_CODE = 3                     # 谎言探测仪命中：锁存停机、鸣笛、人工确认后的专用退出码


class ManualTakeoverRequired(StopRun):
    """检测到谎言探测仪弹窗：立即跳出自动流程，锁存停机并交给人工接管；绝不自动恢复发键。"""
    def __init__(self, detection, frame_at: float, frame_index: int) -> None:
        score = float(getattr(detection, "score", 0.0))
        bbox = getattr(detection, "bbox", None)
        super().__init__(f"检测到谎言探测仪弹窗 score={score:.4f} bbox={bbox} frame={frame_index} -> 锁存停机", code=TAKEOVER_EXIT_CODE)
        self.detection = detection
        self.frame_at = float(frame_at)
        self.frame_index = int(frame_index)


def _is_elevated() -> bool:
    return ke.is_process_elevated()


def _new_patrol_rng():
    """导航随机源（系统熵）：绳冷却/抖动。离线测试可注入 random.Random(seed)。"""
    return random.Random()


def _log_rope_learning_profile(nav: Navigator) -> None:
    """启动/换图时打印爬绳学习档案路径、恢复摘要与忽略旧数据的警告；不写盘。"""
    ex = getattr(nav, "executor", None)
    path = getattr(ex, "rope_profile_path", None) if ex is not None else None
    if path is None:
        return
    log.info(f"爬绳学习档案：{path} | {ex.rope_learning_summary}")
    for warning in ex.rope_learning_warnings:
        log.warn(f"爬绳学习档案警告：{warning}")


def _log_jump_learning_profile(nav: Navigator) -> None:
    """启动/换图时打印跳跃起跳位置学习档案路径、恢复摘要与忽略旧数据的警告；不写盘。"""
    ex = getattr(nav, "executor", None)
    path = getattr(ex, "jump_profile_path", None) if ex is not None else None
    if path is None:
        return
    log.info(f"跳跃学习档案：{path} | {ex.jump_learning_summary}")
    for warning in ex.jump_learning_warnings:
        log.warn(f"跳跃学习档案警告：{warning}")


def _dir_key(hcfg: HumanlikeConfig, direction: str) -> str:
    return hcfg.key_left if direction == DIR_LEFT else hcfg.key_right


def _print_pause() -> None:
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            input("\n" + log.format("INFO", "按回车键退出..."))
    except (EOFError, KeyboardInterrupt):
        pass


def _format_execution_duration(elapsed_sec: float) -> str:
    """执行时长人性化：s→m→h→d，当前单位数值 >999 才进位到下一单位，最终保留一位小数。"""
    try:
        value = float(elapsed_sec)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value) or value < 0.0:
        value = 0.0
    unit = "s"
    for next_unit, factor in (("m", 60.0), ("h", 60.0), ("d", 24.0)):
        if value <= 999.0:
            break
        value /= factor
        unit = next_unit
    return f"{value:.1f} {unit}"


def run_live(map_path: str | Path | None = None, *, overlay: bool = False) -> int:
    """统一出口计时：正常停止/F12/手动Ctrl+C/谎言探测仪接管退出/初始化失败/异常都打印实际执行时长。"""
    started_at = time.perf_counter()
    try:
        return _run_live_impl(map_path, overlay=overlay)
    finally:
        elapsed_sec = max(0.0, time.perf_counter() - started_at)
        log.info(f"已执行 {_format_execution_duration(elapsed_sec)}")


def _run_live_impl(map_path: str | Path | None = None, *, overlay: bool = False) -> int:
    log.info("启动 Utility 决策 + 原频率执行内核；持续运行不限时；只读画面+真实键盘；F12/Ctrl+C急停；不喝药/BUFF"
          + ("；--overlay 只读叠加层随主循环运行" if overlay else ""))
    # 绑定校验先于重模型/锚点初始化：坏配置不得加载学习档案或进入按键流程。
    try:
        bindings = load_skill_bindings(cfg.SKILL_KEY_BINDINGS)
        active_binding = active_skill_binding(bindings)
    except Exception as exc:
        log.warn(f"技能按键绑定配置无效：{exc}")
        return 1
    log.info(f"技能绑定：{format_bindings(bindings)}")
    # 谎言探测仪停机保护：启动前预检模板/音频/ffplay；保护资源缺失时拒绝进入发键流程。
    lie_detector = None
    takeover_alarm = None
    if bool(cfg.LIE_DETECTOR_ENABLED):
        try:
            lie_detector = LieDetector(LieDetectorConfig(
                template_paths=tuple(cfg.LIE_DETECTOR_TEMPLATE_PATHS),
                search_roi=tuple(cfg.LIE_DETECTOR_SEARCH_ROI),
                threshold=float(cfg.LIE_DETECTOR_THRESHOLD), grayscale=bool(cfg.LIE_DETECTOR_TEMPLATE_GRAY),
            ))
            takeover_alarm = TakeoverAlarm(cfg.TAKEOVER_ALARM_AUDIO, cfg.FFPLAY_PATH,
                                           volume=int(cfg.TAKEOVER_ALARM_VOLUME), ack_poll_sec=float(cfg.TAKEOVER_ACK_POLL_SEC))
        except Exception as exc:
            log.error(f"启动失败：谎言探测仪停机保护/接管鸣笛初始化失败：{type(exc).__name__}: {exc} -> 不进入自动发键")
            return 1
        log.info(f"谎言探测仪停机保护已启用：{lie_detector.describe()}；抓帧后最先检测，命中立即取消动作、松键并循环鸣笛待人工F12/回车确认")
        log.info(f"接管鸣笛：{takeover_alarm.audio_path} | ffplay={takeover_alarm.ffplay_path} | 循环播放直到人工确认")
    else:
        log.warn("谎言探测仪停机保护已被配置关闭（LIE_DETECTOR_ENABLED=False）")
    enabled_bindings = [b for b in bindings if b.ratio > 0]
    if len(enabled_bindings) > 1:
        log.info(f"本期单技能模式：按绑定顺序仅使用首个生效技能 {format_binding(active_binding)}；其余正比例绑定暂不混合出招")
    else:
        log.info(f"当前生效技能：{format_binding(active_binding)}")
    if not vc.MODEL_PATH.is_file():
        log.info(f"启动失败：找不到 {vc.MODEL_PATH}")
        return 1
    models: list[vc.YoloOnnxModel] = []
    try:
        models.append(vc.YoloOnnxModel(
            vc.MODEL_PATH, display_name=vc.MODEL_PATH.stem,
            conf_thresholds={"monster": vc.MONSTER_CONF_THRESHOLD},
            max_detections={"monster": vc.MAX_DETECTIONS["monster"]},
            nms_iou=vc.NMS_IOU_THRESHOLD,
        ))
    except Exception as exc:
        log.info(f"模型加载失败：{type(exc).__name__}: {exc}")
        return 1
    try:
        anchor = PlayerPixelAnchor()
    except Exception as exc:
        log.error(f"名字牌锚点初始化失败：{exc}；请先运行 python scripts/init.py 初始化名字牌。")
        return 1
    if not anchor.available:
        log.error(f"名字牌锚点不可用（{anchor.error}），无法可靠定位角色，停止；请先运行 python scripts/init.py 初始化名字牌。")
        return 1

    hcfg = HumanlikeConfig()
    composer = MotionComposer(hcfg)
    # 名字牌丢失脱困：与composer共用系统熵rng；只生成时间线，实际发键仍由下方executor独占异步播放。
    recovery_cfg = AnchorRecoveryConfig(
        initial_passive_sec=float(cfg.ANCHOR_RECOVERY_INITIAL_PASSIVE_SEC),
        round_attempts=int(cfg.ANCHOR_RECOVERY_ROUND_ATTEMPTS),
        gap_min_sec=float(cfg.ANCHOR_RECOVERY_GAP_MIN_SEC),
        gap_max_sec=float(cfg.ANCHOR_RECOVERY_GAP_MAX_SEC),
        cooldown_sec=float(cfg.ANCHOR_RECOVERY_COOLDOWN_SEC),
        move_hold_min_sec=float(cfg.ANCHOR_RECOVERY_MOVE_HOLD_MIN_SEC),
        move_hold_max_sec=float(cfg.ANCHOR_RECOVERY_MOVE_HOLD_MAX_SEC),
    )
    recovery_planner = AnchorRecoveryPlanner(composer, hcfg, recovery_cfg)
    # D 键有界节拍：只决定最早允许出招时刻；采样 busy 门控与 HpBarSampler 归因完全不变。
    attack_rhythm = AttackRhythm(rng=composer.rng, strength=float(hcfg.humanize_strength))
    nav_cfg = NavigatorConfig(
        feet_offset_y_px=float(cfg.PLAYER_FEET_OFFSET_Y_PX),
        same_layer_y_tol_px=float(cfg.SAME_LAYER_Y_TOLERANCE),
    )
    try:
        skill_json_path, skill_jpg_path = skill_paths(active_binding.skill, cfg.SKILLS_DIR)
        grid = HitRateGrid(HitRateConfig(persist_path=skill_json_path), skill_name=active_binding.skill)
    except Exception as exc:
        log.info(f"技能 {active_binding.skill!r} 命中率档案初始化失败：{exc}")
        return 1
    sampler = HpBarSampler(grid, SamplingConfig())
    for warning in grid.load_warnings:
        log.warn(f"{warning}")

    # 默认不指定地图：首帧在前台时 OCR 小地图地图名 -> data/maps/<地图名>.json；--map 仅保留为可选覆盖。
    auto_map = map_path is None
    effective_map = None if auto_map else Path(map_path)
    try:
        map_data = MapData() if auto_map else load_map(effective_map)
    except Exception as exc:
        log.info(f"平台地图加载失败：{type(exc).__name__}: {exc}")
        return 1
    # 分层性能统计只驻留内存；关闭时全部埋点走 NULL_PROFILER 无操作旁路。
    perf = FrameProfiler() if bool(getattr(cfg, "FRAME_PERF_ENABLED", True)) else NULL_PROFILER
    explicit_profile_path = None
    explicit_jump_profile_path = None
    if not auto_map and effective_map is not None:
        try:
            explicit_profile_path = rope_profile_path(effective_map.stem, cfg.ROPE_LEARNING_DIR)
        except Exception as exc:
            log.warn(f"地图名 {effective_map.stem!r} 无法生成爬绳学习档案路径：{exc} -> 本次仅内存学习")
        try:
            explicit_jump_profile_path = jump_profile_path(effective_map.stem, cfg.JUMP_LEARNING_DIR)
        except Exception as exc:
            log.warn(f"地图名 {effective_map.stem!r} 无法生成跳跃学习档案路径：{exc} -> 本次仅内存学习")
    navigator = Navigator(map_data, grid=grid, hcfg=hcfg, config=nav_cfg, rng=_new_patrol_rng(),
                          rope_profile_path=explicit_profile_path, jump_profile_path=explicit_jump_profile_path,
                          perf=perf)
    _log_rope_learning_profile(navigator)
    _log_jump_learning_profile(navigator)
    world_provider = MinimapYellowDotProvider()

    # ---------------- 执行器作业模型：同一时刻只有一个动作在播放 ----------------
    lock = threading.Lock()
    executor: ke.KeyboardTimelineExecutor | None = None
    capturer = None
    job_kind: str | None = None            # "nav" / "attack" / "recovery"
    job_future = None
    job_cancel: threading.Event | None = None
    job_cmd: NavCommand | None = None
    active_nav_token: int | None = None
    pending_nav: NavCommand | None = None
    attack_meta: dict = {}
    counters = {"attack_plans": 0, "attack_down_events": 0, "sample_hits": 0, "sample_nonhits": 0, "sample_discarded": 0,
                "burst_rounds": 0, "burst_down_events": 0}
    # 非精准平地 Burst 播放期间抑制 HpBarSampler：一轮内第2/3/…拍会被 busy 门拒绝，不能污染单刀命中学习。
    burst_state = {"sampling_suppressed": False}
    # 最新完整感知帧快照：供执行器线程在技能键真正按下前一刻无锁竞争地读取（只在 lock 内整体替换不可变字段）。
    latest_snapshot: dict = {"anchor": None, "world": None, "monsters": (), "platform": None, "frame_at": None}
    aim_state: dict = {"target_platform_id": None, "direction": None}
    save_warn_state: dict = {"last": None}
    discard_seen = {"n": 0}

    def on_key_event(e: ke.ExecutedKeyEvent) -> None:
        # 只有当前绑定技能键真正按下的回调才可能产生样本；方向是执行器刚才用最新帧同平台目标校验/覆盖后的最终方向。
        if e.key != active_binding.key or not e.down:
            return
        now_perf = time.perf_counter()
        with lock:
            counters["attack_down_events"] += 1
            if burst_state["sampling_suppressed"]:
                counters["burst_down_events"] += 1
                return
            snap = latest_snapshot
            pid = aim_state.get("target_platform_id")
            direction = aim_state.get("direction")
            anchor_now = snap.get("anchor")
            opened = False
            reject_reason: str | None = None
            platform_now = snap.get("platform")
            if anchor_now is None or pid is None or direction not in (DIR_LEFT, DIR_RIGHT):
                reject_reason = "no_fresh_baseline_or_aim"
            elif str(pid) == TEMP_PLATFORM_ID or platform_now is None or str(platform_now.id) == TEMP_PLATFORM_ID:
                reject_reason = "temp_platform_not_learnable"
            elif not navigator.has_map or str(pid) not in navigator.planner.by_id or str(platform_now.id) != str(pid):
                # 只有真实地图平台上的战斗样本可写网格；本地临时平台/未绑定平台只能临时出招，不能污染学习数据。
                reject_reason = "non_map_platform_not_learnable"
            if reject_reason is None:
                feet = (float(anchor_now[0]), float(anchor_now[1]) + float(nav_cfg.feet_offset_y_px))
                opened = sampler.on_attack_key_down(now_perf, target_platform_id=str(pid), direction=direction, player_feet=feet,
                                                    target_filter=navigator.decider.execution_attack_eligible, strict_direction=True)
            if opened:
                trial = sampler._active
                baseline_txt = "按前有血条→候绿色填充缩短" if (trial is not None and trial.baseline_bar is not None) else "按前无血条→候新条出现"
                sample_log.info(f"START bucket={None if trial is None else trial.bucket} target_platform={pid} dir={direction} "
                                f"skill={active_binding.skill} key={active_binding.key} ({baseline_txt})")
            else:
                if reject_reason is None:
                    reject_reason = sampler.discarded[-1].reason if sampler.discarded else "no_fresh_baseline_or_active_trial"
                    discard_seen["n"] = len(sampler.discarded)
                counters["sample_discarded"] += 1
                sample_log.info(f"DISCARD bucket=- target_platform={pid} dir={direction} reason={reject_reason} "
                                f"skill={active_binding.skill} key={active_binding.key}")

    def report_grid_save(tag: str) -> None:
        err = getattr(grid, "last_save_error", None)
        if err:
            if save_warn_state["last"] != err:
                save_warn_state["last"] = err
                log.warn(f"命中率网格写盘失败（{tag}）：{err} -> 保留内存统计继续；下次保存会重试。")
        else:
            save_warn_state["last"] = None

    def _reap_job(now: float) -> None:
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
        except ke.PlaybackCancelledError as exc:
            reason = "cancelled"
            if kind == "attack" and meta.get("burst"):
                log.info(f"BURST_CANCELLED platform={meta.get('target_platform_id')} skill={meta.get('skill')} key={meta.get('key')} reason={exc}")
            elif kind == "attack":
                log.info(f"ATTACK_CANCELLED platform={meta.get('target_platform_id')} skill={meta.get('skill')} key={meta.get('key')} reason={exc} -> 技能键未按下")
        except Exception as exc:
            raise StopRun(f"真实键盘动作异常：{type(exc).__name__}: {exc}", 1)
        if kind == "nav" and cmd is not None:
            keys_log.info(f"END kind={cmd.kind} keys={'+'.join(cmd.keys)} token={cmd.token} reason={reason}")
            if active_nav_token == cmd.token:
                active_nav_token = None
        elif kind == "attack":
            with lock:
                aim_state["target_platform_id"] = None
                aim_state["direction"] = None
                burst_state["sampling_suppressed"] = False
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
        keys_log.info(f"START kind={cmd.kind} keys={'+'.join(cmd.keys)} token={cmd.token}")

    def _flat_nonprecision_burst_allowed(world_now) -> bool:
        """precision=False 的唯一放行条件：平地、真实已同步平台、非换层/绳上，且总开关与拟人强度均开启。"""
        if not bool(getattr(cfg, "HUMANLIKE_COMBAT_BURST_ENABLED", False)):
            return False
        if float(hcfg.humanize_strength) <= 0.0 or navigator is None or not navigator.has_map:
            return False
        if world_now is None:
            return False
        plat = navigator.current_platform
        ex = navigator.executor
        if plat is None or str(plat.id) == TEMP_PLATFORM_ID:
            return False
        if ex.macro_active or ex.on_rope:
            return False
        if ex.grounded_real_platform_id(world_now) is None:
            return False
        pts = getattr(plat, "points", None)
        if pts:
            ys = [float(p[1]) for p in pts]
            if max(ys) - min(ys) > float(getattr(cfg, "HUMANLIKE_BURST_FLAT_Y_TOL", 1.0)) + 1e-9:
                return False
        return True

    rc = 0
    debug_overlay = None
    overlay_presenter: LiveOverlayPresenter | None = LiveOverlayPresenter() if overlay else None

    def _disable_overlay(stage: str, exc: BaseException) -> None:
        # 诊断附件故障隔离：只禁用显示，不动 main 的抓帧/决策/按键/学习。
        nonlocal overlay_presenter
        if overlay_presenter is None:
            return
        overlay_presenter = None
        if debug_overlay is not None:
            try:
                debug_overlay.hide()
            except Exception:
                pass
        log.warn(f"debug overlay {stage} 失败：{type(exc).__name__}: {exc} -> 仅禁用叠加层，自动流程继续。")

    # 自动侧键盘事件记录：只在真实发键出口 Win32KeyboardBackend.send 成功后打点；退出时打印总计与 Hold 分布。
    auto_key_recorder = kbrec.KeyboardRecoredLogger(source=kbrec.SOURCE_AUTO)
    takeover_triggered = False
    guard_frame_index = 0

    try:
        capturer = ScreenCapturer()
        game_title = str(cfg.WINDOW_TITLE_KEYWORD)
        game_hwnd = _find_game_window_exact(game_title)
        if not game_hwnd:
            log.info(f"找不到标题严格为“{game_title}”的游戏窗口")
            rc = 2
            return rc
        capturer._hwnd = game_hwnd
        region = capturer.locate_client()
        if overlay_presenter is not None:
            try:
                debug_overlay = TransparentOverlay(region["left"], region["top"], region["width"], region["height"])
                overlay_presenter.reset()
                log.info("--overlay：本进程内置只读叠加层已启用（同帧/同网格/真实决策与执行状态；不启动第二份模型/抓屏/录制）。")
                if not debug_overlay.capture_excluded:
                    log.warn("系统拒绝了叠加层抓屏排除设置，若出现框套框请告诉我。")
            except Exception as exc:
                debug_overlay = None
                _disable_overlay("初始化", exc)
        try:
            backend = ke.Win32KeyboardBackend(on_send=auto_key_recorder.record_auto_send)
            executor = ke.KeyboardTimelineExecutor(backend=backend, on_event=on_key_event, target_hwnd=game_hwnd)
        except Exception as exc:
            log.info(f"键盘执行器初始化失败：{exc}")
            rc = 1
            return rc

        map_pending = auto_map
        map_ocr = MinimapNameReader() if auto_map else None
        map_ocr_fails = 0
        if map_pending:
            log.info(f"地图：等待从游戏小地图OCR读取地图名 -> {cfg.DATA_DIR / 'maps' / '<地图名>.json'}")
        elif map_data.platforms:
            log.info(f"地图：{len(map_data.platforms)} 个平台 / {len(map_data.ropes)} 根粗绳 <- {effective_map}")
        else:
            log.info(f"地图：未找到平台JSON（{effective_map}）-> 当前脚底高度的临时平台（仅层内移动/攻击）")
        log.info(f"决策：单列表 Utility（平台锁/UCB/Beta-Binomial）；决策拍={nav_cfg.decision_period_sec:g}s，执行层原频率；"
              f"格子={grid.cfg.cell_width_px:g}x{grid.cfg.cell_height_px:g}px reliable_n>={grid.cfg.reliable_min_attempts} "
              f"网格文件={grid.cfg.persist_path}")
        log.info(f"攻击档案：当前生效技能={active_binding.skill!r} key={active_binding.key!r} ratio={active_binding.ratio}；"
                 f"本次只使用此技能（单技能阶段），技能档案 JSON={skill_json_path} JPG={skill_jpg_path}；"
                 f"新血条出现或既有清晰血条绿色填充缩短均计 HIT，不做同目标归因。")
        log.info("切到游戏窗口保持前台即开始；离开前台自动中止当前动作松键并暂停。")

        start_wall = time.perf_counter()
        next_attack_at = 0.0
        paused = False
        emergency = ke._DefaultEmergencyPoll()
        anchor_lost_since: float | None = None
        last_good_anchor: tuple[float, float] | None = None
        anchor_recovery_attempts = 0
        anchor_recovery_next_at = 0.0
        last_anchor_search_stage: int | None = None

        while True:
            now_loop = time.perf_counter()
            if emergency():
                raise StopRun("F12 物理急停")

            # ---------------- 前台门控 ----------------
            if not ke.game_is_foreground(game_title, game_hwnd):
                perf.pause(now_loop)       # 前台等待只记暂停秒数，不计入活跃循环FPS
                if not paused:
                    paused = True
                    log.info(f"t={now_loop - start_wall:5.1f}s 游戏不在前台：暂停且松键，回前台后恢复。")
                    anchor.reset()
                    navigator.reset()
                    with lock:
                        sampler.reset()
                        aim_state["target_platform_id"] = None
                        aim_state["direction"] = None
                        latest_snapshot.update({"anchor": None, "world": None, "monsters": (), "platform": None, "frame_at": None})
                    pending_nav = None
                    attack_rhythm.reset()
                    if overlay_presenter is not None:
                        overlay_presenter.reset()
                        try:
                            debug_overlay.hide()
                        except Exception as exc:
                            _disable_overlay("hide", exc)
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
                next_attack_at = 0.0
                attack_rhythm.reset()
                if overlay_presenter is not None:
                    overlay_presenter.reset()
                    try:
                        debug_overlay.x, debug_overlay.y = region["left"], region["top"]
                        debug_overlay.show()
                    except Exception as exc:
                        _disable_overlay("show", exc)
                log.info("游戏回到前台：恢复运行。")

            # ---------------- 抓帧 / 推理 / 锚点 / 世界位置 ----------------
            perf.begin_frame()
            try:
                with perf.stage("抓帧（含等新帧）"):
                    frame = capturer.grab()
                    frame_at = time.perf_counter()
                    region = capturer.locate_client()
                # 最高优先级保护：任何 OCR/推理/导航/发键之前，先检查谎言探测仪弹窗。
                if lie_detector is not None:
                    guard_frame_index += 1
                    with perf.stage("安全保护（测谎仪）"):
                        guard_hit = lie_detector.detect(frame)
                    if guard_hit.detected:
                        if job_cancel is not None:
                            try:
                                job_cancel.set()          # 先取消执行器线程/释放已按键；随后抛出锁存停机
                            except Exception:
                                pass
                        raise ManualTakeoverRequired(guard_hit, frame_at, guard_frame_index)
                if map_pending:
                    with perf.stage("地图名OCR"):
                        detected_name = map_ocr.read(frame)
                    if detected_name:
                        _map_name, map_file = resolve_existing_map(cfg.DATA_DIR / "maps", detected_name)
                        if map_file is None:
                            # OCR 的罗马数字有歧义且地图库有多个同基础候选：保持不确定，绝不加载任一猜测地图。
                            map_ocr_fails += 1
                            if map_ocr_fails == 1:
                                log.warn(f"小地图地图名OCR=「{detected_name}」存在多个同基础地名的罗马后缀候选，无法可靠消歧 -> 保持不确定，不加载猜测地图")
                            if map_ocr_fails >= 5:
                                map_pending = False
                                log.warn(f"小地图地图名连续{map_ocr_fails}次无法可靠消歧 -> 本次退化为临时平台；可用 --map 指定明确地图")
                            continue
                        else:
                            if _map_name and _map_name != detected_name:
                                log.info(f"小地图地图名OCR=「{detected_name}」-> 地图库规范名=「{_map_name}」")
                        loaded = load_map(map_file)
                        map_data = loaded
                        effective_map = map_file
                        try:
                            detected_profile_path = rope_profile_path(str(_map_name or map_file.stem), cfg.ROPE_LEARNING_DIR)
                        except Exception as exc:
                            detected_profile_path = None
                            log.warn(f"地图名 {_map_name!r} 无法生成爬绳学习档案路径：{exc} -> 本次仅内存学习")
                        try:
                            detected_jump_profile_path = jump_profile_path(str(_map_name or map_file.stem), cfg.JUMP_LEARNING_DIR)
                        except Exception as exc:
                            detected_jump_profile_path = None
                            log.warn(f"地图名 {_map_name!r} 无法生成跳跃学习档案路径：{exc} -> 本次仅内存学习")
                        navigator = Navigator(map_data, grid=grid, hcfg=hcfg, config=nav_cfg, rng=_new_patrol_rng(),
                                              rope_profile_path=detected_profile_path,
                                              jump_profile_path=detected_jump_profile_path, perf=perf)
                        _log_rope_learning_profile(navigator)
                        _log_jump_learning_profile(navigator)
                        map_pending = False
                        if overlay_presenter is not None:
                            overlay_presenter.reset()
                        log.info(f"小地图地图名=「{detected_name}」 -> {map_file}")
                        if loaded.platforms:
                            log.info(f"地图：{len(loaded.platforms)} 个平台 / {len(loaded.ropes)} 根粗绳 <- {map_file}")
                        else:
                            log.warn(f"尚无该地图JSON（{map_file}）-> 当前脚底高度的临时平台（仅层内移动/攻击）")
                    else:
                        map_ocr_fails += 1
                        if map_ocr_fails == 1:
                            log.info("正在识别小地图地图名（保持游戏在前台）...")
                        if map_ocr_fails >= 5:
                            map_pending = False
                            err = map_ocr.last_error or map_ocr.error
                            log.warn(f"小地图地图名OCR连续{map_ocr_fails}次失败{('：' + err) if err else ''} -> 本次退化为临时平台；可用 --map 覆盖")
                        else:
                            continue
                detections: list[vc.Detection] = []
                raw_monster_candidates: list[vc.RawMonsterCandidate] = []
                with perf.stage("YOLO推理（含前后处理）"):
                    for m in models:
                        if cfg.TARGET_MEMORY_DIAG_ENABLED and hasattr(m, "detect_with_raw"):
                            model_dets, model_raw = m.detect_with_raw(frame)
                            detections.extend(model_dets)           # 正式输出与 detect() 完全一致
                            raw_monster_candidates.extend(model_raw)  # 仅诊断：阈值/NMS前原始 monster 分数
                        else:
                            detections.extend(m.detect(frame))
                raw_now = time.perf_counter()
                with perf.stage("名字牌锚点"):
                    ax, ay, anchor_src = anchor.locate(frame, raw_now, tuple(cfg.PLAYER_CENTER_FALLBACK))
                player_center = (ax, ay) if anchor_src in ANCHOR_VALID_SOURCES else None
                with perf.stage("小地图世界位置"):
                    world_pos = world_provider.get_world_pos(frame, raw_now, anchor=player_center,
                                                             held_keys=executor.held_keys if executor is not None else ())
                if getattr(anchor, "searching", False):
                    st = int(getattr(anchor, "search_stage", -1))
                    if st != last_anchor_search_stage:
                        last_anchor_search_stage = st
                        hw, hh = getattr(anchor, "last_search_half", (None, None))
                        roi = getattr(anchor, "last_search_roi", None)
                        log.info(f"ANCHOR_SEARCH stage={st} half=({hw:.1f},{hh:.1f})px roi={roi} attempts={getattr(anchor, 'search_attempts', 0)} src={anchor_src} -> 从上次位置逐级扩大，不立即全局")
                elif last_anchor_search_stage is not None:
                    if anchor_src == "nameplate":
                        log.info(f"ANCHOR_RELOCKED src=nameplate anchor=({ax:.1f},{ay:.1f}) at_stage={getattr(anchor, 'last_relock_stage', None)} attempts={getattr(anchor, 'search_attempts', 0)}")
                    last_anchor_search_stage = None
                if player_center is not None:
                    last_good_anchor = player_center
                    if anchor_lost_since is not None:
                        log.info(f"ANCHOR_RECOVERED src={anchor_src} anchor=({ax:.1f},{ay:.1f}) lost_for={raw_now - anchor_lost_since:.2f}s recovery_attempts={anchor_recovery_attempts}")
                        anchor_lost_since = None
                        anchor_recovery_attempts = 0
                        anchor_recovery_next_at = 0.0
                        recovery_planner.reset()
                else:
                    if anchor_lost_since is None:
                        anchor_lost_since = raw_now
                        anchor_recovery_attempts = 0
                        anchor_recovery_next_at = raw_now + float(recovery_cfg.initial_passive_sec)
                        recovery_planner.reset()
                        lg = "None" if last_good_anchor is None else f"({last_good_anchor[0]:.1f},{last_good_anchor[1]:.1f})"
                        log.info(f"ANCHOR_LOST src={anchor_src} fallback_xy=({ax:.1f},{ay:.1f}) last_good={lg} -> 暂停决策/攻击并先静默被动搜索{float(recovery_cfg.initial_passive_sec):g}s；仍未重锁才启动低频整轮同向随机脱困动作串")
                monster_dets = [d for d in detections if d.cls_name == "monster"]
            except StopRun:
                raise
            except ke.KeyboardExecutionError:
                raise
            except Exception as exc:
                raise StopRun(f"感知失败：{type(exc).__name__}: {exc}", 1)

            now = time.perf_counter()
            if job_future is not None and job_future.done():
                _reap_job(now)

            # ---------------- 感知血条（无 ID；只用于新血条出现 / 既有血条绿色填充缩短的 HIT 采样）----------------
            raw_boxes = tuple(SampleBox(float(d.x1), float(d.y1), float(d.x2), float(d.y2)) for d in monster_dets)
            try:
                with perf.stage("血条感知"):
                    raw_bars = detect_hp_bars(frame, raw_boxes)
            except Exception:
                raw_bars = ()
            sample_bars = tuple(SampleBar(float(b.x), float(b.y), float(b.width), float(b.height),
                                          fill_width=None if getattr(b, "fill_width", None) is None else float(b.fill_width),
                                          fill_height=None if getattr(b, "fill_height", None) is None else float(b.fill_height),
                                          fill_area=None if getattr(b, "area", None) is None else float(b.area),
                                          partial=bool(getattr(b, "partial", False))) for b in raw_bars)

            # ---------------- Navigator：降频 Utility 决策 + 原频率执行（唯一决策内核）----------------
            active_token = active_nav_token if (job_kind == "nav" and job_future is not None and not job_future.done()) else None
            viewport_width = float(frame.shape[1]) if getattr(frame, "ndim", 0) >= 2 else 1366.0
            obs = Observation(
                now=now, anchor=player_center, world=world_pos,
                monsters=tuple(monster_dets) if player_center is not None else (),
                active_token=active_token, viewport_width=viewport_width,
                raw_monster_candidates=tuple(raw_monster_candidates) if cfg.TARGET_MEMORY_DIAG_ENABLED else (),
            )
            with perf.stage("导航内核（总计）"):
                step = navigator.update(obs)
            for level, message in navigator.drain_target_memory_logs():
                if str(level).upper() == "WARN":
                    target_log.warn(message)
                elif str(level).upper() == "ERROR":
                    target_log.error(message)
                else:
                    target_log.info(message)
            for line in step.events:
                if "][INFO][nav] " in line or "][DEBUG][nav] " in line or "][WARN][nav] " in line or "][ERROR][nav] " in line:
                    nav_log.write_preformatted(line)      # Navigator 事件已是统一格式([日期时间][级别][nav] 消息)
                else:
                    nav_log.info(line)

            # 更新最新完整帧快照 + 推进采样窗口（在 lock 内与技能键 down 回调串行）。
            with perf.stage("快照与命中采样"):
                with lock:
                    if player_center is not None and navigator.current_platform is not None:
                        cands = classify_monsters(monster_dets, anchor=player_center, world=world_pos,
                                                  current_platform=navigator.current_platform,
                                                  platforms=navigator.platforms, cfg=nav_cfg)
                        sample_boxes = tuple(SampleBox(float(c.box.x1), float(c.box.y1), float(c.box.x2), float(c.box.y2),
                                                       platform_id=str(c.platform_id)) for c in cands)
                        latest_snapshot.update({"anchor": player_center, "world": world_pos, "monsters": tuple(monster_dets),
                                                "platform": navigator.current_platform, "frame_at": raw_now})
                    else:
                        sample_boxes = ()
                        latest_snapshot.update({"anchor": None, "world": world_pos, "monsters": (), "platform": navigator.current_platform, "frame_at": raw_now})
                    outcomes = sampler.observe_frame(frame_at, sample_bars, sample_boxes)
                    new_discards = sampler.discarded[discard_seen["n"]:] if len(sampler.discarded) > discard_seen["n"] else []
                    discard_seen["n"] = len(sampler.discarded)
            if outcomes:
                for o in outcomes:
                    if float(hcfg.humanize_strength) > 0.0:
                        attack_rhythm.note_trial_outcome(float(o.resolved_at), hit=bool(o.hit))
                    if o.hit:
                        counters["sample_hits"] += 1
                        kind_txt = "HIT"
                    else:
                        counters["sample_nonhits"] += 1
                        kind_txt = "NO_HIT"
                    e = grid.estimate_cell(o.bucket[0], o.bucket[1])
                    learn_log.info(f"{kind_txt} bucket={o.bucket} dx={o.dx_px:.1f} dy={o.dy_px:.1f} reason={o.reason} "
                          f"-> hits={e.hits}/{e.attempts} mean={e.mean:.3f} ucb={e.ucb:.3f}")
                with perf.stage("学习写盘"):
                    grid.save()
                    report_grid_save("sample")
            # on_key_event 的丢弃已即时打印；这里补打印 observe_frame 阶段新产生的丢弃。
            for d in new_discards:
                if d.reason == "sampler_reset":
                    continue
                counters["sample_discarded"] += 1
                sample_log.info(f"DISCARD at={d.resolved_at:.3f} reason={d.reason}")

            # ---------------- 执行 Navigator 指令 ----------------
            if step.release:
                if job_kind == "nav" and job_future is not None and not job_future.done() and job_cancel is not None:
                    job_cancel.set()
                pending_nav = None
            if step.command is not None:
                pending_nav = step.command
                if job_kind == "nav" and active_nav_token != step.command.token and job_cancel is not None:
                    job_cancel.set()
            if job_kind is None and pending_nav is not None:
                cmd_to_start, pending_nav = pending_nav, None
                _start_nav(cmd_to_start)

            # ---------------- ATTACK：执行器在技能键真正按下前一刻用最新帧同平台目标重新校验/覆盖方向 ----------------
            if (step.fight is not None and step.fight.action == "attack" and job_kind is None and pending_nav is None
                    and now >= next_attack_at and attack_rhythm.ready(now) and not sampler.busy):
                fight = step.fight
                pid = fight.target_platform_id
                hint = fight.direction if fight.direction in (DIR_LEFT, DIR_RIGHT) else DIR_RIGHT
                burst_nonprecision = _flat_nonprecision_burst_allowed(world_pos)
                if burst_nonprecision:
                    # 平地非精准段（precision=False）：实测重尾连拍 + 方向/攻击交叉键重叠 + 小概率微位移。
                    # 该分支不调用 play_attack、不开启 HpBarSampler；方向取本帧决策已确认的朝向。
                    ev = threading.Event()
                    plan = composer.plan_combat_burst(0.0, attack_key=active_binding.key, direction=hint, precision=False)
                    rest = float(composer.bursts.sample_round_rest())
                    attack_holds = [h for h in plan.holds if h.tag == "burst_attack"]
                    plan_end = max(float(h.end) for h in plan.holds)
                    last_attack_end = max(float(h.end) for h in attack_holds)
                    dir_holds = [h for h in plan.holds if h.key == hint]
                    with lock:
                        aim_state["target_platform_id"] = pid
                        aim_state["direction"] = hint
                        burst_state["sampling_suppressed"] = True
                    try:
                        fut = executor.play_async(plan, cancel_event=ev)
                    except Exception:
                        with lock:
                            burst_state["sampling_suppressed"] = False
                        raise
                    job_kind, job_future, job_cancel, job_cmd = "attack", fut, ev, None
                    active_nav_token = None
                    attack_meta = {"target_platform_id": pid, "direction_hint": hint, "started_at": now,
                                   "skill": active_binding.skill, "key": active_binding.key, "burst": True,
                                   "planned_taps": len(attack_holds)}
                    counters["attack_plans"] += 1
                    counters["burst_rounds"] += 1
                    next_attack_at = now + float(plan_end) + rest
                    dir_overlap = any(h.tag == "burst_move_while_attack" for h in dir_holds)
                    micro_move = any(float(h.end) > last_attack_end + 1e-9 for h in dir_holds)
                    log.info(f"ACTION BURST(skill={active_binding.skill},key={active_binding.key}) platform={pid} precision=False "
                             f"taps={len(attack_holds)} dir_overlap={1 if dir_overlap else 0} micro_move={1 if micro_move else 0} "
                             f"duration_ms={float(plan_end) * 1000:.0f} rest_ms={rest * 1000:.0f} hint={hint} score={fight.score:.1f} "
                             f"({fight.attack_reason}) -> 非精准平地连拍，本轮不写单刀命中采样")
                else:
                    with lock:
                        aim_state["target_platform_id"] = pid
                        aim_state["direction"] = hint

                    def resolve_direction(pid=pid, hint=hint) -> str | None:
                        with lock:
                            snap = latest_snapshot
                            cur_hint = aim_state["direction"] if aim_state.get("target_platform_id") == pid else hint
                            anchor_now = snap.get("anchor")
                            world_now = snap.get("world")
                            monsters_now = snap.get("monsters", ())
                            platform_now = snap.get("platform")
                        if anchor_now is None or cur_hint not in (DIR_LEFT, DIR_RIGHT):
                            return None
                        fresh, _chosen = resolve_attack_direction(
                            monsters_now, anchor=anchor_now, world=world_now, current_platform=platform_now,
                            platforms=navigator.platforms, cfg=nav_cfg, target_platform_id=pid, hint_direction=cur_hint,
                            eligibility=navigator.decider.execution_attack_eligible, strict_direction=True,
                        )
                        if fresh not in (DIR_LEFT, DIR_RIGHT):
                            return None
                        with lock:
                            if aim_state.get("target_platform_id") == pid:
                                aim_state["direction"] = fresh
                        return fresh

                    ev = threading.Event()
                    turn_lead = float(composer.jittered_wait(hcfg.attack_turn_lead_sec))
                    pulse = float(composer.sample_attack_pulse())
                    follow = float(composer.jitter.scale(hcfg.attack_follow_sec, composer.rng))
                    fut = executor.play_attack_async(attack_key=active_binding.key, resolve_direction=resolve_direction,
                                                     turn_lead_sec=turn_lead, pulse_sec=pulse, follow_sec=follow, cancel_event=ev)
                    job_kind, job_future, job_cancel, job_cmd = "attack", fut, ev, None
                    active_nav_token = None
                    attack_meta = {"target_platform_id": pid, "direction_hint": hint, "started_at": now,
                                   "skill": active_binding.skill, "key": active_binding.key}
                    counters["attack_plans"] += 1
                    if float(hcfg.humanize_strength) > 0.0:
                        next_attack_at = attack_rhythm.on_attack_started(now)
                    else:
                        next_attack_at = now + max(0.2, composer.jittered_attack_interval(hcfg.attack_interval_sec))
                    log.info(f"ACTION ATTACK(skill={active_binding.skill},key={active_binding.key}) platform={pid} origin={fight.origin_platform_id or '-'} cross={1 if fight.cross_platform else 0} hint={hint} score={fight.score:.1f} plan_dx={fight.dx_px:.1f} plan_dy={fight.dy_px:.1f} ({fight.attack_reason})")

            # ---------------- 锚点丢失恢复：静默 -> 整轮同向的低频随机脱困动作串 ----------------
            if player_center is None and job_kind is None and pending_nav is None and now >= anchor_recovery_next_at:
                attempt = recovery_planner.next_attempt()
                if attempt.index == 1:
                    log.info(
                        f"ANCHOR_RECOVER_ROUND round={attempt.round_no} bias={attempt.bias.upper()} "
                        f"actions=[{','.join(attempt.planned_round_actions)}] -> 本轮只做该侧动作与中性下跳，下一轮重新随机"
                    )
                job_future = executor.play_async(attempt.timeline)
                job_kind = "recovery"
                job_cancel = None
                job_cmd = None
                active_nav_token = None
                anchor_recovery_attempts += 1
                anchor_recovery_next_at = now + float(attempt.duration_sec) + float(attempt.quiet_after_sec)
                if attempt.round_end:
                    tail_txt = f"本轮完成 -> 随后停发按键长静默{float(attempt.quiet_after_sec):g}s，只被动搜索"
                else:
                    tail_txt = f"后静默约{float(attempt.quiet_after_sec):.2f}s（本轮{attempt.index}/{int(recovery_cfg.round_attempts)}）"
                log.info(
                    f"ACTION ANCHOR_RECOVER #{anchor_recovery_attempts} src={anchor_src} round={attempt.round_no} "
                    f"attempt={attempt.index}/{int(recovery_cfg.round_attempts)} bias={attempt.bias.upper()} "
                    f"action={attempt.action} duration_ms={float(attempt.duration_sec) * 1000:.0f} "
                    f"quiet_ms={float(attempt.quiet_after_sec) * 1000:.0f} -> {tail_txt}；等待重新匹配名字牌"
                )

            # ---------------- 可选只读叠加层（诊断附件，放真实动作调度之后，不延迟按键） ----------------
            if overlay_presenter is not None:
                try:
                    with perf.stage("叠加层绘制"):
                        layer = overlay_presenter.render(
                            width=int(region["width"]), height=int(region["height"]), detections=detections,
                            player_center=player_center, world=world_pos, bars=raw_bars,
                            navigator=navigator, step=step, nav_cfg=nav_cfg, now=now,
                        )
                        debug_overlay.x, debug_overlay.y = region["left"], region["top"]
                        debug_overlay.update(layer)
                except Exception as exc:
                    _disable_overlay("绘制/更新", exc)

    except ManualTakeoverRequired as exc:
        takeover_triggered = True
        rc = exc.code
        log.warn(f"人工接管保护触发：{exc.reason} | mono_frame_at={exc.frame_at:.6f} -> 立即停止自动行为、取消当前动作并释放所有按键；不自动恢复")
        if takeover_alarm is not None:
            try:
                takeover_alarm.start()
            except Exception as alarm_exc:
                log.error(f"接管鸣笛启动失败：{alarm_exc} -> 仍保持锁存停机，请人工立即接管")
    except StopRun as exc:
        log.info(f"停止：{exc.reason}")
        rc = exc.code
    except KeyboardInterrupt:
        log.info("Ctrl+C：立即停止并释放按键。")
        rc = 130
    except ke.KeyboardExecutionError as exc:
        log.info(f"真实键盘执行器错误：{type(exc).__name__}: {exc}")
        rc = 1
        rel_exc = tuple(getattr(exc, "release_errors", ()) or ())
        if rel_exc:
            log.warn(f"异常路径仍有未释放按键：{rel_exc}")
    except Exception as exc:
        log.info(f"运行异常：{type(exc).__name__}: {exc}")
        rc = 1
    finally:
        if debug_overlay is not None:
            try:
                debug_overlay.close()
            except Exception as exc:
                log.warn(f"debug overlay 关闭异常：{exc}")
        if executor is not None:
            try:
                if job_cancel is not None:
                    try:
                        job_cancel.set()
                    except Exception:
                        pass
                executor.close(wait=True)
            except Exception as exc:
                log.info(f"关闭执行器异常：{exc}")
        if capturer is not None:
            try:
                capturer.close()
            except Exception:
                pass
        try:
            with lock:
                sampler.reset()
        except Exception:
            pass
        try:
            grid.save()
            report_grid_save("shutdown")
        except Exception:
            pass
        try:
            # 仅结束时一次性输出；FRAME_PERF_ENABLED=False 时 NULL_PROFILER 返回空列表。
            for perf_line in perf.format_report():
                perf_log.info(perf_line)
        except Exception as exc:
            log.warn(f"性能摘要输出失败：{type(exc).__name__}: {exc}")
        try:
            log.info(f"结束摘要：实际按技能键次数={counters['attack_down_events']} 计划={counters['attack_plans']} "
                  f"非精准Burst轮数={counters['burst_rounds']} Burst内按D次数={counters['burst_down_events']} "
                  f"技能={active_binding.skill} key={active_binding.key} "
                  f"采样HIT={counters['sample_hits']} 有效未命中={counters['sample_nonhits']} 丢弃={counters['sample_discarded']} | "
                  f"技能档案 cells={len(grid.cells())} hits={grid.total_hits} attempts={grid.total_attempts} "
                  f"reliable_min_attempts={grid.cfg.reliable_min_attempts} 保存路径={grid.cfg.persist_path} 预览={grid.preview_path}")
        except Exception:
            pass
        if getattr(grid, "last_save_error", None):
            log.warn(f"结束时尚有学习进度未能写盘：{grid.last_save_error} -> 内存摘要可能比磁盘新；旧文件保持有效。")
        try:
            rope_ex = getattr(navigator, "executor", None)
            rope_store = getattr(rope_ex, "_rope_store", None) if rope_ex is not None else None
            if rope_store is not None:
                rope_save_error = rope_ex.rope_learning_save_error
                log.info(f"爬绳学习摘要：{rope_ex.rope_learning_summary} | saves={rope_store.save_successes}/{rope_store.save_attempts} "
                         f"rope_profile_save_error={rope_save_error} 路径={rope_store.path}")
                if rope_save_error:
                    log.warn(f"爬绳学习档案最近一次写盘失败：{rope_save_error} -> 内存学习保留，旧文件仍有效。")
        except Exception as exc:
            log.warn(f"爬绳学习摘要输出失败：{type(exc).__name__}: {exc}")
        try:
            jump_ex = getattr(navigator, "executor", None)
            jump_store = getattr(jump_ex, "_jump_store", None) if jump_ex is not None else None
            if jump_store is not None:
                jump_save_error = jump_ex.jump_learning_save_error
                log.info(f"跳跃学习摘要：{jump_ex.jump_learning_summary} | saves={jump_store.save_successes}/{jump_store.save_attempts} "
                         f"jump_profile_save_error={jump_save_error} 路径={jump_store.path}")
                if jump_save_error:
                    log.warn(f"跳跃学习档案最近一次写盘失败：{jump_save_error} -> 内存学习保留，旧文件仍有效。")
        except Exception as exc:
            log.warn(f"跳跃学习摘要输出失败：{type(exc).__name__}: {exc}")
        try:
            target_memory = getattr(navigator, "target_memory", None)
            if target_memory is not None:
                # 退出时先收尾未闭合的遮挡段，再把剩余诊断行和全局统计写入现有运行日志。
                target_memory.reset("run_exit")
                for level, message in navigator.drain_target_memory_logs():
                    if str(level).upper() == "WARN":
                        target_log.warn(message)
                    else:
                        target_log.info(message)
                target_log.info(f"TARGET_MEMORY_STATS {navigator.target_memory_summary}")
        except Exception as exc:
            log.warn(f"遮挡目标记忆诊断摘要输出失败：{type(exc).__name__}: {exc}")
        held_txt = executor.held_keys if executor is not None else "n/a"
        rel_txt = getattr(executor, "last_release_errors", ()) if executor is not None else ()
        log.info(f"残留按键={held_txt}；释放失败详情={list(rel_txt)}；退出码={rc}")
        if held_txt not in ("n/a", ()):
            log.warn("仍有按键未被后端确认松开；请勿继续自动流程，先人工确认游戏/桌面的按键状态。")
        try:
            auto_key_recorder.print_report()       # executor 已关闭并尽力松键后再汇总；孤立未闭合 down 只计数、不进 Hold 统计
        except Exception as exc:
            log.warn(f"键盘记录汇总输出失败：{type(exc).__name__}: {exc}")
        if takeover_triggered:
            log.warn(f"人工接管：自动行为已锁存停止，按键释放完成（残留={held_txt}）；循环鸣笛中，请按 F12 或在此控制台按回车确认接管…")
    if takeover_triggered:
        # 锁存后不再回到主循环；清理已完成，阻塞等待人工确认，随后停笛并退出，绝不自动恢复。
        try:
            if takeover_alarm is not None:
                ack = takeover_alarm.wait_for_acknowledgement()
                log.info(f"人工已确认接管（{ack}）：停止鸣笛并退出（退出码={rc}）；请人工处理测谎小游戏，完成后重新启动 main.py。")
        except KeyboardInterrupt:
            log.info("鸣笛等待期间 Ctrl+C：立即停止鸣笛并退出。")
            rc = 130
        except Exception as exc:
            log.error(f"等待人工接管确认异常：{type(exc).__name__}: {exc} -> 停止鸣笛并退出。")
        finally:
            if takeover_alarm is not None:
                try:
                    takeover_alarm.stop()
                except Exception:
                    pass
    return rc


def _run_logged(map_path: str | Path | None = None, *, overlay: bool = False) -> int:
    """每次实际自动运行创建一个新时间戳日志；初始化失败不阻断流程，回退为仅终端输出。"""
    try:
        session = RunLogSession()
    except OSError as exc:
        log.warn(f"日志文件初始化失败（{type(exc).__name__}: {exc}）-> 本次仅终端输出，不写日志。")
        return run_live(map_path, overlay=overlay)
    with session:
        rc = run_live(map_path, overlay=overlay)
    if session.error:
        log.warn(f"日志写入失败（{session.error}）-> 终端输出继续，日志可能不完整。")
    return rc


def main() -> int:
    parser = argparse.ArgumentParser(description="Utility 单列表决策自动打怪（持续运行不限时；F12/Ctrl+C急停）")
    parser.add_argument("--map", dest="map_path", default=None, help="可选覆盖；默认OCR小地图地图名并加载 data/maps/<地图名>.json")
    parser.add_argument("--overlay", action="store_true", help="在本进程内置只读 debug 叠加层（同一帧/网格/真实决策与执行状态；不再另开独立 debug.py）")
    parser.add_argument("--no-elevate", action="store_true", help="诊断用：不提权（非管理员会被执行器拒绝）")
    parser.add_argument("--pause-on-exit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.no_elevate and not _is_elevated():
        log.info("=" * 86)
        log.info("当前非管理员，即将请求 UAC 提权并在新管理员窗口启动。")
        try:
            _prompt_active = active_skill_binding(load_skill_bindings(cfg.SKILL_KEY_BINDINGS))
            _prompt_bind = f"当前生效技能 {_prompt_active.skill!r}（key={_prompt_active.key!r}，单技能阶段只发送该绑定技能键）"
        except Exception as exc:
            log.warn(f"技能按键绑定配置无效：{exc}")
            return 1
        log.info(f"只发送方向键/上/下/空格与绑定技能键；{_prompt_bind}；不喝药、不BUFF。点“否/取消”则不会启动、不会发送任何按键。")
        ok, err = relaunch_elevated(__file__, sys.argv[1:])
        if not ok:
            log.info(f"提权启动失败：{err}")
            return 2
        log.info("已请求管理员权限并在新窗口启动；请到新管理员窗口看日志，并切到游戏前台保持。本窗口可关闭。")
        if args.pause_on_exit:
            _print_pause()
        return 0
    rc = _run_logged(args.map_path, overlay=bool(args.overlay))
    if args.pause_on_exit and rc != TAKEOVER_EXIT_CODE:
        _print_pause()
    return rc


if __name__ == "__main__":
    sys.exit(main())
