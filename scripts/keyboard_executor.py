# -*- coding: utf-8 -*-
"""keyboard_executor.py —— 把 MotionComposer 的 KeyTimeline 真正交给 Windows 键盘输入（SendInput 扫描码）

定位：
  * `humanlike_control.MotionComposer` 只产出抽象的 `KeyTimeline`（KeyHold: key,start,end）。
  * 本模块是它的真实执行端：按时间线把各键的覆盖区间转成 key-down / key-up，通过 scripts/win32_input.py
    的 `Win32KeyboardBackend`（SendInput + 扫描码，非虚拟键消息）真实发送给当前前台窗口。
  * 不包含任何旧版固定 ActionIntent 逻辑；仅按新栈 KeyTimeline 播放，安全约束见下。

真实发送的安全约束（默认全部开启）：
  1. **管理员**：游戏是提权进程，非管理员 SendInput 会被 UIPI 拦截。使用默认真实后端时若当前进程不是管理员，
     直接抛 NotElevatedError，不发送任何键。请在管理员终端运行，或由未来的主控制器/启动器用 UAC 提权重启。
  2. **游戏前台**：开始前与每个事件前都检查窗口标题严格相等；绑定 target_hwnd 时还必须前台 HWND 正是它，
     防止另一个同标题顶层窗口抢到焦点时被误发输入。一旦切走立即中止并释放本执行器按下的所有键。
  3. **F12 急停**：默认轮询 GetAsyncKeyState(VK_F12)，按住期间任意时刻检测到就中止 + 释放全部已按键。
  4. **异常必松键**：Ctrl+C、后端 SendInput 抛错、前台丢失、急停，退出播放时都尽最大努力发送 key-up；
     每个仍按住的键最多有限重试 RELEASE_RETRY_ATTEMPTS=3 次（间隔 RELEASE_RETRY_INTERVAL_SEC=0.01s），
     最终失败的键保留在 held_keys/last_release_errors，异常也携带 release_errors，绝不误报“无残留”。
  5. 同一键的多个重叠/相邻 KeyHold 先合并为连续按住段，避免重复 down/up；不同键可同时按住（方向+jump+attack）。
  6. 默认最高 1ms 定时器精度（winmm.timeBeginPeriod(1)）+ 最后几百微秒自旋，结束时恢复定时器精度。

测试：可注入 fake backend / 假时钟 / 假睡眠 / 假急停与前台检测，完全不触碰真实键盘（见 test_keyboard_executor.py）。
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import math
import threading
import time
from typing import Callable, Iterable

import config as cfg
from win32_input import Win32KeyboardBackend, key_name_to_vk
from humanlike_control import KeyTimeline, KeyHold


VK_F12 = 0x7B
RELEASE_RETRY_ATTEMPTS = 3                # 每个仍按住的键：初次释放 + 最多2次有限重试
RELEASE_RETRY_INTERVAL_SEC = 0.01        # 重试间隔；失败键保留在 _held，绝不误报“无残留”


# =============================================================================
# 1. 异常 / 报告
# =============================================================================
class KeyboardExecutionError(RuntimeError):
    """执行失败基类；events 是中止前已成功发出的真实按键事件。"""
    def __init__(self, message: str, events: Iterable["ExecutedKeyEvent"] = ()) -> None:
        super().__init__(message)
        self.events: tuple["ExecutedKeyEvent", ...] = tuple(events)


class NotElevatedError(KeyboardExecutionError):
    """当前进程非管理员，拒绝向提权游戏发送真实键盘输入。"""


class EmergencyStopError(KeyboardExecutionError):
    """F12 物理急停触发。"""


class ForegroundLostError(KeyboardExecutionError):
    """游戏窗口不在前台（开始前不发送；中途丢失则中止并松键）。"""


class ExecutorBusyError(KeyboardExecutionError):
    """同一执行器正在播放另一条时间线。"""


class PlaybackCancelledError(KeyboardExecutionError):
    """控制器显式传入的 cancel_event 主动中止当前时间线（例如爬绳看门狗确认已回落起点）。

    不是故障：执行器仍走与异常路径相同的 finally 有限重试松键，随后把本异常交给调用方；
    已发出的 events 保留在异常上。F12/前台丢失的检查优先于此取消，仍按各自异常上报。
    """


@dataclass(frozen=True)
class ExecutedKeyEvent:
    key: str
    down: bool
    scheduled_offset_sec: float   # 相对时间线最早按键事件的计划偏移
    actual_offset_sec: float      # 发送前实测偏移（同注入时钟）
    lag_ms: float                 # (actual - scheduled) * 1000；略微提前为负
    tag: str = ""


@dataclass(frozen=True)
class PlaybackReport:
    events: tuple[ExecutedKeyEvent, ...]
    duration_sec: float           # 时间线最后一个计划事件（通常是最后松键）的偏移
    origin_earliest_sec: float    # 输入时间线最早的绝对 start（仅记录）
    completed: bool = True


# =============================================================================
# 2. 默认平台能力：管理员 / 前台 / F12 / 1ms 定时器
# =============================================================================
def is_process_elevated() -> bool:
    try:
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        shell32.IsUserAnAdmin.restype = wintypes.BOOL
        return bool(shell32.IsUserAnAdmin())
    except Exception:
        return False


_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.GetForegroundWindow.argtypes = []
_user32.GetWindowTextLengthW.restype = ctypes.c_int
_user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
_user32.GetWindowTextW.restype = ctypes.c_int
_user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_user32.GetAsyncKeyState.restype = ctypes.c_short
_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
_user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
_user32.EnumWindows.restype = wintypes.BOOL
_user32.IsWindowVisible.argtypes = [wintypes.HWND]
_user32.IsWindowVisible.restype = wintypes.BOOL


def foreground_hwnd() -> int:
    """当前前台顶层窗口的 HWND；无前台窗口返回0。"""
    return int(_user32.GetForegroundWindow() or 0)


def foreground_title() -> str:
    """当前前台顶层窗口的完整标题。"""
    hwnd = foreground_hwnd()
    if not hwnd:
        return ""
    n = int(_user32.GetWindowTextLengthW(hwnd))
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    _user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def game_is_foreground(target_title: str | None = None, target_hwnd: int | None = None) -> bool:
    """严格标题相等；给定 target_hwnd 时还必须前台窗口正是该 HWND。

    R7可选加固：只比标题会被另一个同标题顶层窗口冒充；主流程/冒烟验证会传入启动时绑定的游戏 HWND。
    target_hwnd=None 仅保留旧调用兼容（需要标题校验但确实未绑定窗口的场景）。
    """
    title = str(cfg.WINDOW_TITLE_KEYWORD if target_title is None else target_title)
    if target_hwnd is not None:
        try:
            pinned = int(target_hwnd)
        except (TypeError, ValueError):
            return False
        if pinned <= 0 or foreground_hwnd() != pinned:
            return False
    return foreground_title().strip() == title


def find_visible_windows_exact_title(target_title: str) -> tuple[int, ...]:
    """按标题 strip 后完全相等枚举可见顶层窗口的 HWND（只读；不依赖进程名/内存扫描）。"""
    title = str(target_title).strip()
    found: list[int] = []
    if not title:
        return ()

    @_WNDENUMPROC
    def _callback(hwnd, _lparam):
        if _user32.IsWindowVisible(hwnd):
            n = int(_user32.GetWindowTextLengthW(hwnd))
            if n > 0:
                buf = ctypes.create_unicode_buffer(n + 1)
                _user32.GetWindowTextW(hwnd, buf, n + 1)
                if buf.value.strip() == title:
                    found.append(int(hwnd or 0))
        return True

    _user32.EnumWindows(_callback, 0)
    return tuple(found)


class _DefaultEmergencyPoll:
    """只读 F12 物理按键状态；任何窗口焦点下都由系统异步按键状态反映。"""
    def __call__(self) -> bool:
        return bool(_user32.GetAsyncKeyState(VK_F12) & 0x8000)


class _TimerResolution:
    """RAII：winmm.timeBeginPeriod(1) / timeEndPeriod(1)。"""
    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._winmm = None
        self.active = False

    def __enter__(self) -> "_TimerResolution":
        if self.enabled:
            try:
                self._winmm = ctypes.WinDLL("winmm", use_last_error=True)
                self._winmm.timeBeginPeriod.argtypes = [wintypes.UINT]
                self._winmm.timeBeginPeriod.restype = wintypes.UINT
                self._winmm.timeEndPeriod.argtypes = [wintypes.UINT]
                self._winmm.timeEndPeriod.restype = wintypes.UINT
                self.active = int(self._winmm.timeBeginPeriod(1)) == 0
            except Exception:
                self.active = False
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.active and self._winmm is not None:
            try:
                self._winmm.timeEndPeriod(1)
            except Exception:
                pass
            self.active = False


# =============================================================================
# 3. 时间线 → 离散 key down/up 事件
# =============================================================================
@dataclass(frozen=True)
class _ScheduledEvent:
    offset: float
    key: str
    down: bool
    tag: str = ""


def timeline_to_events(timeline: KeyTimeline) -> tuple[list[_ScheduledEvent], float, float]:
    """把 KeyTimeline 规范化为按时间排序的 down/up 事件。

    返回 (events, origin_earliest, duration)。offset 相对最早 hold.start（即调用 play 时立即开始第一件事）。
    同一键由 covered_intervals 合并重叠/相接区间；不同键保持独立可重叠。
    同一时刻先发 key-up 再发 key-down，避免换方向时两个方向键同时被按下。
    """
    holds: list[KeyHold] = list(timeline.holds)
    if not holds:
        return [], 0.0, 0.0
    for h in holds:
        if not isinstance(h.key, str) or not h.key:
            raise KeyboardExecutionError(f"无效按键名：{h.key!r}")
        try:
            start, end = float(h.start), float(h.end)
        except (TypeError, ValueError):
            raise KeyboardExecutionError(f"无效按键时间：{h}") from None
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
            raise KeyboardExecutionError(f"无效按键区间 {h.key}: start={h.start} end={h.end}（必须有限且 end>start）")
    origin = min(h.start for h in holds)
    by_key: dict[str, list[KeyHold]] = {}
    for h in holds:
        by_key.setdefault(h.key, []).append(h)
    events: list[_ScheduledEvent] = []
    for key in sorted(by_key):
        # 同键重叠/首尾相接的区间合并为一段；记录整段最初 down 与最终延长 up 的 tag 供报告
        spans = sorted(by_key[key], key=lambda h: (h.start, h.end))
        merged: list[list] = [[spans[0].start, spans[0].end, spans[0].tag, spans[0].tag]]
        for h in spans[1:]:
            if h.start <= merged[-1][1] + 1e-12:
                if h.end > merged[-1][1]:
                    merged[-1][1] = h.end
                    merged[-1][3] = h.tag
            else:
                merged.append([h.start, h.end, h.tag, h.tag])
        for a, b, tag_down, tag_up in merged:
            events.append(_ScheduledEvent(float(a - origin), key, True, str(tag_down)))
            events.append(_ScheduledEvent(float(b - origin), key, False, str(tag_up)))
    events.sort(key=lambda e: (e.offset, 0 if not e.down else 1, e.key))
    duration = max(e.offset for e in events)
    return events, float(origin), float(duration)


# =============================================================================
# 4. 真实键盘执行器
# =============================================================================
class KeyboardTimelineExecutor:
    """同步 / 异步播放 KeyTimeline 的真实键盘执行器。

    用法（管理员进程且游戏在前台）：
        ex = KeyboardTimelineExecutor()
        plan = MotionComposer().plan_run_jump(time.perf_counter(), "right", air_attacks=1, attack_key="a")
        report = ex.play(plan)          # 阻塞到最后一个松键；或 ex.play_async(plan) -> Future
        ex.close()

    离线测试：传入 fake backend、clock_fn、sleep_fn、emergency_poll、foreground_check。
    """

    def __init__(self, backend=None, *,
                 target_title: str | None = None,
                 target_hwnd: int | None = None,
                 require_foreground: bool = True,
                 foreground_check: Callable[[], bool] | None = None,
                 emergency_poll: Callable[[], bool] | None = None,
                 require_admin: bool | None = None,
                 clock_fn: Callable[[], float] | None = None,
                 sleep_fn: Callable[[float], None] | None = None,
                 enable_timer_resolution: bool = True,
                 max_sleep_chunk_sec: float = 0.005,
                 spin_margin_sec: float = 0.0006,
                 on_event: Callable[[ExecutedKeyEvent], None] | None = None) -> None:
        self._real_backend = backend is None or isinstance(backend, Win32KeyboardBackend)
        self.backend = backend if backend is not None else Win32KeyboardBackend()
        self.target_title = str(cfg.WINDOW_TITLE_KEYWORD if target_title is None else target_title)
        if target_hwnd is not None and int(target_hwnd) <= 0:
            raise ValueError("target_hwnd 必须是正的窗口句柄；未知时请传 None")
        self.target_hwnd = None if target_hwnd is None else int(target_hwnd)
        self.require_foreground = bool(require_foreground)
        self._foreground_check = (foreground_check if foreground_check is not None
                                  else (lambda: game_is_foreground(self.target_title, self.target_hwnd)))
        self._emergency_poll = emergency_poll if emergency_poll is not None else _DefaultEmergencyPoll()
        self.require_admin = bool(self._real_backend if require_admin is None else require_admin)
        self._clock = clock_fn if clock_fn is not None else time.perf_counter
        self._sleep = sleep_fn if sleep_fn is not None else time.sleep
        self.enable_timer_resolution = bool(enable_timer_resolution)
        self.max_sleep_chunk_sec = float(max_sleep_chunk_sec)
        self.spin_margin_sec = float(spin_margin_sec)
        if self.max_sleep_chunk_sec <= 0 or self.spin_margin_sec < 0:
            raise ValueError("max_sleep_chunk_sec 必须>0，spin_margin_sec 必须>=0")
        self._on_event = on_event
        self._lock = threading.Lock()                 # 同步播放独占权（整条时间线期间由播放线程持有）
        self._held_lock = threading.RLock()            # 保护 _held / 上次释放错误快照
        self._lifecycle_lock = threading.RLock()       # 保护 _closed / _pool 的创建与关闭
        self._held: set[str] = set()
        self._pool: ThreadPoolExecutor | None = None
        self._closed = False
        self._last_release_errors: tuple[str, ...] = ()

    # ------------------------------------------------------------------ 只读状态
    @property
    def held_keys(self) -> tuple[str, ...]:
        with self._held_lock:
            return tuple(sorted(self._held))

    @property
    def last_release_errors(self) -> tuple[str, ...]:
        """最近一次释放尝试后仍未松开的键及错误（成功全部释放则为空）。"""
        with self._held_lock:
            return self._last_release_errors

    def _validate_keys(self, events: Iterable[_ScheduledEvent]) -> None:
        for ev in events:
            key_name_to_vk(ev.key)    # 不认识的键在任何真实发送之前就拒绝

    # ------------------------------------------------------------------ 安全检查
    def _check_abort(self) -> None:
        if self._emergency_poll():
            raise EmergencyStopError("F12 emergency stop -> abort playback and release all held keys")
        if self.require_foreground and not self._foreground_check():
            pinned = f", hwnd={self.target_hwnd}" if self.target_hwnd is not None else ""
            raise ForegroundLostError(f"game window is not foreground (need exact title {self.target_title!r}{pinned}) -> abort and release keys")

    def _wait_until(self, target_time: float, executed: list[ExecutedKeyEvent],
                    cancel_event: threading.Event | None = None) -> None:
        """等到绝对时钟 target_time；期间高频检查急停/前台/控制器取消。最后 spin_margin 秒自旋保证亚毫秒精度。"""
        while True:
            try:
                self._check_abort()
            except KeyboardExecutionError as exc:
                exc.events = tuple(executed)
                raise
            if cancel_event is not None and cancel_event.is_set():
                raise PlaybackCancelledError("timeline playback cancelled by controller -> release held keys")
            remaining = target_time - float(self._clock())
            if remaining <= 0.0:
                return
            if remaining > self.spin_margin_sec:
                duration = min(remaining - self.spin_margin_sec, self.max_sleep_chunk_sec)
                if duration > 0.0:
                    self._sleep(duration)

    def _release_all_keys(self) -> list[str]:
        """对每个仍按住的键做有限次 key-up 重试；返回最终仍未释放的键及错误。

        只有后端确认 send(key, False) 成功才从 _held 移除。连续失败达到 RELEASE_RETRY_ATTEMPTS 后保留在
        _held 与 last_release_errors 中，供调用方立即报告残留并允许后续 close/release 再次尝试；绝不静默丢弃。
        """
        errors: list[str] = []
        with self._held_lock:
            for key in sorted(self._held):
                last_exc: Exception | None = None
                released = False
                for attempt in range(int(RELEASE_RETRY_ATTEMPTS)):
                    try:
                        self.backend.send(key, False)
                        released = True
                        break
                    except Exception as exc:
                        last_exc = exc
                        if attempt + 1 < int(RELEASE_RETRY_ATTEMPTS):
                            try:
                                self._sleep(float(RELEASE_RETRY_INTERVAL_SEC))
                            except (KeyboardInterrupt, SystemExit):
                                # 清理阶段不因再次按键中断而放弃有限重试
                                pass
                if released:
                    self._held.discard(key)
                else:
                    assert last_exc is not None
                    errors.append(f"{key}: {type(last_exc).__name__}: {last_exc}")
            self._last_release_errors = tuple(errors)
        return errors

    def release_all_keys(self) -> list[str]:
        """外部可随时安全松键；返回仍未释放的键及错误，可结合 held_keys/last_release_errors 检查。"""
        return self._release_all_keys()

    # ------------------------------------------------------------------ 同步播放
    def play(self, timeline: KeyTimeline, *, cancel_event: threading.Event | None = None) -> PlaybackReport:
        """按 KeyTimeline 实时真实发送按键，阻塞到全部 key-up 发完。

        cancel_event：可选 threading.Event。置位后在下一个等待分片/按下事件前主动中止，释放全部已按键并抛
        PlaybackCancelledError。仅用于调用方看门狗的受控早停；F12/前台丢失检查优先级更高。
        """
        with self._lifecycle_lock:
            if self._closed:
                raise KeyboardExecutionError("executor is closed")
        if not isinstance(timeline, KeyTimeline):
            raise TypeError("play() 需要 humanlike_control.KeyTimeline")
        if not self._lock.acquire(blocking=False):
            raise ExecutorBusyError("executor is busy playing another timeline")
        executed: list[ExecutedKeyEvent] = []
        try:
            # 取得播放锁后再次核对关闭标志：close(wait=False) 抢先关闭时，排队线程不得再开播。
            with self._lifecycle_lock:
                if self._closed:
                    raise KeyboardExecutionError("executor is closed")
            # --- 所有拒绝条件都在发出第一个真实 down 之前 ---
            if self.require_admin and not is_process_elevated():
                raise NotElevatedError(
                    "真实键盘执行器需要管理员权限：游戏是提权进程，非管理员 SendInput 会被 UIPI 拦截。"
                    "请在管理员终端运行，或由主控制器用 UAC 提权重启后再调用。"
                )
            events, origin, duration = timeline_to_events(timeline)
            self._validate_keys(events)
            if not events:
                return PlaybackReport(events=(), duration_sec=0.0, origin_earliest_sec=origin, completed=True)
            if self.held_keys:
                self._release_all_keys()          # 上一次异常残留的兜底；若仍失败会保留在 _held
            self._check_abort()
            start_time = float(self._clock())
            result: PlaybackReport | None = None
            failure: BaseException | None = None
            backend_exc: BaseException | None = None
            rel: list[str] = []
            with _TimerResolution(self.enable_timer_resolution):
                try:
                    for ev in events:
                        target = start_time + ev.offset
                        self._wait_until(target, executed, cancel_event)
                        if ev.down:
                            # 发送 down 前的最后一道闸：急停/前台（等待循环末尾已查，这里防同一时刻突变）；随后查控制器取消。
                            self._check_abort()
                            if cancel_event is not None and cancel_event.is_set():
                                raise PlaybackCancelledError("timeline playback cancelled by controller before key-down -> release held keys")
                        before = float(self._clock())
                        # 真实发送点：down/up 都是 SendInput 扫描码；清理也走同一后端
                        self.backend.send(ev.key, bool(ev.down))
                        with self._held_lock:
                            if ev.down:
                                self._held.add(ev.key)
                            else:
                                self._held.discard(ev.key)
                        record = ExecutedKeyEvent(
                            key=ev.key, down=ev.down, scheduled_offset_sec=float(ev.offset),
                            actual_offset_sec=float(before - start_time),
                            lag_ms=float((before - start_time - ev.offset) * 1000.0), tag=ev.tag,
                        )
                        executed.append(record)
                        if self._on_event is not None:
                            self._on_event(record)
                    result = PlaybackReport(events=tuple(executed), duration_sec=duration,
                                            origin_earliest_sec=origin, completed=True)
                except KeyboardExecutionError as exc:
                    if not exc.events:
                        exc.events = tuple(executed)
                    failure = exc
                except (KeyboardInterrupt, SystemExit) as exc:
                    failure = exc
                except BaseException as exc:
                    backend_exc = exc
                finally:
                    # 正常完成通常已无按住键；任何中止/异常/异常回调都在此有限重试松键，且只尝试这一轮。
                    rel = self._release_all_keys()
            if failure is not None:
                if rel:
                    try:
                        failure.release_errors = tuple(rel)   # Ctrl+C/急停异常也携带未释放键，不静默丢弃
                    except Exception:
                        pass
                raise failure
            if backend_exc is not None:
                suffix = f"; release errors: {rel}" if rel else ""
                wrapped = KeyboardExecutionError(
                    f"keyboard backend failed: {type(backend_exc).__name__}: {backend_exc}{suffix}", tuple(executed)
                )
                wrapped.release_errors = tuple(rel)
                raise wrapped from backend_exc
            if rel:
                # 例如时间线最后一个 key-up 多次失败：不得返回 completed=True 假装成功。
                stuck = KeyboardExecutionError(
                    f"keyboard release failed; unreleased keys: {self.held_keys}; errors: {rel}", tuple(executed)
                )
                stuck.release_errors = tuple(rel)
                raise stuck
            assert result is not None
            return result
        finally:
            self._lock.release()

    # ------------------------------------------------------------------ 动态方向校验的技能键出招
    def play_attack(self, *, attack_key: str, resolve_direction, turn_lead_sec: float, pulse_sec: float,
                    follow_sec: float, cancel_event: threading.Event | None = None, max_reaims: int = 8) -> PlaybackReport:
        """方向键转向 + 技能键脉冲；在技能键真正按下前一刻调用 resolve_direction() 用最新帧重新校验/覆盖方向。

        resolve_direction 为线程安全回调，返回 "left"/"right"；返回 None 表示目标已不可用 -> 不按技能键直接取消。
        若想按方向与当前已按住方向不同：先松开旧方向键，再按新方向，并重新给一个 turn_lead_sec 转向提前量，
        然后在真正发技能键-down 前再次复核；最终技能键-down 只会在最新方向已确认且对应方向键按住时发出。
        仍复用执行器同一把播放锁、前台/F12/取消检查、held_keys 账本与异常有限重试松键。
        """
        with self._lifecycle_lock:
            if self._closed:
                raise KeyboardExecutionError("executor is closed")
        if not self._lock.acquire(blocking=False):
            raise ExecutorBusyError("executor is busy playing another timeline")
        executed: list[ExecutedKeyEvent] = []
        dir_key: str | None = None
        try:
            with self._lifecycle_lock:
                if self._closed:
                    raise KeyboardExecutionError("executor is closed")
            if self.require_admin and not is_process_elevated():
                raise NotElevatedError(
                    "真实键盘执行器需要管理员权限：游戏是提权进程，非管理员 SendInput 会被 UIPI 拦截。"
                    "请在管理员终端运行，或由主控制器用 UAC 提权重启后再调用。"
                )
            key_name_to_vk(attack_key)
            turn_lead = float(turn_lead_sec)
            pulse = float(pulse_sec)
            follow = float(follow_sec)
            if not all(math.isfinite(v) for v in (turn_lead, pulse, follow)) or turn_lead < 0.0 or pulse <= 0.0 or follow < 0.0:
                raise ValueError("turn_lead/follow 必须是非负有限数，pulse 必须 >0")
            if not callable(resolve_direction):
                raise TypeError("resolve_direction 必须可调用")
            if self.held_keys:
                self._release_all_keys()
            self._check_abort()
            start_time = float(self._clock())
            result: PlaybackReport | None = None
            failure: BaseException | None = None
            backend_exc: BaseException | None = None
            rel: list[str] = []

            def emit(key: str, down: bool, tag: str, scheduled_offset: float) -> None:
                if down:
                    self._check_abort()
                    if cancel_event is not None and cancel_event.is_set():
                        raise PlaybackCancelledError("attack playback cancelled before key-down -> release held keys")
                before = float(self._clock())
                self.backend.send(key, bool(down))
                with self._held_lock:
                    if down:
                        self._held.add(key)
                    else:
                        self._held.discard(key)
                record = ExecutedKeyEvent(
                    key=key, down=bool(down), scheduled_offset_sec=float(scheduled_offset),
                    actual_offset_sec=float(before - start_time),
                    lag_ms=float((before - start_time - float(scheduled_offset)) * 1000.0), tag=tag,
                )
                executed.append(record)
                if self._on_event is not None:
                    self._on_event(record)

            with _TimerResolution(self.enable_timer_resolution):
                try:
                    # 1) 初始转向提示：先按方向键，给 turn_lead 提前量
                    fresh = resolve_direction()
                    if fresh not in ("left", "right"):
                        raise PlaybackCancelledError("no live same-platform target at aim time -> attack key not pressed")
                    direction = str(fresh)
                    dir_key = direction
                    emit(dir_key, True, "attack_aim", 0.0)
                    aim_at = start_time + turn_lead
                    reaims = 0
                    while True:
                        self._wait_until(aim_at, executed, cancel_event)
                        # 2) 技能键真正按下前最后一刻：用最新帧重新校验/覆盖方向
                        fresh = resolve_direction()
                        if fresh not in ("left", "right"):
                            raise PlaybackCancelledError("same-platform target lost before attack-key-down -> attack key not pressed")
                        fresh = str(fresh)
                        if fresh == direction:
                            break
                        # 方向被覆盖：松开旧方向，按新方向，重新给转向提前量，再复核
                        before = float(self._clock())
                        self.backend.send(dir_key, False)
                        with self._held_lock:
                            self._held.discard(dir_key)
                        executed.append(ExecutedKeyEvent(key=dir_key, down=False, scheduled_offset_sec=float(max(0.0, before - start_time)),
                                                          actual_offset_sec=float(before - start_time), lag_ms=0.0, tag="attack_reaim_release"))
                        direction = fresh
                        dir_key = direction
                        before2 = float(self._clock())
                        self.backend.send(dir_key, True)
                        with self._held_lock:
                            self._held.add(dir_key)
                        executed.append(ExecutedKeyEvent(key=dir_key, down=True, scheduled_offset_sec=float(max(0.0, before2 - start_time)),
                                                          actual_offset_sec=float(before2 - start_time), lag_ms=0.0, tag="attack_aim_override"))
                        reaims += 1
                        if reaims >= int(max_reaims):
                            # 连续覆盖达到上限：已按最后一次最新方向重按，立即以该方向出招，避免无界重试。
                            direction = fresh
                            break
                        # 重新给转向提前量，再在真正技能键 down 前复核
                        aim_at = float(self._clock()) + turn_lead
                    # 3) 此刻方向键与最新同平台目标一致 -> 真正发技能键 down
                    down_before = float(self._clock())
                    emit(attack_key, True, "attack", max(0.0, down_before - start_time))
                    down_time = float(self._clock())
                    self._wait_until(down_time + pulse, executed, cancel_event)
                    up_before = float(self._clock())
                    emit(attack_key, False, "attack", max(0.0, down_time + pulse - start_time))
                    self._wait_until(up_before + follow, executed, cancel_event)
                    end_before = float(self._clock())
                    emit(dir_key, False, "attack_aim_end", max(0.0, up_before + follow - start_time))
                    duration = float(self._clock() - start_time)
                    result = PlaybackReport(events=tuple(executed), duration_sec=duration, origin_earliest_sec=0.0, completed=True)
                except KeyboardExecutionError as exc:
                    if not exc.events:
                        exc.events = tuple(executed)
                    failure = exc
                except (KeyboardInterrupt, SystemExit) as exc:
                    failure = exc
                except BaseException as exc:
                    backend_exc = exc
                finally:
                    rel = self._release_all_keys()
            if failure is not None:
                if rel:
                    try:
                        failure.release_errors = tuple(rel)
                    except Exception:
                        pass
                raise failure
            if backend_exc is not None:
                suffix = f"; release errors: {rel}" if rel else ""
                wrapped = KeyboardExecutionError(f"keyboard backend failed: {type(backend_exc).__name__}: {backend_exc}{suffix}", tuple(executed))
                wrapped.release_errors = tuple(rel)
                raise wrapped from backend_exc
            if rel:
                stuck = KeyboardExecutionError(f"keyboard release failed; unreleased keys: {self.held_keys}; errors: {rel}", tuple(executed))
                stuck.release_errors = tuple(rel)
                raise stuck
            assert result is not None
            return result
        finally:
            self._lock.release()

    def play_attack_async(self, *, attack_key: str, resolve_direction, turn_lead_sec: float, pulse_sec: float,
                          follow_sec: float, cancel_event: threading.Event | None = None) -> Future:
        """后台线程执行 play_attack；Future.result() 规则同 play_async。"""
        with self._lifecycle_lock:
            if self._closed:
                raise KeyboardExecutionError("executor is closed")
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="key-timeline")
            return self._pool.submit(self.play_attack, attack_key=attack_key, resolve_direction=resolve_direction,
                                     turn_lead_sec=turn_lead_sec, pulse_sec=pulse_sec, follow_sec=follow_sec, cancel_event=cancel_event)

    # ------------------------------------------------------------------ 异步接口
    def play_async(self, timeline: KeyTimeline, *, cancel_event: threading.Event | None = None) -> Future:
        """后台线程播放；Future.result() 返回 PlaybackReport 或抛对应 KeyboardExecutionError（含 PlaybackCancelledError）。"""
        with self._lifecycle_lock:
            if self._closed:
                raise KeyboardExecutionError("executor is closed")
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="key-timeline")
            return self._pool.submit(self.play, timeline, cancel_event=cancel_event)

    def close(self, wait: bool = True) -> None:
        """关闭执行器并释放按键。wait=True 等播放线程结束后再清残留；wait=False 不阻塞。

        wait=False 时若后台仍在播放（持有播放锁），绝不从当前线程并发松键/改 _held：由播放线程退出时自行释放。
        若当前没有播放，则立即做有限重试释放。失败的键保留在 held_keys/last_release_errors。
        """
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=wait, cancel_futures=False)
        if wait:
            # 同步播放可能不经线程池（直接另一线程调 play）；等播放独占权释放后再清理，绝不相交操作按键状态。
            with self._lock:
                self._release_all_keys()
            return
        # 非阻塞路径：尝试取得播放独占权，成功说明工作线程未在播放，可以安全释放；失败则由其 finally 释放。
        if self._lock.acquire(blocking=False):
            try:
                self._release_all_keys()
            finally:
                self._lock.release()

    def __enter__(self) -> "KeyboardTimelineExecutor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
