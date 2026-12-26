# -*- coding: utf-8 -*-
"""keyboard_recored_logger.py —— 自动/人工键盘事件的统一打点与 Hold 统计（只读观测，不参与决策、不发键）。

数据口径：
  * 时钟：每件事记录 time.perf_counter_ns() 的单调高精度纳秒整数 `mono_ns`（Windows 为 QPC），不混入墙上时钟；
    打印的 mono_ns 是原始值，Hold 统计用同一时钟差值 up_ns - down_ns。
  * 事件字段：seq / mono_ns / key（归一化键名）/ action=down|up / auto_repeat=true|false / source=auto|manual / injected。
  * 归一化：pynput 在 Windows 上按住 Ctrl 等修饰键时可能用 ToUnicodeEx 把物理键翻成控制字符（如 Ctrl+C -> '\\x03'）。
    控制/不可打印字符不直接当键名也不丢事件，优先取 KeyCode.vk（0x43 -> "c"）还原物理键；没有 vk 时 C0 控制码
    0x01..0x1A 回退到 Ctrl+字母 a..z，其余输出可见的 u+XXXX，绝不打印空名或原始控制字符。
  * 自动连发：同一键尚未收到 up 时又收到 down，则该 down 标 auto_repeat=true；它照常记录和打印，但不算一次新按键、
    不重置 Hold 起点；收到 up 后按住状态清除。人工侧 pynput 只读监听会为长按自动连发重复投递 on_press，靠此标志避免
    把一次长按走路算成几十次按键。自动侧 SendInput 由执行器显式发 down/up，正常不会重复 down。
  * 来源：自动操作侧在真正发键出口 `win32_input.Win32KeyboardBackend.send` 的 SendInput 成功返回后回调
    `record_auto_send(key, down)`；人工侧由 `on_press/on_release` 事件回调记录（`ManualKeyboardListener` 封装 pynput）。
    pynput 标明 injected=True 的注入事件默认忽略，避免别的程序/脚本注入混进人工统计。
  * Hold：一次有效（非自动连发）down 与同键随后第一个 up 配对；duration = up_ns - down_ns。窗口失焦、急停松键或脚本退出时
    可能只有 down 没有 up：`KeyboardReport.unclosed_down_discarded` 计数并直接丢弃，不进入 Hold 时长统计；
    没有配对 down 的孤立 up 也只计数、不算 Hold。
  * 按键间隔与 KPS（均只统计非自动连发的有效 down；auto_repeat 不计为新按键；未闭合 down 仍是真实按下，计入按键频次与间隔）：
      - 全局 down→down：全部键按时间排序的相邻两次有效 down 的 mono_ns 差（跨键，按键到按键）。
      - 全局 up→down：相邻两个有效记录事件恰为 up 后紧接 down 时，后一个 down 的 mono_ns - 前一个 up 的 mono_ns（松键到下次按下）。
      - 逐键 down→down / up→down：只看该键自己的有效事件序列，分别是同键相邻两次按下间隔、同键上一次松开到下一次按下间隔。
      - KPS：有效 down 次数 / 观测时长。全局 KPS 分母为 first_mono_ns→last_mono_ns 的 span_s；逐键 KPS 同用该全局跨度，
        因此各键 KPS 之和 = 全局 KPS。span 为 0（无事件或仅同一时刻）时 KPS 记 "-"。

打印：
  * 默认 echo=False：逐键事件只在内存中留作最终统计，不再每条按键写一行日志；仅显式 echo=True 用于诊断时才逐事件输出
    `EVENT seq=.. mono_ns=.. key=.. action=down|up auto_repeat=true|false source=.. injected=..`。
  * `print_report()` 只打印最终 `KEYBOARD_REPORT ...` 总计与每个键的 `KEYBOARD_REPORT_KEY ...`：
      - 闭合 Hold、down→down、up→down 的 n 与 min/p50/mean/p90/max，并补充 sd/cv/p10/p25/p75/p95（毫秒）；
      - 全局相邻事件的四类转移间隔：rollover_dd（相邻 down→down）、up_down（up→down）、down_up（down→up）、up_up（up→up）；
      - 每个键的 max_repeat_run（最长一次按住里连续出现多少次系统自动连发 down）；
      - 除首末事件间 span_s / kps 外，另给记录器启动到最终报告的 observed_span_s / observed_kps（含首尾空闲），
        以及 raw_kps（未剔除连发的虚高KPS）和 auto_repeat_ratio。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import statistics
import threading
import time
from typing import Any, Callable

from logger import get_logger


ACTION_DOWN = "down"
ACTION_UP = "up"
SOURCE_AUTO = "auto"
SOURCE_MANUAL = "manual"
_SOURCES = (SOURCE_AUTO, SOURCE_MANUAL)

_LOG = get_logger("kbrec")


# =============================================================================
# 1. 键名归一化：自动侧字符串 / pynput Key 枚举 / pynput KeyCode / Windows VK 统一到同一套小写名字
# =============================================================================
_ALIASES = {
    " ": "space", "spacebar": "space", "space": "space", "jump": "space",
    "return": "enter", "control": "ctrl",
    "alt_l": "alt", "alt_r": "alt", "alt_gr": "alt",
    "ctrl_l": "ctrl", "ctrl_r": "ctrl",
    "shift_l": "shift", "shift_r": "shift",
    "cmd": "win", "cmd_l": "win", "cmd_r": "win",
    "page_up": "pageup", "page_down": "pagedown",
    "caps_lock": "capslock", "num_lock": "numlock", "scroll_lock": "scrolllock",
    "print_screen": "printscreen", "escape": "esc",
}

_VK_NAMES = {
    0x08: "backspace", 0x09: "tab", 0x0D: "enter", 0x10: "shift", 0x11: "ctrl", 0x12: "alt",
    0x13: "pause", 0x14: "capslock", 0x1B: "esc", 0x20: "space",
    0x21: "pageup", 0x22: "pagedown", 0x23: "end", 0x24: "home",
    0x25: "left", 0x26: "up", 0x27: "right", 0x28: "down",
    0x2C: "printscreen", 0x2D: "insert", 0x2E: "delete",
    0x5B: "win", 0x5C: "win", 0x5D: "menu", 0x90: "numlock", 0x91: "scrolllock",
}


def _canonical_text(text: str) -> str:
    raw = text.strip().lower()
    return _ALIASES.get(raw, raw)


def _vk_to_name(vk: int) -> str:
    if vk in _VK_NAMES:
        return _VK_NAMES[vk]
    if 0x41 <= vk <= 0x5A:                      # A-Z
        return chr(vk).lower()
    if 0x30 <= vk <= 0x39:                      # 主键盘 0-9
        return chr(vk)
    if 0x60 <= vk <= 0x69:                      # 小键盘 0-9
        return f"num{vk - 0x60}"
    if 0x70 <= vk <= 0x87:                      # F1-F24
        return f"f{vk - 0x70 + 1}"
    return f"vk_0x{vk:02x}"


def _char_to_name(char: str) -> str:
    """单个字符 -> 可见归一化键名。控制字符先按 Ctrl 字母控制码回退，绝不返回空串/原始控制字符。"""
    if char == " ":
        return "space"
    if char.isprintable():
        return char.lower()
    code = ord(char)
    if 0x01 <= code <= 0x1A:                        # C0: 0x01 -> Ctrl+A ... 0x1A -> Ctrl+Z
        return chr(ord("a") + code - 1)
    if code == 0x7F:
        return "delete"
    return f"u+{code:04x}"


def normalize_key(key: Any) -> str:
    """归一化键名（小写、去别名）。

    自动/人工共用名字：left/right/up/down/space/enter/esc/tab/shift/ctrl/alt/home/end/insert/delete/
    pageup/pagedown/backspace/capslock/win/menu/f1..f24/a..z/0..9 等；无法识别返回 "unknown" 或 vk_0x..。
    例：pynput `Key.left`、字符串 "LEFT"、"left" 都 -> "left"；`Key.space`、KeyCode(' ')、"jump" -> "space"。
    pynput KeyCode 的 char 是不可打印控制字符（如 Ctrl+C 的 '\\x03'）时优先用它的 vk（0x43）还原为 "c"，
    没有 vk 才用控制码回退；输出始终是可打印非空名字。
    """
    if key is None or isinstance(key, bool):
        return "unknown"
    if isinstance(key, str):
        if len(key) == 1:
            return _char_to_name(key)
        name = _canonical_text(key)
        if not name:
            return "unknown"
        return name if name.isprintable() else _char_to_name(name[0])
    if isinstance(key, int):
        return _vk_to_name(int(key) & 0xFF)
    name = getattr(key, "name", None)               # pynput.keyboard.Key 枚举
    if isinstance(name, str) and name:
        canon = _canonical_text(name)
        return canon if canon else "unknown"
    char = getattr(key, "char", None)               # pynput.keyboard.KeyCode(char=..., vk=...)
    vk = getattr(key, "vk", None)
    if isinstance(char, str) and len(char) == 1:
        if char == " " or char.isprintable():
            return _char_to_name(char)
        # 控制字符不是物理键名：优先走同一 KeyCode 的虚拟键码（Ctrl+C: char='\x03', vk=0x43 -> 'c'）。
        if isinstance(vk, int) and vk:
            return _vk_to_name(int(vk) & 0xFF)
        return _char_to_name(char)
    if isinstance(vk, int) and vk:                  # pynput.keyboard.KeyCode.from_vk(...)
        return _vk_to_name(int(vk) & 0xFF)
    return "unknown"


# =============================================================================
# 2. 事件 / Hold / 统计报告
# =============================================================================
def _bool_txt(value: bool) -> str:
    return "true" if bool(value) else "false"


@dataclass(frozen=True)
class KeyEvent:
    seq: int
    mono_ns: int
    key: str
    action: str                 # "down" | "up"
    auto_repeat: bool           # 仅 down 可能为 True：同键未松开的重复 down（系统自动连发）
    source: str                 # "auto" | "manual"
    injected: bool = False

    @property
    def is_down(self) -> bool:
        return self.action == ACTION_DOWN

    def format_line(self) -> str:
        return (f"EVENT seq={self.seq} mono_ns={self.mono_ns} key={self.key} action={self.action} "
                f"auto_repeat={_bool_txt(self.auto_repeat)} source={self.source} injected={_bool_txt(self.injected)}")


@dataclass(frozen=True)
class HoldRecord:
    """一次已闭合的按住：首次有效 down -> 同键 up。"""
    key: str
    down_ns: int
    up_ns: int
    source: str

    @property
    def duration_ns(self) -> int:
        return int(self.up_ns - self.down_ns)

    @property
    def duration_ms(self) -> float:
        return self.duration_ns / 1e6


@dataclass(frozen=True)
class KeyHoldStats:
    key: str
    down_events: int                 # 含 auto_repeat 的全部 down 事件
    auto_repeat_down: int            # 其中标为自动连发的数量（不计入有效按键）
    effective_presses: int           # 非自动连发 down 数量（= closed_holds + unclosed_down_discarded）
    up_events: int                   # 全部 up 事件（含孤立 up）
    closed_holds: int                # 成功配对的 Hold 数
    unclosed_down_discarded: int     # 结束时仍未闭合、统计 Hold 时被丢弃的 down 数（0 或 1）
    orphan_ups: int                  # 没有配对 down 的孤立 up 数
    hold_durations_ns: tuple[int, ...] = ()   # 仅已闭合 Hold
    down_down_ns: tuple[int, ...] = ()         # 同键相邻两次有效 down 的间隔（毫秒统计用纳秒原值）
    up_down_ns: tuple[int, ...] = ()           # 同键上一次 up -> 下一次有效 down 的间隔（仅相邻 up→down）
    max_repeat_run: int = 0                    # 该键最长一次按住中连续自动连发 down 的个数（不含首次有效 down）

    @property
    def hold_count(self) -> int:
        return len(self.hold_durations_ns)


@dataclass(frozen=True)
class KeyboardReport:
    source: str
    event_count: int
    down_events: int
    up_events: int
    auto_repeat_down: int
    effective_presses: int
    closed_holds: int
    unclosed_down_discarded: int
    orphan_ups: int
    ignored_injected: int
    first_mono_ns: int | None
    last_mono_ns: int | None
    span_ns: int
    holds: tuple[HoldRecord, ...]
    key_stats: tuple[KeyHoldStats, ...]
    down_down_ns: tuple[int, ...] = ()          # 全局：相邻两次有效 down（跨键）间隔
    up_down_ns: tuple[int, ...] = ()            # 全局：相邻有效事件 up 紧接 down 的间隔
    rollover_dd_ns: tuple[int, ...] = ()        # 全局相邻有效事件恰为 down→down（未松先按的 rollover）间隔
    down_up_ns: tuple[int, ...] = ()            # 全局相邻有效事件恰为 down→up 的间隔
    up_up_ns: tuple[int, ...] = ()              # 全局相邻有效事件恰为 up→up 的间隔
    started_mono_ns: int | None = None          # 记录器启动时的单调时钟（仅默认真实时钟可得）
    observed_span_ns: int | None = None         # report() 时刻 - started_mono_ns，含会话首尾空闲
    max_repeat_run: int = 0                     # 全部键里最长的一次连续自动连发 down 数

    @property
    def keys(self) -> dict[str, KeyHoldStats]:
        return {s.key: s for s in self.key_stats}

    @property
    def span_s(self) -> float:
        return self.span_ns / 1e9

    @property
    def kps(self) -> float | None:
        """全局有效按下次数 / first_mono_ns→last_mono_ns 跨度；跨度<=0 时无定义返回 None。"""
        if self.span_ns <= 0:
            return None
        return self.effective_presses / self.span_s

    @property
    def raw_kps(self) -> float | None:
        """未剔除 auto_repeat 的原始 down 速率；只用于量化连发会把 KPS 虚增多少，不能当有效按键频率。"""
        if self.span_ns <= 0:
            return None
        return self.down_events / self.span_s

    @property
    def auto_repeat_ratio(self) -> float | None:
        if self.down_events <= 0:
            return None
        return self.auto_repeat_down / self.down_events

    @property
    def observed_kps(self) -> float | None:
        """有效按下次数 / 记录器启动到报告的 observed_span_ns；含开始前等待与末次操作后的空闲。"""
        if self.observed_span_ns is None or self.observed_span_ns <= 0:
            return None
        return self.effective_presses / (self.observed_span_ns / 1e9)

    @property
    def observed_span_s(self) -> float | None:
        return None if self.observed_span_ns is None else self.observed_span_ns / 1e9

    def per_key_kps(self, stats: KeyHoldStats) -> float | None:
        """逐键 KPS 同用全局跨度，保证各键 KPS 之和 = 全局 KPS。"""
        if self.span_ns <= 0:
            return None
        return stats.effective_presses / self.span_s

    def total_line(self) -> str:
        first = "-" if self.first_mono_ns is None else str(self.first_mono_ns)
        last = "-" if self.last_mono_ns is None else str(self.last_mono_ns)
        kps = _rate_txt(self.kps)
        started = "-" if self.started_mono_ns is None else str(self.started_mono_ns)
        observed_s = "-" if self.observed_span_ns is None else f"{self.observed_span_ns / 1e9:.6f}"
        observed_ns = "-" if self.observed_span_ns is None else str(self.observed_span_ns)
        line = (f"KEYBOARD_REPORT source={self.source} events={self.event_count} down_events={self.down_events} "
                f"up_events={self.up_events} auto_repeat_down={self.auto_repeat_down} effective_presses={self.effective_presses} "
                f"closed_holds={self.closed_holds} unclosed_down_discarded={self.unclosed_down_discarded} "
                f"orphan_ups={self.orphan_ups} ignored_injected={self.ignored_injected} "
                f"first_mono_ns={first} last_mono_ns={last} span_ns={self.span_ns} span_s={self.span_ns / 1e9:.6f} kps={kps} "
                + _interval_fields("down_down", self.down_down_ns) + " " + _interval_fields("up_down", self.up_down_ns))
        # 以下为增补字段，统一追加在旧字段之后，保持原有前缀/字段名兼容。
        line += (f" started_mono_ns={started} observed_span_ns={observed_ns} observed_span_s={observed_s} "
                 f"observed_kps={_rate_txt(self.observed_kps)} raw_kps={_rate_txt(self.raw_kps)} "
                 f"auto_repeat_ratio={_rate_txt(self.auto_repeat_ratio)} max_repeat_run={self.max_repeat_run}")
        # 分布形状补充（sd/cv/更细分位）追加在原有 min/p50/mean/p90/max 之后，旧字段保持连续。
        line += " " + _dispersion_fields("down_down", self.down_down_ns)
        line += " " + _dispersion_fields("up_down", self.up_down_ns)
        line += " " + _interval_fields("rollover_dd", self.rollover_dd_ns)
        line += " " + _interval_fields("down_up", self.down_up_ns)
        line += " " + _interval_fields("up_up", self.up_up_ns)
        return line

    def key_line(self, stats: KeyHoldStats) -> str:
        lead = (f"KEYBOARD_REPORT_KEY source={self.source} key={_key_field(stats.key)} down_events={stats.down_events} "
                f"auto_repeat_down={stats.auto_repeat_down} effective_presses={stats.effective_presses} "
                f"up_events={stats.up_events} closed_holds={stats.closed_holds} "
                f"unclosed_down_discarded={stats.unclosed_down_discarded} orphan_ups={stats.orphan_ups}")
        lead += " " + _interval_fields("hold", stats.hold_durations_ns)
        lead += f" kps={_rate_txt(self.per_key_kps(stats))}"
        lead += " " + _interval_fields("down_down", stats.down_down_ns)
        lead += " " + _interval_fields("up_down", stats.up_down_ns)
        lead += f" max_repeat_run={stats.max_repeat_run}"
        lead += " " + _dispersion_fields("hold", stats.hold_durations_ns)
        lead += " " + _dispersion_fields("down_down", stats.down_down_ns)
        lead += " " + _dispersion_fields("up_down", stats.up_down_ns)
        return lead

    def lines(self) -> list[str]:
        out = [self.total_line()]
        out.extend(self.key_line(s) for s in self.key_stats)
        return out

    def format(self) -> str:
        return "\n".join(self.lines())


def _rate_txt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _key_field(key: str) -> str:
    """普通小写字母/数字/下划线直接输出；标点等键名用 JSON 引号转义，避免 '=' 打印成含混的 key==。"""
    text = str(key)
    if text and all(ch.isalnum() or ch == "_" for ch in text) and text.isprintable():
        return text
    return json.dumps(text, ensure_ascii=False)


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * float(q)
    lo = int(math.floor(k))
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _interval_fields(prefix: str, durations_ns: tuple[int, ...]) -> str:
    """兼容的旧统计段：n + min/p50/mean/p90/max（毫秒，纳秒整数求差值后再换算）。"""
    if not durations_ns:
        return (f"{prefix}_n=0 {prefix}_ms_min=- {prefix}_ms_p50=- {prefix}_ms_mean=- "
                f"{prefix}_ms_p90=- {prefix}_ms_max=-")
    ms = [d / 1e6 for d in durations_ns]
    mean = float(statistics.fmean(ms))
    return (f"{prefix}_n={len(ms)} {prefix}_ms_min={min(ms):.3f} {prefix}_ms_p50={_median(ms):.3f} "
            f"{prefix}_ms_mean={mean:.3f} {prefix}_ms_p90={_percentile(ms, 0.90):.3f} "
            f"{prefix}_ms_max={max(ms):.3f}")


def _dispersion_fields(prefix: str, durations_ns: tuple[int, ...]) -> str:
    """分布形状补充：总体标准差 sd、变异系数 cv、p10/p25/p75/p95（毫秒）。"""
    if not durations_ns:
        return (f"{prefix}_ms_sd=- {prefix}_cv=- {prefix}_ms_p10=- {prefix}_ms_p25=- "
                f"{prefix}_ms_p75=- {prefix}_ms_p95=-")
    ms = [d / 1e6 for d in durations_ns]
    mean = float(statistics.fmean(ms))
    sd = float(statistics.pstdev(ms)) if len(ms) > 1 else 0.0
    cv = sd / mean if mean > 0.0 else None
    return (f"{prefix}_ms_sd={sd:.3f} {prefix}_cv={_rate_txt(cv)} {prefix}_ms_p10={_percentile(ms, 0.10):.3f} "
            f"{prefix}_ms_p25={_percentile(ms, 0.25):.3f} {prefix}_ms_p75={_percentile(ms, 0.75):.3f} "
            f"{prefix}_ms_p95={_percentile(ms, 0.95):.3f}")


def _down_down_gaps(downs: list[KeyEvent]) -> tuple[int, ...]:
    return tuple(int(b.mono_ns - a.mono_ns) for a, b in zip(downs, downs[1:]))


def _adjacent_gaps(events: list[KeyEvent], first_action: str, second_action: str) -> tuple[int, ...]:
    """相邻两个有效事件的动作类型恰为 first→second 的间隔；其他过渡不产生样本。"""
    return tuple(int(b.mono_ns - a.mono_ns) for a, b in zip(events, events[1:])
                 if a.action == first_action and b.action == second_action)


def _up_down_gaps(events: list[KeyEvent]) -> tuple[int, ...]:
    return _adjacent_gaps(events, ACTION_UP, ACTION_DOWN)


def _max_repeat_run(events: list[KeyEvent]) -> int:
    """单个键一次按住里连续 auto_repeat down 的最多个数；首次有效 down 或 up 都清零。"""
    run = best = 0
    for e in events:
        if e.action == ACTION_DOWN and e.auto_repeat:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def _build_report(source: str, events: tuple[KeyEvent, ...], ignored_injected: int, *,
                  started_mono_ns: int | None = None, observed_span_ns: int | None = None) -> KeyboardReport:
    open_down: dict[str, KeyEvent] = {}
    holds: list[HoldRecord] = []
    for e in events:
        if e.action == ACTION_DOWN:
            if e.auto_repeat:
                continue                            # 系统自动连发：不是新按键，不新建/不重置 Hold
            if e.key in open_down:
                continue                            # 防御：重复有效 down 也按已按住处理，不覆盖最早起点
            open_down[e.key] = e
        else:
            down = open_down.pop(e.key, None)
            if down is not None:
                holds.append(HoldRecord(key=e.key, down_ns=down.mono_ns, up_ns=e.mono_ns, source=e.source))
            # down 为 None：孤立 up（或已闭合后的重复 up），无 Hold，统计里仅计数。

    # 按键间隔 / KPS 口径：只排除 auto_repeat down（假按键）；未闭合 down 是真实按下仍计入频次与间隔。
    effective_events = [e for e in events if not (e.action == ACTION_DOWN and e.auto_repeat)]
    global_down_down = _down_down_gaps([e for e in effective_events if e.action == ACTION_DOWN])
    global_up_down = _adjacent_gaps(effective_events, ACTION_UP, ACTION_DOWN)
    global_rollover_dd = _adjacent_gaps(effective_events, ACTION_DOWN, ACTION_DOWN)
    global_down_up = _adjacent_gaps(effective_events, ACTION_DOWN, ACTION_UP)
    global_up_up = _adjacent_gaps(effective_events, ACTION_UP, ACTION_UP)

    by_key: dict[str, list[KeyEvent]] = {}
    for e in events:
        by_key.setdefault(e.key, []).append(e)
    per_key: list[KeyHoldStats] = []
    for key in sorted(by_key):
        evs = by_key[key]
        downs = [e for e in evs if e.action == ACTION_DOWN]
        repeats = sum(1 for e in downs if e.auto_repeat)
        ups = sum(1 for e in evs if e.action == ACTION_UP)
        key_holds = [h for h in holds if h.key == key]
        key_effective = [e for e in evs if not (e.action == ACTION_DOWN and e.auto_repeat)]
        key_down_down = _down_down_gaps([e for e in key_effective if e.action == ACTION_DOWN])
        key_up_down = _up_down_gaps(key_effective)
        per_key.append(KeyHoldStats(
            key=key, down_events=len(downs), auto_repeat_down=repeats, effective_presses=len(downs) - repeats,
            up_events=ups, closed_holds=len(key_holds), unclosed_down_discarded=1 if key in open_down else 0,
            orphan_ups=ups - len(key_holds), hold_durations_ns=tuple(h.duration_ns for h in key_holds),
            down_down_ns=key_down_down, up_down_ns=key_up_down,
            max_repeat_run=_max_repeat_run(evs),
        ))

    down_total = sum(s.down_events for s in per_key)
    repeat_total = sum(s.auto_repeat_down for s in per_key)
    up_total = sum(s.up_events for s in per_key)
    closed_total = sum(s.closed_holds for s in per_key)
    unclosed_total = sum(s.unclosed_down_discarded for s in per_key)
    orphan_up_total = sum(s.orphan_ups for s in per_key)
    first_ns = events[0].mono_ns if events else None
    last_ns = events[-1].mono_ns if events else None
    span_ns = int(last_ns - first_ns) if events else 0
    return KeyboardReport(
        source=source, event_count=len(events), down_events=down_total, up_events=up_total,
        auto_repeat_down=repeat_total, effective_presses=down_total - repeat_total, closed_holds=closed_total,
        unclosed_down_discarded=unclosed_total, orphan_ups=orphan_up_total, ignored_injected=int(ignored_injected),
        first_mono_ns=first_ns, last_mono_ns=last_ns, span_ns=max(0, span_ns), holds=tuple(holds), key_stats=tuple(per_key),
        down_down_ns=global_down_down, up_down_ns=global_up_down,
        rollover_dd_ns=global_rollover_dd, down_up_ns=global_down_up, up_up_ns=global_up_up,
        started_mono_ns=started_mono_ns, observed_span_ns=observed_span_ns,
        max_repeat_run=max((s.max_repeat_run for s in per_key), default=0),
    )


# =============================================================================
# 3. 记录器：线程安全；record_auto_send 在真实发键出口调用，on_press/on_release 给人工事件回调用
# =============================================================================
class KeyboardRecoredLogger:
    """键盘事件与 Hold 统计记录器。每个来源（main 自动 / debug 人工）各建一个实例。"""

    def __init__(self, source: str = SOURCE_AUTO, *, echo: bool = False,
                 clock_ns: Callable[[], int] | None = None,
                 sink: Callable[[str], Any] | None = None) -> None:
        src = str(source).strip().lower()
        if src not in _SOURCES:
            raise ValueError(f"source 必须是 {_SOURCES} 之一，实际 {source!r}")
        self.source = src
        # 默认不逐键打印：事件只留内存供最终报告统计；echo=True 仅用于诊断/测试。
        self.echo = bool(echo)
        real_clock = clock_ns is None or clock_ns is time.perf_counter_ns
        self._clock_ns = clock_ns if clock_ns is not None else time.perf_counter_ns
        self._started_mono_ns = time.perf_counter_ns() if real_clock else None
        self._sink = sink if sink is not None else (lambda line: _LOG.info(line))
        self._lock = threading.RLock()
        self._events: list[KeyEvent] = []
        self._pressed: set[str] = set()
        self._seq = 0
        self._ignored_injected = 0

    # ------------------------------------------------------------------ 打点入口
    def record(self, key: Any, action: str, *, mono_ns: int | None = None, injected: bool = False) -> KeyEvent:
        """记录一件事。action="down"/"up"；auto_repeat 由本记录器按该键是否已按住自动判定。"""
        if action not in (ACTION_DOWN, ACTION_UP):
            raise ValueError(f"action 必须是 '{ACTION_DOWN}' 或 '{ACTION_UP}'，实际 {action!r}")
        stamp = int(self._clock_ns() if mono_ns is None else mono_ns)   # 先取单调高精度时钟，再做归一化/统计
        name = normalize_key(key)
        with self._lock:
            self._seq += 1
            if action == ACTION_DOWN:
                auto_repeat = name in self._pressed
                if not auto_repeat:
                    self._pressed.add(name)
            else:
                auto_repeat = False
                self._pressed.discard(name)
            event = KeyEvent(seq=self._seq, mono_ns=stamp, key=name, action=action,
                             auto_repeat=auto_repeat, source=self.source, injected=bool(injected))
            self._events.append(event)
            if self.echo:
                self._emit(event.format_line())
        return event

    def record_auto_send(self, key: str, down: bool) -> KeyEvent:
        """自动操作侧发键出口钩子：Win32 SendInput 成功后按实际 key/down 调用（up 为 down=False 的释放事件）。"""
        return self.record(key, ACTION_DOWN if down else ACTION_UP)

    def on_press(self, key: Any, injected: bool = False) -> KeyEvent | None:
        """人工事件回调 on_press：pynput 传 (key, injected)。injected=True 的注入事件忽略、不记录。"""
        if injected:
            with self._lock:
                self._ignored_injected += 1
            return None
        return self.record(key, ACTION_DOWN)

    def on_release(self, key: Any, injected: bool = False) -> KeyEvent | None:
        """人工事件回调 on_release：pynput 传 (key, injected)。injected=True 的注入事件忽略、不记录。"""
        if injected:
            with self._lock:
                self._ignored_injected += 1
            return None
        return self.record(key, ACTION_UP)

    # ------------------------------------------------------------------ 查询 / 报告
    def snapshot(self) -> tuple[KeyEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def report(self) -> KeyboardReport:
        with self._lock:
            events = tuple(self._events)
            ignored = self._ignored_injected
        now_ns = time.perf_counter_ns() if self._started_mono_ns is not None else None
        observed_ns = None if now_ns is None else max(0, int(now_ns - self._started_mono_ns))
        return _build_report(self.source, events, ignored, started_mono_ns=self._started_mono_ns,
                             observed_span_ns=observed_ns)

    def print_report(self) -> KeyboardReport:
        """只打印最终报告（总计 + 逐键统计）；未闭合 down 丢弃、只计入 unclosed_down_discarded。"""
        rep = self.report()
        for line in rep.lines():
            self._emit(line)
        return rep

    def _emit(self, line: str) -> None:
        try:
            self._sink(line)
        except Exception:
            pass                                    # 观测输出失败绝不能影响发键/松键或人工监听线程


# 短别名，便于按“键盘记录器”语义导入。
KeyboardRecorder = KeyboardRecoredLogger


# =============================================================================
# 4. 人工侧：pynput 只读全局事件回调（不拦截、不注入、不回放）
# =============================================================================
class ManualKeyboardListener:
    """把 pynput 只读键盘监听回调转给 KeyboardRecoredLogger.on_press/on_release。

    长按产生的重复 on_press 由记录器按“同键尚未 up”自动标 auto_repeat；pynput 标明 injected 的事件记录器忽略。
    start() 失败只返回 False 并写 error，不抛出打断 debug 预览。stop() 可重复调用。
    """

    def __init__(self, recorder: KeyboardRecoredLogger) -> None:
        self.recorder = recorder
        self.error: str | None = None
        self._listener = None

    @property
    def running(self) -> bool:
        return self._listener is not None

    def _on_press(self, key: Any, injected: bool = False) -> None:
        self.recorder.on_press(key, injected=bool(injected))

    def _on_release(self, key: Any, injected: bool = False) -> None:
        self.recorder.on_release(key, injected=bool(injected))

    def start(self) -> bool:
        if self._listener is not None:
            return True
        try:
            from pynput import keyboard
        except Exception as exc:                    # pragma: no cover - 依赖缺失时
            self.error = f"缺少 pynput（pip install pynput）：{type(exc).__name__}: {exc}"
            return False
        try:
            listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
            listener.daemon = True
            listener.start()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            return False
        self._listener = listener
        self.error = None
        return True

    def stop(self) -> None:
        listener, self._listener = self._listener, None
        if listener is None:
            return
        try:
            listener.stop()
        except Exception:
            pass
        try:
            listener.join(timeout=1.0)
        except Exception:
            pass

    def __enter__(self) -> "ManualKeyboardListener":
        if not self.start():
            raise RuntimeError(self.error or "键盘监听启动失败")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
