# -*- coding: utf-8 -*-
"""logger.py —— 轻量标准终端日志打印（纯 Python 标准库，不依赖第三方包）。

统一输出格式（每行必带日期时间 + 级别 + 模块名）：
    [日期时间][级别][模块名] 消息
日期时间为本地时间 YYYY-MM-DD HH:MM:SS.ffffff（%Y-%m-%d %H:%M:%S.%f，微秒6位）。
例如：
    [2026-12-25 19:35:25.123456][INFO][debug] 29.4 FPS | monster 0 个 | rope 1 个 | ...
级别：DEBUG < INFO < WARN < ERROR（WARNING 归一化为 WARN）。

用法：
    from logger import get_logger
    log = get_logger("debug")            # 默认级别 INFO；可用 level="DEBUG" 或环境变量 LOG_LEVEL 覆盖
    log.info("29.4 FPS | monster 0 个")
    log.warn("小地图地图名OCR失败 ...")
    log.error("启动失败：...")

可选能力：日志消息里的参数名着色（只给参数名上色，等号和值保持默认色）。
  * 只有交互终端才自动输出 ANSI 转义；重定向/管道自动退回纯文本，不污染日志文件。
  * NO_COLOR=1 强制关闭颜色；FORCE_COLOR=1 强制开启颜色。
  * 在 Windows 传统控制台上自动尝试开启 ENABLE_VIRTUAL_TERMINAL_PROCESSING。
"""

from __future__ import annotations

from datetime import datetime
import os
import re
import sys
import threading
from typing import Callable, TextIO

__all__ = [
    "LEVEL_DEBUG", "LEVEL_INFO", "LEVEL_WARN", "LEVEL_ERROR", "LEVELS",
    "LOG_DATETIME_FORMAT", "Logger", "get_logger", "normalize_level", "format_log_line",
    "ANSI_RESET", "LEVEL_COLORS", "PARAM_COLORS", "colors_enabled", "enable_console_ansi",
    "paint_level", "paint_param", "log_kv", "colorize_event_params",
]

LOG_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S.%f"

LEVEL_DEBUG = "DEBUG"
LEVEL_INFO = "INFO"
LEVEL_WARN = "WARN"
LEVEL_ERROR = "ERROR"
LEVELS = (LEVEL_DEBUG, LEVEL_INFO, LEVEL_WARN, LEVEL_ERROR)
_LEVEL_RANK = {LEVEL_DEBUG: 10, LEVEL_INFO: 20, LEVEL_WARN: 30, LEVEL_ERROR: 40}
_LEVEL_ALIASES = {"WARNING": LEVEL_WARN, "ERR": LEVEL_ERROR, "FATAL": LEVEL_ERROR, "CRITICAL": LEVEL_ERROR}
_WRITE_LOCK = threading.RLock()
# 级别名着色（只染级别字母，方括号与消息保持默认色）：WARN=橙色，ERROR=红色；DEBUG/INFO 不着色。
LEVEL_COLORS: dict[str, str] = {
    LEVEL_WARN: "38;5;208",    # 橙色
    LEVEL_ERROR: "31;1",       # 亮红（粗体红，兼容不支持 256/亮色的终端）
}


def normalize_level(level: str) -> str:
    """把级别名归一化为 DEBUG / INFO / WARN / ERROR；未知级别抛 ValueError。"""
    name = str(level).strip().upper()
    name = _LEVEL_ALIASES.get(name, name)
    if name not in _LEVEL_RANK:
        raise ValueError(f"未知日志级别 {level!r}，可选：{', '.join(LEVELS)}")
    return name


def format_timestamp(when: datetime | None = None) -> str:
    """本地日志日期时间：YYYY-MM-DD HH:MM:SS.ffffff（%Y-%m-%d %H:%M:%S.%f）。"""
    return (datetime.now() if when is None else when).strftime(LOG_DATETIME_FORMAT)


class Logger:
    """按 `[日期时间][级别][模块名] 消息` 格式写标准输出的轻量 Logger。线程安全、每条立即 flush。"""

    def __init__(self, module: str, *, level: str | None = None, stream: TextIO | None = None,
                 color: bool | None = None, now_fn: Callable[[], datetime] | None = None) -> None:
        mod = str(module).strip()
        if not mod:
            raise ValueError("Logger 模块名不能为空")
        self.module = mod
        self._level = normalize_level(level if level is not None else (os.environ.get("LOG_LEVEL") or LEVEL_INFO))
        self._stream = stream
        self._color = color                      # None=自动（看输出流是否交互终端）；True/False=强制
        self._now_fn = now_fn or datetime.now

    @property
    def level(self) -> str:
        return self._level

    @property
    def stream(self) -> TextIO | None:
        return self._stream if self._stream is not None else sys.stdout

    def set_level(self, level: str) -> None:
        self._level = normalize_level(level)

    def is_enabled(self, level: str) -> bool:
        return _LEVEL_RANK[normalize_level(level)] >= _LEVEL_RANK[self._level]

    def colors_enabled(self) -> bool:
        if self._color is not None:
            return bool(self._color)
        return colors_enabled(self.stream)

    def format(self, level: str, message, *args, when: datetime | None = None) -> str:
        """按统一格式生成一行（不写流）：[日期时间][级别][模块名] 消息。"""
        lvl = normalize_level(level)
        text = str(message)
        if args:
            text = text % args
        stamp = format_timestamp(self._now_fn() if when is None else when)
        level_txt = paint_level(lvl, self.colors_enabled())
        return f"[{stamp}][{level_txt}][{self.module}] {text}"

    def log(self, level: str, message, *args) -> bool:
        """写一条日志；低于当前阈值的级别直接丢弃。返回是否实际输出。"""
        lvl = normalize_level(level)
        if not self.is_enabled(lvl):
            return False
        stream = self.stream
        if stream is None:
            return False
        line = self.format(lvl, message, *args)
        with _WRITE_LOCK:
            print(line, file=stream, flush=True)
        return True

    def write_preformatted(self, line: str) -> bool:
        """输出已经由 format_log_line 生成好的统一格式整行，不重复加前缀。"""
        stream = self.stream
        if stream is None:
            return False
        with _WRITE_LOCK:
            print(str(line), file=stream, flush=True)
        return True

    # ---- 标准级别方法 ----
    def debug(self, message, *args) -> bool:
        return self.log(LEVEL_DEBUG, message, *args)

    def info(self, message, *args) -> bool:
        return self.log(LEVEL_INFO, message, *args)

    def warn(self, message, *args) -> bool:
        return self.log(LEVEL_WARN, message, *args)

    def warning(self, message, *args) -> bool:
        return self.log(LEVEL_WARN, message, *args)

    def error(self, message, *args) -> bool:
        return self.log(LEVEL_ERROR, message, *args)


def get_logger(module: str, **kwargs) -> Logger:
    """取得指定模块名的 Logger；默认级别 INFO，可用 level=... 或环境变量 LOG_LEVEL 覆盖。"""
    return Logger(module, **kwargs)


def format_log_line(module: str, level: str, message, *args, when: datetime | None = None) -> str:
    """无状态生成纯文本统一日志行（供 Navigator 事件串等先格式化、稍后原样输出）。"""
    text = str(message)
    if args:
        text = text % args
    return f"[{format_timestamp(when)}][{normalize_level(level)}][{str(module).strip()}] {text}"


# =============================================================================
# 参数名着色（仅终端显示；不改变纯文本内容）
# =============================================================================
ANSI_RESET = "\x1b[0m"
# 只给「参数名」上色，等号和参数值保持终端默认前景色。值为 ANSI SGR 参数（亮色/256 色）。
# 两个基准：direction（含事件里的 dir）= 黄色；platform（含 target_platform）= 蓝色。
PARAM_COLORS: dict[str, str] = {
    "state": "95",             # 亮品红
    "phase": "96",             # 亮青
    "target": "91",            # 亮红
    "lock": "91",              # 亮红（与 target 同语义：当前锁定目标）
    "action": "92",            # 亮绿
    "kind": "38;5;214",        # 琥珀橙
    "direction": "93",         # 亮黄（指定）
    "dir": "93",               # 亮黄（Navigator 原始事件的简写）
    "tag": "38;5;208",         # 橙
    "abs_dx": "38;5;51",       # 亮青蓝
    "dy": "38;5;177",          # 淡紫
    "reason": "38;5;205",      # 亮粉
    "hint": "90",              # 暗灰
    "platform": "94",          # 亮蓝（指定）
    "target_platform": "94",   # 亮蓝（目标平台）
    "detail": "90",            # 暗灰
    "command": "38;5;45",      # 青蓝
    "bubble": "38;5;109",      # 灰蓝
    "events": "38;5;244",      # 中灰
    "dot": "38;5;45",          # 青蓝（[status] 黄点状态）
    "hit_scan": "38;5;214",    # 琥珀橙
    "hit_evidence": "95",      # 亮品红（对应画面洋红 HIT）
    "rope": "38;5;208",        # 橙（原始事件里的绳 ID）
    "record": "38;5;114",      # 浅绿（[status] 被动地图录制进度）
}
_LOG_PARAM_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)=")


def colors_enabled(stream: TextIO | None = None) -> bool:
    """ANSI 颜色开关：NO_COLOR 关闭；FORCE_COLOR 强制；否则仅交互终端启用，重定向到文件保持纯文本。"""
    if os.environ.get("NO_COLOR"):
        return False
    force = os.environ.get("FORCE_COLOR", "")
    if force and force.strip().lower() not in ("0", "false", "no", "off"):
        return True
    target = sys.stdout if stream is None else stream
    try:
        return bool(target is not None and target.isatty())
    except Exception:
        return False


def enable_console_ansi(stream: TextIO | None = None) -> None:
    """Windows 传统控制台也启用 VT 转义处理；失败不阻断（Windows Terminal / mintty 本身支持 ANSI）。"""
    if os.name != "nt" or not colors_enabled(stream):
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
        kernel32.GetStdHandle.restype = wintypes.HANDLE
        kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetConsoleMode.restype = wintypes.BOOL
        kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetConsoleMode.restype = wintypes.BOOL
        handle = kernel32.GetStdHandle(wintypes.DWORD(-11))   # STD_OUTPUT_HANDLE
        mode = wintypes.DWORD()
        if handle and kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, wintypes.DWORD(mode.value | 0x0004))  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


def paint_level(level: str, enabled: bool | None = None, *, stream: TextIO | None = None) -> str:
    """只给级别名本身包 ANSI 颜色码：WARN 橙色、ERROR 红色；DEBUG/INFO 或关闭颜色时原样返回。"""
    name = normalize_level(level)
    use_color = colors_enabled(stream) if enabled is None else bool(enabled)
    code = LEVEL_COLORS.get(name)
    if not use_color or not code:
        return name
    return f"\x1b[{code}m{name}{ANSI_RESET}"


def paint_param(name: str, enabled: bool | None = None, *, stream: TextIO | None = None) -> str:
    """只给参数名包 ANSI 颜色码；未知参数名/关闭颜色时原样返回。"""
    use_color = colors_enabled(stream) if enabled is None else bool(enabled)
    code = PARAM_COLORS.get(name)
    if not use_color or not code:
        return name
    return f"\x1b[{code}m{name}{ANSI_RESET}"


def log_kv(name: str, value, enabled: bool | None = None, *, stream: TextIO | None = None) -> str:
    """生成 `着色参数名=值`，只给 name 上色。"""
    return f"{paint_param(name, enabled, stream=stream)}={value}"


def colorize_event_params(text: str, enabled: bool | None = None, *, stream: TextIO | None = None) -> str:
    """给原始事件串里的已知参数名（如 platform=/dir=/reason=）着色，其他文字原样保留。"""
    use_color = colors_enabled(stream) if enabled is None else bool(enabled)
    if not use_color:
        return str(text)
    return _LOG_PARAM_RE.sub(
        lambda m: (paint_param(m.group(1), True) + "=") if m.group(1) in PARAM_COLORS else m.group(0),
        str(text),
    )
