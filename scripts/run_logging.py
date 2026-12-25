# -*- coding: utf-8 -*-
"""run_logging.py —— main.py 每次实际运行的终端日志持久化（stdout + stderr 双写；落盘剥离终端 ANSI 着色）。

行为（2026-12-22 用户要求）：
  * 日志保存在项目根目录 logs/（不存在自动创建），名称为本地启动时间 YYYY-MM-DD_HH-MM-SS.log；
    同一秒内重复启动追加 _2、_3 …，独占创建，绝不覆盖已有日志。
  * 终端输出保持原样（可有 WARN/ERROR 着色）：同时以 UTF-8、纯文本（去 ANSI）立即写入日志并 flush。
  * 仅自动打包/推理/按键主循环等实际运行通过 main._run_logged 开启会话；--help 或非管理员 UAC 父进程不创建空日志。
  * 日志目录/文件初始化失败不阻断自动流程：调用方打印警告后回退为仅终端输出。运行中写盘失败记录在 session.error，不抛出打断控制。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import sys
import threading
from typing import TextIO

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"
LOG_TIME_FORMAT = "%Y-%m-%d_%H-%M-%S"


class _TeeStream:
    """把写入转给原始终端流，同时抄送日志文件；共享同一把锁保证 stdout/stderr 行不交错破坏。"""

    def __init__(self, primary: TextIO, session: "RunLogSession", lock: threading.RLock) -> None:
        self._primary = primary
        self._session = session
        self._lock = lock

    @property
    def encoding(self):
        return getattr(self._primary, "encoding", None) or "utf-8"

    @property
    def errors(self):
        return getattr(self._primary, "errors", None)

    def isatty(self) -> bool:
        fn = getattr(self._primary, "isatty", None)
        return bool(fn()) if callable(fn) else False

    def fileno(self) -> int:
        return int(self._primary.fileno())

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        with self._lock:
            written = self._primary.write(text)
            self._session._append_log(text)
        return len(text) if written is None else written

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        with self._lock:
            try:
                self._primary.flush()
            finally:
                self._session._flush_log()

    def __getattr__(self, name: str):
        return getattr(self._primary, name)


class RunLogSession:
    """创建一个带时间戳的新日志文件，并在 with 块内镜像 sys.stdout / sys.stderr。"""

    def __init__(self, log_dir: str | Path | None = None, *, now: datetime | None = None) -> None:
        self.log_dir = Path(DEFAULT_LOG_DIR if log_dir is None else log_dir)
        self.started_at = now if now is not None else datetime.now()
        stamp = self.started_at.strftime(LOG_TIME_FORMAT)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.path, self._file = self._create_exclusive(stamp)
        self._lock = threading.RLock()
        self._old_stdout: TextIO | None = None
        self._old_stderr: TextIO | None = None
        self._active = False
        self.error: str | None = None

    @property
    def closed(self) -> bool:
        return self._file.closed

    def _create_exclusive(self, stamp: str) -> tuple[Path, TextIO]:
        suffix_index = 1
        while True:
            suffix = "" if suffix_index == 1 else f"_{suffix_index}"
            candidate = self.log_dir / f"{stamp}{suffix}.log"
            try:
                handle = open(candidate, "x", encoding="utf-8", newline="")
            except FileExistsError:
                suffix_index += 1
                continue
            return candidate, handle

    def _append_log(self, text: str) -> None:
        if not text:
            return
        text = _ANSI_RE.sub("", text)   # 终端可有着色；落盘日志保持纯文本统一格式
        with self._lock:
            if self._file.closed:
                return
            try:
                self._file.write(text)
                self._file.flush()
            except (OSError, ValueError) as exc:
                self.error = f"{type(exc).__name__}: {exc}"

    def _flush_log(self) -> None:
        with self._lock:
            if self._file.closed:
                return
            try:
                self._file.flush()
            except (OSError, ValueError) as exc:
                self.error = f"{type(exc).__name__}: {exc}"

    def __enter__(self) -> "RunLogSession":
        with self._lock:
            if self._active:
                return self
            self._old_stdout, self._old_stderr = sys.stdout, sys.stderr
            sys.stdout = _TeeStream(self._old_stdout, self, self._lock)  # type: ignore[assignment]
            sys.stderr = _TeeStream(self._old_stderr, self, self._lock)  # type: ignore[assignment]
            self._active = True
        return self

    def close(self) -> None:
        with self._lock:
            if self._active:
                # 先恢复终端流，再关闭文件；即使某个终端 flush 失败也不影响退出与落盘。
                try:
                    for stream in (sys.stdout, sys.stderr):
                        try:
                            stream.flush()
                        except Exception:
                            pass
                finally:
                    if self._old_stdout is not None:
                        sys.stdout = self._old_stdout
                    if self._old_stderr is not None:
                        sys.stderr = self._old_stderr
                    self._old_stdout = self._old_stderr = None
                    self._active = False
            if not self._file.closed:
                try:
                    self._file.flush()
                except (OSError, ValueError) as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                finally:
                    try:
                        self._file.close()
                    except (OSError, ValueError) as exc:
                        self.error = f"{type(exc).__name__}: {exc}"

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False
