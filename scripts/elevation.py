# -*- coding: utf-8 -*-
"""elevation.py —— main.py / verify_keyboard_executor.py 共用的 UAC 提权重启。

只负责通过 ShellExecuteW("runas", ...) 启动新的管理员控制台进程；不发送任何按键。
调用方在普通权限父进程里等待本函数返回，真正的自动化在提权后的新进程中进行。
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys
from typing import Iterable

PAUSE_ON_EXIT_FLAG = "--pause-on-exit"


def relaunch_elevated(script_path: str | Path, extra_args: Iterable[str] = ()) -> tuple[bool, str]:
    """用当前 Python 解释器以管理员身份重跑脚本；成功返回 (True, "")，失败不抛异常。

    子进程继承当前工作目录与其余命令行参数，并追加 --pause-on-exit（已有则不重复）。
    返回码 <=32 是 ShellExecuteW 的失败约定（常见 5=UAC 被取消/拒绝）。
    """
    try:
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        shell32.ShellExecuteW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, wintypes.LPCWSTR,
                                          wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_int]
        shell32.ShellExecuteW.restype = ctypes.c_void_p
        script = str(Path(script_path).resolve())
        extra = [str(arg) for arg in extra_args if str(arg) != PAUSE_ON_EXIT_FLAG]
        params = subprocess.list2cmdline([script] + extra + [PAUSE_ON_EXIT_FLAG])
        rc = int(shell32.ShellExecuteW(None, "runas", sys.executable, params, os.getcwd(), 1) or 0)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if rc <= 32:
        return False, f"ShellExecuteW(run) 返回 {rc}（常见 5=UAC 被取消/拒绝）"
    return True, ""
