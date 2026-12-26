# -*- coding: utf-8 -*-
"""win32_input.py —— 新栈键盘执行器的底层 Win32 能力：键名→扫描码与 SendInput 键盘后端。

仅保留底层输入原语；不包含旧版 ActionIntent、固定动作状态机或任何自动决策。
F12 急停轮询与调度策略统一由 scripts/keyboard_executor.py 负责。
真正何时按/松仍由 scripts/keyboard_executor.py 按 MotionComposer 的 KeyTimeline 调度。
Win32KeyboardBackend 可选 on_send(key, down) 发键出口观测回调：仅 SendInput 确认成功返回后调用，供 keyboard_recored_logger 自动打点。
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Callable


_NAMED_VKS = {
    "left": 0x25, "right": 0x27, "up": 0x26, "down": 0x28,
    "alt": 0x12, "space": 0x20, "shift": 0x10, "ctrl": 0x11, "control": 0x11,
    "tab": 0x09, "enter": 0x0D, "return": 0x0D, "esc": 0x1B, "escape": 0x1B,
    "home": 0x24, "end": 0x23,
    "insert": 0x2D, "delete": 0x2E,
}
_EXTENDED_VKS = {0x25, 0x26, 0x27, 0x28, 0x21, 0x22, 0x23, 0x24, 0x2D, 0x2E}


def key_name_to_vk(name: str) -> int:
    key = str(name).strip().lower()
    if key in _NAMED_VKS:
        return _NAMED_VKS[key]
    if len(key) == 1 and ("a" <= key <= "z" or "0" <= key <= "9"):
        return ord(key.upper())
    if key.startswith("f") and key[1:].isdigit() and 1 <= int(key[1:]) <= 12:
        return 0x6F + int(key[1:])
    raise ValueError(f"win32_input 不认识键名 {name!r}；请用方向键名或单个字母/数字。")


def scan_code_for(name: str) -> tuple[int, bool]:
    """返回 (set-1 扫描码, 是否扩展键)。纯查询，不发键。"""
    vk = key_name_to_vk(name)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
    user32.MapVirtualKeyW.restype = wintypes.UINT
    scan = int(user32.MapVirtualKeyW(vk, 0)) & 0xFF     # MAPVK_VK_TO_VSC = 0
    if scan == 0:
        raise ValueError(f"键名 {name!r} (VK={vk}) 没有可用的扫描码。")
    return scan, vk in _EXTENDED_VKS


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class Win32KeyboardBackend:
    """SendInput 扫描码键盘后端。只发 key-down / key-up，不碰鼠标与其它设备。"""

    INPUT_KEYBOARD = 1
    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_SCANCODE = 0x0008

    def __init__(self, on_send: Callable[[str, bool], None] | None = None) -> None:
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
        self._user32.SendInput.restype = wintypes.UINT
        self._scan_cache: dict[str, tuple[int, bool]] = {}
        self._on_send = on_send                    # 可选发键出口观测回调(key, down)；仅 SendInput 确认成功后才调用

    def _scan(self, key: str) -> tuple[int, bool]:
        if key not in self._scan_cache:
            self._scan_cache[key] = scan_code_for(key)
        return self._scan_cache[key]

    def send(self, key: str, down: bool) -> None:
        scan, extended = self._scan(key)
        flags = self.KEYEVENTF_SCANCODE
        if extended:
            flags |= self.KEYEVENTF_EXTENDEDKEY
        if not down:
            flags |= self.KEYEVENTF_KEYUP
        inp = _INPUT(type=self.INPUT_KEYBOARD)
        inp.ki = _KEYBDINPUT(0, scan, flags, 0, 0)
        sent = int(self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)))
        if sent != 1:
            raise OSError(f"SendInput 发送 {key} {'按下' if down else '松开'} 失败，WinError={ctypes.get_last_error()}")
        on_send = self._on_send
        if on_send is not None:
            try:
                on_send(key, bool(down))           # 真实发键出口打点：记录的是后端确认已送入系统的 down/up
            except Exception:
                pass                               # 观测回调异常绝不能反向打断发键或松键

    def close(self) -> None:
        pass
