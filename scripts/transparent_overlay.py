# -*- coding: utf-8 -*-
"""transparent_overlay.py —— 只供人工 debug.py 使用的透明置顶叠加层（不抓屏、不推理、不发键）。

无边框、置顶、逐像素透明、点击穿透、不抢焦点的 Win32 分层窗口，覆盖游戏客户区；
本身设置 WDA_EXCLUDEFROMCAPTURE，不被桌面复制抓回模型。自动化入口 scripts/main.py 不导入本模块。
由旧可视化框架中独立出的 TransparentOverlay，保留原行为，不带入旧版 feature/session/brain 代码。
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes

import numpy as np


user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT), ("style", wintypes.UINT), ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int), ("hInstance", ctypes.c_void_p),
        ("hIcon", ctypes.c_void_p), ("hCursor", ctypes.c_void_p), ("hbrBackground", ctypes.c_void_p),
        ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR), ("hIconSm", ctypes.c_void_p),
    ]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", ctypes.c_long), ("biYPelsPerMeter", ctypes.c_long),
                ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


# 显式声明函数原型，避免 64 位下句柄被截断
kernel32.GetModuleHandleW.restype = ctypes.c_void_p
kernel32.GetModuleHandleW.argtypes = [ctypes.c_void_p]
user32.LoadCursorW.restype = ctypes.c_void_p
user32.LoadCursorW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
user32.RegisterClassExW.restype = wintypes.ATOM
user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.UnregisterClassW.restype = wintypes.BOOL
user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p]
user32.CreateWindowExW.restype = ctypes.c_void_p
user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
user32.DefWindowProcW.restype = LRESULT
user32.DefWindowProcW.argtypes = [ctypes.c_void_p, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
user32.DestroyWindow.argtypes = [ctypes.c_void_p]
user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, wintypes.DWORD]
user32.GetForegroundWindow.restype = ctypes.c_void_p
user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
user32.GetWindowTextW.argtypes = [ctypes.c_void_p, wintypes.LPWSTR, ctypes.c_int]
user32.GetDC.restype = ctypes.c_void_p
user32.GetDC.argtypes = [ctypes.c_void_p]
user32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
user32.UpdateLayeredWindow.restype = wintypes.BOOL
user32.UpdateLayeredWindow.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(wintypes.POINT), ctypes.POINTER(wintypes.SIZE),
                                       ctypes.c_void_p, ctypes.POINTER(wintypes.POINT), wintypes.DWORD,
                                       ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD]
gdi32.CreateCompatibleDC.restype = ctypes.c_void_p
gdi32.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
gdi32.CreateDIBSection.restype = ctypes.c_void_p
gdi32.CreateDIBSection.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, wintypes.DWORD]
gdi32.SelectObject.restype = ctypes.c_void_p
gdi32.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
gdi32.DeleteObject.argtypes = [ctypes.c_void_p]
gdi32.DeleteDC.argtypes = [ctypes.c_void_p]


class TransparentOverlay:
    """无边框、置顶、透明、点击穿透、不抢焦点的全屏叠加层（覆盖游戏客户区）。"""

    WS_EX_TOPMOST = 0x00000008
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_LAYERED = 0x00080000
    WS_EX_NOACTIVATE = 0x08000000
    WS_POPUP = 0x80000000
    SW_HIDE = 0
    SW_SHOWNOACTIVATE = 4
    ULW_ALPHA = 2
    AC_SRC_OVER = 0
    AC_SRC_ALPHA = 1
    WDA_EXCLUDEFROMCAPTURE = 0x00000011

    def __init__(self, x: int, y: int, width: int, height: int) -> None:
        self.x, self.y, self.w, self.h = int(x), int(y), int(width), int(height)
        self._hinst = kernel32.GetModuleHandleW(None)
        self._class_name = f"MapleReactOverlay_{id(self)}"
        self._wndproc = WNDPROC(self._on_message)
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.style = 0x0003
        wc.lpfnWndProc = self._wndproc
        wc.hInstance = self._hinst
        wc.hCursor = user32.LoadCursorW(None, ctypes.c_void_p(32512))
        wc.lpszClassName = self._class_name
        if not user32.RegisterClassExW(ctypes.byref(wc)):
            raise OSError(f"RegisterClassExW 失败: {ctypes.WinError(ctypes.get_last_error())}")
        ex_style = self.WS_EX_TOPMOST | self.WS_EX_TRANSPARENT | self.WS_EX_TOOLWINDOW | self.WS_EX_LAYERED | self.WS_EX_NOACTIVATE
        self.hwnd = user32.CreateWindowExW(ex_style, self._class_name, "MapleReactOverlay", self.WS_POPUP,
                                           self.x, self.y, self.w, self.h, None, None, self._hinst, None)
        if not self.hwnd:
            raise OSError(f"CreateWindowExW 失败: {ctypes.WinError(ctypes.get_last_error())}")
        # 关键：让叠加层本身不被桌面复制 API 抓取，dxcam 抓到的仍是干净的游戏画面
        self.capture_excluded = bool(user32.SetWindowDisplayAffinity(self.hwnd, self.WDA_EXCLUDEFROMCAPTURE))

        # 建立与窗口同尺寸的 32 位 BGRA 顶层 DIB（alpha 通道做逐像素透明）
        self._screen_dc = user32.GetDC(None)
        self._mem_dc = gdi32.CreateCompatibleDC(self._screen_dc)
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = self.w
        bmi.bmiHeader.biHeight = -self.h          # 负数 = 自上而下，和 numpy 行顺序一致
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0            # BI_RGB
        self._bits = ctypes.c_void_p()
        self._bitmap = gdi32.CreateDIBSection(self._mem_dc, ctypes.byref(bmi), 0, ctypes.byref(self._bits), None, 0)
        if not self._bitmap:
            raise OSError(f"CreateDIBSection 失败: {ctypes.WinError(ctypes.get_last_error())}")
        self._old_bitmap = gdi32.SelectObject(self._mem_dc, self._bitmap)
        self._visible = True
        user32.ShowWindow(self.hwnd, self.SW_SHOWNOACTIVATE)

    def _on_message(self, hwnd, msg, wparam, lparam):
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def update(self, bgra: np.ndarray) -> None:
        """把一帧 BGRA（未预乘、透明像素全 0，不透明像素 alpha=255）推到桌面。"""
        layer = np.ascontiguousarray(bgra)
        if layer.shape != (self.h, self.w, 4) or layer.dtype != np.uint8:
            raise ValueError(f"叠加层图像须为 ({self.h},{self.w},4) uint8 BGRA")
        ctypes.memmove(self._bits.value, layer.ctypes.data, layer.nbytes)
        blend = BLENDFUNCTION(self.AC_SRC_OVER, 0, 255, self.AC_SRC_ALPHA)
        dst = wintypes.POINT(self.x, self.y)
        size = wintypes.SIZE(self.w, self.h)
        src = wintypes.POINT(0, 0)
        if not user32.UpdateLayeredWindow(self.hwnd, self._screen_dc, ctypes.byref(dst), ctypes.byref(size),
                                          self._mem_dc, ctypes.byref(src), 0, ctypes.byref(blend), self.ULW_ALPHA):
            raise OSError(f"UpdateLayeredWindow 失败: {ctypes.WinError(ctypes.get_last_error())}")

    def hide(self) -> None:
        if self._visible:
            user32.ShowWindow(self.hwnd, self.SW_HIDE)
            self._visible = False

    def show(self) -> None:
        if not self._visible:
            user32.ShowWindow(self.hwnd, self.SW_SHOWNOACTIVATE)
            self._visible = True

    def close(self) -> None:
        try:
            user32.DestroyWindow(self.hwnd)
        except Exception:
            pass
        try:
            if self._old_bitmap:
                gdi32.SelectObject(self._mem_dc, self._old_bitmap)
            if self._bitmap:
                gdi32.DeleteObject(self._bitmap)
            if self._mem_dc:
                gdi32.DeleteDC(self._mem_dc)
            if self._screen_dc:
                user32.ReleaseDC(None, self._screen_dc)
            user32.UnregisterClassW(self._class_name, self._hinst)
        except Exception:
            pass
