# -*- coding: utf-8 -*-
"""screen_capture.py —— 新栈窗口客户区抓屏：dxcam 优先、mss 兜底，只负责“看”，不发键。

从旧版感知层中独立出的 ScreenCapturer（行为不变）；不再带入旧 YOLO/追踪/小地图逻辑。
main.py / debug.py 用精确标题自行设置 _hwnd；直接单独使用本类时会按标题包含关键字查找。
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import time

import mss
import numpy as np

import config as cfg
from logger import get_logger

log = get_logger("vision")


class ScreenCapturer:
    """用 Win32 API 定位游戏窗口客户区，再以显示器真实像素抓图。

    CAPTURE_BACKEND:
      - auto：优先 dxcam（DXGI Desktop Duplication），失败自动退回 mss；
      - dxcam：强制 Direct3D 抓屏；
      - mss：传统 GDI BitBlt 兜底。
    """

    def __init__(self) -> None:
        self._enable_dpi_awareness()
        self._user32 = ctypes.windll.user32
        self._hwnd: int | None = None
        self._dxcam = None
        self._sct = None
        self._last_dx_frame: np.ndarray | None = None

        preferred = str(cfg.CAPTURE_BACKEND).lower()
        if preferred not in ("auto", "dxcam", "mss"):
            raise RuntimeError(f"config.CAPTURE_BACKEND={cfg.CAPTURE_BACKEND!r} 无效，只能是 'auto' / 'dxcam' / 'mss'。")

        if preferred in ("auto", "dxcam"):
            try:
                import dxcam  # 延迟导入：没装 dxcam 时 auto 仍可退回 mss
                self._dxcam = dxcam.create(output_idx=int(cfg.CAPTURE_OUTPUT_INDEX), output_color="BGR")
                if self._dxcam is None:
                    raise RuntimeError("dxcam.create() 返回空，可能没有可用的显示输出")
                self.backend_name = "dxcam"
            except Exception as exc:
                self._dxcam = None
                if preferred == "dxcam":
                    raise RuntimeError(
                        "已强制使用 dxcam，但初始化失败。\n"
                        f"  原始错误：{type(exc).__name__}: {exc}\n"
                        "  请执行 .venv\\Scripts\\python.exe -m pip install dxcam，或把 config.CAPTURE_BACKEND 改成 \"mss\"。"
                    ) from exc
                log.warn(f"dxcam 不可用（{type(exc).__name__}: {exc}），自动退回较慢的 mss 抓屏。")
        if self._dxcam is None:
            self._sct = mss.MSS()
            self.backend_name = "mss"
        log.info(f"屏幕采集后端          : {self.backend_name}")

    @staticmethod
    def _enable_dpi_awareness() -> None:
        """告诉 Windows：我们要的是物理像素，不要系统缩放后的虚坐标。"""
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

    def _find_game_window(self) -> int:
        keyword = cfg.WINDOW_TITLE_KEYWORD
        found: list[int] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _callback(hwnd, _lparam):
            if self._user32.IsWindowVisible(hwnd):
                length = self._user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    self._user32.GetWindowTextW(hwnd, buf, length + 1)
                    if keyword in buf.value:
                        found.append(hwnd)
            return True

        self._user32.EnumWindows(_callback, 0)
        if not found:
            raise RuntimeError(
                f"没有找到标题包含“{keyword}”的游戏窗口。\n"
                f"  请先启动游戏并保持窗口可见；若游戏标题变了，请修改 config.py 的 WINDOW_TITLE_KEYWORD。"
            )
        return int(found[0])

    def locate_client(self) -> dict:
        """返回 mss 需要的抓图区域（客户区在屏幕上的绝对坐标 + 宽高）。"""
        if self._hwnd is None or not self._user32.IsWindow(self._hwnd):
            self._hwnd = self._find_game_window()
        if self._user32.IsIconic(self._hwnd):
            raise RuntimeError("游戏窗口被最小化了，请还原到屏幕上再运行。")

        rect = wintypes.RECT()
        if not self._user32.GetClientRect(self._hwnd, ctypes.byref(rect)):
            raise RuntimeError("读取游戏窗口客户区尺寸失败（窗口可能刚刚关闭）。")
        origin = wintypes.POINT(0, 0)
        self._user32.ClientToScreen(self._hwnd, ctypes.byref(origin))
        width, height = int(rect.right - rect.left), int(rect.bottom - rect.top)

        expected = tuple(cfg.EXPECTED_CLIENT_SIZE)
        if (width, height) != expected:
            raise RuntimeError(
                f"游戏客户区尺寸是 {width}x{height}，但 config 的 ROI 是按 {expected[0]}x{expected[1]} 标定的。\n"
                "  请把游戏窗口恢复到标定尺寸/缩放（不要最大化或拉伸），否则像素坐标会错位。"
            )
        return {"left": int(origin.x), "top": int(origin.y), "width": width, "height": height}

    def _wait_for_game_foreground(self) -> None:
        """确认游戏窗口在最前面；不在则短暂等待用户切回，超时报可读错误。"""
        if not cfg.CAPTURE_REQUIRE_FOREGROUND:
            return
        if int(self._user32.GetForegroundWindow()) == int(self._hwnd):
            return
        wait_sec = float(cfg.CAPTURE_FOCUS_WAIT_SEC)
        log.info(f"游戏窗口当前不在最前面，桌面抓屏会被其他窗口挡住。请点击游戏窗口切回（最多等待 {wait_sec:.0f} 秒）...")
        deadline = time.perf_counter() + wait_sec
        while time.perf_counter() < deadline:
            time.sleep(0.05)
            if int(self._user32.GetForegroundWindow()) == int(self._hwnd):
                log.info("游戏窗口已回到最前面，继续。")
                return
        raise RuntimeError(
            "游戏窗口不在最前面，无法可靠截屏（桌面抓屏只能看到最上层窗口）。\n"
            "  请点击游戏窗口让它显示在最前面后重新运行；若确实要抓被遮挡的窗口，可把 config.CAPTURE_REQUIRE_FOREGROUND 改成 False（不推荐）。"
        )

    def grab(self) -> np.ndarray:
        """抓一帧，返回 BGR 三通道 uint8 数组，形状 (768, 1366, 3)。"""
        region = self.locate_client()
        self._wait_for_game_foreground()
        if self._dxcam is not None:
            # dxcam 用 (左, 上, 右, 下) 的屏幕绝对像素坐标；只取“上一次 grab 之后新出现”的画面
            dx_region = (region["left"], region["top"], region["left"] + region["width"], region["top"] + region["height"])
            frame = self._dxcam.grab(region=dx_region)
            deadline = time.perf_counter() + float(cfg.CAPTURE_FRAME_TIMEOUT_SEC)
            while frame is None and time.perf_counter() < deadline:
                time.sleep(float(cfg.CAPTURE_POLL_SEC))
                frame = self._dxcam.grab(region=dx_region)
            if frame is None:
                if self._last_dx_frame is not None:
                    return self._last_dx_frame  # 画面长时间静止：沿用上一帧，避免死等
                raise RuntimeError(
                    "dxcam 在限定时间内没有拿到任何新画面。请确认游戏窗口可见且没有被最小化；\n"
                    "  也可以把 config.CAPTURE_BACKEND 改成 \"mss\" 作为兼容兜底。"
                )
            self._last_dx_frame = frame
            return frame

        # mss 兜底：返回 BGRA，前三个通道正好是 OpenCV 要的 BGR；copy 成连续内存
        raw = self._sct.grab(region)
        return np.ascontiguousarray(np.asarray(raw)[:, :, :3])

    def close(self) -> None:
        if self._dxcam is not None:
            try:
                self._dxcam.release()
            except Exception:
                pass
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
