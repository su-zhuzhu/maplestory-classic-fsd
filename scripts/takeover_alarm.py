# -*- coding: utf-8 -*-
"""takeover_alarm.py —— 人工接管循环鸣笛（本机 ffplay 直接播放 assets/sound1.mp3，不发送任何按键）。

行为：
  * start() 非阻塞启动 ffplay：-nodisp -autoexit -loop 0 循环播放指定 MP3，stdout/stderr 丢弃，不依赖游戏焦点。
  * wait_for_acknowledgement()：阻塞等待人工确认。F12 使用 GetAsyncKeyState 全局轮询（先见松开后才认新按下，防误确认）；
    控制台回车通过 msvcrt 读取（仅当提权控制台有焦点时有效）。Ctrl+C 以 KeyboardInterrupt 退出等待，由调用方 stop()。
  * stop()：terminate → 有限等待 → 必要时 kill；可重复调用，不遗留播放子进程。
  * 构造时预检音频与 ffplay 存在，缺失明确抛 ValueError，调用方据此拒绝无保护启动。
测试可注入 popen/按键轮询/睡眠函数，不会真的发声或等待。
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import os
from pathlib import Path
import shutil
import subprocess
import time


VK_F12 = 0x7B


def _default_f12_pressed() -> bool:
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short
        return bool(int(user32.GetAsyncKeyState(VK_F12)) & 0x8000)
    except Exception:
        return False


def _default_console_enter() -> bool:
    """控制台有焦点并且排队按下了回车 -> True；其他键吃掉忽略，Ctrl+C 抛 KeyboardInterrupt。"""
    try:
        import msvcrt
    except Exception:
        return False
    hit = False
    while msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch in ("\r", "\n"):
            hit = True
    return hit


def resolve_ffplay_path(configured: str | os.PathLike | None = None) -> str | None:
    candidates: list[str] = []
    if configured:
        candidates.append(os.fspath(configured))
    found = shutil.which("ffplay")
    if found:
        candidates.append(found)
    candidates.append(r"C:\Program Files\ffmpeg\bin\ffplay.exe")
    for cand in candidates:
        try:
            if cand and Path(cand).is_file():
                return str(Path(cand))
        except OSError:
            continue
    return None


class TakeoverAlarm:
    def __init__(self, audio_path: str | os.PathLike | None = None, ffplay_path: str | os.PathLike | None = None,
                 *, volume: int = 100, ack_poll_sec: float = 0.03,
                 popen=None, sleep_fn=time.sleep, monotonic_fn=time.monotonic) -> None:
        if audio_path is None:
            import config as root_cfg
            audio_path = root_cfg.TAKEOVER_ALARM_AUDIO
        self.audio_path = Path(audio_path)
        if not self.audio_path.is_file() or self.audio_path.stat().st_size <= 0:
            raise ValueError(f"接管鸣笛音频缺失或为空：{self.audio_path}")
        resolved = resolve_ffplay_path(ffplay_path)
        if resolved is None:
            raise ValueError(f"找不到 ffplay，无法保证接管鸣笛：configured={ffplay_path!r}")
        self.ffplay_path = resolved
        vol = int(volume)
        if isinstance(volume, bool) or not (0 <= vol <= 100):
            raise ValueError(f"鸣笛音量必须在0..100，实际 {volume!r}")
        self.volume = vol
        poll = float(ack_poll_sec)
        if not math.isfinite(poll) or poll <= 0.0:
            raise ValueError("ack_poll_sec 必须>0")
        self.ack_poll_sec = poll
        self._popen = popen if popen is not None else subprocess.Popen
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._proc = None
        self.starts = 0
        self.stops = 0

    @property
    def command(self) -> list[str]:
        return [self.ffplay_path, "-hide_banner", "-loglevel", "error", "-nodisp", "-autoexit", "-loop", "0",
                "-volume", str(self.volume), str(self.audio_path)]

    @property
    def playing(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self):
        """启动循环播放并立即返回；ffplay 启动失败抛 RuntimeError，由调用方记录并仍保持停机。"""
        if self.playing:
            return self._proc
        try:
            self._proc = self._popen(self.command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        except Exception as exc:
            self._proc = None
            raise RuntimeError(f"ffplay 鸣笛启动失败：{type(exc).__name__}: {exc}") from exc
        self.starts += 1
        return self._proc

    def stop(self) -> None:
        """停止循环鸣笛：正常 terminate，2秒不退则 kill。重复调用无副作用。"""
        proc, self._proc = self._proc, None
        if proc is None:
            return
        self.stops += 1
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
        except Exception:
            try:
                if proc.poll() is None:
                    proc.kill()
            except Exception:
                pass

    def wait_for_acknowledgement(self, *, f12_poll=None, console_poll=None, sleep_fn=None) -> str:
        """阻塞直到人工确认，返回 'f12' 或 'enter'。F12必须有一次观察到松开后才接受后续按下。"""
        f12_poll = f12_poll if f12_poll is not None else _default_f12_pressed
        console_poll = console_poll if console_poll is not None else _default_console_enter
        sleep_fn = sleep_fn if sleep_fn is not None else self._sleep
        armed = False
        while True:
            if bool(f12_poll()):
                if armed:
                    return "f12"
            else:
                armed = True
            if bool(console_poll()):
                return "enter"
            sleep_fn(self.ack_poll_sec)


__all__ = ["TakeoverAlarm", "resolve_ffplay_path", "VK_F12"]
