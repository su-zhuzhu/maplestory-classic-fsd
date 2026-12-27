# -*- coding: utf-8 -*-
"""scripts/live_map_preview.py —— 录制时只读实时地图窗口（独立子进程）。

数据边界由 MapRecordingWriter.baseline_bytes 给出：
  * [0, baseline_bytes)：录制开始前已有记录 -> 只推断并绘制粗实线平台/绳（蓝色）；历史原始黄点轨迹不上屏。
  * [baseline_bytes, EOF)：本次追加记录 -> 只拿新增帧推断，平台/绳画虚线（洋红）；本次普通原始黄点画小灰圆点，
    最新当前点画大黄点+粗白外环。同来源平台与绳同色，绳线宽额外 +1px 单独强调。
推断直接复用 build_map.parse_recording_lines + infer_map，与离线自学习地图同一算法；本模块不写任何地图/学习文件。
性能：新行增量 parse；本次补录几何只对最近 geometry_window_frames 帧(默认1500)滑动窗口推断，轨迹/当前点仍全量实时累计，
避免长录时每次刷新全量重算导致预览滞后数秒；最终完整地图仍由离线 build_map 全量生成。
父进程只调用 launch_live_map_preview(...)，导入时不创建 Tk；绘图只在子进程 main() 中进行。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import time

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from logger import get_logger

log = get_logger("live_map")

DEFAULT_INTERVAL_SEC = 0.5
DEFAULT_GEOMETRY_WINDOW_FRAMES = 1500   # 本次补录几何推断的最近滑动窗口(约60s@25Hz)；避免累计帧越多 infer_map 越慢导致预览滞后
WINDOW_GEOMETRY = "480x320"
MIN_WINDOW_SIZE = (480, 320)
# 画布配色：颜色只分新旧来源（蓝=已有几何、洋红=本次补录几何）；同来源平台与绳同色，绳用更粗线宽单独强调。
# 原始轨迹只画本次会话：普通历史帧=小灰点；最新当前位置=大黄点+粗白外环。录制前的旧轨迹圆点不显示。
BG = "#0b1220"
SURFACE = "#111c31"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
BASELINE_COLOR = "#4DA3FF"
NEW_COLOR = "#F472B6"
TRAIL_DOT_COLOR = "#7B8494"
CURRENT_DOT_COLOR = "#FFD60A"
CURRENT_RING_COLOR = "#FFFFFF"
BASELINE_LINE_WIDTH = 4.0
NEW_LINE_WIDTH = 3.0
ROPE_EXTRA_WIDTH = 1.0
NEW_DASH = (10, 6)
TRAIL_DOT_RADIUS = 1.5
CURRENT_DOT_RADIUS = 7.0
CURRENT_RING_WIDTH = 3.0


@dataclass
class LiveMapPreviewHandle:
    proc: object | None = None
    error: str = ""

    @property
    def started(self) -> bool:
        return self.proc is not None

    def stop(self) -> None:
        """幂等关闭子进程；已退出或启动失败都安全。"""
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
        except Exception:
            pass
        finally:
            self.proc = None


def launch_live_map_preview(recording_path: str | Path, baseline_bytes: int, map_name: str, *,
                            parent_pid: int | None = None, interval_sec: float = DEFAULT_INTERVAL_SEC,
                            geometry_window_frames: int = DEFAULT_GEOMETRY_WINDOW_FRAMES,
                            python_executable: str | None = None) -> LiveMapPreviewHandle:
    """由录制父进程启动独立只读预览子进程；失败不抛异常，返回 error 供调用方告警。"""
    try:
        n = int(baseline_bytes)
        if n < 0 or isinstance(baseline_bytes, bool):
            raise ValueError(f"baseline_bytes 必须是非负整数，实际 {baseline_bytes!r}")
        interval = float(interval_sec)
        if interval <= 0:
            raise ValueError(f"interval_sec 必须 >0，实际 {interval_sec!r}")
        pid = int(os.getpid() if parent_pid is None else parent_pid)
        cmd = [
            str(sys.executable if python_executable is None else python_executable),
            str(SCRIPTS_DIR / "live_map_preview.py"),
            "--recording", str(Path(recording_path).resolve()),
            "--baseline-bytes", str(n),
            "--name", str(map_name),
            "--parent-pid", str(pid),
            "--interval", str(interval),
            "--geometry-window", str(int(geometry_window_frames)),
        ]
        kwargs: dict = {"cwd": str(PROJECT_ROOT), "stdin": subprocess.DEVNULL}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(cmd, **kwargs)
        return LiveMapPreviewHandle(proc=proc)
    except Exception as exc:
        return LiveMapPreviewHandle(proc=None, error=f"{type(exc).__name__}: {exc}")


class RecordingTail:
    """按字节边界读取追加 JSONL，只交付完整换行结尾的行（半行留到下一拍）。"""

    def __init__(self, path: str | Path, baseline_bytes: int) -> None:
        self.path = Path(path)
        self.offset = int(baseline_bytes)
        self._pending = b""

    def read_complete_lines(self) -> list[str]:
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.offset)
                chunk = fh.read()
        except FileNotFoundError:
            return []
        except OSError:
            raise
        if not chunk:
            return []
        self.offset += len(chunk)
        data = self._pending + chunk
        cut = data.rfind(b"\n")
        if cut < 0:
            self._pending = data
            return []
        complete = data[:cut + 1]
        self._pending = data[cut + 1:]
        return complete.decode("utf-8", errors="replace").splitlines()


@dataclass(frozen=True)
class PreviewSnapshot:
    map_name: str
    baseline_platforms: tuple = ()
    baseline_ropes: tuple = ()
    baseline_points: tuple = ()
    new_platforms: tuple = ()
    new_ropes: tuple = ()
    new_points: tuple = ()
    new_lines: int = 0
    new_frames: int = 0
    new_t_range: tuple[float, float] | None = None
    geometry_frames: int = 0          # 本次几何推断实际使用的最近窗口帧数


class LiveMapModel:
    """只读跟踪一个录制文件；基线固定，本次新帧增量解析+最近窗口推断几何。

    性能修复（2026-12-27）：旧实现每次 poll 都把本次追加的全部帧重新 parse+infer_map，累计数分钟/上万帧后单次推断可达数秒，
    Tk 主线程被阻塞导致预览越来越滞后。现在：
      * 尾文件只增量 parse 新到完整行并累计 raw_points/计数，O(新增)；
      * 几何推断只取最近 `geometry_window_frames` 帧滑动窗口(默认1500帧, 实测约27ms)，单次刷新耗时与录制时长基本无关；
      * 灰点轨迹/当前黄点仍是本次会话全量实时更新；洋红补录几何是最近窗口的局部推断，最终整图仍由离线 build_map 对全量录制生成。
    """

    def __init__(self, path: str | Path, baseline_bytes: int, map_name: str, *, build_config=None,
                 geometry_window_frames: int = DEFAULT_GEOMETRY_WINDOW_FRAMES) -> None:
        self.path = Path(path)
        self.baseline_bytes = int(baseline_bytes)
        self.map_name = str(map_name)
        self.build_config = build_config
        self.geometry_window_frames = max(1, int(geometry_window_frames))
        self.tail: RecordingTail | None = None
        self._snapshot = PreviewSnapshot(map_name=self.map_name)
        self.new_lines: list[str] = []
        self._new_line_count = 0
        self._new_points: list[tuple[float, float]] = []
        self._frame_buffer: list = []
        self._last_phys_line: str | None = None
        self._new_frames_total = 0
        self._first_t: float | None = None
        self._last_t: float | None = None
        self.last_infer_ms: float = 0.0
        self.last_poll_ms: float = 0.0

    def _infer(self, frames):
        import build_map as bm
        cfg = self.build_config if self.build_config is not None else bm.BuildConfig()
        return bm.infer_map(frames, cfg)

    def load_baseline(self) -> None:
        import build_map as bm
        data = b""
        if self.baseline_bytes > 0:
            with open(self.path, "rb") as fh:
                data = fh.read(self.baseline_bytes)
            if len(data) != self.baseline_bytes:
                raise ValueError(f"基线字节不足：需要 {self.baseline_bytes}，实际 {len(data)} ({self.path})")
        text = data.decode("utf-8", errors="replace")
        frames, _stats, raw_points = bm.parse_recording_lines(text.splitlines())
        platforms, ropes, _info = self._infer(frames)
        self.tail = RecordingTail(self.path, self.baseline_bytes)
        phys_lines = [ln for ln in text.splitlines() if ln.strip()]
        self._last_phys_line = phys_lines[-1] if phys_lines else None
        self._snapshot = PreviewSnapshot(
            map_name=self.map_name, baseline_platforms=tuple(platforms), baseline_ropes=tuple(ropes),
            baseline_points=tuple(raw_points),
        )

    def poll(self) -> bool:
        if self.tail is None:
            raise RuntimeError("load_baseline() 尚未调用")
        import build_map as bm
        t_poll = time.perf_counter()
        lines = self.tail.read_complete_lines()
        clean_lines = [ln for ln in lines if ln.strip()]
        if not clean_lines:
            return False
        self.new_lines.extend(lines)
        # 增量解析：把上一物理行作为上下文一起传入，使首行带 idle_skipped 时也能正确展开；解析后丢掉该上下文帧。
        had_ctx = self._last_phys_line is not None
        parse_lines = ([self._last_phys_line] if had_ctx else []) + clean_lines
        frames, _stats, raw_points = bm.parse_recording_lines(parse_lines)
        if had_ctx and frames:
            frames = frames[1:]
        if had_ctx and raw_points:
            raw_points = raw_points[1:]          # 去掉上一行上下文对应的原始点
        self._last_phys_line = clean_lines[-1]
        self._new_line_count += len(clean_lines)
        self._new_points.extend(raw_points)
        if frames:
            self._frame_buffer.extend(frames)
            # 只保留最近窗口，内存与推断耗时均有上界
            if len(self._frame_buffer) > self.geometry_window_frames:
                del self._frame_buffer[:-self.geometry_window_frames]
            self._new_frames_total += len(frames)
            t0, t1 = float(frames[0].t), float(frames[-1].t)
            self._first_t = t0 if self._first_t is None else min(self._first_t, t0)
            self._last_t = t1 if self._last_t is None else max(self._last_t, t1)
        t_inf = time.perf_counter()
        platforms, ropes, _info = self._infer(self._frame_buffer)
        self.last_infer_ms = (time.perf_counter() - t_inf) * 1000.0
        old = self._snapshot
        self._snapshot = PreviewSnapshot(
            map_name=self.map_name, baseline_platforms=old.baseline_platforms, baseline_ropes=old.baseline_ropes,
            baseline_points=old.baseline_points, new_platforms=tuple(platforms), new_ropes=tuple(ropes),
            new_points=tuple(self._new_points), new_lines=int(self._new_line_count), new_frames=int(self._new_frames_total),
            new_t_range=(float(self._first_t), float(self._last_t)) if self._first_t is not None and self._last_t is not None else None,
            geometry_frames=len(self._frame_buffer),
        )
        self.last_poll_ms = (time.perf_counter() - t_poll) * 1000.0
        return True

    def snapshot(self) -> PreviewSnapshot:
        return self._snapshot


def platform_points(platform: dict) -> tuple[tuple[float, float], ...]:
    raw = platform.get("points")
    if raw:
        pts = tuple((float(p[0]), float(p[1])) for p in raw)
        if len(pts) >= 2:
            return pts
    x1, x2, y = float(platform["x1"]), float(platform["x2"]), float(platform["y"])
    return ((x1, y), (x2, y))


def rope_segment(rope: dict) -> tuple[tuple[float, float], tuple[float, float]] | None:
    try:
        x = float(rope.get("x", rope.get("mx")))
        top = float(rope.get("top_y", rope.get("y_top")))
        bottom = float(rope.get("bottom_y", rope.get("y_bottom")))
    except (TypeError, ValueError):
        return None
    return (x, top), (x, bottom)


@dataclass(frozen=True)
class ViewTransform:
    scale: float
    tx: float
    ty: float

    def apply(self, x: float, y: float) -> tuple[float, float]:
        return (float(x) * self.scale + self.tx, float(y) * self.scale + self.ty)


def fit_view(snapshot: PreviewSnapshot, width: float, height: float, *, padding: float = 38.0, min_span: float = 8.0) -> ViewTransform:
    xs: list[float] = []
    ys: list[float] = []
    for plt in tuple(snapshot.baseline_platforms) + tuple(snapshot.new_platforms):
        for x, y in platform_points(plt):
            xs.append(x); ys.append(y)
    for rope in tuple(snapshot.baseline_ropes) + tuple(snapshot.new_ropes):
        seg = rope_segment(rope)
        if seg is not None:
            for x, y in seg:
                xs.append(x); ys.append(y)
    for x, y in tuple(snapshot.new_points):
        xs.append(float(x)); ys.append(float(y))
    w, h = max(1.0, float(width)), max(1.0, float(height))
    if not xs or not ys:
        return ViewTransform(1.0, w / 2.0, h / 2.0)
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    dx, dy = max(max_x - min_x, float(min_span)), max(max_y - min_y, float(min_span))
    cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    min_x, min_y = cx - dx / 2.0, cy - dy / 2.0
    usable_w, usable_h = max(1.0, w - 2.0 * padding), max(1.0, h - 2.0 * padding)
    scale = max(1e-6, min(usable_w / dx, usable_h / dy))
    tx = (w - dx * scale) / 2.0 - min_x * scale
    ty = (h - dy * scale) / 2.0 - min_y * scale
    return ViewTransform(scale, tx, ty)


@dataclass(frozen=True)
class DotLayer:
    role: str
    color: str
    radius: float
    points: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class LineSpec:
    role: str
    color: str
    width: float
    dash: tuple[int, ...] | None
    points: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class RenderPlan:
    width: int
    height: int
    transform: ViewTransform
    dot_layers: tuple[DotLayer, ...]
    lines: tuple[LineSpec, ...]
    current: tuple[float, float] | None


def build_render_plan(snapshot: PreviewSnapshot, width: float, height: float, *, padding: float = 38.0) -> RenderPlan:
    """把快照投影为可测试图层：仅本次会话灰色原始点在最底，随后蓝实线旧几何、洋红虚线补录几何，最上当前黄点。"""
    vt = fit_view(snapshot, width, height, padding=padding)
    dots: list[DotLayer] = []
    if snapshot.new_points:
        dots.append(DotLayer("new_raw", TRAIL_DOT_COLOR, TRAIL_DOT_RADIUS,
                             tuple(vt.apply(x, y) for x, y in snapshot.new_points)))
    lines: list[LineSpec] = []
    for p in snapshot.baseline_platforms:
        lines.append(LineSpec("baseline_platform", BASELINE_COLOR, BASELINE_LINE_WIDTH, None,
                              tuple(vt.apply(x, y) for x, y in platform_points(p))))
    for r in snapshot.baseline_ropes:
        seg = rope_segment(r)
        if seg is not None:
            lines.append(LineSpec("baseline_rope", BASELINE_COLOR, BASELINE_LINE_WIDTH + ROPE_EXTRA_WIDTH, None,
                                  tuple(vt.apply(x, y) for x, y in seg)))
    for p in snapshot.new_platforms:
        lines.append(LineSpec("new_platform", NEW_COLOR, NEW_LINE_WIDTH, NEW_DASH,
                              tuple(vt.apply(x, y) for x, y in platform_points(p))))
    for r in snapshot.new_ropes:
        seg = rope_segment(r)
        if seg is not None:
            lines.append(LineSpec("new_rope", NEW_COLOR, NEW_LINE_WIDTH + ROPE_EXTRA_WIDTH, NEW_DASH,
                                  tuple(vt.apply(x, y) for x, y in seg)))
    current = vt.apply(*snapshot.new_points[-1]) if snapshot.new_points else None
    return RenderPlan(int(width), int(height), vt, tuple(dots), tuple(lines), current)


def status_text(snapshot: PreviewSnapshot) -> tuple[str, str]:
    """返回 (简短状态提示, 底部一行统计)；只保留录制进度需要的信息。"""
    if not snapshot.new_lines:
        hint = "等待补录…" if (snapshot.baseline_points or snapshot.baseline_platforms or snapshot.baseline_ropes) else "等待录制…"
    elif not snapshot.new_platforms and not snapshot.new_ropes:
        hint = "补录几何尚未成形（圆点=原始轨迹）"
    else:
        hint = ""
    win_txt = f"  ·  局部几何最近{snapshot.geometry_frames}帧" if snapshot.geometry_frames else ""
    stats = (f"基线 {len(snapshot.baseline_platforms)}台/{len(snapshot.baseline_ropes)}绳"
             f"  ·  本次 {snapshot.new_lines}行 {len(snapshot.new_platforms)}台/{len(snapshot.new_ropes)}绳/{len(snapshot.new_points)}点{win_txt}")
    return hint, stats


def parent_alive(pid: int | None) -> bool:
    if pid is None or int(pid) <= 0:
        return True
    pid = int(pid)
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            SYNCHRONIZE, WAIT_TIMEOUT = 0x00100000, 0x00000102
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.WaitForSingleObject.restype = wintypes.DWORD
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            h = k32.OpenProcess(SYNCHRONIZE, False, pid)
            if not h:
                return False
            try:
                return k32.WaitForSingleObject(h, 0) == WAIT_TIMEOUT
            finally:
                k32.CloseHandle(h)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class LiveMapWindow:
    """只读 Tk 窗口：离屏批量栅格画原始圆点，Canvas 画推断折线并叠当前点。"""

    def __init__(self, root, model: LiveMapModel, *, parent_pid: int | None = None, interval_sec: float = DEFAULT_INTERVAL_SEC) -> None:
        import tkinter as tk
        self.tk = tk
        self.root = root
        self.model = model
        self.parent_pid = parent_pid
        self.interval_ms = max(50, int(float(interval_sec) * 1000))
        self.closing = False
        self._photo = None
        root.title(f"实时地图 · {model.map_name}")
        root.geometry(WINDOW_GEOMETRY)
        root.minsize(*MIN_WINDOW_SIZE)
        root.configure(bg=SURFACE)
        top = tk.Frame(root, bg=SURFACE)
        top.pack(fill="x")
        tk.Label(top, text=f"实时地图 · {model.map_name}", bg=SURFACE, fg=TEXT,
                 font=("Microsoft YaHei UI", 11, "bold")).pack(side="left", padx=8, pady=4)
        tk.Label(top, text="蓝=已有 · 洋红=补录 · 灰点=轨迹 · 黄点=当前", bg=SURFACE, fg=MUTED,
                 font=("Microsoft YaHei UI", 8)).pack(side="right", padx=8)
        self.status_var = tk.StringVar(value="加载基线…")
        self.canvas = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=6, pady=3)
        tk.Label(root, textvariable=self.status_var, bg=SURFACE, fg=MUTED, anchor="w",
                 font=("Microsoft YaHei UI", 8)).pack(fill="x", padx=8, pady=(1, 4))
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        root.protocol("WM_DELETE_WINDOW", self.close)

    def close(self) -> None:
        self.closing = True
        try:
            self.root.destroy()
        except Exception:
            pass

    def redraw(self) -> None:
        try:
            w = max(2, int(self.canvas.winfo_width()))
            h = max(2, int(self.canvas.winfo_height()))
            snap = self.model.snapshot()
            plan = build_render_plan(snap, w, h)
            from PIL import Image, ImageDraw, ImageTk
            image = Image.new("RGB", (w, h), BG)
            draw = ImageDraw.Draw(image)
            for layer in plan.dot_layers:
                r = float(layer.radius)
                for x, y in layer.points:
                    draw.ellipse((x - r, y - r, x + r, y + r), fill=layer.color)
            photo = ImageTk.PhotoImage(image)
            self._photo = photo
            cv = self.canvas
            cv.delete("all")
            cv.create_image(0, 0, image=photo, anchor="nw")
            for line in plan.lines:
                flat = [v for pt in line.points for v in pt]
                opts = {"fill": line.color, "width": line.width, "capstyle": self.tk.ROUND, "joinstyle": self.tk.ROUND}
                if line.dash is not None:
                    opts["dash"] = tuple(int(v) for v in line.dash)
                cv.create_line(*flat, **opts)
            if plan.current is not None:
                x, y = plan.current
                r = float(CURRENT_DOT_RADIUS)
                cv.create_oval(x - r, y - r, x + r, y + r, fill=CURRENT_DOT_COLOR,
                               outline=CURRENT_RING_COLOR, width=int(CURRENT_RING_WIDTH))
            hint, stats = status_text(snap)
            self.status_var.set((hint + " · " if hint else "") + stats)
        except Exception as exc:
            try:
                self.status_var.set(f"刷新失败（录制继续）：{type(exc).__name__}: {exc}")
            except Exception:
                pass

    def _tick(self) -> None:
        if self.closing:
            return
        if not parent_alive(self.parent_pid):
            self.close()
            return
        try:
            if self.model.poll():
                self.redraw()
        except Exception as exc:
            try:
                self.status_var.set(f"读取失败，稍后重试（录制继续）：{type(exc).__name__}: {exc}")
            except Exception:
                pass
        if not self.closing:
            try:
                self.root.after(self.interval_ms, self._tick)
            except Exception:
                pass

    def run(self) -> int:
        self.root.update_idletasks()
        self.redraw()
        try:
            self.model.load_baseline()
        except Exception as exc:
            self.status_var.set(f"基线加载失败（仍可预览补录）：{type(exc).__name__}: {exc}")
            # 即使基线损坏，也允许后续追加数据尝试刷新。
            self.model.tail = RecordingTail(self.model.path, self.model.baseline_bytes)
        self.redraw()
        self.root.after(self.interval_ms, self._tick)
        self.root.mainloop()
        return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="录制时只读实时地图子进程（复用 build_map 推断；不抓屏/不发键/不写地图）")
    p.add_argument("--recording", required=True)
    p.add_argument("--baseline-bytes", type=int, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--parent-pid", type=int, default=None)
    p.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_SEC)
    p.add_argument("--geometry-window", type=int, default=DEFAULT_GEOMETRY_WINDOW_FRAMES)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    import tkinter as tk
    try:
        root = tk.Tk()
    except Exception as exc:
        log.error(f"无法打开 Tk 窗口：{type(exc).__name__}: {exc}")
        return 2
    model = LiveMapModel(args.recording, args.baseline_bytes, args.name, geometry_window_frames=args.geometry_window)
    return LiveMapWindow(root, model, parent_pid=args.parent_pid, interval_sec=args.interval).run()


if __name__ == "__main__":
    sys.exit(main())
