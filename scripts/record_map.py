# -*- coding: utf-8 -*-
"""scripts/record_map.py —— 只读地图录制（不发送任何按键、不改 data/learned_*）。

每帧原样写入一行 JSONL（约 20~30Hz，默认 25Hz，不做滤波/猜测/补帧/丢帧）：
    {"t": 相对秒, "mx": 黄点x|null, "my": 黄点y|null, "ax": 名字牌锚点x|null, "ay": ...,
     "keys": ["up", "jump"]}；压缩过的下一行可多一个 "idle_skipped": N，表示此前略写了 N 个完全相同的空闲样本。

复用：ScreenCapturer(dxcam 优先) / ProgressiveNameplateAnchor / MinimapYellowDotProvider.detect_dot /
不加载任何视觉模型、不识别绳；只用玩家位置与按键轨迹，供 build_map 离线推断平台和走过的绳。键盘用 pynput 只读 Listener，不注入/不拦截按键。
空闲只降写盘：仍原频率抓帧/读键/读位置；keys 为空且四个坐标连续未变时，确认后降到 2~5Hz 写心跳，按键或任一坐标变化当拍恢复全速。
游戏窗口不在前台时暂停写盘（不采样），回到前台继续；Ctrl+C 保存并退出。默认 OCR 小地图左上角地图名，
直接输出 data/recordings/<map_name>.jsonl；同名文件**有则追加、无则新建**（不覆盖旧数据），追加段的时间 t
自动接在文件已有最大 t 之后（间隔 APPEND_TIME_GAP_SEC），保证 build_map 按 t 排序/分段不会把两次录制混在一起。
录制进程只读键盘钩子与提权游戏同权限才可靠，默认像 main.py 一样自动请求 UAC；--no-elevate 仅诊断用。
地图录制只由本脚本负责；debug.py 只做只读预览，不再录制地图、不监听键盘、不启动实时地图预览子进程。
录制开始后默认用 live_map_preview.py 启动一个只读实时地图子进程：录制前已有记录推断为蓝色粗实线；
本次追加记录单独推断为洋红虚线，并只画本次原始轨迹（普通点为小灰点，当前位置为大黄点+粗白外环）。
--no-live-map 可关闭；子进程只读 JSONL，不抓屏/不发键/不写地图。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import threading
import time

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (SCRIPTS_DIR, PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import config as cfg  # noqa: E402
import keyboard_executor as ke  # noqa: E402
from elevation import relaunch_elevated  # noqa: E402
from live_map_preview import LiveMapPreviewHandle, launch_live_map_preview  # noqa: E402
from minimap_name import MinimapNameReader, resolve_existing_map, sanitize_map_name  # noqa: E402
from navigator import MinimapYellowDotProvider  # noqa: E402
from logger import get_logger  # noqa: E402
from progressive_anchor import ProgressiveNameplateAnchor  # noqa: E402
from screen_capture import ScreenCapturer  # noqa: E402

log = get_logger("record")

KEY_ORDER = ("left", "right", "up", "down", "jump")
ANCHOR_VALID_SOURCES = ("nameplate", "last_pixel")
APPEND_TIME_GAP_SEC = 1.0     # 追加录制时新段首帧 t = 已有最大 t + 此间隔；> build_map 的 0.5s 连续段阈值


class KeyState:
    """pynput 只读键盘监听：只记录 left/right/up/down/jump 的按住状态，不做任何发送。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._down: set[str] = set()
        self._listener = None
        self._norm = None
        self.error: str | None = None

    def start(self) -> bool:
        try:
            from pynput import keyboard
        except Exception as exc:  # pragma: no cover - 依赖缺失时
            self.error = f"缺少 pynput（pip install pynput）：{type(exc).__name__}: {exc}"
            return False
        special = {
            keyboard.Key.left: "left", keyboard.Key.right: "right",
            keyboard.Key.up: "up", keyboard.Key.down: "down", keyboard.Key.space: "jump",
        }

        def norm(key):
            if key in special:
                return special[key]
            ch = getattr(key, "char", None)
            if ch == " ":
                return "jump"
            return None

        self._norm = norm

        def on_press(key):
            name = norm(key)
            if name is not None:
                with self._lock:
                    self._down.add(name)

        def on_release(key):
            name = norm(key)
            if name is not None:
                with self._lock:
                    self._down.discard(name)

        try:
            self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)  # suppress=False 只读旁听
            self._listener.daemon = True
            self._listener.start()
            return True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            return False

    def snapshot(self) -> list[str]:
        with self._lock:
            down = set(self._down)
        return [k for k in KEY_ORDER if k in down]

    def stop(self) -> None:
        listener = self._listener
        self._listener = None
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                pass
            try:
                listener.join(timeout=1.0)
            except Exception:
                pass


def build_record(t: float, dot, anchor_xy, keys: list[str], *, idle_skipped: int = 0) -> dict:
    """一行记录的唯一构造处：缺什么写 null/[]，不猜、不沿用旧值。idle_skipped 仅在已压缩空闲帧时写出。"""
    rec = {
        "t": float(t),
        "mx": None if dot is None else float(dot[0]),
        "my": None if dot is None else float(dot[1]),
        "ax": None if anchor_xy is None else float(anchor_xy[0]),
        "ay": None if anchor_xy is None else float(anchor_xy[1]),
        "keys": list(keys),
    }
    skipped = int(idle_skipped)
    if skipped < 0 or isinstance(idle_skipped, bool):
        raise ValueError("idle_skipped 必须是非负整数")
    if skipped:
        rec["idle_skipped"] = skipped
    return rec


class IdleWriteGate:
    """决定每拍是否落盘；不做抓帧/识别，不改样本内容。

    decide(now, dot, anchor_xy, keys) 返回 None=本拍不写（空闲略过），否则返回应写出的
    idle_skipped 计数（此前被略去的空闲样本数；0 表示未压缩）。坐标必须有效且四者与上一拍
    完全相同、keys 为空才算空闲；任何变化/按键当拍立即写并重置。确认样本数内全写，此后按
    idle_hz 写真实采样心跳。
    """

    def __init__(self, idle_hz: float = 4.0, *, confirm_samples: int = 2) -> None:
        hz = float(idle_hz)
        if not math.isfinite(hz) or hz <= 0.0:
            raise ValueError(f"idle_hz 必须是正有限数，实际 {idle_hz!r}")
        if isinstance(confirm_samples, bool) or int(confirm_samples) < 1:
            raise ValueError("confirm_samples 必须 >=1")
        self.idle_hz = hz
        self.confirm_samples = int(confirm_samples)
        self.interval = 1.0 / hz
        self.reset()

    def reset(self) -> None:
        self._prev_state = None
        self._streak = 0
        self._pending = 0
        self._last_write_at = None

    def _emit(self, now: float) -> int:
        skipped = self._pending
        self._pending = 0
        self._last_write_at = float(now)
        return skipped

    def decide(self, now: float, dot, anchor_xy, keys) -> int | None:
        now = float(now)
        if dot is not None:
            try:
                mx, my = float(dot[0]), float(dot[1])
                ax = None if anchor_xy is None else float(anchor_xy[0])
                ay = None if anchor_xy is None else float(anchor_xy[1])
                valid_dot = math.isfinite(mx) and math.isfinite(my)
                valid_anchor = (ax is None or math.isfinite(ax)) and (ay is None or math.isfinite(ay))
            except (TypeError, ValueError, IndexError):
                valid_dot = valid_anchor = False
                mx = my = ax = ay = None
            state = (mx, my, ax, ay)
        else:
            valid_dot = False
            state = None
        idle = valid_dot and valid_anchor and not keys
        if not idle:
            self._prev_state = None
            self._streak = 0
            return self._emit(now)
        if state == self._prev_state:
            self._streak += 1
        else:
            self._prev_state = state
            self._streak = 1
        if self._streak <= self.confirm_samples or self._last_write_at is None:
            return self._emit(now)
        if now - self._last_write_at + 1e-9 >= self.interval:
            return self._emit(now)
        self._pending += 1
        return None


def inspect_recording_file(path: str | Path | None) -> tuple[int, float | None]:
    """只读扫描已有 JSONL：返回 (有效记录行数, 最大有限 t)；文件不存在/空/无有效 t 返回 (0, None)。"""
    if path is None:
        return 0, None
    p = Path(path)
    if not p.is_file():
        return 0, None
    count = 0
    max_t: float | None = None
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                try:
                    t = float(obj.get("t"))
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(t):
                    continue
                count += 1
                max_t = t if max_t is None else max(max_t, t)
    except OSError:
        return 0, None
    return count, max_t


class MapRecordingWriter:
    """record_map JSONL 追加写入器：有文件则追加、无则新建，绝不覆盖已有历史。

    每行与 record_map.build_record 完全同构：t/mx/my/ax/ay/keys；没有视觉绳标注。
    构造时读取已有文件最大 t；本次会话传入的 elapsed（相对秒）会加 time_offset：
      * 新文件/空文件：time_offset=0；
      * 已有记录：time_offset=已有最大 t + gap_sec（默认 1.0s），新帧严格排在旧帧之后。
    写一行 flush 一行，进程异常退出最多只丢当前未写入帧，不破坏已落盘历史。
    """

    def __init__(self, path: str | Path, *, gap_sec: float = APPEND_TIME_GAP_SEC) -> None:
        gap = float(gap_sec)
        if not math.isfinite(gap) or gap < 0.0:
            raise ValueError(f"gap_sec 必须是非负有限数，实际 {gap_sec!r}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.existed = self.path.exists()
        self.existing_lines, self.previous_end_t = inspect_recording_file(self.path)
        self.time_offset = 0.0 if self.previous_end_t is None else float(self.previous_end_t) + gap
        self.lines_written = 0
        self.closed = False
        needs_newline = False
        if self.existed:
            try:
                if self.path.stat().st_size > 0:
                    with open(self.path, "rb") as raw:
                        raw.seek(-1, 2)
                        needs_newline = raw.read(1) != b"\n"
            except OSError:
                needs_newline = False
        # 文本追加模式 "a"：文件不存在时自动新建；存在时从末尾继续，不截断。
        self._fh = open(self.path, "a", encoding="utf-8", newline="\n")
        if needs_newline:
            self._fh.write("\n")
            self._fh.flush()
        # 实时预览的精确分界：本次第一条记录之前的全部字节（含为旧文件补的尾部换行）。
        try:
            self.baseline_bytes = int(self.path.stat().st_size)
        except OSError:
            self.baseline_bytes = 0

    @property
    def created(self) -> bool:
        return not self.existed

    def write(self, elapsed: float, dot, anchor_xy, keys, *, idle_skipped: int = 0) -> dict:
        if self.closed:
            raise ValueError("MapRecordingWriter 已关闭")
        elapsed = float(elapsed)
        if not math.isfinite(elapsed):
            raise ValueError(f"elapsed 必须是有限秒数，实际 {elapsed!r}")
        t = self.time_offset + max(0.0, elapsed)
        rec = build_record(t, dot, anchor_xy, list(keys or ()), idle_skipped=idle_skipped)
        self._fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._fh.flush()
        self.lines_written += 1
        return rec

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._fh.flush()
        finally:
            self._fh.close()

    def __enter__(self) -> "MapRecordingWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _safe_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", str(name).strip()).strip("._")
    return cleaned or "map"


def _find_game_hwnd(title: str) -> int:
    found = ke.find_visible_windows_exact_title(title)
    return found[0] if found else 0


def run_record(args) -> int:
    title = str(cfg.WINDOW_TITLE_KEYWORD)
    output_dir = Path(args.out_dir) if args.out_dir else (cfg.DATA_DIR / "recordings")
    output_dir.mkdir(parents=True, exist_ok=True)
    override_name = sanitize_map_name(getattr(args, "name", None))
    period = 1.0 / float(args.hz)

    hwnd = _find_game_hwnd(title)
    if not hwnd:
        log.error(f"找不到标题严格为“{title}”的游戏窗口；请先启动游戏。")
        return 2
    keys = KeyState()
    if not keys.start():
        log.error(f"键盘监听启动失败：{keys.error}")
        return 1
    capturer = ScreenCapturer()
    capturer._hwnd = hwnd
    try:
        capturer.locate_client()
    except Exception as exc:
        keys.stop()
        capturer.close()
        log.error(f"游戏客户区不可用：{exc}")
        return 1
    anchor = None
    try:
        anchor = ProgressiveNameplateAnchor()
    except Exception as exc:
        log.warn(f"名字牌锚点初始化失败（ax/ay 记 null）：{exc}")
    if anchor is not None and not anchor.available:
        log.warn(f"名字牌锚点不可用（{anchor.error}）-> ax/ay 记 null")
        anchor = None
    dot_provider = MinimapYellowDotProvider()
    name_reader = None if override_name else MinimapNameReader()
    started = False
    active = False
    start_wall = 0.0
    next_tick = time.perf_counter()
    lines = 0
    ocr_fails = 0
    next_debug_at = 0.0
    writer: MapRecordingWriter | None = None
    live_preview: LiveMapPreviewHandle | None = None
    out_path: Path | None = None
    idle_gate = IdleWriteGate(float(args.idle_hz))
    log.info(f"只读录制就绪（不发任何键）| {float(args.hz):g}Hz | 无视觉标注 | 地图名={'覆盖:' + override_name if override_name else '等待小地图OCR自动读取'}")

    try:
        while True:
            now = time.perf_counter()
            in_game = ke.game_is_foreground(title, hwnd)
            prefetched = None
            if not started:
                if not in_game:
                    if not active:
                        active = True       # 仅用于只打印一次“等待”
                        log.info("等待游戏窗口回到前台（未开始写盘）...")
                    time.sleep(0.05)
                    continue
                try:
                    prefetched = capturer.grab()
                except Exception:
                    if not ke.game_is_foreground(title, hwnd):
                        time.sleep(0.05)
                        continue
                    raise
                if not ke.game_is_foreground(title, hwnd):
                    continue
                map_name = override_name
                if not map_name:
                    ocr_name = name_reader.read(prefetched)
                    if ocr_name:
                        # 与 main/debug 共用地图库规范名消歧：OCR 把 Ⅱ/Ⅲ 误读成 Ⅰ 时，若已有地图库中
                        # 同基础地名的罗马后缀地图唯一，录制也使用该规范名，避免另建拼错的新档案。
                        resolved_name, resolved_path = resolve_existing_map(cfg.DATA_DIR / "maps", ocr_name)
                        if resolved_path is None:
                            ocr_fails += 1
                            if ocr_fails == 1 or ocr_fails % 10 == 0:
                                log.warn(f"小地图地图名 OCR=「{ocr_name}」在已有地图库中有多个同基础地名的罗马后缀候选，无法可靠消歧（已尝试{ocr_fails}次）-> 不猜测、不新建录制；请用 --name 指定规范地图名")
                            time.sleep(0.05)
                            continue
                        map_name = resolved_name
                        if map_name != ocr_name:
                            log.info(f"小地图地图名 OCR=「{ocr_name}」-> 地图库规范名=「{map_name}」")
                    if not map_name:
                        ocr_fails += 1
                        if ocr_fails == 1:
                            log.info("正在识别小地图左上角地图名称，保持游戏在前台...")
                        elif ocr_fails % 10 == 0:
                            err = name_reader.last_error or name_reader.error
                            log.error(f"尚未识别到地图名（已尝试{ocr_fails}次{('，' + err) if err else ''}），继续重试；可用 --name 临时覆盖")
                        time.sleep(0.05)
                        continue
                out_path = output_dir / f"{map_name}.jsonl"
                writer = MapRecordingWriter(out_path)   # 有文件则追加，无则创建；绝不覆盖旧录制
                started = True
                active = True
                start_wall = time.perf_counter()
                next_tick = start_wall
                next_debug_at = start_wall
                if writer.existed:
                    mode_txt = f"追加（已有 {writer.existing_lines} 条有效记录，新段 t 从 {writer.time_offset:.2f}s 起）"
                else:
                    mode_txt = "新建"
                log.info(f"小地图地图名=「{map_name}」 -> {out_path} | {mode_txt}")
                if not getattr(args, "no_live_map", False):
                    live_preview = launch_live_map_preview(out_path, writer.baseline_bytes, map_name)
                    if live_preview.error:
                        log.warn(f"实时地图预览子进程启动失败（录制继续）：{live_preview.error}")
                    elif live_preview.started:
                        log.info(f"实时地图预览子进程已启动：蓝粗实线=已有推断，洋红虚线=本次补录推断，灰点=本次轨迹，黄点白环=当前位置（--no-live-map 可关闭）。")
                log.info("游戏在前台：开始录制。Ctrl+C 保存并退出。")
            else:
                if not in_game:
                    if active:
                        active = False
                        idle_gate.reset()
                        log.info(f"暂停：游戏窗口失去前台，已写 {lines} 行；回到前台继续。")
                    time.sleep(0.05)
                    continue
                if not active:
                    active = True
                    next_tick = time.perf_counter()
                    log.info(f"游戏回到前台：继续录制（已写 {lines} 行）。")

            try:
                frame = prefetched if prefetched is not None else capturer.grab()
            except Exception:
                if not ke.game_is_foreground(title, hwnd):
                    time.sleep(0.05)
                    continue            # 抓帧瞬间切走：不写这帧，回循环顶部按暂停处理
                raise
            sample_t = time.perf_counter() - start_wall
            now_perf = time.perf_counter()
            ax = ay = None
            if anchor is not None:
                try:
                    px, py, src = anchor.locate(frame, now_perf, tuple(cfg.PLAYER_CENTER_FALLBACK))
                    if src in ANCHOR_VALID_SOURCES:
                        ax, ay = px, py
                except Exception:
                    ax = ay = None
            held_now = keys.snapshot()
            try:
                dot = dot_provider.detect_dot(frame, ax=ax, ay=ay, held_keys=held_now, now=now_perf)
            except Exception:
                dot = None
            if args.debug and now_perf >= next_debug_at:
                name_ok = ax is not None and ay is not None
                dot_ok = dot is not None
                x_txt = f"{dot[0]:.1f}" if dot_ok else "-"
                y_txt = f"{dot[1]:.1f}" if dot_ok else "-"
                log.info(f"名字牌={'O' if name_ok else 'X'} 黄点={'O' if dot_ok else 'X'} x={x_txt} y={y_txt}")
                next_debug_at = now_perf + 1.0     # 录制仍按 --hz；debug 仅每秒一行
            if not ke.game_is_foreground(title, hwnd):
                idle_gate.reset()
                continue
            anchor_now = None if ax is None else (ax, ay)
            skipped = idle_gate.decide(sample_t, dot, anchor_now, held_now)
            if skipped is not None:
                writer.write(sample_t, dot, anchor_now, held_now, idle_skipped=skipped)
                lines += 1
            next_tick = max(next_tick + period, time.perf_counter())
            remain = next_tick - time.perf_counter()
            if remain > 0:
                time.sleep(remain)
    except KeyboardInterrupt:
        log.info(f"Ctrl+C：已保存 {lines} 行 -> {out_path if out_path is not None else '（尚未识别到地图名，未写盘）'}")
        return 130
    except Exception as exc:
        log.error(f"录制异常终止：{type(exc).__name__}: {exc}；已保存 {lines} 行 -> {out_path if out_path is not None else '（未写盘）'}")
        return 1
    finally:
        if live_preview is not None:
            live_preview.stop()
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        keys.stop()
        try:
            capturer.close()
        except Exception:
            pass


def _pause_on_exit() -> None:
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            input("\n[record] 按回车键退出...")
    except (EOFError, KeyboardInterrupt):
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="只读地图录制：自动OCR小地图地图名，每帧原样写 data/recordings/<map_name>.jsonl")
    parser.add_argument("--name", default=None, help="诊断用可选覆盖；默认不填，自动读取小地图左上角地图名")
    parser.add_argument("--hz", type=float, default=25.0, help="采样频率，默认25（建议20~30）")
    parser.add_argument("--idle-hz", type=float, default=4.0, help="无按键且坐标连续不变时的心跳写盘频率（2~5Hz，默认4）；抓帧不降频")
    parser.add_argument("--debug", action="store_true", help="可选：每秒打印一行 名字牌=O/X 黄点=O/X x= y=（不影响录制帧率）")
    parser.add_argument("--out-dir", default=None, help="输出目录（默认 data/recordings）")
    parser.add_argument("--no-live-map", action="store_true", help="关闭录制时自动弹出的只读实时地图子进程窗口")
    parser.add_argument("--no-elevate", action="store_true", help="诊断用：不提权（可能读不到提权游戏的按键）")
    # relaunch_elevated 会给管理员子进程追加 --pause-on-exit，让报错/结束信息留在新窗口；必须显式接收。
    parser.add_argument("--pause-on-exit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (5.0 <= float(args.hz) <= 60.0):
        parser.error("--hz 需在 5~60")
    if not (2.0 <= float(args.idle_hz) <= 5.0):
        parser.error("--idle-hz 需在 2~5")
    if float(args.idle_hz) > float(args.hz):
        parser.error("--idle-hz 不得高于采样 --hz")
    if not args.no_elevate and not ke.is_process_elevated():
        log.info("当前非管理员：只读键盘钩子监听提权游戏需同权限，即将请求 UAC 提权（本脚本只读，不发送任何按键）。")
        ok, err = relaunch_elevated(__file__, sys.argv[1:])
        if not ok:
            log.error(f"提权启动失败：{err}")
            if args.pause_on_exit:
                _pause_on_exit()
            return 2
        log.info("已在新管理员窗口启动录制；请切到游戏窗口。本窗口可关闭。")
        return 0
    rc = run_record(args)
    if args.pause_on_exit:
        _pause_on_exit()
    return rc


if __name__ == "__main__":
    sys.exit(main())
