# -*- coding: utf-8 -*-
"""谎言探测仪停机保护离线回归：检测器/模板、循环鸣笛进程管理、F12/回车确认、main 锁存停机释放不发新键。

全部不真正播放声音；main 集成测试用 FakeDetector/FakeAlarm，实际检测器的正样本来自模板合成的客户端帧。
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import config as cfg  # noqa: E402
from lie_detector import LieDetectResult, LieDetector, LieDetectorConfig  # noqa: E402
import takeover_alarm as ta  # noqa: E402
from takeover_alarm import TakeoverAlarm, resolve_ffplay_path  # noqa: E402


class LieDetectorTests(unittest.TestCase):
    @staticmethod
    def _positive_frame():
        tpl = cv2.imread(str(cfg.LIE_DETECTOR_TEMPLATE_PATHS[0]), cv2.IMREAD_COLOR)
        rng = np.random.default_rng(20261226)
        frame = rng.integers(40, 180, size=(768, 1366, 3), dtype=np.uint8)
        # 模拟真实标定位置的弹窗标题栏；周围是任意背景。
        frame[190:190 + tpl.shape[0], 461:461 + tpl.shape[1]] = tpl
        return frame, tpl

    def _detector(self, paths=None, threshold=None):
        return LieDetector(LieDetectorConfig(
            template_paths=tuple(cfg.LIE_DETECTOR_TEMPLATE_PATHS) if paths is None else tuple(paths),
            search_roi=tuple(cfg.LIE_DETECTOR_SEARCH_ROI), threshold=float(cfg.LIE_DETECTOR_THRESHOLD if threshold is None else threshold),
            grayscale=bool(cfg.LIE_DETECTOR_TEMPLATE_GRAY)))

    def test_calibrated_asset_config_and_title_template_detects_exact_and_locally_shifted(self):
        self.assertTrue(cfg.TAKEOVER_ALARM_AUDIO.is_file())
        self.assertEqual(cfg.TAKEOVER_ALARM_AUDIO, cfg.ASSETS_DIR / "sound1.mp3")
        self.assertEqual(cfg.TAKEOVER_ALARM_AUDIO.read_bytes()[:3] in (b"ID3", b"\xff\xfb\x90", b"\xff\xf3\x82"), True)
        self.assertTrue((cfg.LIE_DETECTOR_SEARCH_ROI[0] <= 461 <= cfg.LIE_DETECTOR_SEARCH_ROI[0] + cfg.LIE_DETECTOR_SEARCH_ROI[2]))
        detector = self._detector()
        self.assertEqual(detector.template_count, 1)
        frame, _tpl = self._positive_frame()
        res = detector.detect(frame)
        self.assertTrue(res.detected)
        self.assertGreaterEqual(res.score, 0.99)
        self.assertEqual(res.bbox, (461, 190, 99, 19))
        self.assertEqual(res.reason, "matched")
        # 位置在标定±80px搜索窗内移动仍能识别（模板留出边界）。
        shifted = np.roll(np.roll(frame, 17, axis=1), -11, axis=0)
        r2 = detector.detect(shifted)
        self.assertTrue(r2.detected, r2)
        self.assertEqual((r2.match_x, r2.match_y), (478, 179))

    def test_negative_frames_noise_wrong_ui_and_template_removed_are_not_detected(self):
        detector = self._detector()
        full = cv2.imread(str(cfg.ASSETS_DIR / "full.png"), cv2.IMREAD_COLOR)
        self.assertEqual(full.shape, (768, 1366, 3))
        for name, frame in (("assets/full.png", full), ("uniform", np.zeros((768, 1366, 3), np.uint8)),
                            ("white", np.full((768, 1366, 3), 255, np.uint8))):
            res = detector.detect(frame)
            self.assertFalse(res.detected, (name, res))
            self.assertLess(res.score, cfg.LIE_DETECTOR_THRESHOLD)
        frame, tpl = self._positive_frame()
        # 中央除标题外换成一个无关方块/相似形状 -> 不应命中。
        bad = frame.copy()
        region = bad[190:190 + tpl.shape[0], 461:461 + tpl.shape[1]]
        region[:] = 255 - region
        self.assertFalse(detector.detect(bad).detected)

    def test_brightness_contrast_and_mild_noise_robustness(self):
        detector = self._detector()
        frame, tpl = self._positive_frame()
        variants = {
            "brighter": cv2.convertScaleAbs(frame, alpha=1.0, beta=20),
            "darker": cv2.convertScaleAbs(frame, alpha=0.9, beta=0),
            "contrast": cv2.convertScaleAbs(frame, alpha=1.05, beta=-5),
        }
        rng = np.random.default_rng(7)
        noisy = np.clip(frame.astype(np.int16) + rng.normal(0, 4.0, frame.shape).astype(np.int16), 0, 255).astype(np.uint8)
        variants["noise_sigma4"] = noisy
        for name, var in variants.items():
            res = detector.detect(var)
            self.assertTrue(res.detected, (name, res.score))
            self.assertGreater(res.score, 0.90, name)
        # 纯灰/低对比整帧不会把平坦区域误当高相关命中。
        flat = np.full((768, 1366, 3), 128, np.uint8)
        self.assertFalse(detector.detect(flat).detected)

    def test_grayscale_input_is_supported_and_bad_or_small_frames_are_safe(self):
        detector = self._detector()
        frame, _ = self._positive_frame()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.assertTrue(detector.detect(gray).detected)
        for bad, reason in ((None, "empty_frame"), (np.zeros((50, 50, 3), np.uint8), "roi_outside_frame"),
                            (np.zeros((0, 0, 3), np.uint8), "bad_frame_shape")):
            res = detector.detect(bad)
            self.assertFalse(res.detected)
            self.assertEqual(res.reason, reason)
        small_roi = np.zeros((150, 380, 3), np.uint8)      # ROI x=381>=fw380 -> 安全未命中
        res = detector.detect(small_roi)
        self.assertFalse(res.detected)
        self.assertEqual(res.reason, "roi_outside_frame")
        # ROI落在帧内但比模板还小 -> frame_smaller_than_template。
        near = np.zeros((120, 420, 3), np.uint8)       # ROI有交集但裁剪后只剩39x10，小于99x19模板
        self.assertEqual(detector.detect(near).reason, "frame_smaller_than_template")

    def test_config_template_errors_fail_loudly_at_startup(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.png"
            with self.assertRaises(ValueError):
                self._detector(paths=[missing])
            corrupt = Path(td) / "corrupt.png"; corrupt.write_bytes(b"not an image")
            with self.assertRaises(ValueError):
                self._detector(paths=[corrupt])
            flat = Path(td) / "flat.png"; cv2.imwrite(str(flat), np.zeros((19, 99, 3), np.uint8))
            with self.assertRaises(ValueError):
                self._detector(paths=[flat])
        with self.assertRaises(ValueError):
            LieDetectorConfig(())
        with self.assertRaises(ValueError):
            LieDetectorConfig(tuple(cfg.LIE_DETECTOR_TEMPLATE_PATHS), threshold=0.0)
        # 配置本身合法（50x10正尺寸），但模板99x19大于搜索窗 -> 构造检测器时明确拒绝。
        with self.assertRaises(ValueError):
            LieDetector(LieDetectorConfig(tuple(cfg.LIE_DETECTOR_TEMPLATE_PATHS), search_roi=(0, 0, 50, 10)))
        with self.assertRaises(ValueError):
            LieDetectorConfig(tuple(cfg.LIE_DETECTOR_TEMPLATE_PATHS), search_roi=(-1, 0, 604, 184))


class _FakeProc:
    def __init__(self, wait_timeouts=0):
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.waits = []
        self._timeouts = int(wait_timeouts)

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        if self._timeouts <= 0:
            self.returncode = 0

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.returncode is None:
            if self._timeouts > 0:
                self._timeouts -= 1
                raise subprocess.TimeoutExpired("ffplay", timeout)
            self.returncode = 0
        return self.returncode


class TakeoverAlarmTests(unittest.TestCase):
    def _alarm(self, proc=None, **kw):
        calls = {}

        def popen(cmd, **kwargs):
            calls["cmd"] = list(cmd); calls["kwargs"] = kwargs
            return proc if proc is not None else _FakeProc()
        fake_ffplay = str(Path(sys.executable))              # 预检只要求文件存在；Popen被mock不会真的运行
        alarm = TakeoverAlarm(cfg.TAKEOVER_ALARM_AUDIO, fake_ffplay, volume=88, ack_poll_sec=0.02, popen=popen, **kw)
        return alarm, calls

    def test_start_builds_looping_ffplay_command_on_assets_mp3_and_stop_terminates_once(self):
        proc = _FakeProc()
        alarm, calls = self._alarm(proc)
        self.assertEqual(alarm.audio_path, cfg.TAKEOVER_ALARM_AUDIO)
        self.assertTrue(alarm.audio_path.is_file())
        out = alarm.start()
        self.assertIs(out, proc)
        self.assertEqual(alarm.starts, 1)
        self.assertTrue(alarm.playing)
        cmd = calls["cmd"]
        self.assertEqual(cmd[1:9], ["-hide_banner", "-loglevel", "error", "-nodisp", "-autoexit", "-loop", "0", "-volume"])
        self.assertEqual(cmd[9], "88")
        self.assertEqual(cmd[-1], str(cfg.TAKEOVER_ALARM_AUDIO))
        self.assertEqual(calls["kwargs"].get("stdout"), subprocess.DEVNULL)
        self.assertEqual(calls["kwargs"].get("stderr"), subprocess.DEVNULL)
        self.assertIs(alarm.start(), proc, "已在播放时不重复启动")
        self.assertEqual(alarm.starts, 1)
        alarm.stop()
        self.assertTrue(proc.terminated)
        self.assertFalse(proc.killed)
        self.assertFalse(alarm.playing)
        self.assertEqual((alarm.stops, alarm.starts), (1, 1))
        alarm.stop()
        self.assertEqual(alarm.stops, 1, "重复stop无副作用")

    def test_stop_kills_when_terminate_wait_times_out_and_start_failure_is_reported(self):
        proc = _FakeProc(wait_timeouts=5)
        alarm, _ = self._alarm(proc)
        alarm.start(); alarm.stop()
        self.assertTrue(proc.terminated)
        self.assertTrue(proc.killed)
        self.assertEqual(proc.waits[:1], [2.0])
        def bad_popen(*a, **k):
            raise OSError("no audio device")
        alarm2 = TakeoverAlarm(cfg.TAKEOVER_ALARM_AUDIO, str(Path(sys.executable)), popen=bad_popen)
        with self.assertRaises(RuntimeError):
            alarm2.start()
        self.assertIsNone(alarm2._proc)

    def test_preflight_rejects_missing_audio_or_ffplay(self):
        with self.assertRaises(ValueError):
            TakeoverAlarm(ROOT / "no-such-sound.mp3", str(Path(sys.executable)))
        with mock.patch.object(ta, "resolve_ffplay_path", return_value=None):
            with self.assertRaises(ValueError):
                TakeoverAlarm(cfg.TAKEOVER_ALARM_AUDIO, "missing")
        self.assertEqual(resolve_ffplay_path(str(Path(sys.executable))), str(Path(sys.executable)))
        self.assertTrue(Path(resolve_ffplay_path(cfg.FFPLAY_PATH)).is_file())

    def test_wait_ack_requires_f12_release_then_new_press(self):
        alarm, _ = self._alarm()
        # F12一开始像被按住 -> 必须先看到松开，之后的新按下才确认；同一状态重复不会误确认。
        f12_states = iter([True, True, False, False, True])
        sleeps = []
        ack = alarm.wait_for_acknowledgement(f12_poll=lambda: next(f12_states, True), console_poll=lambda: False, sleep_fn=sleeps.append)
        self.assertEqual(ack, "f12")
        self.assertEqual(len(sleeps), 4)
        self.assertTrue(all(abs(s - 0.02) < 1e-12 for s in sleeps))

    def test_wait_ack_accepts_console_enter_and_ctrl_c_propagates(self):
        alarm, _ = self._alarm()
        enters = iter([False, False, True])
        sleeps = []
        self.assertEqual(alarm.wait_for_acknowledgement(f12_poll=lambda: False, console_poll=lambda: next(enters), sleep_fn=sleeps.append), "enter")
        self.assertEqual(len(sleeps), 2)
        def ctrl_c():
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            alarm.wait_for_acknowledgement(f12_poll=lambda: False, console_poll=ctrl_c, sleep_fn=lambda _s: None)


# ---------------- main 集成：复用现有离线 runtime fakes，全部不真实发键/发声 ----------------
try:
    import tests.test_main_runtime as _tmr
except Exception:  # unittest discover -s tests 时模块在顶层
    import test_main_runtime as _tmr
from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402


class _CountingModel(_tmr.FakeModel):
    last = None
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.detect_calls = 0
        _CountingModel.last = self
    def detect(self, frame):
        self.detect_calls += 1
        return super().detect(frame)


class _ScriptedDetector:
    trigger_at = 4
    last = None
    def __init__(self, config):
        self.config = config
        self.calls = 0
        self.alarm_instances = []
        self.started_at_trigger = None
        self.held_at_trigger = None
        _ScriptedDetector.last = self
    def describe(self):
        return "fake-lie-detector"
    def detect(self, frame):
        self.calls += 1
        if self.calls >= self.trigger_at:
            if _tmr.FakeExecutor.last is not None and self.started_at_trigger is None:
                self.started_at_trigger = len(_tmr.FakeExecutor.last.started)
                self.held_at_trigger = _tmr.FakeExecutor.last.held_keys
            return LieDetectResult(True, 0.987, (461, 190, 99, 19), 0, "fake", "matched")
        return LieDetectResult(False, 0.12, (440, 180, 99, 19), 0, "fake", "below_threshold")


class _FakeAlarm:
    instances = []
    ack = "f12"
    def __init__(self, *args, **kwargs):
        self.args = args; self.kwargs = kwargs
        self.audio_path = args[0]; self.ffplay_path = kwargs.get("ffplay", "fake-ffplay")
        self.starts = 0; self.stops = 0; self.waits = 0; self.events = []
        self.closed_when_started = None
        _FakeAlarm.instances.append(self)
    def start(self):
        self.starts += 1; self.events.append("start")
        self.closed_when_started = _tmr.FakeExecutor.last.closed if _tmr.FakeExecutor.last is not None else None
        return object()
    def wait_for_acknowledgement(self):
        self.waits += 1; self.events.append("wait")
        return self.ack
    def stop(self):
        self.stops += 1; self.events.append("stop")


class MainTakeoverIntegrationTests(unittest.TestCase):
    def setUp(self):
        _ScriptedDetector.last = None
        _ScriptedDetector.trigger_at = 4
        _CountingModel.last = None
        _FakeAlarm.instances = []
        _FakeAlarm.ack = "f12"

    def test_popup_frame_stops_before_inference_cancels_holds_flags_loop_until_ack_then_exits3(self):
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        for _ in range(8):
            grid.record(60.0, 0.0, hit=False)       # 8次失败 -> 可靠坏格 -> 持续 MOVE 保持方向键，供接管取消
        runner = _tmr.MainRuntimeWiringTests()
        import main
        patches = (
            mock.patch.object(main, "LieDetector", _ScriptedDetector),
            mock.patch.object(main, "TakeoverAlarm", _FakeAlarm),
            mock.patch.object(main.vc, "YoloOnnxModel", _CountingModel),
        )
        rc, log, ex, loops = runner._run(grid=grid, max_loops=100, extra_patches=patches)
        det = _ScriptedDetector.last
        alarm = _FakeAlarm.instances[-1]
        self.assertEqual(rc, main.TAKEOVER_EXIT_CODE)
        self.assertEqual(rc, 3)
        self.assertEqual(det.calls, 4)
        self.assertEqual(det.trigger_at, 4)
        self.assertEqual(_CountingModel.last.detect_calls, 3, "阳性帧在ONNX推理前就停机，不再消耗该帧推理/决策")
        self.assertEqual(det.held_at_trigger, ("right",), "触发瞬间确有在途方向保持键")
        self.assertTrue(ex.closed)
        self.assertEqual(ex.held_keys, (), "停机清理后所有已按键已释放")
        self.assertEqual(len(ex.started), det.started_at_trigger, "触发后绝不再启动任何NAV/ATTACK/恢复任务")
        self.assertIn("人工接管保护触发", log)
        self.assertIn("检测到谎言探测仪弹窗 score=0.9870 bbox=(461, 190, 99, 19)", log)
        self.assertIn("锁存停机", log)
        self.assertIn("残留按键=()", log)
        self.assertIn(f"退出码={main.TAKEOVER_EXIT_CODE}", log)
        self.assertIn("循环鸣笛中", log)
        self.assertIn("人工已确认接管（f12）", log)
        self.assertEqual(alarm.starts, 1)
        self.assertEqual(alarm.waits, 1)
        self.assertEqual(alarm.stops, 1)
        self.assertEqual(alarm.events, ["start", "wait", "stop"])
        self.assertFalse(alarm.closed_when_started, "检测命中后先启动鸣笛，同时执行器清理松键；不是等清理完才响")
        self.assertEqual(alarm.args[0], cfg.TAKEOVER_ALARM_AUDIO)
        self.assertEqual(alarm.args[1], cfg.FFPLAY_PATH)

    def test_no_detection_never_starts_alarm_and_no_extra_stop(self):
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        for _ in range(8):
            grid.record(60.0, 0.0, hit=False)       # 可靠坏格 -> MOVE 持续作业供对照
        runner = _tmr.MainRuntimeWiringTests(); import main
        _ScriptedDetector.trigger_at = 9999
        rc, log, ex, loops = runner._run(grid=grid, max_loops=8, extra_patches=(
            mock.patch.object(main, "LieDetector", _ScriptedDetector), mock.patch.object(main, "TakeoverAlarm", _FakeAlarm)))
        self.assertNotEqual(rc, main.TAKEOVER_EXIT_CODE)
        self.assertEqual(_FakeAlarm.instances[-1].starts, 0)
        self.assertEqual(_FakeAlarm.instances[-1].waits, 0)
        self.assertNotIn("人工接管保护触发", log)

    def test_protection_init_failure_refuses_to_start_sending_keys(self):
        runner = _tmr.MainRuntimeWiringTests(); import main
        rc, log, ex, loops = runner._run(max_loops=5, extra_patches=(
            mock.patch.object(main, "LieDetector", side_effect=ValueError("模板缺失")),))
        self.assertEqual(rc, 1)
        self.assertIn("谎言探测仪停机保护/接管鸣笛初始化失败", log)
        self.assertIn("模板缺失", log)
        self.assertIsNone(ex, "保护初始化失败时连执行器都不应创建")
        self.assertEqual(loops, 0)


if __name__ == "__main__":
    unittest.main()
