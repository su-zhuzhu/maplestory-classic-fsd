# -*- coding: utf-8 -*-
"""实时地图预览离线测试：只写临时合成 JSONL，不抓屏、不发键；纯渲染模型不创建 Tk 窗口。"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_map as bm  # noqa: E402
import live_map_preview as lp  # noqa: E402
import record_map as rm  # noqa: E402


def _records(t0: float, x0: float, count: int, *, y: float = 40.0) -> list[dict]:
    out = []
    for i in range(count):
        out.append({"t": round(t0 + i * 0.04, 4), "mx": round(x0 + i * 0.4, 4), "my": y,
                    "ax": 700.0, "ay": 400.0, "keys": ["right"]})
    return out


def _write_records(path: Path, records: list[dict], *, trailing_newline: bool = True) -> None:
    text = "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in records)
    path.write_text(text + ("\n" if trailing_newline else ""), encoding="utf-8")


class BaselineBoundaryTests(unittest.TestCase):
    def test_writer_exposes_exact_byte_boundary_for_new_and_existing_files(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.jsonl"
            w = rm.MapRecordingWriter(p)
            self.assertEqual(w.baseline_bytes, 0)
            w.write(0.0, (10.0, 40.0), (700.0, 400.0), ["right"], idle_skipped=3)
            w.close()
            first = p.read_bytes()
            w2 = rm.MapRecordingWriter(p)
            self.assertEqual(w2.baseline_bytes, len(first))
            w2.write(0.04, (12.0, 41.0), (700.0, 400.0), [])
            w2.close()
            tail = p.read_bytes()[w2.baseline_bytes:].decode("utf-8").splitlines()
            self.assertEqual(len(tail), 1)
            self.assertEqual((json.loads(tail[0])["mx"], json.loads(tail[0])["my"]), (12.0, 41.0))

    def test_missing_trailing_newline_is_normalized_into_baseline_not_new_record(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.jsonl"
            _write_records(p, _records(0.0, 10.0, 4), trailing_newline=False)
            old_len = p.stat().st_size
            w = rm.MapRecordingWriter(p)
            self.assertEqual(w.baseline_bytes, old_len + 1)
            self.assertEqual(p.read_bytes()[w.baseline_bytes - 1:w.baseline_bytes], b"\n")
            w.write(0.2, (99.0, 40.0), (700.0, 400.0), [])
            w.close()
            lines = p.read_bytes()[w.baseline_bytes:].decode("utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["mx"], 99.0)


class TailAndModelTests(unittest.TestCase):
    def test_tail_waits_for_newline_and_does_not_lose_split_line(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.jsonl"
            p.write_bytes(b"old-line\n")
            tail = lp.RecordingTail(p, len(b"old-line\n"))
            with open(p, "ab") as fh:
                fh.write(b'{"t":1,"mx":10,"my":40}\n{"t":2,"mx":11')
            self.assertEqual(tail.read_complete_lines(), ['{"t":1,"mx":10,"my":40}'])
            self.assertEqual(tail.read_complete_lines(), [])
            with open(p, "ab") as fh:
                fh.write(b',"my":41}\n')
            self.assertEqual(tail.read_complete_lines(), ['{"t":2,"mx":11,"my":41}'])
            self.assertEqual(tail.read_complete_lines(), [])

    def test_parse_exposes_only_physical_finite_dot_points_for_trajectory_layer(self):
        lines = [
            json.dumps({"t": 0.0, "mx": 10.0, "my": 40.0, "ax": 700.0, "ay": 400.0, "keys": []}) + "\n",
            json.dumps({"t": 0.52, "mx": 10.0, "my": 40.0, "ax": 700.0, "ay": 400.0, "keys": [], "idle_skipped": 11}) + "\n",
            json.dumps({"t": 0.56, "mx": None, "my": 40.0, "ax": 700.0, "ay": 400.0, "keys": ["right"]}) + "\n",
            json.dumps({"t": 0.60, "mx": 12.0, "my": 41.0, "ax": 700.0, "ay": 400.0, "keys": ["right"]}) + "\n",
        ]
        frames, stats, raw_points = bm.parse_recording_lines(lines)
        self.assertEqual(raw_points, [(10.0, 40.0), (10.0, 40.0), (12.0, 41.0)])
        self.assertEqual(stats["idle_restored_frames"], 11)
        self.assertEqual(len(frames), 1 + 11 + 1 + 1)
        self.assertEqual((frames[1].mx, frames[1].my), (10.0, 40.0))

    def test_baseline_is_static_and_new_frames_are_inferred_and_dotted_incrementally(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "demo.jsonl"
            _write_records(p, _records(0.0, 10.0, 50))          # 录制前：x 10..29.6 的平地
            baseline = p.read_bytes()
            model = lp.LiveMapModel(p, len(baseline), "演示图")
            model.load_baseline()
            s0 = model.snapshot()
            self.assertEqual(len(s0.baseline_platforms), 1)
            self.assertEqual(len(s0.baseline_points), 50)
            self.assertEqual((s0.new_platforms, s0.new_ropes, s0.new_points, s0.new_lines), ((), (), (), 0))
            self.assertFalse(model.poll())
            plan0 = lp.build_render_plan(s0, 900, 600)
            self.assertEqual(plan0.dot_layers, (), "录制开始前的历史圆点轨迹不上屏")
            self.assertEqual(plan0.lines[0].color, lp.BASELINE_COLOR)
            self.assertTrue(any(l.role == "baseline_platform" and l.dash is None and l.width >= 4.0 for l in plan0.lines))
            self.assertIsNone(plan0.current)

            w = rm.MapRecordingWriter(p)
            self.assertEqual(w.baseline_bytes, len(baseline))
            w.write(0.0, (20.0, 40.0), (700.0, 400.0), ["right"])
            self.assertTrue(model.poll())
            s1 = model.snapshot()
            self.assertEqual(len(s1.baseline_points), 50, "基线不随本次追加增长")
            self.assertEqual(s1.new_points, ((20.0, 40.0),))
            self.assertEqual(len(s1.new_platforms), 0, "只有一帧时推断尚未成形")
            self.assertEqual(s1.baseline_platforms, s0.baseline_platforms)
            plan1 = lp.build_render_plan(s1, 900, 600)
            self.assertEqual([d.role for d in plan1.dot_layers], ["new_raw"])
            self.assertEqual(plan1.dot_layers[0].points, (plan1.transform.apply(20.0, 40.0),))
            self.assertEqual((plan1.dot_layers[0].color, plan1.dot_layers[0].radius), ("#7B8494", 1.5))
            self.assertIsNotNone(plan1.current)
            self.assertIn("尚未成形", lp.status_text(s1)[0])

            for i in range(1, 76):                             # 本次从旧路左端重走并延伸到 x=50
                w.write(i * 0.04, (round(20.0 + i * 0.4, 4), 40.0), (700.0, 400.0), ["right"])
            w.close()
            self.assertTrue(model.poll())
            s2 = model.snapshot()
            self.assertEqual(s2.baseline_platforms, s0.baseline_platforms)
            self.assertEqual(len(s2.baseline_points), 50)
            self.assertEqual(len(s2.new_points), 76)
            self.assertEqual(len(s2.new_platforms), 1)
            self.assertLessEqual(s2.new_platforms[0]["x1"], 20.0)
            self.assertGreater(s2.new_platforms[0]["x2"], 49.0)
            plan2 = lp.build_render_plan(s2, 900, 600)
            roles = [l.role for l in plan2.lines]
            self.assertIn("baseline_platform", roles)
            self.assertIn("new_platform", roles)
            bl = next(l for l in plan2.lines if l.role == "baseline_platform")
            nl = next(l for l in plan2.lines if l.role == "new_platform")
            self.assertIsNone(bl.dash)
            self.assertEqual(nl.dash, lp.NEW_DASH)
            self.assertGreater(bl.width, nl.width)
            self.assertEqual([d.role for d in plan2.dot_layers], ["new_raw"])
            self.assertEqual(len(plan2.dot_layers[0].points), 76)
            self.assertGreaterEqual(s2.new_frames, 76)


class RenderModelTests(unittest.TestCase):
    def _snapshot(self):
        return lp.PreviewSnapshot(
            map_name="合成",
            baseline_platforms=({"id": "p0", "points": [[10.0, 100.0], [50.0, 100.0]], "x1": 10.0, "x2": 50.0, "y": 100.0},),
            baseline_ropes=({"id": "r0", "x": 30.0, "top_y": 70.0, "bottom_y": 100.0},),
            baseline_points=((10.0, 99.0), (12.0, 100.5)),
            new_platforms=({"id": "p0", "points": [[40.0, 100.0], [90.0, 100.0]], "x1": 40.0, "x2": 90.0, "y": 100.0},),
            new_ropes=({"id": "r0", "x": 60.0, "top_y": 70.0, "bottom_y": 100.0},),
            new_points=((40.0, 100.0), (60.0, 80.0)), new_lines=2, new_frames=2, new_t_range=(1.0, 1.04),
        )

    def test_plan_has_dot_layers_below_correct_line_styles_and_current_point(self):
        snap = self._snapshot()
        plan = lp.build_render_plan(snap, 1000, 600)
        self.assertEqual([d.role for d in plan.dot_layers], ["new_raw"], "只画本次轨迹，历史 baseline_points 不生成圆点层")
        self.assertEqual((plan.dot_layers[0].color, plan.dot_layers[0].radius), ("#7B8494", 1.5))
        self.assertEqual(len(plan.dot_layers[0].points), 2)
        self.assertEqual([l.role for l in plan.lines], ["baseline_platform", "baseline_rope", "new_platform", "new_rope"])
        bl_p, bl_r, nw_p, nw_r = plan.lines
        self.assertEqual((bl_p.color, bl_r.color, nw_p.color, nw_r.color), ("#4DA3FF", "#4DA3FF", "#F472B6", "#F472B6"), "同来源平台/绳同色，颜色只分新旧")
        self.assertEqual((bl_p.dash, bl_r.dash, nw_p.dash, nw_r.dash), (None, None, lp.NEW_DASH, lp.NEW_DASH))
        self.assertEqual((bl_p.width, bl_r.width, nw_p.width, nw_r.width), (4.0, 5.0, 3.0, 4.0), "绳同色但比同来源平台粗 1px 单独强调")
        self.assertEqual(len(bl_r.points), 2)
        self.assertEqual(bl_r.points[0][0], bl_r.points[1][0], "绳是竖直线段")
        self.assertEqual(plan.current, plan.transform.apply(60.0, 80.0))
        self.assertEqual((lp.CURRENT_DOT_COLOR, lp.CURRENT_RING_COLOR, lp.CURRENT_DOT_RADIUS, lp.CURRENT_RING_WIDTH), ("#FFD60A", "#FFFFFF", 7.0, 3.0))
        self.assertGreater(lp.CURRENT_DOT_RADIUS, lp.TRAIL_DOT_RADIUS * 4)
        for layer in plan.dot_layers:
            for x, y in layer.points:
                self.assertTrue(0 < x < 1000 and 0 < y < 600)
        for line in plan.lines:
            for x, y in line.points:
                self.assertTrue(0 < x < 1000 and 0 < y < 600)
        vt = plan.transform
        sx, sy = vt.apply(90.0, 100.0)
        ex, ey = vt.apply(40.0, 100.0)
        self.assertAlmostEqual(abs(sx - ex) / abs(90.0 - 40.0), vt.scale, places=10)
        self.assertAlmostEqual(sy, ey, places=10)
        # 隐藏的历史原始点不能影响自动缩放范围：基线点即使离得很远也不应挤小当前地图。
        far = lp.PreviewSnapshot("远点", baseline_platforms=snap.baseline_platforms, new_platforms=snap.new_platforms,
                                 baseline_points=((9999.0, -9999.0),), new_points=snap.new_points)
        near = lp.PreviewSnapshot("近点", baseline_platforms=snap.baseline_platforms, new_platforms=snap.new_platforms,
                                  new_points=snap.new_points)
        self.assertEqual(lp.fit_view(far, 1000, 600), lp.fit_view(near, 1000, 600))

    def test_empty_and_only_dots_states_are_valid(self):
        empty = lp.PreviewSnapshot("空")
        pe = lp.build_render_plan(empty, 800, 500)
        self.assertEqual((pe.dot_layers, pe.lines, pe.current), ((), (), None))
        self.assertIn("等待录制", lp.status_text(empty)[0])
        dots_only = lp.PreviewSnapshot("新图", new_points=((12.0, 40.0),), new_lines=1)
        pd = lp.build_render_plan(dots_only, 800, 500)
        self.assertEqual([d.role for d in pd.dot_layers], ["new_raw"])
        self.assertEqual(pd.lines, ())
        self.assertIsNotNone(pd.current)
        hint, stats = lp.status_text(dots_only)
        self.assertIn("尚未成形", hint)
        self.assertIn("原始轨迹", hint)
        self.assertLessEqual(len(stats), 48, "底栏只保留紧凑计数，不占窗口宽度")
        self.assertEqual((lp.WINDOW_GEOMETRY, lp.MIN_WINDOW_SIZE), ("480x320", (480, 320)))


class LauncherAndEntrypointTests(unittest.TestCase):
    def test_launch_builds_child_command_and_stop_is_idempotent(self):
        fake = mock.Mock()
        fake.poll.return_value = None
        fake.wait.return_value = 0
        with mock.patch.object(lp.subprocess, "Popen", return_value=fake) as popen:
            h = lp.launch_live_map_preview(Path("data/recordings/图.jsonl"), 123, "图", parent_pid=456)
        self.assertTrue(h.started)
        cmd = popen.call_args.args[0]
        self.assertEqual(Path(cmd[0]).resolve(), Path(sys.executable).resolve())
        self.assertEqual(Path(cmd[1]).name, "live_map_preview.py")
        self.assertIn("--baseline-bytes", cmd)
        self.assertEqual(cmd[cmd.index("--baseline-bytes") + 1], "123")
        self.assertEqual(cmd[cmd.index("--parent-pid") + 1], "456")
        self.assertEqual(cmd[cmd.index("--name") + 1], "图")
        h.stop()
        fake.terminate.assert_called_once()
        h.stop()
        self.assertEqual(fake.terminate.call_count, 1)
        self.assertFalse(h.started)

    def test_launch_failure_returns_empty_handle_without_raising(self):
        with mock.patch.object(lp.subprocess, "Popen", side_effect=OSError("no python")):
            h = lp.launch_live_map_preview("x.jsonl", 0, "x")
        self.assertFalse(h.started)
        self.assertIn("no python", h.error)
        h.stop()

    def test_record_map_live_preview_flag_default_enabled_and_can_be_disabled(self):
        # record_map.main 只解析参数后调用 run_record；mock 它即可验证两个开关的默认/显式值。
        seen = []
        with mock.patch.object(rm, "run_record", side_effect=lambda a: seen.append(a) or 0):
            with mock.patch.object(sys, "argv", ["record_map.py", "--no-elevate"]):
                rm.main()
            with mock.patch.object(sys, "argv", ["record_map.py", "--no-elevate", "--no-live-map"]):
                rm.main()
        self.assertEqual([a.no_live_map for a in seen], [False, True])

    def test_debug_has_no_map_recording_or_live_preview_hooks(self):
        import debug
        self.assertEqual(vars(debug.parse_args([])), {"snapshot": False, "no_elevate": False, "pause_on_exit": False})
        self.assertTrue(debug.parse_args(["--no-elevate"]).no_elevate)
        src = (SCRIPTS / "debug.py").read_text(encoding="utf-8")
        for token in ("MapRecordingWriter", "KeyState", "record_enabled", "LiveMapPreviewHandle", "launch_live_map_preview",
                      "recordings", "live_map_preview"):
            self.assertNotIn(token, src, f"debug.py 不应再含录制/地图预览挂接：{token}")
        self.assertIn("relaunch_elevated", src)                  # 人工键盘只读钩子需与提权游戏同权限：debug.py 自动请求 UAC
        self.assertIn("keyboard_recored_logger", src)
        with contextlib.redirect_stderr(io.StringIO()):
            for old_flag in ("--no-record", "--no-live-map"):
                with self.assertRaises(SystemExit):
                    debug.parse_args([old_flag])

    def test_debug_main_auto_requests_uac_with_args_and_skips_preview_in_parent(self):
        import debug
        with mock.patch.object(sys, "argv", ["debug.py", "--snapshot"]), \
             mock.patch.object(debug.ke, "is_process_elevated", return_value=False), \
             mock.patch.object(debug, "relaunch_elevated", return_value=(True, "")) as relaunch, \
             mock.patch.object(debug, "_run_debug") as run_debug, \
             contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = debug.main()
        self.assertEqual(rc, 0)
        relaunch.assert_called_once_with(debug.__file__, ["--snapshot"])
        run_debug.assert_not_called()
        self.assertIn("请求 UAC 提权", buf.getvalue())
        self.assertIn("已请求管理员权限并在新管理员窗口启动", buf.getvalue())

    def test_debug_main_uac_cancel_returns_2_without_running_preview(self):
        import debug
        with mock.patch.object(sys, "argv", ["debug.py"]), \
             mock.patch.object(debug.ke, "is_process_elevated", return_value=False), \
             mock.patch.object(debug, "relaunch_elevated", return_value=(False, "ShellExecuteW(run) 返回 5")), \
             mock.patch.object(debug, "_run_debug") as run_debug, \
             contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = debug.main()
        self.assertEqual(rc, 2)
        run_debug.assert_not_called()
        self.assertIn("提权启动失败", buf.getvalue())

    def test_debug_main_elevated_or_no_elevate_runs_preview_directly(self):
        import debug
        for elevated, cli in ((True, ["debug.py", "--snapshot"]), (False, ["debug.py", "--no-elevate", "--snapshot"])):
            with self.subTest(elevated=elevated, cli=cli), \
                 mock.patch.object(sys, "argv", cli), \
                 mock.patch.object(debug.ke, "is_process_elevated", return_value=elevated), \
                 mock.patch.object(debug, "relaunch_elevated") as relaunch, \
                 mock.patch.object(debug, "_run_debug", return_value=7) as run_debug, \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = debug.main()
            self.assertEqual(rc, 7)
            relaunch.assert_not_called()
            run_debug.assert_called_once()
            self.assertTrue(run_debug.call_args.args[0].snapshot)


class RecordMapHookTests(unittest.TestCase):
    def _args(self, tmp, no_live=False):
        return SimpleNamespace(name="Demo", out_dir=str(tmp), hz=25.0, idle_hz=4.0, debug=False,
                               no_live_map=no_live, no_elevate=True, pause_on_exit=False)

    def _run_hooked(self, no_live=False, launch_result=None):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            keys = mock.Mock(); keys.start.return_value = True; keys.snapshot.return_value = []
            cap = mock.Mock(); cap.locate_client.return_value = {"left": 0, "top": 0, "width": 100, "height": 100}
            anchor = SimpleNamespace(available=False, error="none")
            dot = mock.Mock(); dot.detect_dot.return_value = (12.0, 34.0)
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(rm, "_find_game_hwnd", return_value=1), \
                 mock.patch.object(rm, "KeyState", return_value=keys), \
                 mock.patch.object(rm, "ScreenCapturer", return_value=cap), \
                 mock.patch.object(rm, "ProgressiveNameplateAnchor", return_value=anchor), \
                 mock.patch.object(rm, "MinimapYellowDotProvider", return_value=dot), \
                 mock.patch.object(rm.ke, "game_is_foreground", return_value=True), \
                 mock.patch.object(rm, "launch_live_map_preview", return_value=launch_result or lp.LiveMapPreviewHandle(proc=mock.Mock())) as launch, \
                 mock.patch.object(rm.MapRecordingWriter, "write", side_effect=KeyboardInterrupt):
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = rm.run_record(self._args(tmp, no_live))
            return rc, launch, out.getvalue(), err.getvalue()

    def test_record_map_starts_preview_after_writer_and_stops_it_on_exit(self):
        rc, launch, out, _ = self._run_hooked()
        self.assertEqual(rc, 130)
        launch.assert_called_once()
        path, baseline_bytes, name = launch.call_args.args
        self.assertEqual((Path(path).name, baseline_bytes, name), ("Demo.jsonl", 0, "Demo"))
        self.assertTrue(any("实时地图预览子进程已启动" in line for line in out.splitlines()))

    def test_record_map_no_live_map_skips_launch(self):
        _rc, launch, _out, _err = self._run_hooked(no_live=True)
        launch.assert_not_called()

    def test_record_map_launch_failure_warns_but_keeps_recording(self):
        rc, launch, out, _err = self._run_hooked(launch_result=lp.LiveMapPreviewHandle(error="Tk missing"))
        self.assertEqual(rc, 130)
        launch.assert_called_once()
        self.assertIn("][WARN][record] 实时地图预览子进程启动失败", out)
        self.assertIn("录制继续", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
