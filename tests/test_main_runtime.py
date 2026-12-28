# -*- coding: utf-8 -*-
"""main.run_live 离线接线：真实 main 主循环 + 假抓屏/模型/锚点/执行器，无真实屏幕/ONNX/SendInput。

覆盖：Utility ATTACK 意图 -> 执行器 play_attack_async 在 D 前重新校验方向并回调 on_key_event -> 旧账本/探针不存在；
命中后验低 -> MOVE_TO 持续方向保持；D 真实按下开启无 ID 新血条采样。全部用内存网格，不写 data/。
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path
import time
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import main  # noqa: E402
import vision as vc  # noqa: E402
import keyboard_executor as ke  # noqa: E402
from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
from navigator import WorldPos  # noqa: E402


class _FakeFuture:
    def __init__(self, *, done=True, error=None, cancelled=False) -> None:
        self._done = done
        self._error = error
        self.cancelled = cancelled

    def done(self) -> bool:
        return self._done

    def result(self):
        if self._error is not None:
            raise self._error
        return types.SimpleNamespace(completed=True, events=())


class FakeExecutor:
    """假执行器：导航长保持由 cancel_event 结束；ATTACK 同步调用 resolver 两次模拟初始瞄准+D前最终复核。"""
    last: "FakeExecutor | None" = None

    def __init__(self, on_event=None, target_hwnd=None, **kwargs) -> None:
        self.on_event = on_event
        self.target_hwnd = target_hwnd
        self._held: set[str] = set()
        self.last_release_errors: tuple[str, ...] = ()
        self.started: list[tuple[str, tuple[str, ...], float]] = []
        self.d_down_events: list[ke.ExecutedKeyEvent] = []
        self.burst_down_events: list[ke.ExecutedKeyEvent] = []
        self.resolved_directions: list[str] = []
        self.on_resolve = None            # 可选测试钩子(第几次调用, 默认方向)->方向
        self.closed = False
        FakeExecutor.last = self

    @property
    def held_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._held))

    def play_async(self, timeline, *, cancel_event=None):
        keys = tuple(dict.fromkeys(str(h.key) for h in timeline.holds))
        max_end = max(float(h.end) for h in timeline.holds) if timeline.holds else 0.0
        burst_taps = sorted((h for h in timeline.holds if h.tag == "burst_attack"), key=lambda h: h.start)
        if burst_taps:
            # 非精准 Burst 走 play_async(KeyTimeline)：同步回放每一拍 D down，让 main 的 on_key_event 真实走到抑制分支。
            self.started.append(("burst", keys, max_end))
            for h in burst_taps:
                ev = ke.ExecutedKeyEvent(key=h.key, down=True, scheduled_offset_sec=float(h.start),
                                         actual_offset_sec=float(h.start), lag_ms=0.0, tag="burst_attack")
                self.burst_down_events.append(ev)
                if self.on_event is not None:
                    self.on_event(ev)
            return _FakeFuture()
        self.started.append(("hold", keys, max_end))
        self._held.update(keys)
        fut = _FakeFuture(done=False)

        def _done():
            if not fut._done and cancel_event is not None and cancel_event.is_set():
                fut._done = True
                fut.cancelled = True
                for k in keys:
                    self._held.discard(k)
            return fut._done
        fut.done = _done      # type: ignore[method-assign]
        fut.result = lambda: (_ for _ in ()).throw(ke.PlaybackCancelledError("fake cancelled")) if fut.cancelled else types.SimpleNamespace(completed=True, events=())  # type: ignore[method-assign]
        return fut

    def play_attack_async(self, *, attack_key, resolve_direction, turn_lead_sec, pulse_sec, follow_sec, cancel_event=None):
        d1 = resolve_direction()
        if d1 is None:
            return _FakeFuture(error=ke.PlaybackCancelledError("no live target"), cancelled=True)
        d2 = resolve_direction()
        if d2 is None:
            return _FakeFuture(error=ke.PlaybackCancelledError("target lost before D"), cancelled=True)
        self.resolved_directions.extend([str(d1), str(d2)])
        self.started.append(("attack", (attack_key,), pulse_sec))
        ev = ke.ExecutedKeyEvent(key=attack_key, down=True, scheduled_offset_sec=turn_lead_sec,
                                 actual_offset_sec=turn_lead_sec, lag_ms=0.0, tag="attack")
        self.d_down_events.append(ev)
        if self.on_event is not None:
            self.on_event(ev)
        return _FakeFuture()

    def close(self, wait: bool = True) -> None:
        self.closed = True
        self._held.clear()


class FakeModel:
    def __init__(self, *args, **kwargs) -> None:
        self.frames = 0

    def detect(self, frame):
        self.frames += 1
        # 当前帧无 ID 原始检测框：相对锚点(683,434)脚底偏移 dx=+60, dy=0，脚底456
        return [vc.Detection("monster", 0.92, 713.0, 396.0, 773.0, 456.0)]


class FakeAnchor:
    def __init__(self) -> None:
        self.available = True
        self.error = None
        self.searching = False
        self.search_stage = -1
        self.search_attempts = 0
        self.last_relock_stage = None
        self.resets = 0

    def locate(self, frame, now, fallback):
        return 683.0, 434.0, "nameplate"

    def reset(self) -> None:
        self.resets += 1


class FakeCapturer:
    def __init__(self) -> None:
        self.backend_name = "fake-dxcam"
        self._hwnd = None
        self.frames = 0
        self.closed = False

    def locate_client(self):
        return {"left": 0, "top": 0, "width": 1366, "height": 768}

    def grab(self):
        self.frames += 1
        time.sleep(0.022)
        return types.SimpleNamespace(shape=(768, 1366, 3), ndim=3)

    def close(self) -> None:
        self.closed = True


class FakeWorldProvider:
    def __init__(self, *args, **kwargs) -> None:
        self.calls = 0

    def get_world_pos(self, frame, now, **kwargs):
        self.calls += 1
        return WorldPos(25.5, 127.5, "minimap_yellow_dot")


class FakeTransparentOverlay:
    """假透明叠加层：只记录生命周期/收到的 BGRA 图层，不创建真实窗口。"""
    instances: list["FakeTransparentOverlay"] = []
    fail_updates = 0
    pause_gate: dict | None = None

    def __init__(self, x, y, width, height) -> None:
        self.x, self.y, self.w, self.h = x, y, width, height
        self.capture_excluded = True
        self.updates: list = []
        self.update_attempts = 0
        self.events: list[str] = []
        self.hidden = 0
        self.shown = 0
        self.closed = False
        FakeTransparentOverlay.instances.append(self)

    def update(self, layer) -> None:
        self.update_attempts += 1
        self.events.append("update")
        if self.update_attempts <= int(FakeTransparentOverlay.fail_updates):
            raise RuntimeError("injected overlay update failure")
        self.updates.append(layer)
        if FakeTransparentOverlay.pause_gate is not None:
            FakeTransparentOverlay.pause_gate["fg"] = False

    def hide(self) -> None:
        self.hidden += 1
        self.events.append("hide")
        if FakeTransparentOverlay.pause_gate is not None:
            FakeTransparentOverlay.pause_gate["fg"] = True

    def show(self) -> None:
        self.shown += 1
        self.events.append("show")

    def close(self) -> None:
        self.closed = True
        self.events.append("close")


class MainRuntimeWiringTests(unittest.TestCase):
    def _run(self, *, grid: HitRateGrid | None = None, max_loops: int = 12, map_path="__default_explicit__", extra_patches=(),
             overlay: bool = False, overlay_fail_updates: int = 0, overlay_pause_gate=None,
             bindings=None, skills_dir=None, use_real_grid: bool = False, burst_enabled: bool = False):
        FakeExecutor.last = None
        FakeTransparentOverlay.instances = []
        FakeTransparentOverlay.fail_updates = int(overlay_fail_updates)
        FakeTransparentOverlay.pause_gate = overlay_pause_gate
        loops = {"n": 0}

        def emergency_poll():
            loops["n"] += 1
            return loops["n"] > max_loops

        buf = io.StringIO()
        patches = [
            mock.patch.object(main.vc, "YoloOnnxModel", FakeModel),
            mock.patch.object(main, "PlayerPixelAnchor", FakeAnchor),
            mock.patch.object(main, "ScreenCapturer", FakeCapturer),
            mock.patch.object(main, "_find_game_window_exact", lambda _title: 12345),
            mock.patch.object(main, "MinimapYellowDotProvider", FakeWorldProvider),
            mock.patch.object(main, "detect_hp_bars", lambda frame, boxes: ()),
            mock.patch.object(main.ke, "KeyboardTimelineExecutor", FakeExecutor),
            mock.patch.object(main.ke, "_DefaultEmergencyPoll", lambda: emergency_poll),
            mock.patch.object(main.ke, "game_is_foreground", lambda *a, **k: True),
            # 原精准单刀/命中采样接线测试保持 HUMANLIKE_COMBAT_BURST_ENABLED=False；Burst 路径由专门用例打开。
            mock.patch.object(main.cfg, "HUMANLIKE_COMBAT_BURST_ENABLED", bool(burst_enabled)),
            *extra_patches,
        ]
        if not use_real_grid:
            patches.extend([
                mock.patch.object(main, "HitRateConfig", lambda *a, **k: HitRateConfig(persist_path=None)),
                mock.patch.object(main, "HitRateGrid", lambda cfg, **k: grid),
            ])
        if bindings is not None:
            patches.append(mock.patch.object(main.cfg, "SKILL_KEY_BINDINGS", bindings))
        if skills_dir is not None:
            patches.append(mock.patch.object(main.cfg, "SKILLS_DIR", Path(skills_dir)))
        explicit = ROOT / "tests" / "__no_such_map__.json" if map_path == "__default_explicit__" else map_path
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            with contextlib.redirect_stdout(buf):
                rc = main.run_live(map_path=explicit, overlay=overlay)
        return rc, buf.getvalue(), FakeExecutor.last, loops["n"]

    def test_in_range_monster_triggers_only_bound_skill_with_fresh_direction_and_clean_shutdown(self):
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        rc, log, ex, loops = self._run(grid=grid, max_loops=10)
        self.assertEqual(rc, 0)
        self.assertIn("][INFO][nav] DECISION ATTACK platform=__temp__ dir=right", log)
        self.assertIn("当前生效技能：key='a' skill='普通攻击' ratio=100", log)
        self.assertIn("ACTION ATTACK(skill=普通攻击,key=a) platform=__temp__ hint=right", log)
        self.assertIn("DISCARD bucket=- target_platform=__temp__ dir=right reason=temp_platform_not_learnable skill=普通攻击 key=a", log)
        self.assertEqual(ex.resolved_directions, ["right", "right"])
        self.assertEqual(len(ex.d_down_events), 1)
        self.assertTrue(all(ev.key == "a" for ev in ex.d_down_events))
        self.assertTrue(any(k == "attack" and keys == ("a",) for k, keys, _ in ex.started))
        self.assertEqual({ev.key for ev in ex.d_down_events}, {"a"})
        self.assertTrue(ex.closed)
        self.assertEqual(ex.held_keys, ())
        # 临时平台可临时出招，但绝不能写命中率网格/生成学习样本
        self.assertIn("][INFO][sample] DISCARD bucket=- target_platform=__temp__ dir=right reason=temp_platform_not_learnable", log)
        self.assertNotIn("][INFO][sample] START", log)
        self.assertEqual(grid.total_attempts, 0)
        self.assertIn("采样HIT=0 有效未命中=0 丢弃=1", log)
        self.assertIn("残留按键=()", log)
        self.assertIn("实际按技能键次数=1", log)
        self.assertIn("退出码=0", log)
        self.assertNotIn("ATTACK_CANCELLED", log)

    def test_reliable_bad_target_holds_direction_via_executor_then_emergency_releases(self):
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        for _ in range(8):
            grid.record(60.0, 0.0, hit=False)          # 该格8次失败成为可靠坏格 mean=0.1 < 0.5 -> MOVE_TO
        rc, log, ex, loops = self._run(grid=grid, max_loops=10)
        self.assertEqual(rc, 0)
        self.assertIn("][INFO][nav] DECISION MOVE_TO platform=__temp__ dir=right", log)
        self.assertEqual(log.count("][INFO][keys] START kind=MOVE keys=right"), 1)
        self.assertTrue(any(k == "hold" and keys == ("right",) for k, keys, _ in ex.started))
        self.assertEqual(ex.d_down_events, [], "后验命中率低时不 ATTACK，只保持方向靠近")
        self.assertTrue(ex.closed)
        self.assertEqual(ex.held_keys, ())
        self.assertIn("残留按键=()", log)
        self.assertIn("实际按技能键次数=0", log)
        self.assertIn("退出码=0", log)

    def test_new_hp_bar_after_real_d_down_records_hit_in_bucketed_grid_without_track_id(self):
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        state = {"pressed": False}

        def fake_bars(frame, boxes):
            if not state["pressed"]:
                return ()
            # D按下后目标附近出现新血条（只是像素框，无 track_id）
            return (types.SimpleNamespace(x=723, y=384, width=40, height=8),)

        orig_init = FakeExecutor.__init__

        def hooked_init(self, on_event=None, target_hwnd=None, **kw):
            orig_init(self, on_event=on_event, target_hwnd=target_hwnd, **kw)
            orig_cb = self.on_event

            def wrap(ev):
                state["pressed"] = True
                if orig_cb is not None:
                    orig_cb(ev)
            self.on_event = wrap
            hooked_init.wrapped = self

        import json
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            map_file = Path(td) / "test_p0.json"
            map_file.write_text(json.dumps({
                "map_name": "test_p0", "coord_space": "minimap",
                "platforms": [{"id": "p0", "x1": 0.0, "x2": 200.0, "y": 127.5,
                               "points": [[0.0, 127.5], [200.0, 127.5]]}],
                "ropes": [],
            }, ensure_ascii=False), encoding="utf-8")
            rc, log, ex, loops = self._run(grid=grid, max_loops=40, map_path=map_file,
                                           extra_patches=[mock.patch.object(FakeExecutor, "__init__", hooked_init),
                                                          mock.patch.object(main, "detect_hp_bars", fake_bars)])
        self.assertEqual(rc, 0)
        self.assertIn("][INFO][nav] DECISION ATTACK platform=p0", log)
        self.assertIn("][INFO][sample] START bucket=(3, 0) target_platform=p0", log)
        self.assertIn("][INFO][learn] HIT bucket=(3, 0)", log)
        self.assertNotIn("temp_platform_not_learnable", log)
        self.assertEqual((grid.total_hits, grid.total_attempts), (1, 1))
        cell = grid.cell(3, 0)
        self.assertEqual((cell.hits, cell.attempts), (1, 1))

    def test_flat_nonprecision_attack_uses_burst_and_suppresses_single_hit_sampling(self):
        """平地 precision=False：主循环走 play_async(Burst KeyTimeline)，多拍 D 不开启/丢弃 HpBarSampler。"""
        import json
        import re
        import tempfile
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        with tempfile.TemporaryDirectory() as td:
            map_file = Path(td) / "test_p0.json"
            map_file.write_text(json.dumps({
                "map_name": "test_p0", "coord_space": "minimap",
                "platforms": [{"id": "p0", "x1": 0.0, "x2": 200.0, "y": 127.5,
                               "points": [[0.0, 127.5], [200.0, 127.5]]}],
                "ropes": [],
            }, ensure_ascii=False), encoding="utf-8")
            rc, log, ex, loops = self._run(grid=grid, max_loops=40, map_path=map_file, burst_enabled=True)
        self.assertEqual(rc, 0)
        self.assertIn("][INFO][nav] DECISION ATTACK platform=p0", log)
        rounds = re.findall(r"ACTION BURST\(skill=.*?\) platform=p0 precision=False taps=(\d+) dir_overlap=([01]) micro_move=([01]) duration_ms=(\d+) rest_ms=(\d+)", log)
        self.assertTrue(rounds, log[-2500:])
        planned_taps = [int(r[0]) for r in rounds]
        self.assertTrue(all(1 <= n <= 41 for n in planned_taps), planned_taps)
        for _taps, _dirov, _micro, duration, rest in rounds:
            self.assertTrue(100 <= int(duration) <= 8000, duration)      # 相对时间线时长，绝不是绝对 perf_counter
            self.assertTrue(300 <= int(rest) <= 1600, rest)
        self.assertNotIn("ACTION ATTACK(", log, "平地已启用 Burst，不应同时走旧精准 play_attack")
        self.assertEqual(ex.resolved_directions, [], "Burst 分支不调用精准 play_attack 的方向复核")
        self.assertTrue(ex.started and ex.started[0][0] == "burst", ex.started)
        self.assertTrue(any(k == "burst" for k, _keys, _d in ex.started), ex.started)
        self.assertFalse(any(k == "attack" for k, _keys, _d in ex.started), ex.started)
        self.assertEqual(len(ex.burst_down_events), sum(planned_taps), "每一拍 D down 都真实经过 main 回调")
        self.assertTrue(all(ev.key == "d" for ev in ex.burst_down_events))
        self.assertIn(f"非精准Burst轮数={len(rounds)} Burst内按D次数={sum(planned_taps)}", log)
        self.assertIn("采样HIT=0 有效未命中=0 丢弃=0", log)
        self.assertNotIn("][INFO][sample] START", log)
        self.assertNotIn("][INFO][sample] DISCARD", log)
        self.assertEqual((grid.total_hits, grid.total_attempts), (0, 0), "非精准 Burst 不写单刀命中率网格")
        self.assertEqual(ex.held_keys, ())
        self.assertIn("本轮不写单刀命中采样", log)
        self.assertIn("残留按键=()", log)

    def test_default_binding_persists_empty_profile_under_data_skills_json_and_jpg(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            skills = Path(td) / "skills"
            rc, log, ex, _loops = self._run(use_real_grid=True, skills_dir=skills, max_loops=8)
            self.assertEqual(rc, 0)
            self.assertEqual({ev.key for ev in ex.d_down_events}, {"a"})
            self.assertEqual(sorted(p.name for p in skills.iterdir()), ["普通攻击.html", "普通攻击.jpg", "普通攻击.json"])
            import json
            doc = json.loads((skills / "普通攻击.json").read_text(encoding="utf-8"))
            self.assertEqual(doc["skill"], "普通攻击")
            self.assertEqual(doc["cells"], [])
            self.assertIn(f"JSON={skills / '普通攻击.json'}", log)
            self.assertIn(f"预览={skills / '普通攻击.jpg'}", log)
            self.assertIn("结束摘要：实际按技能键次数=1", log)
            self.assertNotIn("按D", log)
            self.assertNotIn("ATTACK(D)", log)

    def test_custom_single_binding_uses_its_own_key_skill_and_profile_files(self):
        import json
        import tempfile
        binding = [{"key": "d", "skill": "魔法双击", "ratio": 100}]
        with tempfile.TemporaryDirectory() as td:
            skills = Path(td) / "skills"
            rc, log, ex, _loops = self._run(use_real_grid=True, skills_dir=skills, bindings=binding, max_loops=8)
            self.assertEqual(rc, 0)
            self.assertEqual({ev.key for ev in ex.d_down_events}, {"d"})
            self.assertEqual([keys for k, keys, _ in ex.started if k == "attack"], [("d",)])
            self.assertIn("当前生效技能：key='d' skill='魔法双击' ratio=100", log)
            self.assertIn("ACTION ATTACK(skill=魔法双击,key=d)", log)
            self.assertEqual(sorted(p.name for p in skills.iterdir()), ["魔法双击.html", "魔法双击.jpg", "魔法双击.json"])
            self.assertEqual(json.loads((skills / "魔法双击.json").read_text(encoding="utf-8"))["skill"], "魔法双击")
            self.assertFalse((skills / "普通攻击.json").exists())

    def test_multiple_positive_bindings_use_only_first_enabled_in_this_phase(self):
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        binding = [{"key": "a", "skill": "普通攻击", "ratio": 30}, {"key": "d", "skill": "魔法双击", "ratio": 70}]
        rc, log, ex, _loops = self._run(grid=grid, bindings=binding, max_loops=9)
        self.assertEqual(rc, 0)
        self.assertEqual({ev.key for ev in ex.d_down_events}, {"a"})
        self.assertEqual([keys for k, keys, _ in ex.started if k == "attack"], [("a",)])
        self.assertIn("本期单技能模式：按绑定顺序仅使用首个生效技能 key='a' skill='普通攻击' ratio=30", log)
        self.assertIn("ACTION ATTACK(skill=普通攻击,key=a)", log)
        self.assertNotIn("ACTION ATTACK(skill=魔法双击,key=d)", log)
        self.assertNotIn("ACTION ATTACK(skill=魔法双击", log)

    def test_invalid_bindings_fail_before_any_model_or_key_action(self):
        binding = [{"key": "a", "skill": "普通攻击", "ratio": 90}]
        rc, log, ex, loops = self._run(bindings=binding, max_loops=5)
        self.assertEqual(rc, 1)
        self.assertIsNone(ex)
        self.assertEqual(loops, 0)
        self.assertIn("技能按键绑定配置无效", log)
        self.assertIn("ratio 总和必须等于100", log)

    def test_overlay_is_optional_and_disabled_path_never_creates_window(self):
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        rc, log, ex, _loops = self._run(grid=grid, max_loops=5,
                                        extra_patches=[mock.patch.object(main, "TransparentOverlay", FakeTransparentOverlay)])
        self.assertEqual(rc, 0)
        self.assertEqual(FakeTransparentOverlay.instances, [], "默认不开启 --overlay，不创建窗口、不增加逐帧绘制")
        self.assertNotIn("--overlay：", log)
        self.assertEqual(len(ex.d_down_events), 1)

    def test_overlay_enabled_draws_same_main_frame_scores_confidence_and_actual_attack_border(self):
        import numpy as np
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        rc, log, ex, _loops = self._run(grid=grid, max_loops=10, overlay=True,
                                        extra_patches=[mock.patch.object(main, "TransparentOverlay", FakeTransparentOverlay)])
        self.assertEqual(rc, 0)
        self.assertEqual(len(FakeTransparentOverlay.instances), 1)
        ov = FakeTransparentOverlay.instances[0]
        self.assertTrue(ov.closed)
        self.assertGreaterEqual(len(ov.updates), 1, "主循环每帧把真实状态交给同进程叠加层")
        layer = ov.updates[0]
        self.assertEqual(layer.shape, (768, 1366, 4))
        # FakeModel 原始检测 confidence=0.92；main 的未知格 Utility 分 >0，且实际 step.fight 攻击这只怪 -> 粗绿边框。
        import debug_overlay
        col = debug_overlay.ATTACK_HINT_BGR
        green = (layer[:, :, 0] == col[0]) & (layer[:, :, 1] == col[1]) & (layer[:, :, 2] == col[2]) & (layer[:, :, 3] == 255)
        self.assertGreater(int(green.sum()), 250, "真实 step.fight 指向的怪应为粗亮绿圆角框")
        self.assertIn("--overlay：本进程内置只读叠加层已启用", log)
        self.assertEqual(len(ex.d_down_events), 1, "叠加层只是附件，不改变真实出招")
        self.assertTrue(ex.closed)
        self.assertNotIn("WARN debug overlay", log)

    def test_overlay_init_failure_only_warns_and_main_still_attacks_cleanly(self):
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        rc, log, ex, _loops = self._run(
            grid=grid, max_loops=10, overlay=True,
            extra_patches=[mock.patch.object(main, "TransparentOverlay", side_effect=OSError("no display window"))],
        )
        self.assertEqual(rc, 0)
        self.assertEqual(FakeTransparentOverlay.instances, [])
        self.assertEqual(len(ex.d_down_events), 1)
        self.assertTrue(ex.closed)
        self.assertEqual(log.count("][WARN][main] debug overlay 初始化 失败"), 1)
        self.assertIn("no display window", log)
        self.assertIn("自动流程继续", log)
        self.assertNotIn("找不到标题严格为", log)

    def test_overlay_update_failure_only_disables_display_and_does_not_break_attack_or_cleanup(self):
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        rc, log, ex, _loops = self._run(grid=grid, max_loops=12, overlay=True, overlay_fail_updates=1,
                                        extra_patches=[mock.patch.object(main, "TransparentOverlay", FakeTransparentOverlay)])
        self.assertEqual(rc, 0)
        ov = FakeTransparentOverlay.instances[0]
        self.assertTrue(ov.closed)
        self.assertEqual(ov.update_attempts, 1, "失败一次后永久禁用显示，不每帧刷异常/重试")
        self.assertEqual(len(ex.d_down_events), 1, "显示异常不能阻止 main 实际攻击")
        self.assertTrue(ex.closed)
        self.assertEqual(ex.held_keys, ())
        self.assertEqual(log.count("][WARN][main] debug overlay 绘制/更新 失败"), 1)
        self.assertIn("仅禁用叠加层，自动流程继续", log)
        self.assertIn("实际按技能键次数=1", log)
        self.assertIn("退出码=0", log)

    def test_overlay_hides_on_foreground_pause_shows_on_resume_and_resets_presenter(self):
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        gate = {"fg": True}
        created = []
        OriginalPresenter = main.LiveOverlayPresenter

        class CountingPresenter(OriginalPresenter):
            def __init__(self):
                super().__init__()
                self.reset_calls = 0
                created.append(self)

            def reset(self):
                self.reset_calls += 1
                super().reset()

        rc, log, ex, _loops = self._run(
            grid=grid, max_loops=14, overlay=True, overlay_pause_gate=gate,
            extra_patches=[mock.patch.object(main, "TransparentOverlay", FakeTransparentOverlay),
                           mock.patch.object(main.ke, "game_is_foreground", lambda *a, **k: gate["fg"]),
                           mock.patch.object(main, "LiveOverlayPresenter", CountingPresenter)],
        )
        self.assertEqual(rc, 0)
        ov = FakeTransparentOverlay.instances[0]
        self.assertGreaterEqual(ov.hidden, 1)
        self.assertGreaterEqual(ov.shown, 1)
        self.assertTrue(ov.closed)
        # 第一次 update -> 假 Overlay 让游戏失焦 -> hide -> hide 让游戏回前台 -> show -> 继续 update。
        first_hide = ov.events.index("hide")
        first_show = ov.events.index("show")
        self.assertLess(first_hide, first_show)
        self.assertGreaterEqual(ov.events.count("update"), 2)
        self.assertIn("游戏不在前台", log)
        self.assertIn("游戏回到前台：恢复运行", log)
        self.assertTrue(ex.closed)
        self.assertEqual(len(created), 1)
        self.assertGreaterEqual(created[0].reset_calls, 3, "启用时初始化1次 + 失焦暂停1次 + 回前台恢复1次，清理诊断用宏目标锁存")

    def test_default_main_ocrs_minimap_name_and_loads_matching_map_without_timestamp(self):
        import json
        import tempfile

        class FakeNameReader:
            calls = 0

            def __init__(self, *a, **kwargs):
                self.error = self.last_error = None

            def read(self, frame):
                FakeNameReader.calls += 1
                return "测试地图1"

        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        with tempfile.TemporaryDirectory() as td:
            maps = Path(td) / "maps"
            maps.mkdir()
            (maps / "测试地图1.json").write_text(json.dumps({
                "map_name": "测试地图1", "coord_space": "minimap",
                "platforms": [{"id": "p0", "x1": 0.0, "x2": 400.0, "y": 127.5, "points": [[0.0, 127.5], [400.0, 127.5]]}],
                "ropes": [],
            }, ensure_ascii=False), encoding="utf-8")
            rc, log, ex, _loops = self._run(
                grid=grid, max_loops=12, map_path=None,
                extra_patches=[mock.patch.object(main, "MinimapNameReader", FakeNameReader), mock.patch.object(main.cfg, "DATA_DIR", Path(td))],
            )
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(FakeNameReader.calls, 1)
        self.assertIn("小地图地图名=「测试地图1」", log)
        self.assertIn("测试地图1.json", log)
        self.assertIn("地图：1 个平台 / 0 根粗绳", log)
        self.assertEqual(ex.held_keys, ())

    def test_main_auto_map_disambiguates_roman_i_misread_only_when_library_candidate_is_unique(self):
        import json
        import tempfile

        class FakeNameReader:
            calls = 0

            def __init__(self, *a, **kwargs):
                self.error = self.last_error = None

            def read(self, frame):
                FakeNameReader.calls += 1
                return "测试地图Ⅰ"       # OCR 把双竖笔Ⅱ误读成单竖笔Ⅰ

        doc = {"map_name": "测试地图Ⅱ", "coord_space": "minimap",
               "platforms": [{"id": "p0", "x1": 0.0, "x2": 400.0, "y": 127.5, "points": [[0.0, 127.5], [400.0, 127.5]]}],
               "ropes": []}
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        with tempfile.TemporaryDirectory() as td:
            maps = Path(td) / "maps"
            maps.mkdir()
            (maps / "测试地图Ⅱ.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            rc, log, ex, _loops = self._run(
                grid=grid, max_loops=12, map_path=None,
                extra_patches=[mock.patch.object(main, "MinimapNameReader", FakeNameReader), mock.patch.object(main.cfg, "DATA_DIR", Path(td))],
            )
            self.assertEqual(rc, 0)
            self.assertIn("小地图地图名OCR=「测试地图Ⅰ」-> 地图库规范名=「测试地图Ⅱ」", log)
            self.assertIn("地图：1 个平台 / 0 根粗绳", log)
            self.assertIn("测试地图Ⅱ.json", log)
            self.assertEqual(ex.held_keys, ())

    def test_main_auto_map_ambiguous_roman_candidates_never_guesses_and_degrades_after_retries(self):
        import json
        import tempfile

        class FakeNameReader:
            def __init__(self, *a, **kwargs):
                self.error = self.last_error = None

            def read(self, frame):
                return "测试地图Ⅰ"

        doc = {"map_name": "测试地图Ⅱ", "coord_space": "minimap",
               "platforms": [{"id": "p0", "x1": 0.0, "x2": 400.0, "y": 127.5, "points": [[0.0, 127.5], [400.0, 127.5]]}],
               "ropes": []}
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        with tempfile.TemporaryDirectory() as td:
            maps = Path(td) / "maps"
            maps.mkdir()
            for suffix in ("Ⅱ", "Ⅲ"):
                (maps / f"测试地图{suffix}.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            rc, log, ex, _loops = self._run(
                grid=grid, max_loops=12, map_path=None,
                extra_patches=[mock.patch.object(main, "MinimapNameReader", FakeNameReader), mock.patch.object(main.cfg, "DATA_DIR", Path(td))],
            )
            self.assertEqual(rc, 0)
            self.assertIn("存在多个同基础地名的罗马后缀候选，无法可靠消歧", log)
            self.assertIn("本次退化为临时平台；可用 --map 指定明确地图", log)
            self.assertNotIn("地图：1 个平台 / 0 根粗绳", log)
            self.assertNotIn("测试地图Ⅱ.json", log)
            self.assertNotIn("测试地图Ⅲ.json", log)
            self.assertEqual(ex.held_keys, ())


if __name__ == "__main__":
    unittest.main(verbosity=2)
