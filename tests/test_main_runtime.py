# -*- coding: utf-8 -*-
"""main.run_live 的离线接线冒烟：真实 main 主循环 + 假抓屏/假模型/假锚点/假执行器/假学习器。

不抓真实屏幕、不加载真实 ONNX、不调用 SendInput、不读写 data/ 下的学习账本。
只验证：navigator 的 Decision -> main 的 ATTACK(D)/持续靠近保持 -> 原执行器作业回收/急停收尾 全链路无异常。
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
import vision_core as vc  # noqa: E402
import keyboard_executor as ke  # noqa: E402
from navigator import WorldPos  # noqa: E402


class _FakeFuture:
    def __init__(self, executor: "FakeExecutor", cancel_event, keys: tuple[str, ...], timeline, kind: str) -> None:
        self.executor = executor
        self.cancel_event = cancel_event
        self.keys = tuple(keys)
        self.timeline = timeline
        self.kind = kind
        self._done = kind != "hold"
        self.cancelled = False

    def done(self) -> bool:
        if not self._done and self.cancel_event is not None and self.cancel_event.is_set():
            self._done = True
            self.cancelled = True
            self.executor._release(self.keys)
        return self._done

    def result(self):
        if self.cancelled:
            raise ke.PlaybackCancelledError("fake cancelled")
        return types.SimpleNamespace(completed=True, events=())


class FakeExecutor:
    """假执行器：D 出招/短时间线立即完成；长保持(MOVE/CLIMB_*)挂起到 cancel_event 置位，并模拟松键。"""
    last: "FakeExecutor | None" = None

    def __init__(self, on_event=None, target_hwnd=None, **kwargs) -> None:
        self.on_event = on_event
        self.target_hwnd = target_hwnd
        self._held: set[str] = set()
        self.last_release_errors: tuple[str, ...] = ()
        self.started: list[tuple[str, tuple[str, ...], float]] = []
        self.d_down_events: list[ke.ExecutedKeyEvent] = []
        self.closed = False
        FakeExecutor.last = self

    @property
    def held_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._held))

    def _release(self, keys) -> None:
        for k in tuple(keys):
            self._held.discard(k)

    def play_async(self, timeline, *, cancel_event=None):
        keys = tuple(dict.fromkeys(str(h.key) for h in timeline.holds))
        max_end = max(float(h.end) for h in timeline.holds) if timeline.holds else 0.0
        has_d = any(str(h.key).lower() == "d" for h in timeline.holds)
        kind = "finite" if (has_d or max_end <= 0.6) else "hold"
        self.started.append((kind, keys, max_end))
        if kind == "hold":
            self._held.update(keys)
        elif has_d:
            # D 出招：真实时间线里 d 在 turn lead 后按下；这里立即回调 on_event（main 的探针绑定逻辑与真实一致）。
            ev = ke.ExecutedKeyEvent(key="d", down=True, scheduled_offset_sec=0.07, actual_offset_sec=0.07, lag_ms=0.0, tag="attack")
            self.d_down_events.append(ev)
            if self.on_event is not None:
                self.on_event(ev)
        return _FakeFuture(self, cancel_event, keys, timeline, kind)

    def close(self, wait: bool = True) -> None:
        self.closed = True
        self._held.clear()


class FakeModel:
    def __init__(self, *args, **kwargs) -> None:
        self.frames = 0

    def detect(self, frame):
        self.frames += 1
        # 同层、圈内、已 observed 的稳定怪物框（屏幕中心 dx=+60, 底边 y2=feet=456）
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
        time.sleep(0.022)            # 让真实 tracker 累计 >=4帧且存续 >=0.20s；不抓任何真实画面
        return types.SimpleNamespace(shape=(768, 1366, 3), ndim=3)

    def close(self) -> None:
        self.closed = True


class FakeWorldProvider:
    def __init__(self, *args, **kwargs) -> None:
        self.calls = 0

    def get_world_pos(self, frame, now, **kwargs):
        self.calls += 1
        return WorldPos(25.5, 127.5, "minimap_yellow_dot")


class FakeRangeLearner:
    """不读写 data/ 的学习器替身；只实现 main 调用的接口。"""
    last: "FakeRangeLearner | None" = None

    def __init__(self, cfg=None, learning_enabled=True) -> None:
        self.cfg = types.SimpleNamespace(
            persist_path="<memory-only-test-ledger>", min_hits_for_range=3, active_probe_enabled=True,
            probe_growth_factor=1.25, probe_min_step_px=20.0, probe_tolerance_px=24.0, probe_confirm_misses=2,
            explore_probability=0.35, explore_band_upper_factor=1.30, converge_stable_hits=40,
        )
        self.load_warnings: list[str] = []
        self.last_save_error = None
        self.attack_decisions: list[tuple[str, float, float]] = []
        self.exploratory_fired = 0
        self.reach_x = float(getattr(FakeRangeLearner, "reach_x", 200.0))
        FakeRangeLearner.last = self

    def _estimate(self):
        rx = self.reach_x
        return types.SimpleNamespace(
            status="locked", ready=True, locked=True, reach_x=rx, reach_y_up=None, reach_y_down=None,
            p90_x=rx, p90_y_up=0.0, p90_y_down=0.0, recent_hits=10, x_samples=10, up_samples=0, down_samples=0,
            total_hits=10, total_misses=2, miss_rate=0.1, explore_attempts=2, explore_hits=1, explore_misses=1,
            explore_miss_rate=0.5, stable_hits=40, stable_hits_required=40, stable_px_threshold=3.0,
            probe_enabled=True, probe_low_px=rx, probe_high_px=None, probe_planned_px=None, probe_done=True,
            probe_attempts=3, probe_hits=2, probe_misses=1, max_cast_x=rx, gate_y_up=None, gate_y_down=None,
        )

    def get_estimate(self, skill):
        return self._estimate()

    def decide_attack(self, skill, abs_dx, dy, now=0.0):
        self.attack_decisions.append((skill, float(abs_dx), float(dy)))
        attack = bool(self.reach_x > 0.0 and abs_dx <= self.reach_x)
        mode = "locked" if attack else "approach"
        return types.SimpleNamespace(attack=attack, exploratory=False, probe=False, mode=mode, reason=mode, estimate=self._estimate())

    def note_exploratory_fired(self, skill, now, **kw):
        self.exploratory_fired += 1

    def record_confirmed_hit(self, *a, **kw):
        raise AssertionError("本冒烟不产生命中证据")

    def record_miss(self, *a, **kw):
        raise AssertionError("本冒烟不应到 MISS 截止")


class FakeHitDetector:
    def detect(self, frame, views, other_player_count=0, player_center=None, max_attack_distance_px=None):
        return types.SimpleNamespace(searched_tracks=tuple(int(v.track_id) for v in views), hp_bars=())


class MainRuntimeWiringTests(unittest.TestCase):
    def _run(self, *, reach_x: float, max_loops: int = 16, map_path="__default_explicit__", extra_patches=()):
        FakeRangeLearner.reach_x = reach_x
        FakeExecutor.last = None
        FakeRangeLearner.last = None
        loops = {"n": 0}

        def emergency_poll():
            loops["n"] += 1
            return loops["n"] > max_loops

        buf = io.StringIO()
        patches = [
            mock.patch.object(main.vc, "YoloOnnxModel", FakeModel),
            mock.patch.object(main, "PlayerPixelAnchor", FakeAnchor),
            mock.patch.object(main, "ScreenCapturer", FakeCapturer),
            mock.patch.object(main, "_find_game_window_exact", lambda _title: 12345),   # 不依赖真实游戏窗口
            mock.patch.object(main, "MinimapYellowDotProvider", FakeWorldProvider),
            mock.patch.object(main, "AttackRangeLearner", FakeRangeLearner),
            mock.patch.object(main, "RangeLearnConfig", lambda *a, **k: None),
            mock.patch.object(main, "HitFeedbackDetector", FakeHitDetector),
            mock.patch.object(main.ke, "KeyboardTimelineExecutor", FakeExecutor),
            mock.patch.object(main.ke, "_DefaultEmergencyPoll", lambda: emergency_poll),
            mock.patch.object(main.ke, "game_is_foreground", lambda *a, **k: True),
            *extra_patches,
        ]
        explicit = ROOT / "tests" / "__no_such_map__.json" if map_path == "__default_explicit__" else map_path
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            with contextlib.redirect_stdout(buf):
                rc = main.run_live(map_path=explicit)
        return rc, buf.getvalue(), FakeExecutor.last, FakeRangeLearner.last, loops["n"]

    def test_in_range_monster_triggers_only_skill_d_and_clean_shutdown(self):
        rc, log, ex, learner, loops = self._run(reach_x=200.0, max_loops=18)
        self.assertEqual(rc, 0)
        self.assertIn("STATE PATROL -> FIGHT_ON_PLATFORM", log)
        self.assertIn("ACTION ATTACK(D) #", log)
        self.assertEqual(len(ex.d_down_events), 1)                       # 唯一自动技能 D；没有 A/普通攻击
        self.assertTrue(all(ev.key == "d" for ev in ex.d_down_events))
        self.assertTrue(any(k == "finite" and "d" in keys for k, keys, _ in ex.started))
        self.assertEqual(learner.attack_decisions[-1][0], "skill_d")
        self.assertEqual({ev.key for ev in ex.d_down_events}, {"d"})
        self.assertTrue(ex.closed)
        self.assertEqual(ex.held_keys, ())
        self.assertIn("残留按键=()", log)
        self.assertIn("实际按D次数=1", log)
        self.assertIn("退出码=0", log)
        self.assertLess(loops, 25)

    def test_out_of_range_target_holds_direction_via_executor_then_emergency_releases(self):
        rc, log, ex, learner, loops = self._run(reach_x=0.0, max_loops=18)
        self.assertEqual(rc, 0)
        self.assertIn("STATE PATROL -> FIGHT_ON_PLATFORM", log)
        self.assertIn("[keys] START kind=MOVE keys=right", log)
        # 怪物确认前 PATROL 已先向右扫（token1）；确认后切 FIGHT_ON_PLATFORM，旧的松键取消，approach 重新起一条持续保持（token2）。
        # 之后同一方向多帧不再逐帧重发：整段 ~18 帧只有这两条 START。
        self.assertEqual(log.count("[keys] START kind=MOVE keys=right"), 2, log)
        self.assertIn("STATE PATROL -> FIGHT_ON_PLATFORM reason=monster_reachable_on_platform", log)
        self.assertIn("TARGET #", log)
        self.assertIn("route=same_platform", log)
        self.assertIn("END kind=MOVE keys=right token=1 reason=cancelled", log)
        self.assertIn("START kind=MOVE keys=right token=2", log)
        self.assertEqual(len([1 for k, keys, _ in ex.started if k == "hold" and "right" in keys]), 2)
        self.assertEqual(ex.d_down_events, [], "未进射程绝不出招")
        self.assertTrue(all(skill == "skill_d" for skill, _dx, _dy in learner.attack_decisions))
        # 急停/退出路径：main finally 先置 cancel 再 close；执行器（真实实现会有限重试松键）无残留
        self.assertTrue(ex.closed)
        self.assertEqual(ex.held_keys, ())
        self.assertIn("残留按键=()", log)
        self.assertIn("实际按D次数=0", log)
        self.assertIn("退出码=0", log)
        self.assertNotIn("forced", log.lower())


    def test_default_main_ocrs_minimap_name_and_loads_matching_map_without_timestamp(self):
        import json
        import tempfile
        from pathlib import Path

        class FakeNameReader:
            calls = 0

            def __init__(self, *a, **kwargs):
                self.error = self.last_error = None

            def read(self, frame):
                FakeNameReader.calls += 1
                return "测试地图1"

        with tempfile.TemporaryDirectory() as td:
            maps = Path(td) / "maps"
            maps.mkdir()
            (maps / "测试地图1.json").write_text(json.dumps({
                "map_name": "测试地图1", "coord_space": "minimap",
                "platforms": [{"id": "p0", "x1": 0.0, "x2": 400.0, "y": 127.5, "points": [[0.0, 127.5], [400.0, 127.5]]}],
                "ropes": [],
            }, ensure_ascii=False), encoding="utf-8")
            boot = types.SimpleNamespace(DATA_DIR=Path(td))
            rc, log, ex, _learner, _loops = self._run(
                reach_x=50.0, max_loops=18, map_path=None,
                extra_patches=[mock.patch.object(main, "MinimapNameReader", FakeNameReader), mock.patch.object(main.cfg, "DATA_DIR", Path(td))],
            )
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(FakeNameReader.calls, 1)
        self.assertIn("小地图地图名=「测试地图1」", log)
        self.assertIn("测试地图1.json", log)
        self.assertIn("地图：1 个平台 / 0 根粗绳", log)
        self.assertIn("STATE PATROL -> FIGHT_ON_PLATFORM", log)
        self.assertNotIn("正在识别小地图地图名", log)
        self.assertEqual(ex.held_keys, ())


if __name__ == "__main__":
    unittest.main(verbosity=2)
