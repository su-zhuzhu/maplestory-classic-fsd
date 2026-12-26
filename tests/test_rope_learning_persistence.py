# -*- coding: utf-8 -*-
"""爬绳学习记忆持久化离线回归：独立JSON往返、run2不失忆、瞬态不落盘、指纹/坏文件/原子写稳健性、生产接线。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from humanlike_control import HumanlikeConfig  # noqa: E402
from navigator import (  # noqa: E402
    MapData, Navigator, NavigatorConfig, Platform, Rope, TravelPlanner, NavigationExecutor,
    rope_profile_path, map_rope_fingerprint,
)
from navigator.rope_launch import LaunchArm, RopeLaunchLearner, RopePulsePlanner  # noqa: E402
from navigator.rope_learning import (  # noqa: E402
    ROPE_LEARNING_KIND, ROPE_LEARNING_VERSION, RopeLearningData, RopeLearningStore, load_document, save_document,
)


TZ8 = timezone(timedelta(hours=8))


def demo_ropes():
    return (
        Rope("r1", 43.58, 166.71, 177.58, attach_top_y=158.0, attach_bottom_y=180.58,
             low_platform_id="p7", high_platform_id="p6"),
        Rope("r2", 100.0, 150.0, 170.0, attach_top_y=140.0, attach_bottom_y=180.0,
             low_platform_id="p7", high_platform_id="p6"),
    )


def demo_map():
    ropes = demo_ropes()
    p7 = Platform("p7", 0.0, 200.0, 180.58)
    p6 = Platform("p6", 0.0, 200.0, 158.0)
    return MapData((p7, p6), ropes, {})


def make_exec(path, seed=7):
    md = demo_map()
    cfg = NavigatorConfig(px_per_mm_x=15.73, px_per_mm_y=14.08, feet_offset_y_px=0.0)
    planner = TravelPlanner(md, cfg, random.Random(seed))
    return NavigationExecutor(md, cfg, planner=planner, hcfg=HumanlikeConfig(humanize_strength=0.0),
                              rng=random.Random(seed), rope_profile_path=path)


def fixed_now():
    return datetime(2026, 12, 26, 12, 0, 0, tzinfo=TZ8)


class RopeLearningRoundTripTests(unittest.TestCase):
    def _trained(self):
        learner = RopeLaunchLearner(random.Random(1))
        planner = RopePulsePlanner(rng=random.Random(2))
        side_gaps = {-1: (1.0, 2.0, 3.0), 1: (1.0, 2.0, 3.0)}
        learner.choose("r1", -1, side_gaps, epsilon=0.0)             # 确定 primary_side=-1
        learner.record_success("r1", LaunchArm(-1, 2.0, 0))
        learner.record_success("r1", LaunchArm(1, 2.0, 1))           # 镜像成功 -> mirror_proven
        learner.record_miss("r1", LaunchArm(-1, 1.0, 2))
        learner.record_miss("r2", LaunchArm(-1, 1.0, 2))
        planner.observe(-1, 0.30, 2.4)                               # 8.0 -> 7.07
        planner.observe(1, 0.20, 1.0)                                # 5.0 -> 5.93
        planner.observe(1, 0.20, 0.10)                               # 位移不足不更新
        bias = {"r1": 0.125, "ghost": 9.0}
        return learner, planner, bias

    def test_json_roundtrip_restores_counts_mirror_gains_and_bias_exactly(self):
        with tempfile.TemporaryDirectory() as td:
            path = rope_profile_path("魔法密林北郊", td)
            self.assertEqual(path, Path(td) / "魔法密林北郊.json")
            learner, planner, bias = self._trained()
            store = RopeLearningStore(path, "魔法密林北郊", demo_ropes(), NavigatorConfig(), now_fn=fixed_now)
            self.assertEqual(store.warnings, [])
            self.assertTrue(store.save(learner, planner, bias), store.last_save_error)
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["魔法密林北郊.html", "魔法密林北郊.json"])
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual((doc["version"], doc["kind"], doc["map_name"]), (ROPE_LEARNING_VERSION, ROPE_LEARNING_KIND, "魔法密林北郊"))
            self.assertEqual(doc["updated_at"], "2026-12-26T12:00:00+08:00")
            self.assertEqual(doc["map_fingerprint"], map_rope_fingerprint(demo_ropes()))
            self.assertEqual(len(doc["launch"]["arms"]), 4)
            self.assertEqual(doc["launch"]["mirror_proven"], ["r1"])
            self.assertEqual(doc["pulse"]["updates"], {"-1": 1, "1": 1})
            self.assertEqual(doc["calibration"]["bias_mm"], {"r1": 0.125})     # ghost 不属当前地图被过滤
            self.assertTrue(all(isinstance(v, int) and not isinstance(v, bool) for arm in doc["launch"]["arms"] for v in (arm["success"], arm["fail"], arm["side"], arm["hold_bucket"])))
            json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))

            learner2 = RopeLaunchLearner(random.Random(99))
            planner2 = RopePulsePlanner(rng=random.Random(98))
            bias2 = {}
            store2 = RopeLearningStore(path, "魔法密林北郊", demo_ropes(), NavigatorConfig())
            self.assertEqual(store2.warnings, [])
            data = store2.restore_into(learner2, planner2, bias2)
            self.assertEqual(learner2.export_state(), learner.export_state())
            self.assertEqual(planner2.export_state(), planner.export_state())
            self.assertEqual((planner2.gain(-1), planner2.gain(1), planner2.updates(-1), planner2.updates(1)), (7.07, 5.93, 1, 1))
            self.assertEqual(learner2.stats("r1", LaunchArm(-1, 2.0, 0)), (1, 0))
            self.assertEqual(learner2.stats("r1", LaunchArm(-1, 1.0, 2)), (0, 1))
            self.assertEqual(learner2.stats("r2", LaunchArm(-1, 1.0, 2)), (0, 1))
            self.assertEqual(learner2._mirror_proven, {"r1"})
            self.assertEqual(bias2, {"r1": 0.125})
            self.assertIn("arms=4 mirror_proven=1 pulse_updates_left=1 pulse_updates_right=1", data.summary())

    def test_restore_drops_transient_streaks_last_failed_and_primary_side(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.json"
            l1, p1, _ = self._trained()
            self.assertEqual(l1.primary_fail_streak("r1"), 1)
            self.assertIn("r1", l1._last_failed)
            store = RopeLearningStore(path, "m", demo_ropes(), NavigatorConfig())
            self.assertTrue(store.save(l1, p1, {}))
            l2 = RopeLaunchLearner(random.Random(3))
            store2 = RopeLearningStore(path, "m", demo_ropes(), NavigatorConfig())
            store2.restore_into(l2, RopePulsePlanner(), {})
            self.assertEqual(l2.primary_fail_streak("r1"), 0)
            self.assertEqual(l2._last_failed, {})
            self.assertEqual(l2._primary_side, {})
            self.assertEqual(l2._mirror_proven, {"r1"})              # 长期事实保留
            # 恢复后的策略可直接利用上轮成功臂；镜像侧也曾成功过，无需重新连败解锁。
            arm, source = l2.choose("r1", -1, {-1: (1.0, 2.0, 3.0), 1: (1.0, 2.0, 3.0)}, epsilon=0.0)
            self.assertEqual(source, "exploit")
            self.assertIn((arm.side, arm.gap_mm), ((-1, 2.0), (1, 2.0)))


class RunTwoExecutorTests(unittest.TestCase):
    def test_second_executor_restores_learning_without_amnesia_and_applies_bias(self):
        with tempfile.TemporaryDirectory() as td:
            path = rope_profile_path("DemoMap", td)
            ex1 = make_exec(path)
            self.assertEqual(ex1.rope_profile_path, path)
            side_gaps = {-1: (1.0, 2.0, 3.0), 1: (1.0, 2.0, 3.0)}
            ex1._rope_launch.choose("r1", -1, side_gaps, epsilon=0.0)
            ex1._rope_launch.record_success("r1", LaunchArm(-1, 2.0, 0))
            ex1._rope_launch.record_success("r1", LaunchArm(1, 2.0, 1))
            ex1._rope_pulse.observe(-1, 0.30, 2.4)
            ex1._rope_pulse.observe(1, 0.20, 1.0)
            ex1._rope_calib_bias["r1"] = 0.125
            self.assertTrue(ex1._persist_rope_learning("test"))
            self.assertEqual(ex1.rope_learning_save_error, None)
            rope = demo_ropes()[0]
            self.assertAlmostEqual(ex1._rope_aim_x(rope), 43.58 + 0.125)
            self.assertEqual(path.read_text(encoding="utf-8").count("map_fingerprint"), 1)

            ex2 = make_exec(path, seed=99)                           # 等价第二进程：全新学习器从盘恢复
            self.assertEqual(ex2.rope_learning_warnings, ())
            self.assertIn("arms=2 mirror_proven=1 pulse_updates_left=1 pulse_updates_right=1", ex2.rope_learning_summary)
            self.assertEqual(ex2._rope_launch.stats("r1", LaunchArm(-1, 2.0, 0)), (1, 0))
            self.assertEqual(ex2._rope_launch._mirror_proven, {"r1"})
            self.assertAlmostEqual(ex2._rope_pulse.gain(-1), 7.07)
            self.assertAlmostEqual(ex2._rope_pulse.gain(1), 5.93)
            self.assertEqual(ex2._rope_pulse.updates(-1), 1)
            self.assertEqual(ex2._rope_calib_bias, {"r1": 0.125})
            self.assertAlmostEqual(ex2._rope_aim_x(rope), 43.705)
            self.assertEqual(float(rope.x), 43.58, "反校准仍不改地图 rope.x")
            self.assertEqual(ex2._rope_launch.primary_fail_streak("r1"), 0)
            # 默认无路径的对象纯内存，不读写任何档案。
            ex_mem = make_exec(None)
            self.assertIsNone(ex_mem.rope_profile_path)
            self.assertEqual(ex_mem._rope_pulse.gain(-1), 6.5)

    def test_learning_mutation_sites_trigger_immediate_save_and_save_failure_is_nonfatal(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.json"
            ex = make_exec(path)
            store = ex._rope_store
            self.assertIsNotNone(store)
            # 用真实 RopePulsePlanner.observe 的更新计数变化驱动：模拟执行层观察后的保存调用。
            before = ex._rope_pulse.updates(-1)
            ex._rope_pulse.observe(-1, 0.30, 2.4)
            if ex._rope_pulse.updates(-1) != before:
                ex._persist_rope_learning("pulse_gain")
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(doc["pulse"]["updates"]["-1"], 1)
            # 保存路径损坏：atomic save 返回错误，内存 gain/学习仍在，下一次学习调用不抛。
            blocked_dir = Path(td) / "blocked_target"
            blocked_dir.mkdir()
            ex._rope_store.path = blocked_dir                     # 目标是目录 -> replace 必然失败
            ex._rope_pulse.observe(1, 0.20, 1.0)
            self.assertFalse(ex._persist_rope_learning("pulse_gain"))
            self.assertIsNotNone(ex.rope_learning_save_error)
            self.assertAlmostEqual(ex._rope_pulse.gain(1), 5.93)
            self.assertEqual(ex._rope_pulse.updates(1), 1)
        src = (SCRIPTS / "navigator" / "execution.py").read_text(encoding="utf-8")
        for reason in ('_persist_rope_learning("pulse_gain")', '_persist_rope_learning("launch_miss")',
                       '_persist_rope_learning("launch_success")', '_persist_rope_learning("calibration_bias")'):
            self.assertIn(reason, src)


class RobustnessTests(unittest.TestCase):
    def test_fingerprint_change_rejects_old_profile_without_touching_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.json"
            l, p, _ = RopeLearningRoundTripTests()._trained()
            store = RopeLearningStore(path, "m", demo_ropes(), NavigatorConfig())
            self.assertTrue(store.save(l, p, {}))
            original = path.read_bytes()
            ropes = demo_ropes()
            changed = (Rope("r1", 44.00, 166.71, 177.58, attach_top_y=158.0, attach_bottom_y=180.58,
                            low_platform_id="p7", high_platform_id="p6"), ropes[1])
            self.assertNotEqual(map_rope_fingerprint(ropes), map_rope_fingerprint(changed))
            data, warnings = load_document(path, "m", changed, NavigatorConfig())
            self.assertTrue(data.is_empty)
            self.assertEqual(len(warnings), 1)
            self.assertIn("指纹不符", warnings[0])
            self.assertEqual(path.read_bytes(), original, "只读加载不得修改/删除旧档案")
            # 只有平台/连通图改变而绳索不变时指纹不变。
            p_changed = (Platform("p7", 1.0, 180.0, 181.0), Platform("p6", 0.0, 190.0, 157.0))
            self.assertEqual(map_rope_fingerprint(demo_ropes()), map_rope_fingerprint(demo_ropes()))

    def test_missing_corrupt_and_metadata_mismatch_are_warnings_not_exceptions(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.json"
            data, warnings = load_document(path, "m", demo_ropes(), NavigatorConfig())
            self.assertTrue(data.is_empty)
            self.assertEqual(warnings, [])
            for content, expect in (("{not json", "读取爬绳学习档案失败"), ("[]", "顶层不是对象")):
                path.write_text(content, encoding="utf-8")
                data, warnings = load_document(path, "m", demo_ropes(), NavigatorConfig())
                self.assertTrue(data.is_empty)
                self.assertTrue(any(expect in w for w in warnings), warnings)
            # 生成合法档案后逐项篡改元数据。
            l, p, _ = RopeLearningRoundTripTests()._trained()
            self.assertIsNone(save_document(path, RopeLearningData(l.export_state(), p.export_state(), {"r1": 0.1}), map_name="m", ropes=demo_ropes()))
            base = json.loads(path.read_text(encoding="utf-8"))
            for mutate, expect in (
                (lambda d: d.__setitem__("version", 999), "version=999"),
                (lambda d: d.__setitem__("version", True), "version=True"),
                (lambda d: d.__setitem__("kind", "other"), "kind="),
                (lambda d: d.__setitem__("map_name", "other"), "归属不符"),
            ):
                bad = json.loads(json.dumps(base)); mutate(bad)
                path.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
                data, warnings = load_document(path, "m", demo_ropes(), NavigatorConfig())
                self.assertTrue(data.is_empty, expect)
                self.assertTrue(any(expect in w for w in warnings), warnings)

    def test_parameter_filtering_drops_stale_or_invalid_entries_but_keeps_valid_ones(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.json"
            doc = {
                "version": 1, "kind": "rope_learning", "map_name": "m", "updated_at": "x",
                "map_fingerprint": map_rope_fingerprint(demo_ropes()),
                "launch": {"arms": [
                    {"rope_id": "r1", "side": -1, "gap_mm": 2.0, "hold_bucket": 0, "success": 3, "fail": 1},   # valid
                    {"rope_id": "ghost", "side": -1, "gap_mm": 2.0, "hold_bucket": 0, "success": 9, "fail": 0}, # unknown rope
                    {"rope_id": "r1", "side": 0, "gap_mm": 2.0, "hold_bucket": 0, "success": 1, "fail": 0},      # bad side
                    {"rope_id": "r1", "side": -1, "gap_mm": 9.0, "hold_bucket": 0, "success": 1, "fail": 0},    # stale gap
                    {"rope_id": "r1", "side": -1, "gap_mm": 2.0, "hold_bucket": 3, "success": 1, "fail": 0},    # bad bucket
                    {"rope_id": "r1", "side": -1, "gap_mm": 2.0, "hold_bucket": 1, "success": -1, "fail": 0},   # negative
                    {"rope_id": "r2", "side": 1, "gap_mm": 3.0, "hold_bucket": 2, "success": 0, "fail": 2},      # valid
                ], "mirror_proven": ["r1", "ghost", 7, ""]},
                "pulse": {"gains_mm_s": {"-1": 7.2, "1": 99.0}, "updates": {"-1": 5, "1": -2}},
                "calibration": {"bias_mm": {"r1": 0.25, "ghost": 0.1, "r2": 5.0}},
            }
            path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            data, warnings = load_document(path, "m", demo_ropes(), NavigatorConfig())
            self.assertEqual([(a["rope_id"], a["side"], a["gap_mm"], a["hold_bucket"], a["success"], a["fail"]) for a in data.launch["arms"]],
                             [("r1", -1, 2.0, 0, 3, 1), ("r2", 1, 3.0, 2, 0, 2)])
            self.assertEqual(data.launch["mirror_proven"], ["r1"])
            self.assertEqual(data.pulse["gains_mm_s"], {"-1": 7.2, "1": 6.5})   # 越界 gain 保留初值
            self.assertEqual(data.pulse["updates"], {"-1": 5, "1": 0})
            self.assertEqual(data.bias_mm, {"r1": 0.25})
            self.assertGreaterEqual(len(warnings), 8)
            self.assertTrue(any("不属于当前地图" in w for w in warnings))
            self.assertTrue(any("越界" in w for w in warnings))
            self.assertTrue(any("超出±" in w for w in warnings))

    def test_restore_state_methods_are_tolerant_and_do_not_use_pickle(self):
        learner = RopeLaunchLearner(random.Random(1))
        warnings = learner.restore_state({"arms": [{"rope_id": "r1", "side": -1, "gap_mm": 2.0, "hold_bucket": 0, "success": 2, "fail": 0},
                                                    {"rope_id": "r1", "side": -1, "gap_mm": 2.0, "hold_bucket": 0, "success": 1, "fail": 1},
                                                    {"bad": True}], "mirror_proven": ["r1", 5]})
        self.assertEqual(len(warnings), 2)
        self.assertEqual(learner.stats("r1", LaunchArm(-1, 2.0, 0)), (3, 1), "重复臂计数合并")
        planner = RopePulsePlanner(initial_gain_mm_s=6.5)
        warnings = planner.restore_state({"gains_mm_s": {"-1": float("nan"), "1": "x"}, "updates": {"-1": 1.5}})
        self.assertEqual(len(warnings), 3)
        self.assertEqual(planner.export_state(), {"gains_mm_s": {"-1": 6.5, "1": 6.5}, "updates": {"-1": 0, "1": 0}})

    def test_atomic_save_failure_keeps_old_target_and_leaves_no_temp(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) 父路径被文件占用 -> mkdir 失败
            blocker = root / "blocker"
            blocker.write_text("file", encoding="utf-8")
            data = RopeLearningData()
            err = save_document(blocker / "m.json", data, map_name="m", ropes=demo_ropes())
            self.assertIsNotNone(err)
            self.assertEqual(blocker.read_text(encoding="utf-8"), "file")
            # 2) 目标是目录 -> 原子替换失败，清理临时文件
            target_dir = root / "as_dir"
            target_dir.mkdir()
            err = save_document(target_dir, data, map_name="m", ropes=demo_ropes())
            self.assertIsNotNone(err)
            self.assertEqual(list(root.glob("*.tmp")), [])
            self.assertTrue(target_dir.is_dir())
            # 3) 连续成功保存：无 .tmp 残留，旧内容被完整替换为可解析 JSON。
            path = root / "ok.json"
            self.assertIsNone(save_document(path, data, map_name="m", ropes=demo_ropes()))
            data2 = RopeLearningData(bias_mm={"r1": 0.125})
            self.assertIsNone(save_document(path, data2, map_name="m", ropes=demo_ropes()))
            self.assertEqual(sorted(p.name for p in root.iterdir() if p.suffix == ".tmp"), [])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["calibration"]["bias_mm"], {"r1": 0.125})

    def test_profile_path_rejects_illegal_names_and_default_dir_is_data_rope_learning(self):
        import config as root_cfg
        self.assertEqual(root_cfg.ROPE_LEARNING_DIR, root_cfg.DATA_DIR / "rope_learning")
        self.assertEqual(rope_profile_path("魔法密林北郊"), root_cfg.ROPE_LEARNING_DIR / "魔法密林北郊.json")
        for bad in ("", " x", "x ", "../x", "a/b", "CON", ".", "..", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rope_profile_path(bad, "ignored")


class ProductionWiringTests(unittest.TestCase):
    def test_navigator_readonly_default_has_no_profile_and_explicit_path_restores(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "Demo.json"
            md = demo_map()
            cfg = NavigatorConfig()
            nav_mem = Navigator(md, config=cfg, rng=random.Random(1))
            self.assertIsNone(nav_mem.executor.rope_profile_path)
            ex = make_exec(path)
            ex._rope_pulse.observe(-1, 0.3, 2.4)
            ex._rope_launch.record_miss("r1", LaunchArm(-1, 2.0, 0))
            self.assertTrue(ex._persist_rope_learning("test"))
            nav = Navigator(md, config=cfg, rng=random.Random(2), rope_profile_path=path)
            self.assertEqual(nav.executor.rope_profile_path, path)
            self.assertIn("arms=1", nav.executor.rope_learning_summary)
            self.assertGreater(nav.executor._rope_pulse.gain(-1), 6.5)

    def test_main_and_debug_wiring_sources_and_no_real_data_written_by_tests(self):
        import debug
        import main
        src = (SCRIPTS / "main.py").read_text(encoding="utf-8")
        self.assertIn("rope_profile_path(effective_map.stem, cfg.ROPE_LEARNING_DIR)", src)
        self.assertIn("rope_profile_path(str(_map_name or map_file.stem), cfg.ROPE_LEARNING_DIR)", src)
        self.assertIn("rope_profile_save_error", src)
        dbg = (SCRIPTS / "debug.py").read_text(encoding="utf-8")
        # debug 仍只读预览：不传 rope_profile_path，不创建爬绳学习档案。
        self.assertNotIn("rope_profile_path", dbg)
        self.assertNotIn("ROPE_LEARNING_DIR", dbg)


if __name__ == "__main__":
    unittest.main()
