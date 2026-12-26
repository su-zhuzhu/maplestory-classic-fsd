# -*- coding: utf-8 -*-
"""结束时分层性能统计离线回归：假 clock 验证 FPS/耗时数学、暂停排除、子层不重复扣残差、异常也计时、Navigator 实际子层调用数与无操作旁路。"""
from __future__ import annotations

from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from frame_perf import FrameProfiler, NULL_PROFILER, NullProfiler, StageStat  # noqa: E402
from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
from humanlike_control import HumanlikeConfig  # noqa: E402
from navigator import MapData, Navigator, NavigatorConfig, Observation, Platform, WorldPos  # noqa: E402


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class FrameProfilerMathTests(unittest.TestCase):
    def test_total_loop_fps_layer_avg_max_equivalent_fps_and_residual(self):
        clock = FakeClock()
        perf = FrameProfiler(clock)
        # 帧1起点 t=0；本帧 A=10ms，其他30ms -> t=.040
        perf.begin_frame()
        with perf.stage("抓帧测试"):
            clock.advance(0.010)
        clock.advance(0.030)
        # 帧2起点 t=.040：与上次起点形成有效间隔 .040s
        perf.begin_frame()
        with perf.stage("抓帧测试"):
            clock.advance(0.030)                 # A 第二次：平均(10+30)/2=20ms，最大30ms
        with perf.stage("条件层测试"):
            clock.advance(0.020)                 # 仅本帧调用一次：20ms
        clock.advance(0.010)
        # 帧3起点 t=.100：第二个有效间隔 .060s；随后没有下一帧，不强行造间隔
        perf.begin_frame()
        self.assertEqual((perf.frames, perf.intervals), (3, 2))
        self.assertAlmostEqual(perf.active_sec, 0.100, places=9)
        self.assertAlmostEqual(perf.loop_fps, 20.0, places=9)
        self.assertAlmostEqual(perf.avg_period_ms, 50.0, places=9)

        r = perf.report()
        self.assertEqual((r["frames"], r["intervals"]), (3, 2))
        self.assertAlmostEqual(r["loop_fps"], 20.0, places=9)
        self.assertAlmostEqual(r["avg_period_ms"], 50.0, places=9)
        by = {s["name"]: s for s in r["stages"]}
        a = by["抓帧测试"]
        self.assertEqual((a["count"], a["charge"]), (2, True))
        self.assertAlmostEqual(a["avg_ms"], 20.0, places=9)
        self.assertAlmostEqual(a["max_ms"], 30.0, places=9)
        self.assertAlmostEqual(a["equivalent_fps"], 50.0, places=9)   # 调用2 / 累计 .040s；平均20ms
        self.assertAlmostEqual(a["active_pct"], 40.0, places=9)   # .040 / .100
        b = by["条件层测试"]
        self.assertEqual(b["count"], 1)
        self.assertAlmostEqual(b["avg_ms"], 20.0, places=9)
        self.assertAlmostEqual(b["equivalent_fps"], 50.0, places=9)
        self.assertAlmostEqual(b["active_pct"], 20.0, places=9)
        # 顶层已计 A .040 + B .020 = .060；残差 .100-.060=.040，不能被零调用层影响。
        self.assertFalse(r["residual_clamped"])
        self.assertAlmostEqual(r["residual_sec"], 0.040, places=9)
        self.assertAlmostEqual(r["residual_avg_ms"], 20.0, places=9)
        self.assertAlmostEqual(r["residual_active_pct"], 40.0, places=9)

        lines = perf.format_report()
        self.assertIn("总循环FPS=20.00", lines[0])
        self.assertIn("平均周期=50.00ms", lines[0])
        self.assertIn("统计帧次=3 有效间隔=2 活跃计时=0.10s", lines[0])
        text = "\n".join(lines)
        self.assertIn("抓帧测试: 调用=2 平均=20.00ms 最大=30.00ms 等效FPS=50.0 占活跃=40.0%", text)
        self.assertIn("条件层测试: 调用=1 平均=20.00ms 最大=20.00ms 等效FPS=50.0 占活跃=20.0%", text)
        self.assertIn("其他（调度/日志/未计时，按顶层残差）: 平均=20.00ms/帧 占活跃=40.0%", text)
        self.assertIn("口径：", text)

    def test_wall_pause_is_excluded_and_resume_does_not_form_cross_pause_interval(self):
        clock = FakeClock()
        perf = FrameProfiler(clock)
        perf.begin_frame()                      # 第1帧 t0
        clock.advance(0.040)
        perf.begin_frame()                      # 第2帧 t=.040 -> 有效间隔 .040
        clock.advance(0.040)                    # t=.080，进入暂停
        perf.pause()
        clock.advance(30.0)                     # 前台等待30秒
        perf.pause()                            # 暂停分支每轮重复调用不得重置起点
        clock.advance(5.0)
        perf.begin_frame()                      # 恢复首帧 t=35.08：只累计暂停35s，不形成跨暂停间隔
        clock.advance(0.060)
        perf.begin_frame()                      # 恢复后第2帧 -> 新有效间隔 .060
        self.assertEqual((perf.frames, perf.intervals), (4, 2))
        self.assertAlmostEqual(perf.active_sec, 0.100, places=9)
        self.assertAlmostEqual(perf.paused_sec, 35.0, places=9)
        self.assertAlmostEqual(perf.loop_fps, 20.0, places=9)
        self.assertAlmostEqual(perf.avg_period_ms, 50.0, places=9)
        line = perf.format_report()[0]
        self.assertIn("总循环FPS=20.00", line)
        self.assertIn("前台暂停=35.00s（不计入）", line)

    def test_one_frame_or_empty_never_divide_by_zero(self):
        clock = FakeClock()
        empty = FrameProfiler(clock)
        self.assertEqual(empty.format_report(), [])
        self.assertIsNone(empty.loop_fps)
        self.assertEqual(empty.report()["stages"], [])

        one = FrameProfiler(clock)
        one.begin_frame()
        with one.stage("单帧层"):
            clock.advance(0.0125)
        self.assertEqual((one.frames, one.intervals, one.active_sec), (1, 0, 0.0))
        self.assertIsNone(one.loop_fps)
        lines = one.format_report()
        self.assertIn("总循环FPS=n/a 平均周期=n/a", lines[0])
        self.assertIn("单帧层: 调用=1 平均=12.50ms 最大=12.50ms 等效FPS=80.0 占活跃=n/a", lines[1])
        self.assertIn("平均=n/a", lines[2])

    def test_zero_duration_stage_reports_na_equivalent_fps(self):
        perf = FrameProfiler(FakeClock())
        perf.begin_frame()
        with perf.stage("零耗时层"):
            pass
        st = perf.report()["stages"][0]
        self.assertEqual(st["count"], 1)
        self.assertEqual(st["avg_ms"], 0.0)
        self.assertIsNone(st["equivalent_fps"])
        self.assertIn("等效FPS=n/a", "\n".join(perf.format_report()))

    def test_charge_false_substage_is_informational_and_never_double_deducted(self):
        clock = FakeClock()
        perf = FrameProfiler(clock)
        perf.begin_frame()
        with perf.stage("顶层总耗时"):
            clock.advance(0.020)                # 顶层包含子层整段
            with perf.stage("内部子层", charge=False):
                clock.advance(0.005)
        clock.advance(0.015)                    # 本帧总到 .040
        perf.begin_frame()                      # 间隔 .040
        r = perf.report()
        by = {s["name"]: s for s in r["stages"]}
        self.assertTrue(by["顶层总耗时"]["charge"])
        self.assertFalse(by["内部子层"]["charge"])
        self.assertAlmostEqual(by["顶层总耗时"]["total_sec"], 0.025, places=9, msg="外层墙钟包含嵌套子层整段")
        self.assertAlmostEqual(by["内部子层"]["total_sec"], 0.005, places=9)
        # 只扣 charged 顶层 .025；若误把子层 .005 再扣一次会得 .010。
        self.assertAlmostEqual(r["residual_sec"], 0.015, places=9)
        lines = perf.format_report()
        self.assertIn("[子层] 内部子层: 调用=1", "\n".join(lines))
        self.assertNotIn("[子层] 顶层总耗时", "\n".join(lines))

    def test_residual_clamps_to_zero_when_last_frame_work_exceeds_recorded_active_intervals(self):
        clock = FakeClock()
        perf = FrameProfiler(clock)
        perf.begin_frame()
        with perf.stage("顶层A"):
            clock.advance(0.010)
        perf.begin_frame()                      # active=.010
        with perf.stage("顶层A"):
            clock.advance(0.050)                # 最后帧不再有下一帧起点，但阶段已计时 .050
        r = perf.report()
        self.assertAlmostEqual(perf.active_sec, 0.010, places=9)
        self.assertTrue(r["residual_clamped"])
        self.assertEqual(r["residual_sec"], 0.0)
        self.assertIn("残差已钳为0", "\n".join(perf.format_report()))

    def test_exception_inside_stage_still_records_once_and_propagates(self):
        clock = FakeClock()
        perf = FrameProfiler(clock)
        perf.begin_frame()
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with perf.stage("异常层"):
                clock.advance(0.012)
                raise RuntimeError("boom")
        st = perf.stage_stat("异常层")
        self.assertEqual(st.count, 1)
        self.assertAlmostEqual(st.total_sec, 0.012, places=9)
        self.assertAlmostEqual(st.max_ms, 12.0, places=9)
        # 退出上下文后后续统计照常可用。
        with perf.stage("异常层"):
            clock.advance(0.008)
        self.assertEqual((st.count, st.avg_ms, st.max_ms), (2, 10.0, 12.0))

    def test_stage_charge_mismatch_and_empty_name_rejected(self):
        perf = FrameProfiler(FakeClock())
        with perf.stage("一致性"):
            pass
        with self.assertRaises(ValueError):
            with perf.stage("一致性", charge=False):
                pass
        with self.assertRaises(ValueError):
            with perf.stage(""):
                pass

    def test_disabled_null_profiler_is_complete_noop(self):
        n = NullProfiler()
        self.assertIs(NULL_PROFILER.__class__, NullProfiler)
        n.begin_frame()
        with n.stage("任意层") as inner:
            self.assertIsNone(inner)
        n.pause()
        self.assertEqual(n.format_report(), [])
        self.assertEqual(n.report()["stages"], [])
        self.assertEqual((n.frames, n.intervals, n.active_sec, n.paused_sec), (0, 0, 0.0, 0.0))
        self.assertFalse(n.has_data)
        self.assertEqual(NULL_PROFILER.format_report(),[])


class _Det:
    def __init__(self, dx: float, conf: float = 0.9) -> None:
        cx, fy = 500.0 + float(dx), 400.0
        self.cls_name, self.conf = "monster", float(conf)
        self.x1, self.y1, self.x2, self.y2 = cx - 20.0, fy - 60.0, cx + 20.0, fy


class NavigatorPerfHookTests(unittest.TestCase):
    """真实 Navigator.update + FrameProfiler：每次更新都记遮挡记忆/执行器 step，Utility 只在实际决策拍记。"""

    def _make(self, perf=None):
        md = MapData((Platform("p0", 0.0, 400.0, 100.0),), (), None)
        cfg = NavigatorConfig(px_per_mm_x=1.0, px_per_mm_y=1.0, feet_offset_y_px=0.0, same_platform_y_tol_mm=3.0,
                              decision_period_sec=0.20, decision_switch_confirm_sec=0.15, target_memory_ttl_sec=0.8)
        grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        return Navigator(md, grid=grid, config=cfg, hcfg=HumanlikeConfig(humanize_strength=0.0),
                         rng=random.Random(7), perf=perf)

    @staticmethod
    def _observe(nav, now, boxes=()):
        world = WorldPos(100.0, 100.0, "minimap_yellow_dot")
        return nav.update(Observation(now=now, anchor=(500.0, 400.0), world=world, monsters=tuple(boxes)))

    def _frames(self, nav):
        out = []
        # t=0 决策拍1：可见；t=.1 非决策拍：可见；t=.2 决策拍2：可见。
        out.append(self._observe(nav, 0.0, [_Det(60.0)]))
        out.append(self._observe(nav, 0.1, [_Det(60.0, 0.88)]))
        out.append(self._observe(nav, 0.2, [_Det(60.0, 0.87)]))
        # t=.3 非决策拍：消失 -> 遮挡记忆已更新，结论沿用；t=.4 决策拍3：memory_hold。
        out.append(self._observe(nav, 0.3, []))
        out.append(self._observe(nav, 0.4, []))
        # t=.5 非决策拍：重现；t=.6 决策拍4。
        out.append(self._observe(nav, 0.5, [_Det(60.0, 0.91)]))
        out.append(self._observe(nav, 0.6, [_Det(60.0, 0.90)]))
        # t=.7 非决策拍空世界锚点也走执行器 step（锚点 None 分支），遮挡记忆不更新；t=.8 恢复且是决策拍5。
        out.append(nav.update(Observation(now=0.7, anchor=None, world=None, monsters=())))
        out.append(self._observe(nav, 0.8, [_Det(60.0, 0.89)]))
        return out

    def test_real_navigator_stage_counts_match_frames_and_decision_ticks(self):
        perf = FrameProfiler()
        nav = self._make(perf)
        steps = self._frames(nav)
        self.assertEqual(len(steps), 9)
        self.assertEqual((perf.frames, perf.intervals), (0, 0), "FrameProfiler只负责计时；begin_frame由main主循环调用")
        mem = perf.stage_stat("导航·遮挡记忆与分类")
        dec = perf.stage_stat("导航·Utility决策打分")
        ex = perf.stage_stat("导航·执行器状态机step")
        self.assertEqual((mem.count, mem.charge), (8, False), "8个有效锚点帧；anchor=None分支不更新记忆")
        self.assertEqual((ex.count, ex.charge), (9, False), "9帧全部进执行器step，包含anchor=None帧")
        self.assertEqual((dec.count, dec.charge), (5, False), "决策拍 t=0,.2,.4,.6,.8 共5次，不是每帧9次")
        # 内外层口径：只有主循环的 charged 顶层阶段才扣残差，这里没有顶层阶段。
        r = perf.report()
        self.assertTrue(all(s["charge"] is False for s in r["stages"]))
        self.assertEqual(r["residual_sec"], 0.0)
        self.assertTrue(any(s.decision.memory_hold for s in steps if s.decision is not None), "遮挡帧仍走真实memory_hold决策")
        text = "\n".join(perf.format_report(title="子层验证"))
        for label in ("[子层] 导航·遮挡记忆与分类: 调用=8", "[子层] 导航·Utility决策打分: 调用=5", "[子层] 导航·执行器状态机step: 调用=9"):
            self.assertIn(label, text)

    def test_preview_does_not_record_perf_calls(self):
        perf = FrameProfiler()
        nav = self._make(perf)
        self._observe(nav, 0.0, [_Det(60.0)])
        before = {st.name: st.count for st in perf.stages()}
        world = WorldPos(100.0, 100.0, "minimap_yellow_dot")
        pv = nav.preview_update(Observation(now=0.1, anchor=(500.0, 400.0), world=world, monsters=()))
        self.assertIsNone(pv.fight)
        after = {st.name: st.count for st in perf.stages()}
        self.assertEqual(before, after, "preview_update是只读预览，不进入真实性能统计")

    def test_perf_none_keeps_legacy_behavior_identical(self):
        a = self._make(None)
        b = self._make(FrameProfiler())
        ra = self._frames(a)
        rb = self._frames(b)

        def sig(steps):
            return [(s.decision.intent if s.decision is not None else None,
                     s.decision.target_platform_id if s.decision is not None else None,
                     s.decision.direction if s.decision is not None else None,
                     s.decision.memory_hold if s.decision is not None else None,
                     s.fight is not None,
                     s.command.kind if s.command is not None else None,
                     s.phase, s.intent) for s in steps]
        self.assertEqual(sig(ra), sig(rb))
        self.assertIsNone(a._perf)
        self.assertIsNotNone(b._perf)


class ProductionWiringSourceTests(unittest.TestCase):
    def test_config_and_main_wire_all_layers_and_exit_report(self):
        cfg_src = (ROOT / "config.py").read_text(encoding="utf-8")
        self.assertIn("FRAME_PERF_ENABLED = True", cfg_src)
        src = (ROOT / "scripts" / "main.py").read_text(encoding="utf-8")
        self.assertIn("from frame_perf import FrameProfiler, NULL_PROFILER", src)
        self.assertIn('perf_log = get_logger("perf")', src)
        self.assertIn("perf = FrameProfiler() if bool(getattr(cfg, \"FRAME_PERF_ENABLED\", True)) else NULL_PROFILER", src)
        self.assertIn("perf.begin_frame()", src)
        self.assertIn("perf.pause(now_loop)", src)
        self.assertGreaterEqual(src.count("perf=perf"), 2, "显式地图与自动换图两处Navigator都要共享同一profiler")
        labels = ("抓帧（含等新帧）", "安全保护（测谎仪）", "地图名OCR", "YOLO推理（含前后处理）", "名字牌锚点",
                  "小地图世界位置", "血条感知", "导航内核（总计）", "快照与命中采样", "学习写盘", "叠加层绘制")
        for label in labels:
            self.assertEqual(src.count(f'perf.stage("{label}")'), 1, label)
        self.assertEqual(src.count("for perf_line in perf.format_report():"), 1)
        self.assertIn("perf_log.info(perf_line)", src)
        self.assertIn("性能摘要输出失败", src)
        # 报告在统一finally收尾内、最终grid.save之后；失败只warn不影响主退出路径。
        self.assertLess(src.index('report_grid_save("shutdown")'), src.index("for perf_line in perf.format_report():"))
        self.assertLess(src.index("for perf_line in perf.format_report():"), src.index("结束摘要：实际按技能键次数"))
        core_src = (ROOT / "scripts" / "navigator" / "core.py").read_text(encoding="utf-8")
        self.assertIn("jump_profile_path: str | Path | None = None, perf=None", core_src)
        for label in ("导航·遮挡记忆与分类", "导航·Utility决策打分", "导航·执行器状态机step"):
            self.assertIn(f'self._perf_stage("{label}")', core_src)
        self.assertIn("self._perf.stage(name, charge=False)", core_src)


if __name__ == "__main__":
    unittest.main()
