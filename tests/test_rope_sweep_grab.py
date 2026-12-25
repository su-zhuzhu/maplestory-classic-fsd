# -*- coding: utf-8 -*-
"""短助跑扫掠抓绳 / 原地微调回退 / 兜底巡逻不抢占 / 丢观测后平台重同步 的离线回归。"""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig, MotionComposer  # noqa: E402
from navigator import (  # noqa: E402
    CLIMB_DOWN, CLIMB_UP, INTENT_PATROL, INTENT_TRANSITION, Decision, MapData, NavigationExecutor,
    NavigatorConfig, Observation, Platform, Rope, TravelPlanner, WorldPos,
)


def fresh(x: float, y: float) -> WorldPos:
    return WorldPos(x, y, "minimap_yellow_dot")


def make_cfg(**kw) -> NavigatorConfig:
    base = dict(px_per_mm_x=15.73, px_per_mm_y=14.08, feet_offset_y_px=0.0)
    base.update(kw)
    return NavigatorConfig(**base)


def make_exec(md: MapData, cfg: NavigatorConfig, seed: int = 7):
    planner = TravelPlanner(md, cfg, random.Random(seed))
    ex = NavigationExecutor(md, cfg, planner=planner, hcfg=HumanlikeConfig(), rng=random.Random(seed))
    return ex, planner


def sweep_map(rope_id="r1", rope_x=43.58, low=("p7", 10.58, 125.86, 180.58), top_y=166.71, bottom_y=177.58):
    p_low = Platform(low[0], low[1], low[2], low[3])
    p_high = Platform("p6", 40.0, 95.0, 158.0)
    rope = Rope(rope_id, rope_x, top_y, bottom_y, attach_top_y=158.0, attach_bottom_y=low[3],
                low_platform_id=p_low.id, high_platform_id=p_high.id)
    md = MapData((p_low, p_high), (rope,), {
        (p_low.id, "p6"): ({"kind": CLIMB_UP, "rope_ids": (rope_id,)},),
        ("p6", p_low.id): ({"kind": CLIMB_DOWN, "rope_ids": (rope_id,)},),
    })
    return md, p_low, p_high, rope


ANCHOR = (500.0, 600.0)


def enter_climb_up(md, cfg, *, rope_id="r1", start_wx=60.0, start_wy=180.58, low_id="p7", seed=7):
    ex, planner = make_exec(md, cfg, seed=seed)
    world = fresh(start_wx, start_wy)
    ex._sync_platform(ANCHOR, world, 1366.0, 0.0)
    assert ex.current_platform is not None and str(ex.current_platform.id) == low_id
    plan = planner.plan(ex.current_platform, start_wx, planner.by_id["p6"], 0.0)
    assert plan is not None and plan.steps and plan.steps[0].kind == CLIMB_UP
    cmd, rel = ex._start_edge(plan.steps[0], planner.by_id["p6"], ANCHOR, world, 0.0)
    return ex, cmd, planner


def stage_to_grab(ex: NavigationExecutor, stop_wx: float, *, t_release=0.05, t_settle=0.15, t_grab=0.24):
    """从 _start_edge 发出的 CLIMB_ALIGN 开始：按住接近→松键停稳→ALIGN_PAUSE→发扫掠。"""
    token = ex._align_hold[0]
    w = fresh(stop_wx, 180.58)
    out1 = ex._update_climb_up(Observation(now=t_release, anchor=ANCHOR, world=w, active_token=token), ANCHOR, w, t_release)
    assert out1 == (None, True), out1
    out2 = ex._update_climb_up(Observation(now=t_settle, anchor=ANCHOR, world=w), ANCHOR, w, t_settle)
    assert out2 == (None, False), out2
    assert ex.phase == "ALIGN_PAUSE", (ex.phase, ex.events)
    out3 = ex._update_climb_up(Observation(now=t_grab, anchor=ANCHOR, world=w), ANCHOR, w, t_grab)
    return out3


def run_miss(ex: NavigationExecutor, *, start_wx: float, land_wx: float, y_path=None, ground_y=180.58):
    """模拟一次只跳不抓：屏幕脚底完整抛物线回到起跳高度，world_y 未越过普通跳跃上限。"""
    t0 = float(ex._grab_started_at)
    if y_path is None:
        y_path = [(0.10, 179.90), (0.20, 179.30), (0.30, 178.90), (0.40, ground_y)]
    ax_path = {0.10: 590.0, 0.20: 570.0, 0.30: 575.0, 0.40: 600.0}
    out = None
    events = []
    for dt, wy in y_path:
        now = t0 + dt
        anchor = (ANCHOR[0], ax_path.get(dt, 600.0))
        wx = start_wx + (land_wx - start_wx) * min(1.0, dt / 0.30)
        if dt >= 0.40:
            wx = land_wx
        w = fresh(wx, wy)
        out = ex._update_climb_up(Observation(now=now, anchor=anchor, world=w), anchor, w, now)
        events = ex.events
    return out, events


class SweepTimelineTests(unittest.TestCase):
    def test_sweep_holds_up_before_registered_jump_and_direction_releases_in_range(self):
        for seed in range(40):
            comp = MotionComposer(HumanlikeConfig(), random.Random(seed))
            tl = comp.plan_sweep_grab(0.0, DIR_RIGHT, up_hold_sec=5.0, dir_hold_min_sec=0.10, dir_hold_max_sec=0.18)
            up = tl.spans("up")
            right = tl.spans("right")
            space = tl.spans("space")
            self.assertEqual(len(up), 1)
            self.assertEqual(len(right), 1)
            self.assertEqual(len(space), 1)
            self.assertEqual(up[0].start, 0.0)
            self.assertEqual(up[0].end, 5.0)
            self.assertGreater(right[0].start, up[0].start, "Up 必须已先按下")
            self.assertEqual(right[0].start, space[0].start, "方向+Space 同时起跳")
            self.assertEqual(tl.takeoff_time, space[0].start)
            self.assertLessEqual(space[0].start, right[0].start + 1e-12)
            self.assertLess(right[0].end, up[0].end, "方向键到时先松，Up 继续按住")
            self.assertLessEqual(space[0].end, up[0].end)
            self.assertGreaterEqual(right[0].duration, 0.10 - 1e-9)
            self.assertLessEqual(right[0].duration, 0.18 + 1e-9)
            self.assertLessEqual(space[0].duration, HumanlikeConfig().jump_tap_sec * 1.15 + 1e-9)
            self.assertEqual(set(tl.keys_down_at(right[0].start + 1e-4)), {"up", "right", "space"})
            self.assertEqual(set(tl.keys_down_at(right[0].end + 0.01)), {"up"})

    def test_inplace_vertical_plan_uses_up_first_then_jump(self):
        comp = MotionComposer(HumanlikeConfig(), random.Random(3))
        tl = comp.plan_jump_climb(0.5, up_hold_sec=5.0)
        up = tl.spans("up")[0]
        jump = tl.spans("space")[0]
        self.assertEqual(up.start, 0.5)
        self.assertGreater(jump.start, 0.5)
        self.assertLess(jump.start, up.end)
        self.assertIn("up", tl.keys_down_at(jump.start + 1e-4))
        self.assertIn("space", tl.keys_down_at(jump.start + 1e-4))


class SweepGeometryAndModeTests(unittest.TestCase):
    def test_r1_shape_jumps_toward_wider_right_standing_left(self):
        md, *_ = sweep_map("r1", 43.58)
        ex, cmd, _planner = enter_climb_up(md, make_cfg())
        self.assertEqual(ex._climb_mode, "SWEEP")
        self.assertEqual(ex._sweep_direction, DIR_RIGHT)
        self.assertEqual(ex._sweep_launch_side, -1)
        self.assertGreaterEqual(ex._sweep_offset_mm, 1.0)
        self.assertLessEqual(ex._sweep_offset_mm, 1.5)
        self.assertAlmostEqual(ex._align_target_x, 43.58 - ex._sweep_offset_mm, places=6)
        self.assertEqual((cmd.kind, cmd.keys, ex.phase), ("CLIMB_ALIGN", ("left",), "ROPE_ALIGN"))
        self.assertTrue(any("CLIMB_UP_MODE rope=r1 mode=SWEEP jump=RIGHT stand=left" in e for e in ex.events), ex.events)

    def test_r2_shape_jumps_toward_wider_left_standing_right(self):
        md, *_ = sweep_map("r2", 90.54)
        ex, cmd, _planner = enter_climb_up(md, make_cfg(), rope_id="r2", start_wx=70.0)
        self.assertEqual(ex._climb_mode, "SWEEP")
        self.assertEqual(ex._sweep_direction, DIR_LEFT)
        self.assertEqual(ex._sweep_launch_side, 1)
        self.assertAlmostEqual(ex._align_target_x, 90.54 + ex._sweep_offset_mm, places=6)
        self.assertEqual((cmd.kind, cmd.keys), ("CLIMB_ALIGN", ("right",)))

    def test_launch_side_without_room_for_offset_falls_back_to_inplace(self):
        # 绳左只剩 1.0mm 放不下最大 1.5mm 偏移；右侧虽宽也不能朝左窄侧站。
        md, *_ = sweep_map("r1", 13.0, low=("p7", 12.0, 100.0, 180.58))
        ex, cmd, _planner = enter_climb_up(md, make_cfg(), start_wx=13.0)
        self.assertEqual(ex._climb_mode, "INPLACE")
        self.assertIsNone(cmd)
        self.assertEqual(ex.phase, "ALIGN_PAUSE")
        self.assertAlmostEqual(ex._align_target_x, 13.0)
        self.assertTrue(any("mode=INPLACE reason=launch_room" in e for e in ex.events), ex.events)
        self.assertEqual(tuple(make_cfg().rope_inplace_offsets_mm), (0.0, -0.5, 0.5))

    def test_landing_side_clearance_under_three_mm_falls_back_to_inplace(self):
        # 朝更宽右侧跳，但右侧越过绳芯只有 2.5mm < 3.0mm；起跳左侧 1.6mm 站得下也回退原地微调。
        md, *_ = sweep_map("r1", 20.6, low=("p7", 19.0, 23.1, 180.58))
        ex, cmd, _planner = enter_climb_up(md, make_cfg(), start_wx=20.6)
        self.assertEqual(ex._climb_mode, "INPLACE")
        self.assertIsNone(cmd)
        self.assertTrue(any("mode=INPLACE reason=landing_clearance=2.50mm<3.00mm" in e for e in ex.events), ex.events)

    def test_sweep_offset_jitter_stays_in_configured_range(self):
        offsets = []
        for seed in range(20):
            md, *_ = sweep_map("r1", 43.58)
            ex, _cmd, _p = enter_climb_up(md, make_cfg(), seed=seed)
            offsets.append(ex._sweep_offset_mm)
        self.assertTrue(all(1.0 <= v <= 1.5 for v in offsets), offsets)
        self.assertGreater(max(offsets) - min(offsets), 0.1, "偏移应随 RNG 抖动而非写死中点")


class RopeAlignQuantizationTests(unittest.TestCase):
    def _center_exec(self, **kw):
        p_lo = Platform("p7", 0.0, 300.0, 100.0)
        p_hi = Platform("p6", 0.0, 300.0, 60.0)
        rope = Rope("r1", 150.0, 60.0, 100.0, attach_top_y=60.0, attach_bottom_y=100.0,
                    low_platform_id="p7", high_platform_id="p6")
        c = make_cfg(px_per_mm_x=10.0, rope_align_tol_mm=0.50, rope_align_hard_tol_mm=0.62, rope_align_accept_tol_mm=1.0,
                     rope_align_max_corrections=2, rope_coast_lead_sec=0.0, rope_velocity_window_sec=0.20, **kw)
        ex, _planner = make_exec(MapData((p_lo, p_hi), (rope,), None), c)
        ex._rope = rope
        ex._climb_mode = "DOWN"
        ex.transition_kind = CLIMB_DOWN
        ex.phase = "ROPE_ALIGN"
        ex.events = []
        return ex

    def _settled_at(self, ex, gap: float, now=0.10):
        ex._align_hold = None
        ex._align_settling = True
        ex._align_release_at = 0.0
        wx = 150.0 - gap
        ex._wx_hist = [(0.05, wx), (now, wx)]
        w = fresh(wx, 100.0)
        return ex._update_rope_align(Observation(now=now, anchor=ANCHOR, world=w), ANCHOR, w, now), w

    def test_one_grid_stop_inside_preferred_accepts(self):
        ex = self._center_exec()
        out, _w = self._settled_at(ex, 0.30)
        self.assertEqual(out, (None, False))
        self.assertEqual(ex.phase, "ALIGN_PAUSE")
        self.assertTrue(any("ROPE_ALIGNED rope=r1 gap=+0.30mm<=±0.50mm" in e for e in ex.events), ex.events)

    def test_one_grid_stop_outside_preferred_first_micro_corrects_then_accepts_with_budget(self):
        ex = self._center_exec()
        out, w = self._settled_at(ex, 0.96)
        self.assertEqual(out[0].kind, "CLIMB_ALIGN")
        self.assertEqual(out[0].keys, ("right",), "gap 为正说明绳在右边，应向右补推")
        self.assertEqual((ex.phase, ex._align_corrections), ("ROPE_ALIGN", 1))
        self.assertTrue(any("ROPE_ALIGN_CORRECT rope=r1 gap=+0.96mm" in e for e in ex.events), ex.events)
        self.assertFalse(any("CLIMB_ALIGN_FAILED" in e for e in ex.events))
        # 预算用完仍停在同一格量化残差：最终带 ±1.00mm 内接受，而不是再次 misaligned_stop。
        ex._align_corrections = 2
        ex._reset_align_fields()
        ex._align_corrections = 2
        out2, _w = self._settled_at(ex, 1.00, now=0.40)
        self.assertEqual(out2, (None, False))
        self.assertEqual(ex.phase, "ALIGN_PAUSE")
        self.assertTrue(any("ROPE_ALIGNED rope=r1 gap=+1.00mm within±1.00mm after=2 corrections" in e for e in ex.events), ex.events)
        self.assertFalse(any("CLIMB_ALIGN_FAILED" in e for e in ex.events))

    def test_clearly_outside_final_band_still_fails_without_blind_grab(self):
        ex = self._center_exec()
        out, _w = self._settled_at(ex, 1.04)
        self.assertEqual(out, (None, True))
        self.assertEqual(ex.phase, "")
        self.assertIn("reason=misaligned_stop gap=+1.04mm", ex.events[-1])
        self.assertTrue(ex.planner.rope_blocked("r1", 0.10))


class SweepGrabClosedLoopTests(unittest.TestCase):
    def test_natural_one_grid_stop_is_accepted_as_staging_band_and_launches_sweep(self):
        md, *_ = sweep_map("r1", 43.58)
        ex, cmd, _planner = enter_climb_up(md, make_cfg())
        self.assertEqual(cmd.kind, "CLIMB_ALIGN")
        cmd2, rel2 = stage_to_grab(ex, stop_wx=42.58)       # 与绳心差 +1.00mm，仍在左侧站位带 [0.50,2.00]
        self.assertEqual((cmd2.kind, rel2, ex.phase), ("CLIMB_UP", False, "GRAB"))
        self.assertTrue(any("ROPE_STAGE_ALIGNED rope=r1" in e and "stand=left" in e for e in ex.events), ex.events)
        self.assertFalse(any("CLIMB_ALIGN_FAILED" in e or "misaligned_stop" in e for e in ex.events), ex.events)
        self.assertEqual(set(cmd2.keys), {"up", "right", "space"})
        tl = cmd2.timeline
        self.assertEqual(tl.spans("up")[0].start, 0.0)
        self.assertEqual(tl.spans("right")[0].start, tl.spans("space")[0].start)
        self.assertGreater(tl.spans("right")[0].start, 0.0)
        self.assertTrue(any("mode=SWEEP attempt=1 direction=RIGHT stand=left" in e for e in ex.events), ex.events)

    def test_r2_staging_right_then_sweeps_left(self):
        md, *_ = sweep_map("r2", 90.54)
        ex, cmd, _planner = enter_climb_up(md, make_cfg(), rope_id="r2", start_wx=70.0)
        self.assertEqual(cmd.keys, ("right",))
        cmd2, rel2 = stage_to_grab(ex, stop_wx=91.58)       # 站在绳右侧约 1.04mm
        self.assertEqual((cmd2.kind, rel2, ex.phase), ("CLIMB_UP", False, "GRAB"))
        self.assertEqual(set(cmd2.keys), {"up", "left", "space"})
        self.assertTrue(any("stand=right" in e and "direction=LEFT" in e for e in ex.events), ex.events)

    def test_world_y_sustained_climb_confirms_catch_holds_up_then_tops_out_and_logs_calibration(self):
        md, _low, _high, rope = sweep_map("r1", 43.58)
        ex, _cmd, _planner = enter_climb_up(md, make_cfg())
        cmd2, rel2 = stage_to_grab(ex, stop_wx=42.58)
        self.assertEqual((cmd2.kind, rel2, ex.phase), ("CLIMB_UP", False, "GRAB"))
        t0 = float(ex._grab_started_at)
        frames = [
            (0.10, 590.0, 179.50, 43.00),
            (0.20, 560.0, 177.00, 43.60),
            (0.30, 530.0, 175.00, 43.70),   # progress=5.58mm > 75/14.08=5.33mm，第三份新鲜样本确认吸住
            (0.40, 505.0, 172.00, 43.72),
            (0.50, 490.0, 170.00, 43.68),
        ]
        for dt, ay, wy, wx in frames:
            now = t0 + dt
            w = fresh(wx, wy)
            anchor = (ANCHOR[0], ay)
            out = ex._update_climb_up(Observation(now=now, anchor=anchor, world=w), anchor, w, now)
            self.assertEqual(out, (None, False), (dt, ex.events))
        self.assertTrue(ex._grab_confirmed)
        self.assertEqual(ex.phase, "GRAB")
        self.assertAlmostEqual(ex._grab_world_y_progress, 180.58 - 170.0, places=2)
        self.assertTrue(any("CLIMB_GRAB_CONFIRMED rope=r1 mode=SWEEP" in e and "jump_limit=5.33mm" in e for e in ex.events), ex.events)
        self.assertTrue(any("ROPE_CALIB_SAMPLE rope=r1 tag=catch" in e for e in ex.events), ex.events)
        self.assertFalse(any("ROPE_CALIB_UPDATED" in e for e in ex.events), "样本不足前不得凭单帧改有效绳心")
        # 到顶：屏幕脚底不再上行超过 rope_top_no_improve_sec，且 elapsed/rise 达标 → 松 Up 切目标方向。
        now = t0 + 0.90
        w = fresh(43.70, 168.0)
        anchor = (ANCHOR[0], 490.0)
        cmd, release = ex._update_climb_up(Observation(now=now, anchor=anchor, world=w), anchor, w, now)
        self.assertEqual((cmd.kind, release, ex.phase, ex.facing), ("CLIMB_DISMOUNT", True, "CLIMB_DISMOUNT", DIR_RIGHT))
        self.assertTrue(any("CLIMB_UP_TOP rope=r1" in e for e in ex.events), ex.events)
        # 在绳稳定样本一致后，本次运行内有效绳心向观测位置修正；原地图数据对象不改。
        self.assertTrue(any("ROPE_CALIB_UPDATED rope=r1 bias=+0.120mm" in e for e in ex.events), ex.events)
        self.assertAlmostEqual(ex._rope_aim_x(rope), 43.70, places=6)
        self.assertEqual(rope.x, 43.58)

    def test_short_jump_arc_does_not_confirm_then_first_miss_reverses_from_landing_side_and_second_miss_exhausts(self):
        md, *_ = sweep_map("r1", 43.58)
        ex, _cmd, planner = enter_climb_up(md, make_cfg())
        cmd2, rel2 = stage_to_grab(ex, stop_wx=42.58)
        self.assertEqual((cmd2.kind, rel2), ("CLIMB_UP", False))
        token1 = cmd2.token
        out, events = run_miss(ex, start_wx=42.58, land_wx=44.58)
        self.assertEqual(out, (None, True))
        self.assertEqual(ex.phase, "RETRY_WAIT")
        self.assertFalse(ex._grab_confirmed)
        self.assertTrue(any("CLIMB_SWEEP_MISS rope=r1 attempt=1/2 direction=RIGHT" in e for e in events), events)
        self.assertFalse(any("CLIMB_GRAB_CONFIRMED" in e for e in events), events)
        # 已落回地面且在绳右侧(原起跳左侧的对面)：不再对准，立即从当前落点反向 LEFT 第二跳。
        now = float(ex._grab_started_at if ex._grab_started_at is not None else 0) + 0.40 + 0.05
        w_land = fresh(44.58, 180.58)
        cmd3, rel3 = ex._update_climb_up(Observation(now=now, anchor=ANCHOR, world=w_land, active_token=None), ANCHOR, w_land, now)
        self.assertIsNotNone(cmd3)
        self.assertEqual((cmd3.kind, rel3, ex.phase), ("CLIMB_UP", False, "GRAB"))
        self.assertNotEqual(cmd3.token, token1)
        self.assertEqual((ex._sweep_direction, ex._sweep_launch_side), (DIR_LEFT, 1))
        self.assertEqual(set(cmd3.keys), {"up", "left", "space"})
        self.assertTrue(any("CLIMB_SWEEP_REVERSE_PLAN rope=r1 landed_x=44.58" in e for e in ex.events), ex.events)
        self.assertTrue(any("CLIMB_SWEEP_REVERSE rope=r1 mode=SWEEP attempt=2 direction=LEFT" in e for e in ex.events), ex.events)
        self.assertEqual(ex._grab_failures, 1, "反向第二跳沿用同一总次数计数，不重置成无限重试")
        # 第二跳也抓空：两次封顶，冷却并清空宏，不原地继续点。
        out2, events2 = run_miss(ex, start_wx=44.58, land_wx=42.10)
        self.assertEqual(out2, (None, True))
        self.assertEqual(ex.phase, "")
        self.assertFalse(ex.macro_active)
        self.assertIsNone(ex.transition_kind)
        self.assertTrue(any("CLIMB_SWEEP_MISS rope=r1 attempt=2/2 direction=LEFT" in e for e in events2), events2)
        self.assertTrue(any("CLIMB_SWEEP_EXHAUSTED rope=r1 attempts=2" in e for e in events2), events2)
        self.assertTrue(planner.rope_blocked("r1", float(ex._grab_started_at) + 0.40))
        self.assertFalse(any("mode=INPLACE" in e for e in events2), "正常平台扫掠失败不得偷偷回退原地连点")

    def test_landing_still_on_original_side_does_not_blind_reverse(self):
        md, *_ = sweep_map("r1", 43.58)
        ex, _cmd, _planner = enter_climb_up(md, make_cfg())
        cmd2, _ = stage_to_grab(ex, stop_wx=42.58)
        self.assertEqual(cmd2.kind, "CLIMB_UP")
        out, _events = run_miss(ex, start_wx=42.58, land_wx=42.10)   # 落点仍在绳左侧=原起跳侧
        self.assertEqual(out, (None, True))
        self.assertEqual(ex.phase, "RETRY_WAIT")
        now = float(ex._grab_started_at) + 0.45
        w = fresh(42.10, 180.58)
        cmd3, rel3 = ex._update_climb_up(Observation(now=now, anchor=ANCHOR, world=w, active_token=None), ANCHOR, w, now)
        self.assertFalse(any("CLIMB_SWEEP_REVERSE" in e or "CLIMB_SWEEP_REVERSE_PLAN" in e for e in ex.events), ex.events)
        self.assertTrue(any("CLIMB_SWEEP_RESTAGE rope=r1" in e for e in ex.events), ex.events)
        self.assertEqual((ex.phase, ex._sweep_launch_side, ex._sweep_direction), ("ROPE_ALIGN", 1, DIR_LEFT))
        # 只允许重新对准到对侧站位（这里从42.10向右走），不是第二跳 CLIMB_UP。
        self.assertIsNotNone(cmd3)
        self.assertEqual((cmd3.kind, cmd3.keys), ("CLIMB_ALIGN", ("right",)))
        self.assertFalse(rel3)
        self.assertAlmostEqual(ex._align_target_x, 43.58 + ex._sweep_offset_mm, places=6)

    def test_no_fresh_world_after_miss_never_issues_blind_reverse_jump(self):
        md, *_ = sweep_map("r1", 43.58)
        ex, _cmd, _planner = enter_climb_up(md, make_cfg())
        cmd2, _ = stage_to_grab(ex, stop_wx=42.58)
        self.assertEqual(cmd2.kind, "CLIMB_UP")
        out, _events = run_miss(ex, start_wx=42.58, land_wx=44.58)
        self.assertEqual(out, (None, True))
        now = float(ex._grab_started_at) + 0.45
        stale = WorldPos(44.58, 180.58, "minimap_yellow_dot_hold")
        cmd3, rel3 = ex._update_climb_up(Observation(now=now, anchor=ANCHOR, world=stale, active_token=None), ANCHOR, stale, now)
        self.assertIsNone(cmd3)
        self.assertFalse(rel3)
        self.assertNotEqual(ex.phase, "GRAB")
        self.assertFalse(any("CLIMB_SWEEP_REVERSE" in e for e in ex.events), ex.events)


class NarrowInplaceGrabTests(unittest.TestCase):
    def test_inplace_offsets_try_zero_then_minus_then_plus_half_mm_and_exhaust(self):
        md, *_ = sweep_map("r1", 13.0, low=("p7", 12.0, 100.0, 180.58))
        ex, _cmd, planner = enter_climb_up(md, make_cfg(), start_wx=13.0)
        self.assertEqual((ex._climb_mode, ex.phase), ("INPLACE", "ALIGN_PAUSE"))
        offsets = (0.0, -0.5, 0.5)
        t = 0.10
        for i, expected_offset in enumerate(offsets):
            self.assertEqual(ex.phase, "ALIGN_PAUSE")
            w_issue = fresh(float(ex._align_target_x), 180.58)
            cmd, rel = ex._update_climb_up(Observation(now=t, anchor=ANCHOR, world=w_issue), ANCHOR, w_issue, t)
            self.assertEqual((cmd.kind, rel, ex.phase), ("CLIMB_UP", False, "GRAB"))
            self.assertEqual(set(cmd.keys), {"up", "space"})
            up = cmd.timeline.spans("up")[0]
            jump = cmd.timeline.spans("space")[0]
            self.assertEqual(up.start, 0.0)
            self.assertGreater(jump.start, 0.0, "原地起抓也必须 Up 先按、再叠 jump")
            self.assertIn("up", cmd.timeline.keys_down_at(jump.start + 1e-4))
            self.assertTrue(any(f"mode=INPLACE attempt={i + 1}/3 offset={expected_offset:+.2f}mm" in e for e in ex.events), ex.events)
            miss_t = t + 0.50
            out = ex._grab_missed(miss_t, "fell_back_to_takeoff", 600.0)
            self.assertEqual(out, (None, True))
            if i < len(offsets) - 1:
                self.assertEqual(ex.phase, "RETRY_WAIT")
                self.assertTrue(any("CLIMB_GRAB_MISS rope=r1 mode=INPLACE" in e and f"attempt={i + 1}/3 offset={expected_offset:+.2f}mm" in e for e in ex.events), ex.events)
                t = miss_t + 0.05
                next_target = 13.0 + offsets[i + 1]
                w_next = fresh(next_target, 180.58)
                res = ex._update_climb_up(Observation(now=t, anchor=ANCHOR, world=w_next, active_token=None), ANCHOR, w_next, t)
                self.assertEqual(res, (None, False))
                self.assertEqual(ex.phase, "ALIGN_PAUSE")
                self.assertAlmostEqual(ex._align_target_x, next_target, places=6)
                self.assertTrue(any(f"CLIMB_ALIGN_NEXT rope=r1 offset={offsets[i + 1]:+.2f}mm attempt={i + 2}/3" in e for e in ex.events), ex.events)
                t += 0.10
            else:
                self.assertEqual(ex.phase, "")
                self.assertFalse(ex.macro_active)
                self.assertTrue(any("CLIMB_GRAB_EXHAUSTED rope=r1 mode=INPLACE attempts=3" in e for e in ex.events), ex.events)
                self.assertIn("r1", planner._rope_blocked)

    def test_inplace_alignment_respects_own_tighter_band_not_center_one_mm(self):
        md, *_ = sweep_map("r1", 13.0, low=("p7", 12.0, 100.0, 180.58))
        ex, _cmd, _planner = enter_climb_up(md, make_cfg(), start_wx=13.0)
        ex._issue_inplace_grab(ANCHOR, 0.2, fresh(13.0, 180.58))
        # 目标 rope.x-0.5=12.5；停在13.0 差0.5，不应被原地 ±0.25 首选带直接接受，更不能用中心 ±1.0 吞掉。
        ex._grab_failures = 1
        ex.phase = "RETRY_WAIT"
        ex._reset_align_fields()
        w = fresh(13.0, 180.58)
        cmd, _rel = ex._handle_grab_retry(Observation(now=0.3, anchor=ANCHOR, world=w), ANCHOR, w, 0.3)
        self.assertIsNotNone(cmd)
        self.assertEqual((cmd.kind, ex.phase), ("CLIMB_ALIGN", "ROPE_ALIGN"))
        self.assertEqual(cmd.keys, ("left",))
        self.assertAlmostEqual(ex._align_target_x, 12.5, places=6)


class PatrolCannotPreemptTests(unittest.TestCase):
    def test_zero_score_patrol_does_not_preempt_rope_align(self):
        md, *_ = sweep_map("r1", 43.58)
        ex, cmd_align, _planner = enter_climb_up(md, make_cfg())
        self.assertEqual((cmd_align.kind, ex.phase, ex.transition_kind), ("CLIMB_ALIGN", "ROPE_ALIGN", CLIMB_UP))
        patrol = Decision(intent=INTENT_PATROL, target_platform_id="p7", direction=None, score=0.0,
                          reason="top:patrol fallback", decided_at=0.05, winner_kind="patrol")
        w = fresh(60.0, 180.58)
        cmd, release, fight, events = ex.step(Observation(now=0.05, anchor=ANCHOR, world=w, active_token=cmd_align.token), patrol, 0.05)
        self.assertIsNone(cmd)
        self.assertFalse(release)
        self.assertIsNone(fight)
        self.assertEqual((ex.phase, ex.transition_kind), ("ROPE_ALIGN", CLIMB_UP))
        self.assertFalse(any("TRANSITION_PREEMPTED" in e for e in events), events)
        self.assertFalse(any("PATROL" in e for e in events), events)

    def test_patrol_does_not_preempt_during_sweep_grab_hold_up_wait(self):
        md, *_ = sweep_map("r1", 43.58)
        ex, _cmd, _planner = enter_climb_up(md, make_cfg())
        cmd2, _ = stage_to_grab(ex, stop_wx=42.58)
        self.assertEqual(cmd2.kind, "CLIMB_UP")
        patrol = Decision(intent=INTENT_PATROL, target_platform_id="p7", direction=None, score=0.0, decided_at=0.30, winner_kind="patrol")
        w = fresh(43.72, 172.0)
        anchor = (ANCHOR[0], 505.0)
        now = float(ex._grab_started_at) + 0.40
        cmd, release, fight, events = ex.step(Observation(now=now, anchor=anchor, world=w, active_token=cmd2.token), patrol, now)
        self.assertIsNone(cmd)
        self.assertFalse(release)
        self.assertEqual((ex.phase, ex.transition_kind), ("GRAB", CLIMB_UP))
        self.assertFalse(any("TRANSITION_PREEMPTED" in e for e in events), events)


class PlatformResyncAfterLossTests(unittest.TestCase):
    def _resync_map_and_exec(self, **cfgkw):
        p6 = Platform("p6", 40.0, 95.0, 165.58)
        p7 = Platform("p7", 10.0, 125.0, 180.58)
        rope = Rope("r1", 43.58, 166.71, 177.58, attach_top_y=165.58, attach_bottom_y=180.58,
                    low_platform_id="p7", high_platform_id="p6")
        md = MapData((p6, p7), (rope,), {
            ("p6", "p7"): ({"kind": CLIMB_DOWN, "rope_ids": ("r1",)},),
            ("p7", "p6"): ({"kind": CLIMB_UP, "rope_ids": ("r1",)},),
        })
        return md, make_exec(md, make_cfg(**cfgkw))

    def _start_down_from_p6(self, ex, planner, now=0.0):
        w = fresh(43.58, 165.58)
        ex._sync_platform(ANCHOR, w, 1366.0, now)
        self.assertEqual(ex.current_platform.id, "p6")
        plan = planner.plan(ex.current_platform, 43.58, planner.by_id["p7"], now)
        self.assertEqual(plan.steps[0].kind, CLIMB_DOWN)
        ex._start_edge(plan.steps[0], planner.by_id["p7"], ANCHOR, w, now)
        return w

    def test_anchor_loss_abort_then_relock_on_p7_rebinds_immediately_and_blocks_stale_p6_transition(self):
        md, (ex, planner) = self._resync_map_and_exec()
        self._start_down_from_p6(ex, planner)
        self.assertTrue(ex.macro_active)
        # 脱离后锚点丢失：ABORT 只清宏字段；current 仍是 p6，但标记待重同步。
        cmd, release, fight, events = ex.step(Observation(now=0.20, anchor=None, world=None), None, 0.20)
        self.assertTrue(release)
        self.assertEqual(ex.current_platform.id, "p6")
        self.assertTrue(ex.platform_sync_pending)
        self.assertTrue(any("ABORT CLIMB_DOWN reason=tracking_or_world_lost" in e for e in events), events)
        # 2.66s 后重锁在 p7：第一帧新鲜 world=(89.58,180.58) 就立即重绑，不等 0.15s，也不开旧 p6->p7 的 CLIMB_DOWN。
        w7 = fresh(89.58, 180.58)
        cmd2, rel2, fight2, events2 = ex.step(Observation(now=3.00, anchor=(1320.0, 491.0), world=w7), None, 3.00)
        self.assertIsNone(cmd2)
        self.assertEqual(ex.current_platform.id, "p7")
        self.assertFalse(ex.platform_sync_pending)
        self.assertEqual((ex.phase, ex.transition_kind), ("", None))
        self.assertTrue(any("PLATFORM_REBOUND p6->p7 reason=resync_after_loss world=(89.58,180.58)" in e for e in events2), events2)
        self.assertFalse(any("TRANSITION_START" in e or "kind=CLIMB_DOWN" in e for e in events2), events2)

    def test_unconfirmed_platform_rebind_blocks_starting_new_transition_until_confirmed_and_redecides(self):
        md, (ex, planner) = self._resync_map_and_exec()
        p6_world = fresh(43.58, 165.58)
        ex._sync_platform(ANCHOR, p6_world, 1366.0, 0.0)
        self.assertEqual(ex.current_platform.id, "p6")
        stale_tx = Decision(intent=INTENT_TRANSITION, target_platform_id="p7", direction="left", score=500.0,
                            reason="stale", decided_at=0.05, winner_kind="monster")
        w7 = fresh(89.58, 180.58)
        t0 = 0.05
        inv0 = ex.transition_invalidations
        cmd, release, fight, events = ex.step(Observation(now=t0, anchor=ANCHOR, world=w7), stale_tx, t0)
        self.assertIsNone(cmd)
        self.assertEqual((ex.phase, ex.transition_kind), ("", None))
        self.assertEqual(ex.current_platform.id, "p6")
        self.assertTrue(ex.platform_sync_pending)
        self.assertFalse(any("TRANSITION_START" in e for e in events), events)
        self.assertEqual(ex.transition_invalidations, inv0)
        # 连续确认窗满后重绑到真实 p7；此时 target 已是当前平台，不可能再发 p6->p7 的任何宏。
        t1 = t0 + float(ex.cfg.platform_rebind_confirm_sec) + 0.02
        cmd2, release2, fight2, events2 = ex.step(Observation(now=t1, anchor=ANCHOR, world=w7), stale_tx, t1)
        self.assertIsNone(cmd2)
        self.assertEqual(ex.current_platform.id, "p7")
        self.assertFalse(ex.platform_sync_pending)
        self.assertEqual((ex.phase, ex.transition_kind), ("", None))
        self.assertEqual(ex.transition_invalidations, inv0 + 1, "平台重绑必须通知 Navigator 作废旧承诺")
        self.assertTrue(any("PLATFORM_REBOUND p6->p7 reason=confirmed" in e for e in events2), events2)
        self.assertFalse(any("TRANSITION_START" in e for e in events2), events2)

    def test_climb_down_failed_marks_resync_and_next_fresh_frame_rebinds_to_true_platform(self):
        md, (ex, planner) = self._resync_map_and_exec()
        self._start_down_from_p6(ex, planner)
        w6 = fresh(43.58, 165.58)
        cmd_down, rel_down, _fight_down, _events_down = ex.step(Observation(now=0.10, anchor=ANCHOR, world=w6, active_token=None), None, 0.10)
        self.assertEqual((cmd_down.kind, ex.phase), ("CLIMB_DOWN", "DESCEND"))
        self.assertFalse(rel_down)
        t_fail = 0.10 + float(ex.cfg.climb_down_grab_timeout_sec) + 0.02
        # 实测角色早已在 p7 地面；失败出口不再把 p6 当真。
        cmd, release, _fight, events = ex.step(Observation(now=t_fail, anchor=ANCHOR, world=fresh(89.58, 180.58)), None, t_fail)
        self.assertEqual((ex.phase, ex.transition_kind), ("", None))
        self.assertTrue(any("CLIMB_DOWN_FAILED rope=r1" in e for e in events), events)
        self.assertTrue(ex.platform_sync_pending)
        t_next = t_fail + 0.02
        cmd2, _rel2, _f2, events2 = ex.step(Observation(now=t_next, anchor=ANCHOR, world=fresh(89.58, 180.58)), None, t_next)
        self.assertIsNone(cmd2)
        self.assertEqual(ex.current_platform.id, "p7")
        self.assertFalse(ex.platform_sync_pending)
        self.assertTrue(any("PLATFORM_REBOUND p6->p7 reason=resync_after_descent_failed" in e for e in events2), events2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
