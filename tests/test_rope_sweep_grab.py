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
    CLIMB_DOWN, CLIMB_UP, INTENT_MOVE, INTENT_PATROL, INTENT_TRANSITION, JUMP_UP, DROP_DOWN, Decision, MapData, NavigationExecutor,
    NavigatorConfig, Observation, Platform, Rope, TravelPlanner, WorldPos, load_map,
)


def fresh(x: float, y: float) -> WorldPos:
    return WorldPos(x, y, "minimap_yellow_dot")


def make_cfg(**kw) -> NavigatorConfig:
    base = dict(px_per_mm_x=15.73, px_per_mm_y=14.08, feet_offset_y_px=0.0)
    base.update(kw)
    return NavigatorConfig(**base)


def make_exec(md: MapData, cfg: NavigatorConfig, seed: int = 7):
    planner = TravelPlanner(md, cfg, random.Random(seed))
    # 本文件的状态机/落点回归用 strength=0 固定旧等待时长，便于按精确时刻断言；新默认有界拟人时序见 test_humanlike_timing。
    ex = NavigationExecutor(md, cfg, planner=planner, hcfg=HumanlikeConfig(humanize_strength=0.0), rng=random.Random(seed))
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


def stage_to_grab(ex: NavigationExecutor, stop_wx: float, *, t_release=None, t_settle=None, t_grab=None):
    """新脉冲控制器：第一枚有限脉冲播完→新鲜world停在stop_wx→停稳确认候选格→ALIGN_PAUSE后发扫掠。

    兼容旧调用只传 stop_wx；返回 (CLIMB_UP命令, False)，phase=GRAB。stop_wx 应是本侧一个候选 gap±tol。
    """
    assert ex.phase == "ROPE_ALIGN" and ex._stage_phase == "PULSE", (ex.phase, ex._stage_phase, ex.events)
    dur = float(ex._stage_pulse_duration or 0.0)
    started = float(ex._stage_pulse_started_at or 0.0)
    w = fresh(stop_wx, 180.58)
    t_end = started + dur + 0.02
    out1 = ex._update_climb_up(Observation(now=t_end, anchor=ANCHOR, world=w, active_token=None), ANCHOR, w, t_end)
    assert out1 == (None, False), (out1, ex.events)
    assert ex._stage_phase == "SETTLE", (ex._stage_phase, ex.events)
    t_stopped = t_end + 0.20
    out2 = ex._update_climb_up(Observation(now=t_stopped, anchor=ANCHOR, world=w, active_token=None), ANCHOR, w, t_stopped)
    assert out2 == (None, False), (out2, ex.events)
    assert ex.phase == "ALIGN_PAUSE", (ex.phase, ex._stage_phase, ex.events)
    t_issue = t_stopped + float(ex.cfg.rope_release_pause_sec) + 0.02
    out3 = ex._update_climb_up(Observation(now=t_issue, anchor=ANCHOR, world=w, active_token=None), ANCHOR, w, t_issue)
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
        cfg = HumanlikeConfig()
        for seed in range(40):
            comp = MotionComposer(cfg, random.Random(seed))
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
            # 新默认有界拟人：Up→方向、方向→Space 依次在10–35ms内随机错开，不再亚毫秒同时下发。
            self.assertGreaterEqual(right[0].start - up[0].start, 0.010 - 1e-9)
            self.assertLessEqual(right[0].start - up[0].start, 0.035 + 1e-9)
            self.assertEqual(tl.takeoff_time, right[0].start)
            self.assertGreaterEqual(space[0].start - right[0].start, 0.010 - 1e-9)
            self.assertLessEqual(space[0].start - right[0].start, 0.035 + 1e-9)
            self.assertLess(right[0].end, up[0].end, "方向键到时先松，Up 继续按住")
            self.assertLessEqual(space[0].end, up[0].end)
            self.assertGreaterEqual(right[0].duration, 0.10 - 1e-9)
            self.assertLessEqual(right[0].duration, 0.18 + 1e-9)
            self.assertGreaterEqual(space[0].duration, cfg.jump_tap_range_sec[0] - 1e-9)
            self.assertLessEqual(space[0].duration, cfg.jump_tap_range_sec[1] + 1e-9)
            self.assertEqual(set(tl.keys_down_at(right[0].start + 1e-4)), {"up", "right"})
            self.assertEqual(set(tl.keys_down_at(space[0].start + 1e-4)), {"up", "right", "space"})
            self.assertNotIn("right", tl.keys_down_at(right[0].end + 0.01))
            self.assertIn("up", tl.keys_down_at(right[0].end + 0.01))
            self.assertEqual(set(tl.keys_down_at(max(right[0].end, space[0].end) + 0.01)), {"up"})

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
        self.assertIn(ex._sweep_offset_mm, tuple(ex.cfg.rope_sweep_gap_candidates_mm))
        self.assertIsNotNone(ex._stage_arm)
        self.assertEqual(ex._stage_arm.side, -1)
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

    def test_sweep_gap_candidates_choose_reachable_grids_with_prior_and_exploration(self):
        offsets = []
        for seed in range(40):
            md, *_ = sweep_map("r1", 43.58)
            ex, _cmd, _p = enter_climb_up(md, make_cfg(), seed=seed)
            self.assertIn(ex._sweep_offset_mm, (1.0, 2.0, 3.0))
            self.assertEqual(ex._stage_arm.gap_mm, ex._sweep_offset_mm)
            offsets.append(ex._sweep_offset_mm)
        self.assertGreaterEqual(offsets.count(2.0), 25, "gap≈2.0 应因实机成功先验优先，但保留探索多样性")
        self.assertGreater(len(set(offsets)), 1, "小概率探索应能试其它候选格，而非所有seed都固定一格")


class RopeAlignQuantizationTests(unittest.TestCase):
    def _center_exec(self, **kw):
        p_lo = Platform("p7", 0.0, 300.0, 100.0)
        p_hi = Platform("p6", 0.0, 300.0, 60.0)
        rope = Rope("r1", 150.0, 60.0, 100.0, attach_top_y=60.0, attach_bottom_y=100.0,
                    low_platform_id="p7", high_platform_id="p6")
        opts = dict(px_per_mm_x=10.0, rope_align_tol_mm=0.50, rope_align_hard_tol_mm=0.62, rope_align_accept_tol_mm=1.0,
                    rope_align_max_corrections=2, rope_coast_lead_sec=0.0, rope_velocity_window_sec=0.20)
        opts.update(kw)
        c = make_cfg(**opts)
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


    def test_sparse_frame_sliding_after_release_is_not_mistaken_for_stopped(self):
        # 实机帧间隔≈0.155s > stop_window0.06s：旧判定只看 now-0.06 内样本→只剩1帧→位移0→滑行中误判停稳。
        ex = self._center_exec(rope_align_tol_mm=0.50, rope_align_accept_tol_mm=1.0, rope_coast_lead_sec=0.10)
        ex._align_hold = None
        ex._align_settling = True
        ex._align_release_at = 0.0
        ex._wx_hist = [(0.0, 150.5)]
        w1 = fresh(150.0, 100.0)      # 松键后首帧已滑0.5mm(5px，px_per_mm_x=10)
        out1 = ex._update_rope_align(Observation(now=0.155, anchor=ANCHOR, world=w1), ANCHOR, w1, 0.155)
        self.assertEqual(out1, (None, False))
        self.assertEqual(ex.phase, "ROPE_ALIGN")
        self.assertTrue(ex._align_settling, "仍在滑行，不能标成已停稳")
        self.assertFalse(any("ROPE_ALIGNED" in e for e in ex.events), ex.events)
        # 下一帧新鲜样本几乎不动(0.1mm)才判停稳并接受±0.50mm内的位置。
        w2 = fresh(149.9, 100.0)
        out2 = ex._update_rope_align(Observation(now=0.31, anchor=ANCHOR, world=w2), ANCHOR, w2, 0.31)
        self.assertEqual(out2, (None, False))
        self.assertEqual(ex.phase, "ALIGN_PAUSE")
        self.assertTrue(any("ROPE_ALIGNED rope=r1 gap=+0.10mm<=±0.50mm" in e for e in ex.events), ex.events)

    def test_climb_down_rechecks_fresh_world_before_pressing_down_and_corrects_drift(self):
        ex = self._center_exec(rope_align_tol_mm=0.50, rope_align_accept_tol_mm=1.0)
        ex.phase = "ALIGN_PAUSE"
        ex._align_pause_until = 0.0
        ex._climb_mode = "DOWN"
        ex._align_target_x = 150.0
        ex._align_corrections = 0
        # 与实机 r1 同形：ROPE_ALIGNED 时 gap=+0.16mm，暂停后新鲜 world 左滑到偏离目标1.16mm(>最终带1.00)。
        w = fresh(148.84, 100.0)
        cmd, rel = ex._update_climb_down(Observation(now=0.20, anchor=ANCHOR, world=w), ANCHOR, w, 0.20)
        self.assertEqual((cmd.kind, cmd.keys, rel), ("CLIMB_ALIGN", ("right",), False), "不得发出 Down，先向右补按回目标")
        self.assertEqual((ex.phase, ex._align_corrections), ("ROPE_ALIGN", 1))
        line = next(e for e in ex.events if "CLIMB_DOWN_ALIGN_DRIFT" in e)
        for part in ("rope=r1 gap=+1.16mm tol=±1.00mm world_x=148.84 target_x=150.00 try=1/2", "不盲按，补按修正"):
            self.assertIn(part, line)
        self.assertFalse(any("CLIMB_DOWN rope=" in e for e in ex.events), ex.events)

    def test_climb_down_drift_corrections_are_bounded_then_fail_without_pressing_down(self):
        ex = self._center_exec(rope_align_tol_mm=0.50, rope_align_accept_tol_mm=1.0)
        ex.phase = "ALIGN_PAUSE"
        ex._align_pause_until = 0.0
        ex._climb_mode = "DOWN"
        ex._align_target_x = 150.0
        ex._align_corrections = 2       # 已用完2次预算
        w = fresh(148.84, 100.0)
        cmd, rel = ex._update_climb_down(Observation(now=0.20, anchor=ANCHOR, world=w), ANCHOR, w, 0.20)
        self.assertEqual((cmd, rel), (None, True))
        self.assertEqual(ex.phase, "")
        self.assertIn("reason=descent_align_drift gap=+1.16mm tol=±1.00mm", ex.events[-1])
        self.assertTrue(ex.planner.rope_blocked("r1", 0.20))
        self.assertFalse(any("CLIMB_DOWN rope=" in e for e in ex.events), ex.events)

    def test_climb_down_within_final_band_at_press_time_still_starts_and_failure_logs_world(self):
        ex = self._center_exec(rope_align_tol_mm=0.50, rope_align_accept_tol_mm=1.0, climb_down_grab_timeout_sec=0.60)
        ex.phase = "ALIGN_PAUSE"
        ex._align_pause_until = 0.0
        ex._climb_mode = "DOWN"
        ex._align_target_x = 150.0
        w = fresh(149.20, 100.0)        # 仍落后0.80mm，在最终带±1.00mm内
        cmd, rel = ex._update_climb_down(Observation(now=0.20, anchor=ANCHOR, world=w), ANCHOR, w, 0.20)
        self.assertEqual((cmd.kind, cmd.keys, rel, ex.phase), ("CLIMB_DOWN", ("down",), False, "DESCEND"))
        self.assertTrue(any("CLIMB_DOWN rope=r1" in e and "world=(149.20,100.00) target_x=150.00" in e for e in ex.events), ex.events)
        out = ex._update_climb_down(Observation(now=0.90, anchor=ANCHOR, world=w), ANCHOR, w, 0.90)
        self.assertEqual(out, (None, True))
        self.assertTrue(any("CLIMB_DOWN_FAILED rope=r1 reason=no_descent_after_0.70s" in e and "world=(149.20,100.00)" in e for e in ex.events), ex.events)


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
        self.assertEqual(ex._rope_launch.stats("r1", ex._stage_arm), (1, 0), "确认吸住应把成功记到实际起跳站位/时长档")
        self.assertAlmostEqual(ex._grab_world_y_progress, 180.58 - 170.0, places=2)
        self.assertTrue(any("CLIMB_GRAB_CONFIRMED rope=r1 mode=SWEEP" in e and "jump_limit=5.33mm" in e for e in ex.events), ex.events)
        self.assertTrue(any("ROPE_CALIB_SAMPLE rope=r1 tag=catch" in e for e in ex.events), ex.events)
        self.assertFalse(any("ROPE_CALIB_UPDATED" in e for e in ex.events), "样本不足前不得凭单帧改有效绳心")
        # 到顶：原屏幕看门狗条件达标且新鲜 world 最佳进展已到地图绳 top_y 附近(允许细小像素误差) → 松 Up 切目标方向。
        now = t0 + 0.90
        w = fresh(43.70, 166.80)          # rope.top_y=166.71；实测世界坐标略低0.09mm，在容差内仍得到顶
        anchor = (ANCHOR[0], 490.0)
        cmd, release = ex._update_climb_up(Observation(now=now, anchor=anchor, world=w), anchor, w, now)
        self.assertEqual((cmd.kind, release, ex.phase, ex.facing), ("CLIMB_DISMOUNT", True, "CLIMB_DISMOUNT", DIR_RIGHT))
        self.assertTrue(any("CLIMB_UP_TOP rope=r1" in e and "world_best_y=166.80 rope_top_y=166.71 world_tol=1.00mm" in e for e in ex.events), ex.events)
        # 在绳稳定样本一致后，本次运行内有效绳心向观测位置修正；原地图数据对象不改。
        self.assertTrue(any("ROPE_CALIB_UPDATED rope=r1 bias=+0.120mm" in e for e in ex.events), ex.events)
        self.assertAlmostEqual(ex._rope_aim_x(rope), 43.70, places=6)
        self.assertEqual(rope.x, 43.58)

    def test_long_rope_screen_plateau_midway_does_not_release_up_until_fresh_world_reaches_top_within_tolerance(self):
        # 实机回归：长绳攀爬时镜头跟随，屏幕名字牌在125px后停住，但 world_y 仍在上升且离绳顶很远。
        # 原屏幕看门狗单凭 net_up=125 会在2.93s误报到顶；现在必须再有新鲜世界坐标到达 rope.top_y 附近的证据。
        md, _low, _high, rope = sweep_map("r1", 43.58)
        self.assertEqual(rope.top_y, 166.71)
        ex, _cmd, _planner = enter_climb_up(md, make_cfg())
        cmd2, rel2 = stage_to_grab(ex, stop_wx=42.58)
        self.assertEqual((cmd2.kind, rel2, ex.phase), ("CLIMB_UP", False, "GRAB"))
        t0 = float(ex._grab_started_at)
        for dt, ay, wy, wx in (
            (0.10, 590.0, 179.50, 43.00),
            (0.20, 560.0, 177.00, 43.60),
            (0.30, 530.0, 175.00, 43.70),
            (0.40, 505.0, 172.00, 43.72),
            (0.50, 490.0, 170.00, 43.68),   # 已确认抓住；屏幕脚底最后一次刷新最高点
        ):
            now = t0 + dt
            w = fresh(wx, wy)
            anchor = (ANCHOR[0], ay)
            self.assertEqual(ex._update_climb_up(Observation(now=now, anchor=anchor, world=w), anchor, w, now), (None, False))
        self.assertTrue(ex._grab_confirmed)
        # 世界仍在上升：168.00、167.72 都离 rope.top_y=166.71 超过1.0mm(细小像素容差)。
        for dt, wy in ((0.90, 168.00), (1.00, 168.00), (1.10, 167.72)):
            now = t0 + dt
            w = fresh(43.70, wy)
            anchor = (ANCHOR[0], 490.0)     # 屏幕脚底早已静止：elapsed/rise/still_sec 三项原条件均满足
            out = ex._update_climb_up(Observation(now=now, anchor=anchor, world=w), anchor, w, now)
            self.assertEqual(out, (None, False), (dt, ex.events))
            self.assertEqual(ex.phase, "GRAB", "世界未到顶时不得切 CLIMB_DISMOUNT/松 Up")
            self.assertFalse(any("CLIMB_UP_TOP" in e for e in ex.events), ex.events)
        self.assertAlmostEqual(float(ex._grab_world_best_y), 167.72)
        self.assertGreater(float(ex._grab_world_best_y), float(rope.top_y) + float(ex.cfg.rope_top_world_tol_mm))
        # world 最佳进展到167.70：比 top_y 低0.99mm，在1.0mm容差内；此时屏幕仍静止，两路证据齐备才到顶。
        now = t0 + 1.20
        w = fresh(43.70, 167.70)
        anchor = (ANCHOR[0], 490.0)
        cmd, release = ex._update_climb_up(Observation(now=now, anchor=anchor, world=w), anchor, w, now)
        self.assertEqual((cmd.kind, cmd.keys, release, ex.phase, ex.facing), ("CLIMB_DISMOUNT", ("right",), True, "CLIMB_DISMOUNT", DIR_RIGHT))
        top = next(e for e in ex.events if "CLIMB_UP_TOP rope=r1" in e)
        self.assertIn("elapsed=1.20s net_up=110.0px", top)
        self.assertIn("world_best_y=167.70 rope_top_y=166.71 world_tol=1.00mm", top)
        self.assertIn("屏幕与新鲜世界坐标均确认到顶", top)

    def test_fresh_world_at_top_alone_does_not_release_up_while_original_screen_evidence_still_rising(self):
        # 世界坐标早已进入绳顶容差，但屏幕脚底仍在刷新高点的最近0.35s内：原屏幕条件未齐，不得提前松 Up。
        md, _low, _high, rope = sweep_map("r1", 43.58)
        ex, _cmd, _planner = enter_climb_up(md, make_cfg())
        stage_to_grab(ex, stop_wx=42.58)
        t0 = float(ex._grab_started_at)
        for dt, ay, wy, wx in (
            (0.10, 590.0, 179.50, 43.00),
            (0.20, 560.0, 177.00, 43.60),
            (0.30, 530.0, 175.00, 43.70),
            (0.40, 505.0, 172.00, 43.72),
            (0.50, 490.0, 170.00, 43.68),
        ):
            now = t0 + dt
            w = fresh(wx, wy)
            anchor = (ANCHOR[0], ay)
            self.assertEqual(ex._update_climb_up(Observation(now=now, anchor=anchor, world=w), anchor, w, now), (None, False))
        self.assertTrue(ex._grab_confirmed)
        # 0.80s：world 已到167.50，在 top_y+1.0=167.71 容差内；但屏幕脚底490→480→460仍在刷新高点。
        for dt, ay, wy in ((0.60, 480.0, 168.50), (0.80, 460.0, 167.50), (0.90, 460.0, 167.40), (1.10, 460.0, 167.40)):
            now = t0 + dt
            w = fresh(43.70, wy)
            anchor = (ANCHOR[0], ay)
            out = ex._update_climb_up(Observation(now=now, anchor=anchor, world=w), anchor, w, now)
            self.assertEqual(out, (None, False), (dt, ex.events))
            self.assertEqual(ex.phase, "GRAB")
            self.assertFalse(any("CLIMB_UP_TOP" in e for e in ex.events), ex.events)
        self.assertLessEqual(float(ex._grab_world_best_y), float(rope.top_y) + float(ex.cfg.rope_top_world_tol_mm))
        self.assertLess(float(now) - float(ex._grab_last_progress_at), float(ex.cfg.rope_top_no_improve_sec) + 1e-9)
        # 1.20s：屏幕脚底自0.80s起已0.40s无新高，原条件+世界顶证据均满足 → 才松 Up 切目标方向。
        now = t0 + 1.20
        w = fresh(43.70, 167.40)
        anchor = (ANCHOR[0], 460.0)
        cmd, release = ex._update_climb_up(Observation(now=now, anchor=anchor, world=w), anchor, w, now)
        self.assertEqual((cmd.kind, cmd.keys, release, ex.phase, ex.facing), ("CLIMB_DISMOUNT", ("right",), True, "CLIMB_DISMOUNT", DIR_RIGHT))
        top = next(e for e in ex.events if "CLIMB_UP_TOP rope=r1" in e)
        self.assertIn("world_best_y=167.40 rope_top_y=166.71 world_tol=1.00mm", top)
        with self.assertRaises(ValueError):
            make_cfg(rope_top_world_tol_mm=-0.01)

    def test_climb_top_dismount_confirms_by_fresh_world_landing_even_when_walking_anchor_y_is_unstable(self):
        # 复现实机：爬到顶后持续按方向键已走上目标平台，但行走/镜头使屏幕锚点 y 抖动，不能只等 _landing_stable。
        p7 = Platform("p7", 10.58, 125.86, 180.58)
        p6 = Platform("p6", 40.58, 90.69, 165.60)
        rope = Rope("r1", 43.58, 166.71, 177.58, attach_top_y=165.60, attach_bottom_y=180.58,
                    low_platform_id="p7", high_platform_id="p6")
        md = MapData((p7, p6), (rope,), {("p7", "p6"): ({"kind": CLIMB_UP, "rope_ids": ("r1",)},)})
        ex, _cmd, _planner = enter_climb_up(md, make_cfg())
        cmd2, rel2 = stage_to_grab(ex, stop_wx=42.58)
        self.assertEqual((cmd2.kind, rel2), ("CLIMB_UP", False))
        t0 = float(ex._grab_started_at)
        for dt, ay, wy, wx in ((0.10, 590.0, 179.50, 43.00), (0.20, 560.0, 177.00, 43.60),
                               (0.30, 530.0, 175.00, 43.70), (0.40, 505.0, 170.00, 43.72),
                               (0.50, 490.0, 167.00, 43.68)):
            now = t0 + dt
            w = fresh(wx, wy)
            anchor = (ANCHOR[0], ay)
            self.assertEqual(ex._update_climb_up(Observation(now=now, anchor=anchor, world=w), anchor, w, now), (None, False))
        self.assertTrue(ex._grab_confirmed)
        top_t = t0 + 0.90
        w_top = fresh(43.70, 166.00)
        anchor_top = (ANCHOR[0], 490.0)
        cmd, release = ex._update_climb_up(Observation(now=top_t, anchor=anchor_top, world=w_top), anchor_top, w_top, top_t)
        self.assertEqual((cmd.kind, cmd.keys, release, ex.phase, ex.facing), ("CLIMB_DISMOUNT", ("right",), True, "CLIMB_DISMOUNT", DIR_RIGHT))
        self.assertEqual(ex._dismount_start_x, 43.70)
        self.assertIn("start_world_x=43.70", ex.events[-1])
        # 1) 小地图仍显示在 p7 底部（没落到目标）→ 绝不收尾，计数清零；锚点 y 大幅变化使旧 _landing_stable 路径不成立。
        now1 = top_t + 0.05
        w7 = fresh(44.00, 180.58)
        a1 = (ANCHOR[0], 600.0)
        out1 = ex._update_climb_up(Observation(now=now1, anchor=a1, world=w7), a1, w7, now1)
        self.assertEqual(out1, (None, False))
        self.assertEqual((ex.phase, ex._dismount_land_hits), ("CLIMB_DISMOUNT", 0))
        # 2) 新鲜 world 到 p6 且右移仍未到最小离绳横移量：不算落地。
        now2 = top_t + 0.10
        w_small = fresh(43.90, 165.60)
        a2 = (ANCHOR[0], 455.0)
        out2 = ex._update_climb_up(Observation(now=now2, anchor=a2, world=w_small), a2, w_small, now2)
        self.assertEqual(out2, (None, False))
        self.assertEqual((ex.phase, ex._dismount_land_hits), ("CLIMB_DISMOUNT", 0))
        # 3) 新鲜 world 已到 p6 且右移 0.30mm：第1帧命中但仍按住方向；再来1帧确认 → 收尾并松方向键，不用等屏幕 y 稳定。
        now3 = top_t + 0.15
        w3 = fresh(44.00, 165.60)
        a3 = (ANCHOR[0], 450.0)
        out3 = ex._update_climb_up(Observation(now=now3, anchor=a3, world=w3), a3, w3, now3)
        self.assertEqual(out3, (None, False))
        self.assertEqual((ex.phase, ex._dismount_land_hits), ("CLIMB_DISMOUNT", 1))
        self.assertFalse(ex._landing_stable(now3), "测试前提：行走时屏幕锚点 y 不稳定，旧路径此时不会判落地")
        now4 = top_t + 0.20
        w4 = fresh(44.08, 165.60)
        a4 = (ANCHOR[0], 440.0)
        out4 = ex._update_climb_up(Observation(now=now4, anchor=a4, world=w4), a4, w4, now4)
        self.assertEqual(out4, (None, True), "确认落在目标平台后应返回 release=True 让主循环松开方向键")
        self.assertEqual((ex.phase, ex.transition_kind, ex.current_platform.id, ex._hold), ("", None, "p6", None))
        self.assertTrue(any("CLIMB_DISMOUNT_LANDED rope=r1 target=p6 dir=RIGHT moved=0.38mm" in e and "hits=2/2" in e for e in ex.events), ex.events)
        self.assertTrue(any("DONE CLIMB_UP on=p6 reason=climb_dismount_world_landed" in e for e in ex.events), ex.events)

    def test_climb_top_dismount_ignores_held_or_missing_world_and_never_confirms_on_other_platform(self):
        p7 = Platform("p7", 10.58, 125.86, 180.58)
        p6 = Platform("p6", 40.58, 90.69, 165.60)
        rope = Rope("r2", 90.54, 164.46, 172.58, attach_top_y=164.46, attach_bottom_y=180.58,
                    low_platform_id="p7", high_platform_id="p6")
        md = MapData((p7, p6), (rope,), {("p7", "p6"): ({"kind": CLIMB_UP, "rope_ids": ("r2",)},)})
        ex, _cmd, _planner = enter_climb_up(md, make_cfg(), rope_id="r2", start_wx=80.0, start_wy=180.58)
        cmd2, rel2 = stage_to_grab(ex, stop_wx=91.58)
        self.assertEqual((cmd2.kind, rel2), ("CLIMB_UP", False))
        t0 = float(ex._grab_started_at)
        for dt, ay, wy, wx in ((0.10, 590.0, 179.50, 90.80), (0.20, 560.0, 177.00, 90.70),
                               (0.30, 530.0, 175.00, 90.65), (0.40, 505.0, 170.00, 90.60),
                               (0.50, 490.0, 167.00, 90.60)):
            now = t0 + dt
            w = fresh(wx, wy)
            anchor = (ANCHOR[0], ay)
            self.assertEqual(ex._update_climb_up(Observation(now=now, anchor=anchor, world=w), anchor, w, now), (None, False))
        top_t = t0 + 0.90
        w_top = fresh(90.60, 164.50)
        a_top = (ANCHOR[0], 490.0)
        cmd, release = ex._update_climb_up(Observation(now=top_t, anchor=a_top, world=w_top), a_top, w_top, top_t)
        self.assertEqual((cmd.kind, cmd.keys, release, ex.facing), ("CLIMB_DISMOUNT", ("left",), True, DIR_LEFT))
        self.assertEqual(ex._dismount_start_x, 90.60)
        # 向左横移离开了绳列、但小地图仍在 p7 或位置是旧值保持/缺失：都不累计确认。
        for i, (world, src) in enumerate(((WorldPos(90.0, 180.58, "minimap_yellow_dot"), "fresh_p7"),
                                          (WorldPos(89.0, 164.60, "minimap_yellow_dot_hold"), "hold"),
                                          (None, "none"),
                                          (WorldPos(90.6, 164.5, "minimap_yellow_dot"), "back_at_rope_start"))):
            now = top_t + 0.05 * (i + 1)
            anchor = (ANCHOR[0], 470.0 - 10.0 * i)
            out = ex._update_climb_up(Observation(now=now, anchor=anchor, world=world), anchor, world, now)
            self.assertEqual(out, (None, False), (src, ex.events))
            self.assertEqual((ex.phase, ex._dismount_land_hits), ("CLIMB_DISMOUNT", 0), src)
        # 真正到 p6 且左移≥阈值：连续2帧新鲜确认才收尾到 p6。
        now5 = top_t + 0.30
        w5 = fresh(90.20, 164.58)
        a5 = (ANCHOR[0], 430.0)
        self.assertEqual(ex._update_climb_up(Observation(now=now5, anchor=a5, world=w5), a5, w5, now5), (None, False))
        self.assertEqual(ex._dismount_land_hits, 1)
        now6 = top_t + 0.35
        w6 = fresh(90.10, 164.58)
        a6 = (ANCHOR[0], 425.0)
        out = ex._update_climb_up(Observation(now=now6, anchor=a6, world=w6), a6, w6, now6)
        self.assertEqual(out, (None, True))
        self.assertEqual((ex.phase, ex.current_platform.id), ("", "p6"))
        self.assertTrue(any("CLIMB_DISMOUNT_LANDED rope=r2 target=p6 dir=LEFT moved=0.50mm" in e for e in ex.events), ex.events)

    def test_unconfirmed_grab_above_near_band_times_out_releases_up_and_logs_instead_of_hanging(self):
        # 复现：反向扫掠落点略高（屏幕脚底比起点高5px，>near_tol4且未回落到起点±2），world_y又没持续爬升确认。
        # 旧逻辑 rise>=2 已算离地，但既不走 fell_back 也不走 stayed_near，会无限按住 Up 到60s。
        md, *_ = sweep_map("r2", 90.54)
        ex, _cmd, planner = enter_climb_up(md, make_cfg(rope_grab_retries=1), rope_id="r2", start_wx=80.0, start_wy=180.58)
        cmd, rel = stage_to_grab(ex, stop_wx=91.58)
        self.assertEqual((cmd.kind, rel, ex.phase), ("CLIMB_UP", False, "GRAB"))
        self.assertGreater(float(ex.cfg.rope_grab_unconfirmed_timeout_sec), float(ex.cfg.rope_grab_still_fail_sec))
        t0 = float(ex._grab_started_at)
        start_y = float(ex._grab_start_y)
        world = fresh(92.58, 180.58)
        for dt in (0.20, 0.50, 1.00, 1.40):
            now = t0 + dt
            anchor = (ANCHOR[0], start_y - 5.0)       # 稳定在比起跳高5px：非回落、非近点
            out = ex._update_climb_up(Observation(now=now, anchor=anchor, world=world), anchor, world, now)
            self.assertEqual(out, (None, False), (dt, ex.events))
            self.assertEqual((ex.phase, ex._grab_rose, ex._grab_near_since), ("GRAB", True, None))
        now = t0 + float(ex.cfg.rope_grab_unconfirmed_timeout_sec) + 0.01
        anchor = (ANCHOR[0], start_y - 5.0)
        out = ex._update_climb_up(Observation(now=now, anchor=anchor, world=world), anchor, world, now)
        self.assertEqual(out, (None, True), "超时必须返回 release=True 让主循环松开 Up")
        self.assertEqual(ex.phase, "RETRY_WAIT")
        miss = next(e for e in ex.events if "CLIMB_SWEEP_MISS" in e)
        self.assertIn("attempt=1/2 direction=LEFT reason=unconfirmed_timeout", miss)
        self.assertIn("rise=5.0px world_y_progress=0.00mm", miss)
        self.assertIn("arm=", miss)
        self.assertIn("-> 松开 Up 等落回地面", miss)
        # 第2次（反向）同样未确认：超时后直接耗尽冷却、清宏释放，不再无限停住。
        now2 = now + 0.10
        ex._sweep_direction, ex._sweep_launch_side = DIR_RIGHT, -1
        cmd2, rel2 = ex._issue_sweep(ANCHOR, now2, fresh(86.58, 180.58), reverse=True)
        self.assertEqual((cmd2.kind, set(cmd2.keys), rel2, ex._grab_failures), ("CLIMB_UP", {"up", "right", "space"}, False, 1))
        t1 = float(ex._grab_started_at)
        anchor = (ANCHOR[0], start_y - 5.0)
        out2 = ex._update_climb_up(Observation(now=t1 + 1.60, anchor=anchor, world=fresh(86.58, 180.58)), anchor, fresh(86.58, 180.58), t1 + 1.60)
        self.assertEqual(out2, (None, True))
        self.assertEqual((ex.phase, ex.transition_kind, ex._hold, ex.macro_active), ("", None, None, False))
        self.assertTrue(any("CLIMB_SWEEP_MISS rope=r2 attempt=2/2 direction=RIGHT reason=unconfirmed_timeout" in e for e in ex.events), ex.events)
        self.assertTrue(any("CLIMB_SWEEP_EXHAUSTED rope=r2 attempts=2" in e for e in ex.events), ex.events)
        self.assertIn("r2", planner._rope_blocked)
        self.assertFalse(ex._grab_confirmed)

    def test_short_jump_arc_does_not_confirm_then_first_miss_reverses_from_landing_side_and_second_miss_exhausts(self):
        md, *_ = sweep_map("r1", 43.58)
        ex, _cmd, planner = enter_climb_up(md, make_cfg(rope_grab_retries=1, rope_mirror_after_failures=1, rope_launch_explore_epsilon=0.0))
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
        ex, _cmd, _planner = enter_climb_up(md, make_cfg(rope_mirror_after_failures=1))  # 首次失败后策略改选另一侧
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


class RetryPolicyAndLoopsTests(unittest.TestCase):
    """用户策略：抓绳/跳跃各自配置额外重试次数(默认3，不含首次)；用尽后才失败/冷却；封锁默认60s。"""

    def test_retry_counts_are_independent_config_fields_and_validated(self):
        c = make_cfg()
        self.assertEqual((c.rope_grab_retries, c.jump_retries), (3, 3))
        self.assertEqual(c.failed_transition_cooldown_sec, 60.0)
        self.assertGreaterEqual(c.jump_retry_pause_sec, 0.0)
        c2 = make_cfg(rope_grab_retries=0, jump_retries=5)
        self.assertEqual((c2.rope_grab_retries, c2.jump_retries, c2.failed_transition_cooldown_sec), (0, 5, 60.0))
        for field in ("rope_grab_retries", "jump_retries"):
            for bad in (-1, True, 1.5):
                with self.assertRaises(ValueError, msg=(field, bad)):
                    make_cfg(**{field: bad})

    def test_default_sweep_budget_uses_different_arms_restages_far_landing_and_switches_side_after_two_failures(self):
        md, *_ = sweep_map("r1", 43.58)
        cfg = make_cfg(rope_launch_explore_epsilon=0.0)       # 固定策略路径便于断言；默认探索率另测
        ex, _cmd, planner = enter_climb_up(md, cfg)
        # 初始按先验优先宽侧(左) gap≈2.0，目标世界x=43.58-2=41.58；这里刻意停在同侧另一个候选 gap1.0(42.58)。
        self.assertEqual(ex._stage_arm.side, -1)
        cmd1, rel1 = stage_to_grab(ex, stop_wx=42.58)
        arm1 = ex._stage_arm
        self.assertEqual((arm1.side, arm1.gap_mm), (-1, 1.0), "同侧候选格被实际停到也接受并归因到实际格")
        self.assertEqual((cmd1.kind, rel1, ex.phase), ("CLIMB_UP", False, "GRAB"))
        self.assertTrue(any("ROPE_ALIGN_PULSE rope=r1" in e for e in ex.events), ex.events)
        self.assertTrue(any("ROPE_STAGE_STOPPED rope=r1" in e for e in ex.events), ex.events)
        out, events = run_miss(ex, start_wx=42.58, land_wx=44.58)     # 第一跳落到了绳右侧 gap1.0
        self.assertEqual(out, (None, True))
        self.assertEqual((ex.phase, ex._grab_failures), ("RETRY_WAIT", 1))
        self.assertFalse(planner.rope_blocked("r1", float(ex._grab_started_at) + 0.40))
        self.assertTrue(any("CLIMB_SWEEP_MISS rope=r1 attempt=1/4 direction=RIGHT" in e and f"arm={arm1.label()}" in e for e in events), events)
        self.assertEqual(ex._rope_launch.stats("r1", arm1), (0, 1))
        # 第1次失败仍只允许宽侧：换到不同 gap≈2.0 的站位，且落点gap1.0不命中下一档 → 不立即反向，重新脉冲对准。
        now2 = float(ex._grab_started_at) + 0.45
        w_land = fresh(44.58, 180.58)
        cmd_restage, rel = ex._update_climb_up(Observation(now=now2, anchor=ANCHOR, world=w_land, active_token=None), ANCHOR, w_land, now2)
        self.assertEqual((cmd_restage.kind, cmd_restage.keys, rel, ex.phase, ex._stage_phase), ("CLIMB_ALIGN", ("left",), False, "ROPE_ALIGN", "PULSE"))
        self.assertEqual((ex._stage_arm.side, ex._stage_arm.gap_mm), (-1, 2.0))
        self.assertNotEqual(ex._stage_arm.hold_bucket, arm1.hold_bucket, "同一站位组失败后不能继续沿用刚失败的时长档")
        self.assertFalse(any("CLIMB_SWEEP_REVERSE" in e for e in ex.events), "gap1.0落点不是策略下一档，不得盲目反向")
        self.assertTrue(any("CLIMB_SWEEP_RESTAGE rope=r1" in e and "landed_gap=1.00mm" in e for e in ex.events), ex.events)
        # 新档重新脉冲对准到左侧 gap2.0(41.58)，发起第2/4次扫掠。
        cmd2, rel2 = stage_to_grab(ex, stop_wx=41.58)
        arm2 = ex._stage_arm
        self.assertEqual((cmd2.kind, rel2, ex.phase, arm2.side, arm2.gap_mm), ("CLIMB_UP", False, "GRAB", -1, 2.0))
        self.assertTrue(any("attempt=2 direction=RIGHT" in e for e in ex.events), ex.events)
        out2, events2 = run_miss(ex, start_wx=41.58, land_wx=44.58)
        self.assertEqual(out2, (None, True))
        self.assertEqual((ex.phase, ex._grab_failures), ("RETRY_WAIT", 2))
        self.assertFalse(planner.rope_blocked("r1", float(ex._grab_started_at) + 0.40))
        self.assertEqual(ex._rope_launch.primary_fail_streak("r1"), 2)
        # 宽侧已连续失败2次 → 解锁另一侧；策略下一档是右侧 gap1.0，恰与当前落点(44.58,gap1.0)匹配 → 此处才允许免对准反向。
        now3 = float(ex._grab_started_at) + 0.45
        w_r = fresh(44.58, 180.58)
        cmd3, rel3 = ex._update_climb_up(Observation(now=now3, anchor=ANCHOR, world=w_r, active_token=None), ANCHOR, w_r, now3)
        arm3 = ex._stage_arm
        self.assertEqual((cmd3.kind, rel3, ex.phase, arm3.side, arm3.gap_mm), ("CLIMB_UP", False, "GRAB", 1, 1.0))
        self.assertEqual(set(cmd3.keys), {"up", "left", "space"})
        self.assertTrue(any("CLIMB_SWEEP_REVERSE_PLAN rope=r1" in e and "landed_gap=1.00mm" in e and "arm=" in e for e in ex.events), ex.events)
        self.assertTrue(any("attempt=3 direction=LEFT stand=right" in e for e in ex.events), ex.events)
        out3, events3 = run_miss(ex, start_wx=44.58, land_wx=42.58)
        self.assertEqual(out3, (None, True))
        self.assertEqual((ex.phase, ex._grab_failures), ("RETRY_WAIT", 3))
        self.assertFalse(planner.rope_blocked("r1", float(ex._grab_started_at) + 0.40))
        # 第4次：换到另一侧 gap2.0 的候选；落点在左侧不匹配 → 重新脉冲对准后再扫；失败才冷却。
        now4 = float(ex._grab_started_at) + 0.45
        w_l = fresh(42.58, 180.58)
        cmd_restage4, rel4 = ex._update_climb_up(Observation(now=now4, anchor=ANCHOR, world=w_l, active_token=None), ANCHOR, w_l, now4)
        self.assertEqual((cmd_restage4.kind, cmd_restage4.keys, rel4, ex._stage_arm.side, ex._stage_arm.gap_mm), ("CLIMB_ALIGN", ("right",), False, 1, 2.0))
        cmd4, rel4b = stage_to_grab(ex, stop_wx=45.58)       # 绳右 gap=45.58-43.58=2.0
        self.assertEqual((cmd4.kind, rel4b, ex.phase, ex._stage_arm.side, ex._stage_arm.gap_mm), ("CLIMB_UP", False, "GRAB", 1, 2.0))
        self.assertEqual(cmd4.keys, ("up", "left", "space"))
        out4, events4 = run_miss(ex, start_wx=45.58, land_wx=42.10)
        self.assertEqual(out4, (None, True))
        self.assertEqual(ex.phase, "")
        self.assertFalse(ex.macro_active)
        self.assertTrue(any("CLIMB_SWEEP_MISS rope=r1 attempt=4/4 direction=LEFT" in e for e in events4), events4)
        self.assertTrue(any("CLIMB_SWEEP_EXHAUSTED rope=r1 attempts=4 retries=3" in e for e in events4), events4)
        self.assertTrue(planner.rope_blocked("r1", float(ex._grab_started_at) + 0.40))
        # 学习统计：每次成败都落在实际使用的 侧×gap×时长档；不同 rope_id 隔离。
        self.assertEqual(ex._rope_launch.stats("r1", arm3), (0, 1))
        self.assertEqual(ex._rope_launch.stats("r2", arm3), (0, 0))

    def test_rope_retry_count_config_can_disable_retries_without_changing_jump_count(self):
        md, *_ = sweep_map("r1", 43.58)
        cfg = make_cfg(rope_grab_retries=0)
        self.assertEqual(cfg.jump_retries, 3)
        ex, _cmd, planner = enter_climb_up(md, cfg)
        stage_to_grab(ex, stop_wx=42.58)
        out, events = run_miss(ex, start_wx=42.58, land_wx=44.58)
        self.assertEqual(out, (None, True))
        self.assertEqual(ex.phase, "")
        self.assertFalse(ex.macro_active)
        self.assertTrue(any("CLIMB_SWEEP_MISS rope=r1 attempt=1/1 direction=RIGHT" in e for e in events), events)
        self.assertTrue(any("CLIMB_SWEEP_EXHAUSTED rope=r1 attempts=1 retries=0" in e for e in events), events)
        self.assertTrue(planner.rope_blocked("r1", float(ex._grab_started_at) + 0.40))


    def test_alignment_failures_consume_shared_retry_budget_and_switch_arms_without_cooling_until_fourth(self):
        md, *_ = sweep_map("r1", 43.58)
        cfg = make_cfg(rope_launch_explore_epsilon=0.0)
        ex, _cmd, planner = enter_climb_up(md, cfg)
        self.assertEqual(ex.phase, "ROPE_ALIGN")
        self.assertEqual(ex.cfg.rope_align_max_pulses, 10)
        prev = ex._stage_arm
        for n in (1, 2, 3):
            now = float(n) * 5.0
            wx_bad = float(ex._align_target_x) + 2.0       # 模拟脉冲耗尽/停点不在任何候选格
            cmd, rel = ex._stage_align_failed(now, "misaligned_stop", wx=wx_bad)
            self.assertEqual((cmd.kind, rel, ex.phase, ex._stage_phase), ("CLIMB_ALIGN", False, "ROPE_ALIGN", "PULSE"))
            self.assertEqual(ex._grab_failures, n)
            self.assertEqual(ex._rope_launch.stats("r1", prev), (0, 1))
            self.assertNotEqual(ex._stage_arm, prev, "对准失败后必须换不同组合")
            self.assertFalse(planner.rope_blocked("r1", now), "重试预算内对准失败不冷却绳")
            self.assertTrue(any(f"CLIMB_ALIGN_FAILED rope=r1 reason=misaligned_stop" in e and f"attempts={n}/4" in e and "不立即冷却" in e for e in ex.events), ex.events)
            self.assertTrue(any(f"ROPE_ALIGN_RETRY rope=r1 from={prev.label()}" in e and f"attempt={n + 1}/4" in e for e in ex.events), ex.events)
            prev = ex._stage_arm
        # 第4次（首次+3次重试）仍对准失败：这时才耗尽并冷却 r1。
        now = 20.0
        cmd, rel = ex._stage_align_failed(now, "pulse_timeout", wx=float(ex._align_target_x) + 2.0)
        self.assertEqual((cmd, rel), (None, True))
        self.assertEqual((ex.phase, ex.transition_kind, ex.macro_active), ("", None, False))
        self.assertTrue(any("CLIMB_ALIGN_FAILED rope=r1 reason=pulse_timeout" in e and "attempts=4/4" in e for e in ex.events), ex.events)
        self.assertTrue(any("CLIMB_SWEEP_EXHAUSTED rope=r1 attempts=4 retries=3 reason=align_and_sweep_budget_spent" in e for e in ex.events), ex.events)
        self.assertTrue(planner.rope_blocked("r1", now))

    def test_far_landing_gap_about_four_mm_never_blind_reverses_even_after_mirror_side_unlocked(self):
        md, *_ = sweep_map("r2", 90.54)
        cfg = make_cfg(rope_mirror_after_failures=1, rope_launch_explore_epsilon=0.0)
        ex, _cmd, planner = enter_climb_up(md, cfg, rope_id="r2", start_wx=70.0)
        cmd, rel = stage_to_grab(ex, stop_wx=91.58)          # 实际命中右侧 gap≈1.04 候选格
        arm = ex._stage_arm
        self.assertEqual((cmd.kind, rel, arm.side, arm.gap_mm), ("CLIMB_UP", False, 1, 1.0))
        out, _events = run_miss(ex, start_wx=91.58, land_wx=86.58)   # 实机反复失败落点：左侧 gap=3.96mm，非候选
        self.assertEqual(out, (None, True))
        self.assertEqual((ex.phase, ex._grab_failures), ("RETRY_WAIT", 1))
        now = float(ex._grab_started_at) + 0.45
        w = fresh(86.58, 180.58)
        cmd2, rel2 = ex._update_climb_up(Observation(now=now, anchor=ANCHOR, world=w, active_token=None), ANCHOR, w, now)
        self.assertIsNotNone(cmd2)
        self.assertEqual((cmd2.kind, rel2, ex.phase), ("CLIMB_ALIGN", False, "ROPE_ALIGN"))
        self.assertEqual(ex._stage_arm.side, -1, "宽侧失败达阈值后换到另一侧候选")
        self.assertFalse(any("CLIMB_SWEEP_REVERSE" in e and "mode=SWEEP" in e for e in ex.events), "远落点 gap3.96 不在候选容差，不得立即反向跳")
        self.assertTrue(any("CLIMB_SWEEP_RESTAGE rope=r2" in e and "landed_gap=3.96mm" in e and "landed_off_candidate" in e for e in ex.events), ex.events)
        self.assertFalse(any("TRANSITION_FAILED" in e or "CLIMB_ALIGN_FAILED" in e for e in ex.events), ex.events)
        self.assertFalse(planner.rope_blocked("r2", now))

    def test_staging_emits_multiple_finite_pulses_when_first_stop_is_not_a_candidate(self):
        md, *_ = sweep_map("r1", 43.58)
        ex, cmd1, _planner = enter_climb_up(md, make_cfg(rope_launch_explore_epsilon=0.0))
        self.assertEqual((cmd1.kind, cmd1.keys, ex._stage_phase), ("CLIMB_ALIGN", ("left",), "PULSE"))
        dur1 = float(ex._stage_pulse_duration)
        self.assertTrue(0.06 - 1e-9 <= dur1 <= 0.35 + 1e-9, "第一枚必须是有限短脉冲，不是hold_max长按")
        t1 = 0.0 + dur1 + 0.02
        w_mid = fresh(38.58, 180.58)        # 第一脉冲冲过头到绳左 gap=+5.0，不命中候选 → 下一脉冲应反向向右
        out1 = ex._update_climb_up(Observation(now=t1, anchor=ANCHOR, world=w_mid), ANCHOR, w_mid, t1)
        self.assertEqual(out1, (None, False))
        t2 = t1 + 0.20
        out2 = ex._update_climb_up(Observation(now=t2, anchor=ANCHOR, world=w_mid), ANCHOR, w_mid, t2)
        self.assertEqual(out2, (None, False))
        self.assertEqual((ex.phase, ex._stage_phase, ex._stage_pulse_count), ("ROPE_ALIGN", "GAP", 1), "停稳未命中后先停键冷却，不立刻连发")
        self.assertIsNotNone(ex._stage_next_pulse_at)
        # 冷却窗内即使有新观测也不提前发脉冲。
        t_early = t2 + float(ex.cfg.rope_align_pulse_gap_sec) * 0.5
        self.assertEqual(ex._update_climb_up(Observation(now=t_early, anchor=ANCHOR, world=w_mid), ANCHOR, w_mid, t_early), (None, False))
        self.assertEqual((ex._stage_phase, ex._stage_pulse_count), ("GAP", 1))
        t_gap = t2 + float(ex.cfg.rope_align_pulse_gap_sec) + 0.01
        cmd2, rel2 = ex._update_climb_up(Observation(now=t_gap, anchor=ANCHOR, world=w_mid), ANCHOR, w_mid, t_gap)
        self.assertIsNotNone(cmd2)
        self.assertEqual((cmd2.kind, cmd2.keys, rel2, ex.phase, ex._stage_phase), ("CLIMB_ALIGN", ("right",), False, "ROPE_ALIGN", "PULSE"))
        self.assertNotEqual(cmd2.token, cmd1.token)
        self.assertEqual(ex._stage_pulse_count, 2)
        self.assertTrue(0.06 - 1e-9 <= float(ex._stage_pulse_duration) <= 0.35 + 1e-9)
        self.assertTrue(any("ROPE_ALIGN_PULSE rope=r1 pulse=1/10 dir=LEFT duration_ms=" in e for e in ex.events), ex.events)
        self.assertTrue(any("ROPE_ALIGN_PULSE rope=r1 pulse=2/10 dir=RIGHT duration_ms=" in e for e in ex.events), ex.events)
        self.assertTrue(any("ROPE_STAGE_STOPPED rope=r1" in e and "actual_gap=+5.00mm candidate=-" in e for e in ex.events), ex.events)
        self.assertFalse(any("CLIMB_ALIGN_FAILED" in e for e in ex.events))
        # 第二脉冲后停在候选 gap2.0(41.58)：停稳→ALIGN_PAUSE→扫掠。
        dur2 = float(ex._stage_pulse_duration)
        t3 = t_gap + dur2 + 0.02
        w_ok = fresh(41.58, 180.58)
        self.assertEqual(ex._update_climb_up(Observation(now=t3, anchor=ANCHOR, world=w_ok), ANCHOR, w_ok, t3), (None, False))
        t4 = t3 + 0.20
        self.assertEqual(ex._update_climb_up(Observation(now=t4, anchor=ANCHOR, world=w_ok), ANCHOR, w_ok, t4), (None, False))
        self.assertEqual((ex.phase, ex._stage_arm.gap_mm), ("ALIGN_PAUSE", 2.0))
        t5 = t4 + float(ex.cfg.rope_release_pause_sec) + 0.02
        cmd3, rel3 = ex._update_climb_up(Observation(now=t5, anchor=ANCHOR, world=w_ok), ANCHOR, w_ok, t5)
        self.assertEqual((cmd3.kind, rel3, ex.phase), ("CLIMB_UP", False, "GRAB"))
        self.assertTrue(any("ROPE_STAGE_ALIGNED rope=r1" in e and "actual_gap=2.00mm" in e for e in ex.events), ex.events)

class NarrowInplaceGrabTests(unittest.TestCase):
    def test_inplace_offsets_cycle_and_exhaust_after_configured_attempts(self):
        md, *_ = sweep_map("r1", 13.0, low=("p7", 12.0, 100.0, 180.58))
        ex, _cmd, planner = enter_climb_up(md, make_cfg(), start_wx=13.0)
        self.assertEqual((ex._climb_mode, ex.phase), ("INPLACE", "ALIGN_PAUSE"))
        offsets = (0.0, -0.5, 0.5, 0.0)       # 默认 rope_grab_retries=3：首次+3次重试=4次；三偏移列表按顺序循环
        total = 4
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
            self.assertTrue(any(f"mode=INPLACE attempt={i + 1}/{total} offset={expected_offset:+.2f}mm" in e for e in ex.events), ex.events)
            miss_t = t + 0.50
            out = ex._grab_missed(miss_t, "fell_back_to_takeoff", 600.0)
            self.assertEqual(out, (None, True))
            if i < total - 1:
                self.assertEqual(ex.phase, "RETRY_WAIT")
                self.assertTrue(any("CLIMB_GRAB_MISS rope=r1 mode=INPLACE" in e and f"attempt={i + 1}/{total} offset={expected_offset:+.2f}mm" in e for e in ex.events), ex.events)
                self.assertFalse(planner.rope_blocked("r1", miss_t), "重试预算内不得提前冷却")
                t = miss_t + 0.05
                next_target = 13.0 + offsets[i + 1]
                w_next = fresh(next_target, 180.58)
                res = ex._update_climb_up(Observation(now=t, anchor=ANCHOR, world=w_next, active_token=None), ANCHOR, w_next, t)
                self.assertEqual(res, (None, False))
                self.assertEqual(ex.phase, "ALIGN_PAUSE")
                self.assertAlmostEqual(ex._align_target_x, next_target, places=6)
                self.assertTrue(any(f"CLIMB_ALIGN_NEXT rope=r1 offset={offsets[i + 1]:+.2f}mm attempt={i + 2}/{total}" in e for e in ex.events), ex.events)
                t += 0.10
            else:
                self.assertEqual(ex.phase, "")
                self.assertFalse(ex.macro_active)
                self.assertTrue(any(f"CLIMB_GRAB_EXHAUSTED rope=r1 mode=INPLACE attempts={total} retries=3" in e for e in ex.events), ex.events)
                self.assertTrue(planner.rope_blocked("r1", miss_t))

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


class JumpAirWorldLandingTests(unittest.TestCase):
    """JUMP_AIR 方向键持续按住：落地后须由新鲜 world 立即收尾/判落错并松键，不能按到平台外。"""

    def _takeoff(self, **cfgkw):
        p6 = Platform("p6", 0.0, 300.0, 100.0)
        p5 = Platform("p5", 100.0, 300.0, 60.0)
        md = MapData((p6, p5), (), {("p6", "p5"): ({"kind": JUMP_UP, "direction": DIR_RIGHT, "takeoff_ranges": ((100.0, 110.0),)},)})
        c = make_cfg(**cfgkw)
        ex, planner = make_exec(md, c)
        w0 = fresh(80.0, 100.0)
        ex._sync_platform(ANCHOR, w0, 1366.0, 0.0)
        self.assertEqual(ex.current_platform.id, "p6")
        plan = planner.plan(ex.current_platform, 80.0, p5, 0.0)
        self.assertEqual(plan.steps[0].kind, JUMP_UP)
        cmd0, _rel = ex._start_edge(plan.steps[0], p5, ANCHOR, w0, 0.0)
        self.assertEqual((cmd0.kind, ex.phase), ("JUMP_REPOSITION", "JUMP_RUN"))
        w_reach = fresh(100.0, 100.0)
        cmd, rel, fight, events = ex.step(Observation(now=0.10, anchor=ANCHOR, world=w_reach), None, 0.10)
        self.assertEqual((cmd.kind, cmd.keys, rel, ex.phase), ("JUMP_UP", ("right", "space"), False, "JUMP_AIR"))
        self.assertEqual((ex._land_started_at, ex._world_land_hits), (0.10, 0))
        return ex, planner, p5

    def test_landing_on_target_platform_releases_direction_even_when_walking_anchor_y_is_unstable(self):
        ex, planner, p5 = self._takeoff()
        self.assertEqual(ex.cfg.land_world_confirm_samples, 1)
        # 上升段：世界脚底 y 持续减小(y 越小越高)，尚在目标平台高度以下或正穿过高度，不能当落地。
        for now, ay, wx, wy in ((0.15, 580.0, 102.0, 95.0), (0.35, 500.0, 108.0, 50.0)):
            w = fresh(wx, wy)
            a = (ANCHOR[0], ay)
            out = ex.step(Observation(now=now, anchor=a, world=w), None, now)
            self.assertEqual(out[:2], (None, False), (now, out[3]))
            self.assertEqual((ex.phase, ex._world_land_hits), ("JUMP_AIR", 0))
        # 过顶点后回落：world y 自最高点 50 增大到目标 p5 表面 61，才确认落地并返回 release=True 松 right。
        now = 0.45
        w = fresh(110.0, 61.0)
        a = (ANCHOR[0], 470.0)
        cmd, release, fight, events = ex.step(Observation(now=now, anchor=a, world=w), None, now)
        self.assertIsNone(cmd)
        self.assertTrue(release, "确认已落地必须立即松掉持续按住的 right 方向键")
        self.assertIsNone(fight)
        self.assertEqual((ex.phase, ex.transition_kind, ex._hold, ex.current_platform.id), ("", None, None, "p5"))
        self.assertTrue(any("AIR_WORLD_LANDED kind=JUMP_UP target=p5 actual=p5 world=(110.00,61.00) elapsed=0.35s hits=1/1 apex_drop=11.00mm since_apex=0.10s left_source=true" in e for e in events), events)
        self.assertTrue(any("DONE JUMP_UP on=p5" in e for e in events), events)
        self.assertFalse(planner.is_blocked("p6", "p5", JUMP_UP, now))

    def test_failed_jump_back_onto_source_releases_direction_immediately_and_blocks_only_that_route(self):
        ex, planner, _p5 = self._takeoff(jump_retries=0)
        # 必须先真实观察到离台/过顶点：上升经过 y=85（高于 p6 表面 y=100，不匹配任何平台）。
        w_air = fresh(108.0, 85.0)
        out_air = ex.step(Observation(now=0.22, anchor=(ANCHOR[0], 520.0), world=w_air), None, 0.22)
        self.assertEqual(out_air[:2], (None, False))
        self.assertTrue(ex._air_left_source)
        now = 0.42
        w = fresh(120.0, 100.0)       # 过顶点后明确落回源平台 p6(y=100)，不是目标 p5(y=60)
        a = (ANCHOR[0], 520.0 - 50.0)
        cmd, release, _fight, events = ex.step(Observation(now=now, anchor=a, world=w), None, now)
        self.assertIsNone(cmd)
        self.assertTrue(release, "落错平台也必须立刻松方向键，不能继续走远")
        self.assertEqual((ex.phase, ex.transition_kind, ex._hold, ex.current_platform.id), ("", None, None, "p6"))
        self.assertTrue(any("TRANSITION_FAILED kind=JUMP_UP expected=p5 actual=p6 reason=jump_landed_off_target" in e for e in events), events)
        self.assertTrue(planner.is_blocked("p6", "p5", JUMP_UP, now))
        self.assertFalse(ex.macro_active)
        # 后续帧不会再按 right；宏已清空，等待决策层按封锁后的路网重选。
        self.assertEqual(ex.step(Observation(now=now + 0.05, anchor=a, world=w), None, now + 0.05)[:2], (None, False))

    def test_world_first_rejects_overlapping_surface_when_actual_is_source_not_target(self):
        # 实机日志：target=p3 与源 p1 的斜坡表面在落点高度只差约0.84mm，落入几何落地容差；
        # 小地图归属明确仍是源 p1。必须按落回源重试，不能 DONE on=p3 或把停留记到 p3。
        p1 = Platform("p1", 0.0, 300.0, 70.0)
        p3 = Platform("p3", 100.0, 300.0, 68.5)  # 与源高度差1.5mm < platform_land_y_tol_mm=1.70
        md = MapData((p1, p3), (), {("p1", "p3"): ({"kind": JUMP_UP, "direction": DIR_RIGHT, "takeoff_ranges": ((100.0, 110.0),)},)})
        c = make_cfg()
        self.assertLess(abs(70.0 - 68.5), float(c.platform_land_y_tol_mm))
        ex, planner = make_exec(md, c)
        w0 = fresh(80.0, 70.0)
        ex._sync_platform(ANCHOR, w0, 1366.0, 0.0)
        self.assertEqual(ex.current_platform.id, "p1")
        plan = planner.plan(ex.current_platform, 80.0, p3, 0.0)
        ex._start_edge(plan.steps[0], p3, ANCHOR, w0, 0.0)
        out0 = ex.step(Observation(now=0.10, anchor=ANCHOR, world=fresh(100.0, 70.0)), None, 0.10)
        self.assertEqual((out0[0].kind, ex.phase), ("JUMP_UP", "JUMP_AIR"))
        # 真实离开源并过顶点，随后新鲜脚底落回源p1的y=70；p3虽仅有1.5mm高差，归属仍是p1。
        out_air = ex.step(Observation(now=0.22, anchor=(ANCHOR[0], 520.0), world=fresh(108.0, 62.0)), None, 0.22)
        self.assertEqual(out_air[:2], (None, False))
        now = 0.42
        w = fresh(120.0, 70.0)
        cmd, release, _fight, events = ex.step(Observation(now=now, anchor=(ANCHOR[0], 470.0), world=w), None, now)
        self.assertIsNone(cmd)
        self.assertTrue(release, "确认落回源也必须立即松方向键")
        self.assertEqual((ex.phase, ex.current_platform.id), ("RETRY_WAIT", "p1"))
        self.assertTrue(any("JUMP_RETRY_SCHEDULED kind=JUMP_UP p1->p3 retry=1/3 attempt=2/4 reason=jump_landed_off_target world=(120.00,70.00)" in e for e in events), events)
        self.assertFalse(any("AIR_WORLD_LANDED" in e or "DONE JUMP_UP on=p3" in e for e in events), events)
        self.assertFalse(planner.is_blocked("p1", "p3", JUMP_UP, now), "落回源应进入重试而非立即封锁")
        self.assertTrue(ex.macro_active)

    def test_world_first_waits_minimum_air_time_and_ignores_held_or_missing_world(self):
        ex, _planner, _p5 = self._takeoff()
        # 刚起跳 0.10~0.29s 内即使世界坐标暂时与 p5 吻合也不得确认（防止把起跳/上升当落地）。
        for now, ay in ((0.20, 560.0), (0.30, 530.0), (0.39, 500.0)):
            w = fresh(110.0, 60.0)
            a = (ANCHOR[0], ay)
            out = ex.step(Observation(now=now, anchor=a, world=w), None, now)
            self.assertEqual(out[:2], (None, False), (now, out[3]))
            self.assertEqual((ex.phase, ex._world_land_hits), ("JUMP_AIR", 0))
        # 满0.30s后：旧值保持/非黄点来源都不算新鲜脚底位置，不累计命中，也不误判落错。
        for now, world in ((0.40, WorldPos(110.0, 60.0, "minimap_yellow_dot_hold")), (0.45, WorldPos(110.0, 60.0, "other_source"))):
            a = (ANCHOR[0], 480.0)
            out = ex.step(Observation(now=now, anchor=a, world=world), None, now)
            self.assertEqual(out[:2], (None, False), (now, out[3]))
            self.assertEqual((ex.phase, ex._world_land_hits, ex.current_platform.id), ("JUMP_AIR", 0, "p6"))
        # 第一份有效新鲜落地位置到了才收尾。
        now = 0.50
        w = fresh(112.0, 60.5)
        a = (ANCHOR[0], 475.0)
        out = ex.step(Observation(now=now, anchor=a, world=w), None, now)
        self.assertEqual(out[:2], (None, True))
        self.assertEqual((ex.phase, ex.current_platform.id), ("", "p5"))
        self.assertTrue(any("AIR_WORLD_LANDED kind=JUMP_UP target=p5 actual=p5" in e for e in ex.events), ex.events)

    def test_world_confirm_samples_config_requires_consecutive_fresh_hits(self):
        ex, _planner, _p5 = self._takeoff(land_world_confirm_samples=2)
        # 先到过顶点上方 y=54，后续 y=60.5 才是回落而不是上升。
        out_up = ex.step(Observation(now=0.28, anchor=(ANCHOR[0], 520.0), world=fresh(106.0, 54.0)), None, 0.28)
        self.assertEqual((out_up[:2], ex._world_land_hits), ((None, False), 0))
        now1 = 0.42
        w1 = fresh(110.0, 60.5)
        a1 = (ANCHOR[0], 480.0)
        out1 = ex.step(Observation(now=now1, anchor=a1, world=w1), None, now1)
        self.assertEqual(out1[:2], (None, False), "仅1帧命中，配置需2帧时继续按住并观察")
        self.assertEqual((ex.phase, ex._world_land_hits), ("JUMP_AIR", 1))
        # 中途一帧不是新鲜世界位置：连续计数清零。
        now2 = 0.46
        out2 = ex.step(Observation(now=now2, anchor=a1, world=WorldPos(110.0, 60.5, "minimap_yellow_dot_hold")), None, now2)
        self.assertEqual(out2[:2], (None, False))
        self.assertEqual(ex._world_land_hits, 0)
        now3 = 0.50
        w3 = fresh(111.0, 60.2)
        out3 = ex.step(Observation(now=now3, anchor=a1, world=w3), None, now3)
        self.assertEqual((out3[:2], ex.phase, ex._world_land_hits), (((None, False)), "JUMP_AIR", 1))
        now4 = 0.54
        w4 = fresh(112.0, 60.1)
        out4 = ex.step(Observation(now=now4, anchor=a1, world=w4), None, now4)
        self.assertEqual(out4[:2], (None, True))
        self.assertEqual((ex.phase, ex.current_platform.id), ("", "p5"))
        self.assertTrue(any("hits=2/2" in e and "AIR_WORLD_LANDED" in e for e in ex.events), ex.events)

    def test_world_none_during_air_macro_aborts_releases_and_does_not_crash(self):
        ex, planner, _p5 = self._takeoff()
        now = 0.42
        a = (ANCHOR[0], 500.0)
        cmd, release, fight, events = ex.step(Observation(now=now, anchor=a, world=None), None, now)
        self.assertIsNone(cmd)
        self.assertTrue(release, "腾空中 world 整帧缺失：释放持续按住的 right，避免盲走")
        self.assertIsNone(fight)
        self.assertEqual((ex.phase, ex.transition_kind, ex._hold, ex.macro_active), ("", None, None, False))
        self.assertTrue(any("TRACKING_LOST 世界位置缺失" in e for e in events), events)
        self.assertTrue(any("ABORT JUMP_UP reason=tracking_or_world_lost" in e for e in events), events)
        self.assertFalse(planner.is_blocked("p6", "p5", JUMP_UP, now), "观测丢失不算落错平台/不封锁路线")


class AirLandingTrajectoryRegressionTests(unittest.TestCase):
    """实机 20:42 假落地：起跳按键延迟/上升穿过平台高度时 world 仍贴源或目标，不能判 DONE/FAILED。"""

    def _jump_takeoff(self, **kw):
        return JumpAirWorldLandingTests()._takeoff(**kw)

    def test_contact_with_source_before_leaving_is_not_landed_and_does_not_block_route(self):
        ex, planner, _p5 = self._jump_takeoff()
        # 发出 JUMP_UP 后 0.32s 小地图仍报源平台 p6：可能按键尚未生效或仍在台面，继续按住等真实轨迹。
        out = ex.step(Observation(now=0.42, anchor=(ANCHOR[0], 515.0), world=fresh(102.0, 100.0)), None, 0.42)
        self.assertEqual(out[:2], (None, False), out[3])
        self.assertEqual((ex.phase, ex.transition_kind, ex._world_land_hits, ex.current_platform.id), ("JUMP_AIR", JUMP_UP, 0, "p6"))
        self.assertFalse(planner.is_blocked("p6", "p5", JUMP_UP, 0.42), "尚未离台不能把跳跃判失败并封锁路线")
        self.assertFalse(any("TRANSITION_FAILED" in e for e in out[3]), out[3])
        # 随后上升(y减小)越过最高点，再回落(y增大)到 p5 表面，才收尾。
        out_up = ex.step(Observation(now=0.50, anchor=(ANCHOR[0], 505.0), world=fresh(108.0, 80.0)), None, 0.50)
        self.assertEqual(out_up[:2], (None, False))
        out_top = ex.step(Observation(now=0.56, anchor=(ANCHOR[0], 495.0), world=fresh(108.5, 58.0)), None, 0.56)
        self.assertEqual(out_top[:2], (None, False), "上升越过顶点仍不算落地")
        self.assertEqual(ex._world_land_hits, 0)
        out_down = ex.step(Observation(now=0.64, anchor=(ANCHOR[0], 480.0), world=fresh(110.0, 60.5)), None, 0.64)
        self.assertEqual(out_down[:2], (None, True), out_down[3])
        self.assertEqual(ex.current_platform.id, "p5")
        self.assertFalse(planner.is_blocked("p6", "p5", JUMP_UP, 0.64))
        self.assertFalse(any("TRANSITION_FAILED" in e for e in out_down[3]))

    def test_crossing_target_height_while_still_rising_does_not_confirm_as_landing(self):
        ex, planner, _p5 = self._jump_takeoff()
        # 先离开源平台上方，再于满 land_min_air_sec 后处于目标 p5 高度带内，但 world y 仍在刷新最高点(上升)。
        out0 = ex.step(Observation(now=0.22, anchor=(ANCHOR[0], 540.0), world=fresh(105.0, 80.0)), None, 0.22)
        self.assertEqual(out0[:2], (None, False))
        out_cross = ex.step(Observation(now=0.42, anchor=(ANCHOR[0], 500.0), world=fresh(110.0, 60.5)), None, 0.42)
        self.assertEqual(out_cross[:2], (None, False), "上升途中穿过 p5 高度不能 DONE")
        self.assertEqual((ex.phase, ex.current_platform.id, ex._world_land_hits), ("JUMP_AIR", "p6", 0))
        self.assertFalse(planner.is_blocked("p6", "p5", JUMP_UP, 0.42))
        self.assertFalse(any("AIR_WORLD_LANDED" in e or "DONE" in e for e in out_cross[3]), out_cross[3])
        # 继续上升到真正顶点 y=55（高于目标平台 60，不匹配），再回落到 p5 才确认。
        out_top = ex.step(Observation(now=0.50, anchor=(ANCHOR[0], 490.0), world=fresh(111.0, 55.0)), None, 0.50)
        self.assertEqual(out_top[:2], (None, False))
        out_down = ex.step(Observation(now=0.58, anchor=(ANCHOR[0], 478.0), world=fresh(111.5, 60.8)), None, 0.58)
        self.assertEqual(out_down[:2], (None, True), out_down[3])
        self.assertEqual(ex.current_platform.id, "p5")
        self.assertTrue(any("AIR_WORLD_LANDED kind=JUMP_UP target=p5 actual=p5" in e and "apex_drop=5.80mm" in e for e in out_down[3]), out_down[3])

    def test_occluded_airborne_phase_still_confirms_real_return_to_source_only_after_min_flight(self):
        ex, planner, _p5 = self._jump_takeoff(jump_retries=0)
        # 腾空段小地图全程被遮挡/无fresh帧：落回源 p6 时世界读数与起跳相同，既无离台帧也无 apex_drop。
        out_early = ex.step(Observation(now=0.55, anchor=(ANCHOR[0], 560.0), world=fresh(101.0, 100.0)), None, 0.55)
        self.assertEqual(out_early[:2], (None, False), "起跳后0.45s<0.60s，仍可能按键延迟/未离台，不判失败")
        self.assertFalse(planner.is_blocked("p6", "p5", JUMP_UP, 0.55))
        out_late = ex.step(Observation(now=0.75, anchor=(ANCHOR[0], 575.0), world=fresh(101.0, 100.0)), None, 0.75)
        self.assertEqual(out_late[:2], (None, True), "已超过最短飞行时长且新鲜world持续贴源平台，确认落回源并松键")
        self.assertEqual(ex.current_platform.id, "p6")
        self.assertTrue(any("TRANSITION_FAILED kind=JUMP_UP expected=p5 actual=p6 reason=jump_landed_off_target" in e for e in out_late[3]), out_late[3])
        self.assertTrue(planner.is_blocked("p6", "p5", JUMP_UP, 0.75))

    def test_jump_failure_back_on_source_retries_internally_after_pause_and_can_succeed_without_blocking(self):
        ex, planner, _p5 = self._jump_takeoff()
        # 第一次起跳落回源 p6：只安排重试，不立即 TRANSITION_FAILED/mark_blocked。
        w_air = fresh(108.0, 85.0)
        ex.step(Observation(now=0.22, anchor=(ANCHOR[0], 520.0), world=w_air), None, 0.22)
        out_fail = ex.step(Observation(now=0.42, anchor=(ANCHOR[0], 520.0), world=fresh(120.0, 100.0)), None, 0.42)
        self.assertEqual(out_fail[:2], (None, True))
        self.assertEqual((ex.phase, ex.transition_kind, ex.current_platform.id, ex._jump_retry_index), ("RETRY_WAIT", JUMP_UP, "p6", 1))
        self.assertEqual((ex._target_platform.id, ex._transition_source.id), ("p5", "p6"))
        self.assertTrue(any("JUMP_RETRY_SCHEDULED kind=JUMP_UP p6->p5 retry=1/3 attempt=2/4" in e for e in out_fail[3]), out_fail[3])
        self.assertFalse(any("TRANSITION_FAILED" in e or "JUMP_RETRY_EXHAUSTED" in e for e in out_fail[3]), out_fail[3])
        self.assertFalse(planner.is_blocked("p6", "p5", JUMP_UP, 0.42))
        # 停顿期间不发键。
        out_wait = ex.step(Observation(now=0.50, anchor=(ANCHOR[0], 520.0), world=fresh(120.0, 100.0)), None, 0.50)
        self.assertEqual(out_wait[:2], (None, False))
        self.assertEqual(ex.phase, "RETRY_WAIT")
        # 0.42+0.30=0.72s 后从真实落点重新规划同一目标，自动发起第2/4次尝试。
        restart_at = 0.80
        out_retry = ex.step(Observation(now=restart_at, anchor=(ANCHOR[0], 520.0), world=fresh(105.0, 100.0)), None, restart_at)
        self.assertEqual((out_retry[0].kind, out_retry[0].keys, ex.phase), ("JUMP_UP", ("right", "space"), "JUMP_AIR"))
        self.assertEqual((ex._jump_retry_index, ex.current_platform.id), (1, "p6"))
        self.assertTrue(any("JUMP_RETRY_RESTART kind=JUMP_UP p6->p5 retry=1/3 attempt=2/4" in e for e in out_retry[3]), out_retry[3])
        self.assertFalse(planner.is_blocked("p6", "p5", JUMP_UP, restart_at))
        # 重试一次成功：正常 DONE，重试计数清零，路线从未被封锁。
        for t, wx, wy in ((0.95, 107.0, 80.0), (1.10, 108.0, 55.0)):
            out_mid = ex.step(Observation(now=t, anchor=(ANCHOR[0], 500.0), world=fresh(wx, wy)), None, t)
            self.assertEqual(out_mid[:2], (None, False))
        out_done = ex.step(Observation(now=1.20, anchor=(ANCHOR[0], 480.0), world=fresh(110.0, 60.5)), None, 1.20)
        self.assertEqual(out_done[:2], (None, True), out_done[3])
        self.assertEqual((ex.phase, ex.transition_kind, ex.current_platform.id, ex._jump_retry_index), ("", None, "p5", 0))
        self.assertTrue(any("DONE JUMP_UP on=p5" in e for e in out_done[3]), out_done[3])
        self.assertFalse(planner.is_blocked("p6", "p5", JUMP_UP, 1.20))

    def test_default_jump_retries_exhaust_after_four_total_attempts_then_mark_blocked_for_sixty_seconds(self):
        ex, planner, _p5 = self._jump_takeoff()
        now = 0.75      # 初始起跳0.10s，满最短飞行时长后仍贴源p6
        for retry_no in (1, 2, 3):
            out = ex.step(Observation(now=now, anchor=(ANCHOR[0], 560.0), world=fresh(105.0, 100.0)), None, now)
            self.assertEqual(out[:2], (None, True), (retry_no, out[3]))
            self.assertEqual((ex.phase, ex.transition_kind, ex._jump_retry_index), ("RETRY_WAIT", JUMP_UP, retry_no))
            self.assertTrue(any(f"JUMP_RETRY_SCHEDULED kind=JUMP_UP p6->p5 retry={retry_no}/3 attempt={retry_no + 1}/4" in e for e in out[3]), out[3])
            self.assertFalse(planner.is_blocked("p6", "p5", JUMP_UP, now), "第N次失败仍在重试预算内，不封锁")
            self.assertFalse(any("JUMP_RETRY_EXHAUSTED" in e or "TRANSITION_FAILED" in e for e in out[3]), out[3])
            restart_at = now + float(ex.cfg.jump_retry_pause_sec) + 0.005
            out_retry = ex.step(Observation(now=restart_at, anchor=(ANCHOR[0], 560.0), world=fresh(105.0, 100.0)), None, restart_at)
            self.assertEqual((out_retry[0].kind, ex.phase, ex._jump_retry_index), ("JUMP_UP", "JUMP_AIR", retry_no))
            self.assertTrue(any(f"JUMP_RETRY_RESTART kind=JUMP_UP p6->p5 retry={retry_no}/3 attempt={retry_no + 1}/4" in e for e in out_retry[3]), out_retry[3])
            now = restart_at + 0.65
        # 第4次（首次+3次重试）再落回源 p6：此时才最终失败并 mark_blocked 60秒。
        out_final = ex.step(Observation(now=now, anchor=(ANCHOR[0], 560.0), world=fresh(105.0, 100.0)), None, now)
        self.assertEqual(out_final[:2], (None, True), out_final[3])
        self.assertEqual((ex.phase, ex.transition_kind, ex.current_platform.id, ex._jump_retry_index), ("", None, "p6", 0))
        self.assertFalse(ex.macro_active)
        self.assertTrue(any("JUMP_RETRY_EXHAUSTED kind=JUMP_UP p6->p5 attempts=4/4 retries=3/3" in e and "封锁该路线60s" in e for e in out_final[3]), out_final[3])
        self.assertTrue(any("TRANSITION_FAILED kind=JUMP_UP expected=p5 actual=p6 reason=jump_landed_off_target" in e for e in out_final[3]), out_final[3])
        self.assertEqual(planner.active_blocks(now), {("p6", "p5", JUMP_UP): 60.0})
        self.assertTrue(planner.is_blocked("p6", "p5", JUMP_UP, now + 59.9))
        self.assertTrue(planner.is_blocked("p6", "p5", JUMP_UP, now + 60.0 - 1e-6))
        self.assertFalse(planner.is_blocked("p6", "p5", JUMP_UP, now + 60.0 + 1e-6), "60秒到期自动解除")

    def test_drop_back_on_source_also_uses_jump_retry_budget_and_second_attempt_can_reach_p7(self):
        ex, planner, _p7, _p6 = DropAirWorldLandingTests()._enter_drop(jump_retry_pause_sec=0.20)
        # 首次下跳未离开源 p6（腾空段无fresh帧/被遮挡），起跳后满最短时长确认落回源 → 安排重试不封锁。
        out_fail = ex.step(Observation(now=0.72, anchor=(ANCHOR[0], 560.0), world=fresh(65.0, 165.60)), None, 0.72)
        self.assertEqual(out_fail[:2], (None, True), out_fail[3])
        self.assertEqual((ex.phase, ex.transition_kind, ex._jump_retry_index, ex.current_platform.id), ("RETRY_WAIT", DROP_DOWN, 1, "p6"))
        self.assertTrue(any("JUMP_RETRY_SCHEDULED kind=DROP_DOWN p6->p7 retry=1/3 attempt=2/4 reason=drop_landed_off_target" in e for e in out_fail[3]), out_fail[3])
        self.assertFalse(any("TRANSITION_FAILED" in e for e in out_fail[3]), out_fail[3])
        self.assertFalse(planner.is_blocked("p6", "p7", DROP_DOWN, 0.72))
        # 0.92s后重新规划：DROP_WAIT_RELEASE→DROP_PAUSE，下一步再发 down+space。
        t_restart = 0.95
        out_restart = ex.step(Observation(now=t_restart, anchor=(ANCHOR[0], 560.0), world=fresh(65.0, 165.60)), None, t_restart)
        self.assertEqual((out_restart[0], ex.phase, ex._jump_retry_index), (None, "DROP_PAUSE", 1))
        self.assertTrue(any("JUMP_RETRY_RESTART kind=DROP_DOWN p6->p7 retry=1/3 attempt=2/4" in e for e in out_restart[3]), out_restart[3])
        t_issue = t_restart + float(ex.cfg.drop_release_pause_sec) + 0.05
        out_issue = ex.step(Observation(now=t_issue, anchor=(ANCHOR[0], 560.0), world=fresh(65.0, 165.60)), None, t_issue)
        self.assertEqual((out_issue[0].kind, out_issue[0].keys, ex.phase), (DROP_DOWN, ("down", "space"), "DROP_AIR"))
        out_fall = ex.step(Observation(now=t_issue + 0.25, anchor=(ANCHOR[0], 600.0), world=fresh(65.0, 173.0)), None, t_issue + 0.25)
        self.assertEqual(out_fall[:2], (None, False), out_fall[3])
        out_done = ex.step(Observation(now=t_issue + 0.60, anchor=(ANCHOR[0], 650.0), world=fresh(65.0, 180.58)), None, t_issue + 0.60)
        self.assertEqual(out_done[:2], (None, True), out_done[3])
        self.assertEqual((ex.phase, ex.transition_kind, ex.current_platform.id, ex._jump_retry_index), ("", None, "p7", 0))
        self.assertTrue(any("DONE DROP_DOWN on=p7 reason=landed" in e for e in out_done[3]), out_done[3])
        self.assertFalse(planner.is_blocked("p6", "p7", DROP_DOWN, t_issue + 0.60))

    def test_drop_early_source_contact_is_not_failure_then_real_descent_to_p7_finishes(self):
        ex, planner, _p7, _p6 = DropAirWorldLandingTests()._enter_drop()
        # 下跳命令下达后 0.33s 小地图仍贴源 p6（按键延迟/尚未下台）：不能判落错封锁。
        out_early = ex.step(Observation(now=0.40, anchor=(ANCHOR[0], 565.0), world=fresh(65.0, 164.8)), None, 0.40)
        self.assertEqual(out_early[:2], (None, False), out_early[3])
        self.assertEqual((ex.phase, ex.current_platform.id, ex._world_land_hits), ("DROP_AIR", "p6", 0))
        self.assertFalse(planner.is_blocked("p6", "p7", DROP_DOWN, 0.40))
        self.assertFalse(any("TRANSITION_FAILED" in e for e in out_early[3]), out_early[3])
        # 真正下落穿过两平台之间，world y 增大到173，不再匹配任何平台。
        out_fall = ex.step(Observation(now=0.56, anchor=(ANCHOR[0], 600.0), world=fresh(65.0, 173.0)), None, 0.56)
        self.assertEqual(out_fall[:2], (None, False), out_fall[3])
        self.assertTrue(ex._air_left_source)
        out_land = ex.step(Observation(now=0.95, anchor=(ANCHOR[0], 650.0), world=fresh(65.0, 180.58)), None, 0.95)
        self.assertEqual(out_land[:2], (None, True), out_land[3])
        self.assertEqual(ex.current_platform.id, "p7")
        self.assertFalse(planner.is_blocked("p6", "p7", DROP_DOWN, 0.95))
        self.assertTrue(any("AIR_WORLD_LANDED kind=DROP_DOWN target=p7 actual=p7" in e and "apex_drop=15.78mm" in e for e in out_land[3]), out_land[3])


class MapEvidencePreferenceTests(unittest.TestCase):
    """p6->p4/p5：地图同时含 observed_jump 与 inferred 边时，必须走实测记录的方向/起跳点。"""

    def setUp(self):
        self.md = load_map(ROOT / "data" / "maps" / "魔法密林北郊.json")
        self.cfg = NavigatorConfig()
        self.planner = TravelPlanner(self.md, self.cfg, random.Random(7))

    def _first(self, dst_id, start_x=45.69):
        plan = self.planner.plan(self.planner.by_id["p6"], start_x, self.planner.by_id[dst_id], 0.0)
        self.assertIsNotNone(plan)
        self.assertTrue(plan.steps)
        self.assertEqual(plan.steps[0].kind, JUMP_UP)
        return plan.steps[0]

    def test_p6_to_p4_uses_observed_left_jump_from_right_approach_not_inferred_right_jump(self):
        e = self._first("p4")
        self.assertEqual(e.evidence, "observed_jump")
        self.assertEqual(e.jump_direction, DIR_LEFT)
        self.assertEqual(e.direction, DIR_RIGHT, "从左侧走过来到实测起跳带，停稳后反向向左跳")
        self.assertAlmostEqual(e.point_x, 61.3333, places=4)
        self.assertGreater(e.turn_px, 0.0)

    def test_p6_to_p5_uses_observed_right_jump_takeoff_not_earlier_inferred_range(self):
        e = self._first("p5")
        self.assertEqual(e.evidence, "observed_jump")
        self.assertEqual(e.jump_direction, DIR_RIGHT)
        self.assertEqual(e.direction, DIR_RIGHT)
        self.assertAlmostEqual(e.point_x, 69.3929, places=4)

    def test_p6_to_p7_keeps_inferred_drop_when_only_climb_down_is_observed(self):
        # observed 只淘汰“同 kind”的 inferred；不能因 CLIMB_DOWN 实测而误删可用的 DROP_DOWN 边。
        plan = self.planner.plan(self.planner.by_id["p6"], 65.0, self.planner.by_id["p7"], 0.0)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].kind, DROP_DOWN)
        self.assertEqual(plan.steps[0].evidence, "inferred")
        self.assertEqual(plan.steps[0].cost_px, 80.0)


    def test_executor_p6_to_p4_uses_observed_edge_reverses_then_confirms_real_descending_landing(self):
        ex, planner = make_exec(self.md, self.cfg, seed=7)
        w0 = fresh(45.69, 165.68)
        ex._sync_platform(ANCHOR, w0, 1366.0, 0.0)
        plan = planner.plan(ex.current_platform, 45.69, planner.by_id["p4"], 0.0)
        cmd, rel = ex._start_edge(plan.steps[0], planner.by_id["p4"], ANCHOR, w0, 0.0)
        self.assertEqual((cmd.kind, ex.phase), ("JUMP_REPOSITION", "JUMP_RUN"))
        self.assertEqual(cmd.keys, ("right",))
        # 走到实测起跳带：先松右键、短停反向，再 LEFT+Jump（不再用外推的 RIGHT 跳）。
        out = ex.step(Observation(now=1.0, anchor=ANCHOR, world=fresh(61.6, 158.56)), None, 1.0)
        self.assertEqual(out[:2], (None, True))
        self.assertEqual(ex.phase, "JUMP_RUN")
        self.assertTrue(any("JUMP_REVERSE_PAUSE target=p4" in e for e in out[3]), out[3])
        out_wait = ex.step(Observation(now=1.05, anchor=ANCHOR, world=fresh(61.6, 158.56)), None, 1.05)
        self.assertEqual(out_wait[:2], (None, False))
        out_jump = ex.step(Observation(now=1.16, anchor=ANCHOR, world=fresh(62.0, 158.55)), None, 1.16)
        self.assertEqual((out_jump[0].kind, out_jump[0].keys, ex.phase), ("JUMP_UP", ("left", "space"), "JUMP_AIR"))
        self.assertTrue(any("JUMP_UP takeoff dir=LEFT target=p4" in e for e in out_jump[3]), out_jump[3])
        # 上升穿过 p4 高度带（满0.30s后）也不算落地；继续到顶点上方，回落时确认 DONE p4。
        rise_cross = ex.step(Observation(now=1.50, anchor=ANCHOR, world=fresh(61.5, 154.2)), None, 1.50)
        self.assertEqual(rise_cross[:2], (None, False), rise_cross[3])
        self.assertEqual((ex.phase, ex.current_platform.id, ex._world_land_hits), ("JUMP_AIR", "p6", 0))
        top = ex.step(Observation(now=1.58, anchor=ANCHOR, world=fresh(61.0, 151.0)), None, 1.58)
        self.assertEqual(top[:2], (None, False))
        land = ex.step(Observation(now=1.95, anchor=ANCHOR, world=fresh(60.0, 155.0)), None, 1.95)
        self.assertEqual(land[:2], (None, True), land[3])
        self.assertEqual((ex.phase, ex.current_platform.id), ("", "p4"))
        self.assertTrue(any("DONE JUMP_UP on=p4" in e for e in land[3]), land[3])
        self.assertFalse(planner.is_blocked("p6", "p4", JUMP_UP, 1.95))

    def test_executor_p6_to_p5_uses_observed_edge_and_confirms_only_after_apex_descent(self):
        ex, planner = make_exec(self.md, self.cfg, seed=7)
        w0 = fresh(45.69, 165.68)
        ex._sync_platform(ANCHOR, w0, 1366.0, 0.0)
        plan = planner.plan(ex.current_platform, 45.69, planner.by_id["p5"], 0.0)
        cmd, rel = ex._start_edge(plan.steps[0], planner.by_id["p5"], ANCHOR, w0, 0.0)
        self.assertEqual((cmd.kind, cmd.keys, ex.phase), ("JUMP_REPOSITION", ("right",), "JUMP_RUN"))
        out_jump = ex.step(Observation(now=1.0, anchor=ANCHOR, world=fresh(69.5, 158.32)), None, 1.0)
        self.assertEqual((out_jump[0].kind, out_jump[0].keys, ex.phase), ("JUMP_UP", ("right", "space"), "JUMP_AIR"))
        self.assertTrue(any("JUMP_UP takeoff dir=RIGHT target=p5" in e for e in out_jump[3]), out_jump[3])
        # 满0.30s后仍处目标 p5 高度带内、但 world_y 仍在刷新最高点(上升穿过)：不算落地。
        rise_cross = ex.step(Observation(now=1.50, anchor=ANCHOR, world=fresh(73.0, 154.4)), None, 1.50)
        self.assertEqual(rise_cross[:2], (None, False), rise_cross[3])
        self.assertEqual((ex.phase, ex.current_platform.id, ex._world_land_hits), ("JUMP_AIR", "p6", 0))
        top = ex.step(Observation(now=1.60, anchor=ANCHOR, world=fresh(74.0, 151.0)), None, 1.60)
        self.assertEqual(top[:2], (None, False))
        land = ex.step(Observation(now=1.95, anchor=ANCHOR, world=fresh(76.0, 154.2)), None, 1.95)
        self.assertEqual(land[:2], (None, True), land[3])
        self.assertEqual((ex.phase, ex.current_platform.id), ("", "p5"))
        self.assertTrue(any("DONE JUMP_UP on=p5" in e for e in land[3]), land[3])
        self.assertFalse(planner.is_blocked("p6", "p5", JUMP_UP, 1.95))


class DropAirWorldLandingTests(unittest.TestCase):
    """DROP_DOWN 是非持续时间线(自动松 down+space)：DROP_AIR 必须用新鲜 world 立即收尾/判落错并有时效兜底。"""

    def _enter_drop(self, **cfgkw):
        p6 = Platform("p6", 0.0, 300.0, 165.60)
        p7 = Platform("p7", 0.0, 300.0, 180.58)
        md = MapData((p6, p7), (), {("p6", "p7"): ({"kind": DROP_DOWN, "drop_ranges": ((60.0, 70.0),)},)})
        c = make_cfg(**cfgkw)
        ex, planner = make_exec(md, c)
        w0 = fresh(65.0, 165.60)
        ex._sync_platform(ANCHOR, w0, 1366.0, 0.0)
        self.assertEqual(ex.current_platform.id, "p6")
        plan = planner.plan(ex.current_platform, 65.0, p7, 0.0)
        self.assertEqual(plan.steps[0].kind, DROP_DOWN)
        cmd0, rel0 = ex._start_edge(plan.steps[0], p7, ANCHOR, w0, 0.0)
        self.assertEqual((cmd0, rel0, ex.phase), (None, False, "DROP_PAUSE"))
        # DROP_PAUSE 结束：发出一次性 down+space 时间线，进入 DROP_AIR。
        cmd, rel, fight, events = ex.step(Observation(now=0.07, anchor=ANCHOR, world=w0), None, 0.07)
        self.assertEqual((cmd.kind, cmd.keys, rel, ex.phase), ("DROP_DOWN", ("down", "space"), False, "DROP_AIR"))
        self.assertEqual((ex._land_started_at, ex._world_land_hits), (0.07, 0))
        return ex, planner, p7, p6

    def test_drop_landing_on_target_finishes_macro_and_updates_current_platform_even_if_anchor_y_unstable(self):
        ex, planner, p7, _p6 = self._enter_drop()
        # 时间线已结束，角色静止在 p7；屏幕锚点 y 受名字牌/镜头影响抖动，旧 _landing_stable 不成立。
        for now, ay, wx, wy, src in ((0.12, 592.0, 65.0, 179.0, "minimap_yellow_dot"),
                                      (0.20, 586.0, 65.0, 180.58, "minimap_yellow_dot")):
            w = WorldPos(wx, wy, src)
            a = (ANCHOR[0], ay)
            out = ex.step(Observation(now=now, anchor=a, world=w), None, now)
            self.assertEqual(out[:2], (None, False), (now, out[3]))
            self.assertEqual((ex.phase, ex.transition_kind, ex._world_land_hits), ("DROP_AIR", DROP_DOWN, 0), "未满 land_min_air_sec 不确认")
        now = 0.37       # elapsed=0.30 >= land_min_air_sec
        w = fresh(65.0, 180.58)
        a = (ANCHOR[0], 560.0)
        self.assertFalse(ex._landing_stable(now), "测试前提：锚点 y 抖动，旧稳定窗不成立")
        cmd, release, fight, events = ex.step(Observation(now=now, anchor=a, world=w), None, now)
        self.assertIsNone(cmd)
        self.assertTrue(release)
        self.assertIsNone(fight)
        self.assertEqual((ex.phase, ex.transition_kind, ex._hold, ex.macro_active), ("", None, None, False))
        self.assertEqual(ex.current_platform.id, "p7", "DONE 后当前平台必须同步切到真实落点 p7，不能仍留 p6")
        self.assertTrue(any("AIR_WORLD_LANDED kind=DROP_DOWN target=p7 actual=p7 world=(65.00,180.58) elapsed=0.30s hits=1/1" in e for e in events), events)
        self.assertTrue(any("DONE DROP_DOWN on=p7 reason=landed" in e for e in events), events)
        self.assertFalse(planner.is_blocked("p6", "p7", DROP_DOWN, now))
        # 后续同位置帧正常：不会重复发键/重复 DONE。
        nxt = ex.step(Observation(now=now + 0.05, anchor=a, world=w), None, now + 0.05)
        self.assertEqual(nxt[:2], (None, False))

    def test_drop_landing_back_on_source_fails_releases_blocks_only_route_and_sets_current_source(self):
        ex, planner, _p7, _p6 = self._enter_drop(jump_retries=0)
        for now, ay, wy in ((0.14, 590.0, 174.0), (0.22, 578.0, 177.0)):
            w = fresh(65.0, wy)
            a = (ANCHOR[0], ay)
            out = ex.step(Observation(now=now, anchor=a, world=w), None, now)
            self.assertEqual(out[:2], (None, False))
            self.assertEqual(ex._world_land_hits, 0)
        now = 0.39
        w = fresh(65.0, 165.60)      # 实际落回源平台 p6，不是目标 p7
        a = (ANCHOR[0], 570.0)
        cmd, release, _fight, events = ex.step(Observation(now=now, anchor=a, world=w), None, now)
        self.assertIsNone(cmd)
        self.assertTrue(release)
        self.assertEqual((ex.phase, ex.transition_kind, ex._hold, ex.current_platform.id, ex.macro_active), ("", None, None, "p6", False))
        self.assertTrue(any("TRANSITION_FAILED kind=DROP_DOWN expected=p7 actual=p6 reason=drop_landed_off_target" in e for e in events), events)
        self.assertTrue(planner.is_blocked("p6", "p7", DROP_DOWN, now))
        self.assertFalse(planner.is_blocked("p6", "p7", JUMP_UP, now))
        self.assertFalse(any("DONE DROP_DOWN" in e for e in events), events)

    def test_drop_world_first_requires_fresh_consecutive_samples(self):
        ex, _planner, _p7, _p6 = self._enter_drop(land_world_confirm_samples=2)
        # 每帧锚点 y 明显变化，使旧稳定窗路径不成立，专门验证 world-first 的连续新鲜样本门控。
        ay_map = {0.27: 596.0, 0.38: 590.0, 0.42: 582.0, 0.46: 575.0, 0.50: 569.0, 0.54: 562.0}
        # 0.27s 时即使世界坐标恰好与 p7 吻合，腾空不足 0.30s 不确认也不计命中。
        w_t = fresh(65.0, 180.58)
        out = ex.step(Observation(now=0.27, anchor=(ANCHOR[0], ay_map[0.27]), world=w_t), None, 0.27)
        self.assertEqual(out[:2], (None, False))
        self.assertEqual((ex.phase, ex._world_land_hits), ("DROP_AIR", 0))
        # 满0.30s后第1帧新鲜目标命中1/2；中间旧值保持/其它非黄点来源不计入且清零。
        out = ex.step(Observation(now=0.38, anchor=(ANCHOR[0], ay_map[0.38]), world=w_t), None, 0.38)
        self.assertEqual(out[:2], (None, False))
        self.assertEqual((ex.phase, ex._world_land_hits), ("DROP_AIR", 1))
        for now, world in ((0.42, WorldPos(65.0, 180.58, "minimap_yellow_dot_hold")), (0.46, WorldPos(65.0, 180.58, "other_source"))):
            out = ex.step(Observation(now=now, anchor=(ANCHOR[0], ay_map[now]), world=world), None, now)
            self.assertEqual(out[:2], (None, False), (now, out[3]))
            self.assertEqual((ex.phase, ex._world_land_hits), ("DROP_AIR", 0), "非新鲜位置不能累计落地确认")
        out = ex.step(Observation(now=0.50, anchor=(ANCHOR[0], ay_map[0.50]), world=fresh(65.0, 180.58)), None, 0.50)
        self.assertEqual((out[:2], ex.phase, ex._world_land_hits), ((None, False), "DROP_AIR", 1))
        self.assertFalse(ex._landing_stable(0.50), "锚点抖动时旧路径不成立，确认来自world-first")
        out = ex.step(Observation(now=0.54, anchor=(ANCHOR[0], ay_map[0.54]), world=fresh(65.0, 180.58)), None, 0.54)
        self.assertEqual(out[:2], (None, True))
        self.assertEqual((ex.phase, ex.current_platform.id), ("", "p7"))
        self.assertTrue(any("hits=2/2" in e and "AIR_WORLD_LANDED kind=DROP_DOWN target=p7 actual=p7" in e for e in ex.events), ex.events)

    def test_unconfirmed_air_timeout_discards_and_releases_without_blocking_route(self):
        ex, planner, _p7, _p6 = self._enter_drop(air_unconfirmed_timeout_sec=1.0)
        self.assertEqual(ex.cfg.air_unconfirmed_timeout_sec, 1.0)
        # 一直在空中/世界始终匹配不到平台：旧路径既不 stable 也不结束。
        w_air = fresh(65.0, 172.50)
        a = (ANCHOR[0], 560.0)
        out_mid = ex.step(Observation(now=0.57, anchor=a, world=w_air), None, 0.57)   # elapsed=0.50<1.0
        self.assertEqual(out_mid[:2], (None, False))
        self.assertEqual((ex.phase, ex.transition_kind), ("DROP_AIR", DROP_DOWN))
        inv0 = ex.transition_invalidations
        now = 1.08       # elapsed=1.01>=1.0
        cmd, release, fight, events = ex.step(Observation(now=now, anchor=a, world=w_air), None, now)
        self.assertIsNone(cmd)
        self.assertTrue(release, "超时必须释放本次腾空宏的残留按键")
        self.assertIsNone(fight)
        self.assertEqual((ex.phase, ex.transition_kind, ex._hold, ex.macro_active), ("", None, None, False))
        self.assertEqual(ex.transition_invalidations, inv0 + 1, "通知 Navigator 作废旧承诺并重决策")
        self.assertFalse(planner.is_blocked("p6", "p7", DROP_DOWN, now), "未确认落点不得当物理落错封锁路线")
        self.assertEqual(ex._platform_resync_reason, "air_timeout")
        self.assertTrue(ex.platform_sync_pending)
        line = next(e for e in events if "AIR_LANDING_TIMEOUT" in e)
        for part in ("AIR_LANDING_TIMEOUT kind=DROP_DOWN target=p7 elapsed=1.01s world_src=minimap_yellow_dot", "丢弃本次并释放按键（不封锁路线）"):
            self.assertIn(part, line)
        # 下一帧：真实 world 已在 p7，则按 air_timeout 来源立即重同步到 p7；不沿用旧 p6 开新动作。
        w_now = fresh(65.0, 180.58)
        out_next = ex.step(Observation(now=1.13, anchor=a, world=w_now), None, 1.13)
        self.assertEqual(out_next[:2], (None, False))
        self.assertEqual(ex.current_platform.id, "p7")
        self.assertFalse(ex.platform_sync_pending)
        self.assertTrue(any("PLATFORM_REBOUND p6->p7 reason=resync_after_air_timeout" in e for e in out_next[3]), out_next[3])

    def test_old_landing_stable_path_remains_default_when_world_first_not_requested(self):
        ex, planner, p7, _p6 = self._enter_drop()
        # 直接调用 _resolve_landing(world_first默认False)仍要求锚点稳定；不因本修复改变旧单测语义。
        ex._land_started_at = 0.0
        ex._land_samples = []
        for t in (0.36, 0.40, 0.44, 0.48):
            ex._push_land_sample(t, 400.0)
            out = ex._resolve_landing(p7, fresh(65.0, 180.58), t, DROP_DOWN, "drop_landed_off_target")
            if t < 0.44:
                self.assertIsNone(out)
        self.assertEqual(out, (None, True))
        self.assertEqual(ex.current_platform.id, "p7")
        self.assertFalse(planner.is_blocked("p6", "p7", DROP_DOWN, 0.48))


class PatrolCoverageObservationTests(unittest.TestCase):
    """PATROL 只负责把当前平台纳入视口：看全即原地观察；不再在平台两端无限往返。"""

    @staticmethod
    def _patrol():
        return Decision(intent=INTENT_PATROL, target_platform_id="p7", direction=None, score=0.0,
                        reason="top:patrol fallback", decided_at=0.0, winner_kind="patrol")

    def _exec(self, platforms, world_x=60.0, world_y=180.58, cfg=None):
        md = MapData(tuple(platforms), (), None)
        ex, _planner = make_exec(md, cfg or make_cfg())
        ex._sync_platform(ANCHOR, fresh(world_x, world_y), 1366.0, 0.0)
        self.assertIsNotNone(ex.current_platform)
        return ex

    def _step(self, ex, now, *, wx=None, wy=180.58, ax=683.0, vw=1366.0, source="minimap_yellow_dot", decision=None):
        world = None if wx is None else WorldPos(wx, wy, source)
        obs = Observation(now=now, anchor=(ax, 600.0), world=world, viewport_width=vw)
        return ex.step(obs, self._patrol() if decision is None else decision, now)

    def test_r1_width_partial_coverage_walks_toward_unseen_side_then_observes_in_place(self):
        p7 = Platform("p7", 10.58, 125.86, 180.58)
        ex = self._exec((p7,), world_x=60.0)
        # 视口中心在屏幕x=683：可见world宽1366/15.73=86.84mm，初始world60只看到[16.58,103.42]，两端都有未见段。
        cmd, rel, fight, events = self._step(ex, 0.05, wx=60.0)
        self.assertEqual((cmd.kind, cmd.keys, rel), ("PATROL", ("right",), False))
        line = next(e for e in events if "PATROL_CMD" in e)
        for part in (f"token={cmd.token}", "dir=right", "prev_patrol_dir=-", "prev_facing=right", "prev_hold=none",
                     "branch=both_sides_unseen_keep_preference", "world_src=minimap_yellow_dot", "world_xy=(60.00,180.58)",
                     "platform=p7", "x1=10.58 x2=125.86 width=115.28mm", "coverage_full=false",
                     "visible_world_x=[16.58,103.42]", "seen_ranges=[16.58~103.42]", "gaps=[10.58~16.58,103.42~125.86]", "ttl=8s"):
            self.assertIn(part, line)
        first_token = cmd.token
        # 向右走：仍在补右侧未见段，同向不换 token；到world70时可见右沿推进到113.42，但人离右边缘还很远。
        obs_kept = self._step(ex, 0.10, wx=70.0)
        self.assertIsNone(obs_kept[0])
        self.assertFalse(obs_kept[1])
        self.assertEqual(ex._hold[0], first_token, "同向持续补看不应无故换 token")
        gaps_mid = ex._patrol_gaps(ex._patrol_coverage, 10.58, 125.86)
        self.assertEqual([(round(a, 2), round(b, 2)) for a, b in gaps_mid], [(10.58, 16.58), (113.42, 125.86)])
        self.assertAlmostEqual(115.28 - sum(b - a for a, b in gaps_mid), 96.84, places=2)
        # 到82.44：右端已见到、左端仍有缺口 -> 只反向一次。此时仅走到平台右侧内部，并未走到物理右边缘。
        rev, rel_rev, _f, ev_rev = self._step(ex, 0.20, wx=82.44)
        self.assertEqual((rev.kind, rev.keys, rel_rev), ("PATROL", ("left",), False))
        self.assertNotEqual(rev.token, first_token)
        self.assertEqual(ex._patrol_dir, DIR_LEFT)
        rev_line = next(e for e in ev_rev if "PATROL_CMD" in e)
        self.assertIn("branch=left_unseen", rev_line)
        self.assertIn("gaps=[10.58~16.58]", rev_line)
        self.assertIn(f"prev_hold=token{first_token}:PATROL:right", rev_line)
        # 向左：只有走到world54.00时视口左沿才盖到x1=10.58（人离左边缘也还有43.42mm）。中间同向保持。
        for t, wx in ((0.30, 75.0), (0.40, 60.0), (0.50, 55.0)):
            c, *_rest, ev = self._step(ex, t, wx=wx)
            self.assertIsNone(c)
            self.assertEqual(ex._hold[0], rev.token)
        done_cmd, released, _f, done_ev = self._step(ex, 0.60, wx=54.0)
        self.assertIsNone(done_cmd, "看全后不再发方向键")
        self.assertTrue(released, "原地观察应松开仍在按的左方向")
        self.assertEqual((ex.phase, ex._hold, ex.patrol_direction, ex._patrol_mode), ("", None, None, "OBSERVE"))
        done_line = next(e for e in done_ev if "PATROL_OBSERVE" in e)
        self.assertIn("coverage_seen_mm=115.28/115.28", done_line)
        self.assertIn("coverage_full=true", done_line)
        self.assertIn("gaps=[]", done_line)
        self.assertIn("原地观察", done_line)
        # 原地继续可见整个平台：不重发命令、不重复刷屏 OBSERVE。
        again = self._step(ex, 0.70, wx=54.0)
        self.assertIsNone(again[0])
        self.assertFalse(again[1])
        self.assertFalse(any("PATROL_OBSERVE" in e or "PATROL_CMD" in e for e in again[3]), again[3])

    def test_short_platform_is_fully_seen_immediately_and_stays_observing(self):
        pshort = Platform("pn", 50.0, 100.0, 180.58)   # 宽50mm < 单屏可见86.84mm
        ex = self._exec((pshort,), world_x=75.0)
        for t in (0.0, 0.5, 5.0, 10.0, 20.0):
            cmd, rel, _f, events = self._step(ex, t, wx=75.0)
            self.assertIsNone(cmd)
            self.assertFalse(rel)
            self.assertEqual(ex._patrol_mode, "OBSERVE")
            if t == 0.0:
                self.assertTrue(any("PATROL_OBSERVE platform=pn" in e and "coverage_seen_mm=50.00/50.00" in e for e in events), events)
            else:
                self.assertFalse(any("PATROL_OBSERVE" in e or "PATROL_COVERAGE_EXPIRED" in e for e in events), events)
        self.assertEqual(ex.patrol_direction, None, "短平台原地观察不应有任何方向键")
        self.assertEqual(ex._hold, None)

    def test_moderately_wide_platform_stops_once_viewport_covers_it_not_at_physical_edge(self):
        # 平台宽70mm < 单屏86.84mm，但从world20出发时右端还没见到；只需走到world36.58让视口右沿盖住x2=80，无需走到右边缘80。
        pmed = Platform("pm", 10.0, 80.0, 180.58)
        ex = self._exec((pmed,), world_x=20.0)
        cmd, *_ = self._step(ex, 0.05, wx=20.0)
        self.assertEqual((cmd.kind, cmd.keys), ("PATROL", ("right",)))
        line = next(e for e in ex.events if "PATROL_CMD" in e)
        self.assertIn("branch=right_unseen", line)
        self.assertIn("gaps=[63.42~80.00]", line)
        self.assertIsNone(self._step(ex, 0.15, wx=30.0)[0])
        stop_cmd, released, _f, events = self._step(ex, 0.25, wx=36.58)
        self.assertIsNone(stop_cmd)
        self.assertTrue(released)
        self.assertEqual(ex._patrol_mode, "OBSERVE")
        self.assertTrue(any("PATROL_OBSERVE platform=pm" in e and "coverage_seen_mm=70.00/70.00" in e for e in events), events)
        # 36.58 远未到右边缘80：巡逻只走到“看全”为止。
        self.assertLess(36.58, 80.0 - 40.0)

    def test_observation_ttl_expires_old_far_sightings_and_resumes_patrol_only_then(self):
        p7 = Platform("p7", 10.58, 125.86, 180.58)
        ex = self._exec((p7,), world_x=60.0)
        self.assertIsNotNone(self._step(ex, 0.05, wx=60.0)[0])
        self.assertIsNone(self._step(ex, 0.10, wx=70.0)[0])
        self.assertEqual(self._step(ex, 0.20, wx=82.44)[0].keys, ("left",))
        for t, wx in ((0.30, 75.0), (0.40, 60.0), (0.50, 55.0)):
            self.assertIsNone(self._step(ex, t, wx=wx)[0])
        self.assertIsNone(self._step(ex, 0.60, wx=54.0)[0])
        self.assertEqual(ex._patrol_mode, "OBSERVE")
        # 一直原地看到 t=8.10s（<最右端最后所见 t=0.20 + 8s）：旧覆盖尚未过期，仍观察。
        self.assertIsNone(self._step(ex, 8.10, wx=54.0)[0])
        self.assertEqual(ex._patrol_mode, "OBSERVE")
        self.assertFalse(any("PATROL_COVERAGE_EXPIRED" in e for e in ex.events), ex.events)
        # t=8.80：右远端旧观测超过8s有效期；当前视口只盖[10.58,97.42]，恢复巡逻向右补看右侧未见段。
        cmd, rel, _f, events = self._step(ex, 8.80, wx=54.0)
        self.assertIsNotNone(cmd)
        self.assertEqual((cmd.kind, cmd.keys), ("PATROL", ("right",)))
        self.assertEqual(ex._patrol_mode, "WALK")
        exp = next(e for e in events if "PATROL_COVERAGE_EXPIRED" in e)
        self.assertIn("恢复巡逻补看未见段", exp)
        cmd_line = next(e for e in events if "PATROL_CMD" in e)
        self.assertIn("branch=right_unseen", cmd_line)
        self.assertIn("gaps=[", cmd_line)
        self.assertIn("ttl=8s", cmd_line)

    def test_invalid_world_frames_do_not_change_coverage_or_flip_direction(self):
        p7 = Platform("p7", 10.58, 125.86, 180.58)
        ex = self._exec((p7,), world_x=124.0)
        # 初始见[47.71,125.86]，缺左端 -> 向左；若用旧锚点规则，下面 anchor=100 会把它翻成向右。
        cmd0, *_rest, ev0 = self._step(ex, 0.05, wx=124.0, ax=1200.0)
        self.assertEqual((cmd0.kind, cmd0.keys), ("PATROL", ("left",)))
        self.assertTrue(any("branch=left_unseen" in e and "gaps=[10.58~47.71]" in e for e in ev0), ev0)
        snapshot = list(ex._patrol_coverage)
        self.assertTrue(snapshot)
        for t, wx, src, ax in ((0.10, None, "", 100.0), (0.15, 120.0, "minimap_yellow_dot_hold", 100.0), (0.20, None, "", 1200.0)):
            cmd, rel, _f, events = self._step(ex, t, wx=wx, ax=ax, source=src)
            self.assertIsNone(cmd, "失效帧沿用已选方向，不应产生翻向新命令")
            self.assertFalse(rel)
            self.assertEqual((ex._patrol_dir, ex._hold[0]), (DIR_LEFT, cmd0.token))
            self.assertEqual(ex._patrol_coverage, snapshot, "失效帧不计入也不清空覆盖")
            self.assertFalse(any("TRANSITION_PREEMPTED" in e for e in events))
        self.assertTrue(any("invalid_world_continue_same_direction" in e for e in ex.events), ex.events)
        # 新鲜位置回来：仍按覆盖缺口选左，不因之前 anchor/无 world 帧翻向。
        cmd1, rel1, _f, ev1 = self._step(ex, 0.25, wx=118.0, ax=300.0)
        self.assertIsNone(cmd1)
        self.assertFalse(rel1)
        self.assertEqual(ex._patrol_dir, DIR_LEFT)
        self.assertEqual(ex._hold[0], cmd0.token)

    def test_observing_platform_does_not_start_moving_when_world_temporarily_missing(self):
        pshort = Platform("pn", 50.0, 100.0, 180.58)
        ex = self._exec((pshort,), world_x=75.0)
        self._step(ex, 0.05, wx=75.0)
        self.assertEqual(ex._patrol_mode, "OBSERVE")
        for t, wx, src in ((0.10, None, ""), (0.15, 75.0, "minimap_yellow_dot_hold")):
            cmd, rel, _f, events = self._step(ex, t, wx=wx, source=src)
            self.assertIsNone(cmd)
            self.assertFalse(rel)
            self.assertEqual((ex._patrol_mode, ex._hold), ("OBSERVE", None))
            self.assertTrue(any("PATROL_OBS" in e and "patrol_action=OBSERVE" in e for e in events), events)

    def test_platform_switch_resets_coverage_and_short_new_platform_observes_immediately(self):
        p7 = Platform("p7", 10.58, 125.86, 180.58)
        pn = Platform("pn", 70.0, 95.0, 150.0)
        ex = self._exec((p7, pn), world_x=60.0)
        self.assertIsNotNone(self._step(ex, 0.05, wx=60.0)[0])
        self.assertEqual(ex._patrol_coverage_platform, "p7")
        self.assertEqual(ex._patrol_mode, "WALK")
        # 直接切到另一平台（真实运行由 _sync_platform 重绑触发）：旧平台覆盖清零；新窄平台一帧看全 -> 释放旧方向原地观察。
        ex.current_platform = pn
        cmd, released, _f, events = self._step(ex, 0.10, wx=82.0, wy=150.0)
        self.assertIsNone(cmd)
        self.assertTrue(released, "离开旧平台的行走方向键应松开")
        self.assertEqual((ex._patrol_coverage_platform, ex._patrol_mode, ex._hold), ("pn", "OBSERVE", None))
        self.assertTrue(all(seg[0] >= 70.0 - 1e-6 and seg[1] <= 95.0 + 1e-6 for seg in ex._patrol_coverage), ex._patrol_coverage)
        reset = next(e for e in events if "PATROL_COVERAGE_RESET" in e)
        self.assertIn("platform=pn", reset)
        self.assertIn("prev_platform=p7", reset)
        self.assertTrue(any("PATROL_OBSERVE platform=pn" in e for e in events), events)
        self.assertFalse(any("coverage_full=false" in e for e in events if "PATROL_OBSERVE" in e), events)

    def test_observing_patrol_is_still_fallback_and_real_move_target_takes_over_immediately(self):
        pshort = Platform("pn", 50.0, 100.0, 180.58)
        ex = self._exec((pshort,), world_x=75.0)
        self.assertIsNone(self._step(ex, 0.05, wx=75.0)[0])
        self.assertEqual(ex._patrol_mode, "OBSERVE")
        move = Decision(intent=INTENT_MOVE, target_platform_id="pn", direction=DIR_RIGHT, score=500.0,
                        reason="near_monster", decided_at=0.10, winner_kind="monster")
        cmd, rel, fight, events = self._step(ex, 0.10, wx=75.0, decision=move)
        self.assertIsNotNone(cmd)
        self.assertEqual((cmd.kind, cmd.keys, rel, fight), ("MOVE", ("right",), False, None))
        self.assertEqual((ex.phase, ex._hold[1], ex._patrol_mode), ("HOLD", DIR_RIGHT, "OBSERVE"))
        # 目标消失后回到 PATROL：覆盖仍在有效期内，立即恢复原地观察并松开 MOVE 键。
        self.assertTrue(self._step(ex, 0.15, wx=75.0)[1])
        self.assertEqual((ex._hold, ex._patrol_mode), (None, "OBSERVE"))

    def test_idle_hold_release_on_anchor_loss_is_logged_without_changing_direction(self):
        p7 = Platform("p7", 10.58, 125.86, 180.58)
        ex = self._exec((p7,), world_x=60.0)
        obs1 = Observation(now=0.05, anchor=(700.0, 600.0), world=fresh(60.0, 180.58), viewport_width=1366.0)
        cmd1, *_ = ex.step(obs1, self._patrol(), 0.05)
        self.assertEqual((cmd1.kind, cmd1.keys), ("PATROL", ("right",)))
        cmd2, release2, _fight2, events2 = ex.step(Observation(now=0.10, anchor=None, world=fresh(60.0, 180.58)), self._patrol(), 0.10)
        self.assertIsNone(cmd2)
        self.assertTrue(release2)
        line = next(e for e in events2 if "HOLD_RELEASED" in e)
        for part in ("reason=anchor_lost", "kind=PATROL", f"token={cmd1.token}", "direction=right", "patrol_dir=right", "仅诊断"):
            self.assertIn(part, line)
        self.assertEqual(ex._patrol_dir, DIR_RIGHT, "锚点丢失只松键，不清已由覆盖选定的方向")
        # 锚点恢复但 world 仍无效：沿用原右方向重新发同向命令，不翻成左。
        cmd3, rel3, _f3, events3 = ex.step(Observation(now=0.15, anchor=(300.0, 600.0), world=None, viewport_width=1366.0), self._patrol(), 0.15)
        self.assertEqual((cmd3.kind, cmd3.keys, rel3), ("PATROL", ("right",), False))
        self.assertEqual(ex._patrol_dir, DIR_RIGHT)
        self.assertTrue(any("invalid_world_continue_same_direction" in e for e in events3), events3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
