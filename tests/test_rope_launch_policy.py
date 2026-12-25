# -*- coding: utf-8 -*-
"""抓绳扫掠：运行内成功率学习 + 脉冲位移规划 的纯离线回归。"""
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

from navigator.rope_launch import (  # noqa: E402
    LaunchArm, RopeLaunchLearner, RopePulsePlanner, hold_range_for_bucket,
)


class RopeLaunchLearnerTests(unittest.TestCase):
    SIDE_GAPS = {-1: (1.0, 2.0, 3.0), 1: (1.0, 2.0, 3.0)}

    def test_prior_prefers_wide_side_gap2_then_miss_changes_gap_or_hold_bucket(self):
        rng = random.Random(7)
        lr = RopeLaunchLearner(rng)
        arm, source = lr.choose("r1", -1, self.SIDE_GAPS, epsilon=0.0)
        self.assertEqual((arm.side, arm.gap_mm, source), (-1, 2.0, "prior"))
        self.assertIn(arm.hold_bucket, (0, 1, 2))
        lr.record_miss("r1", arm)
        self.assertEqual(lr.stats("r1", arm), (0, 1))
        self.assertEqual(lr.primary_fail_streak("r1"), 1)
        nxt, _src = lr.choose("r1", -1, self.SIDE_GAPS, epsilon=0.0)
        self.assertEqual(nxt.side, -1, "宽侧只失败1次(<mirror_after=2)仍不换侧")
        self.assertNotEqual(nxt, arm, "刚失败组合不得作为下一次首选")
        self.assertNotEqual((nxt.gap_mm, nxt.hold_bucket), (arm.gap_mm, arm.hold_bucket))

    def test_after_two_wide_side_failures_mirror_side_is_allowed_and_tried(self):
        lr = RopeLaunchLearner(random.Random(3))
        a1, _ = lr.choose("r1", -1, self.SIDE_GAPS, epsilon=0.0)
        lr.record_miss("r1", a1)
        a2, _ = lr.choose("r1", -1, self.SIDE_GAPS, epsilon=0.0)
        self.assertEqual(a2.side, -1)
        lr.record_miss("r1", a2)
        self.assertEqual(lr.primary_fail_streak("r1"), 2)
        a3, _ = lr.choose("r1", -1, self.SIDE_GAPS, epsilon=0.0, mirror_after=2)
        self.assertEqual(a3.side, 1, "宽侧连续失败达到阈值后应换到另一侧")
        self.assertNotEqual(a3, a2)
        # 未达阈值（配置3）则仍只在宽侧。
        lr2 = RopeLaunchLearner(random.Random(3))
        b1, _ = lr2.choose("r2", 1, self.SIDE_GAPS, epsilon=0.0, mirror_after=3)
        lr2.record_miss("r2", b1)
        b2, _ = lr2.choose("r2", 1, self.SIDE_GAPS, epsilon=0.0, mirror_after=3)
        lr2.record_miss("r2", b2)
        b3, _ = lr2.choose("r2", 1, self.SIDE_GAPS, epsilon=0.0, mirror_after=3)
        self.assertTrue(all(a.side == 1 for a in (b1, b2, b3)))

    def test_success_is_reused_next_time_and_stats_are_isolated_per_rope_and_side(self):
        lr = RopeLaunchLearner(random.Random(11))
        arm, _ = lr.choose("r1", -1, self.SIDE_GAPS, epsilon=0.0)
        lr.record_success("r1", arm)
        self.assertEqual(lr.stats("r1", arm), (1, 0))
        self.assertEqual(lr.primary_fail_streak("r1"), 0)
        again, source = lr.choose("r1", -1, self.SIDE_GAPS, epsilon=0.0)
        self.assertEqual(again, arm, "成功过的 站位×时长档 应优先复用")
        self.assertEqual(source, "exploit")
        # 不同绳、不同侧完全隔离。
        self.assertEqual(lr.stats("r2", arm), (0, 0))
        other_side = LaunchArm(1, arm.gap_mm, arm.hold_bucket)
        self.assertEqual(lr.stats("r1", other_side), (0, 0))
        r2_arm, r2_source = lr.choose("r2", -1, self.SIDE_GAPS, epsilon=0.0)
        self.assertEqual(r2_source, "prior")

    def test_only_available_side_gaps_are_selected_and_none_when_no_room(self):
        lr = RopeLaunchLearner(random.Random(5))
        arm, _ = lr.choose("r1", -1, {-1: (1.0,), 1: (1.0, 2.0)}, epsilon=0.0)
        self.assertEqual((arm.side, arm.gap_mm), (-1, 1.0))
        nxt = None
        for _ in range(6):
            cur, _ = lr.choose("r1", -1, {-1: (1.0,), 1: (1.0, 2.0)}, epsilon=0.0)
            nxt = cur
            lr.record_miss("r1", cur)
            self.assertIn(cur.gap_mm, (1.0, 2.0))
        self.assertIsNotNone(nxt)
        self.assertEqual(lr.choose("r1", -1, {}), (None, "none"))
        self.assertEqual(lr.choose("r1", -1, {-1: ()}), (None, "none"))

    def test_success_on_mirror_side_keeps_mirror_available_without_waiting_for_more_primary_failures(self):
        lr = RopeLaunchLearner(random.Random(5))
        for _ in range(2):
            a, _ = lr.choose("r1", -1, self.SIDE_GAPS, epsilon=0.0)
            lr.record_miss("r1", a)
        m, _ = lr.choose("r1", -1, self.SIDE_GAPS, epsilon=0.0)
        self.assertEqual(m.side, 1)
        lr.record_success("r1", m)
        self.assertEqual(lr.primary_fail_streak("r1"), 0)
        again, source = lr.choose("r1", -1, self.SIDE_GAPS, epsilon=0.0)
        self.assertEqual((again.side, again.gap_mm), (1, m.gap_mm), "镜像侧成功过的组合应继续可选并优先复用")
        self.assertEqual(source, "exploit")

    def test_hold_buckets_partition_configured_range_without_overlap(self):
        lo, hi = 0.10, 0.18
        ranges = [hold_range_for_bucket(lo, hi, b) for b in range(3)]
        self.assertAlmostEqual(ranges[0][0], lo)
        self.assertAlmostEqual(ranges[-1][1], hi)
        for (a1, b1), (a2, b2) in zip(ranges, ranges[1:]):
            self.assertAlmostEqual(b1, a2, places=9)
            self.assertLess(a1, b1)
        self.assertEqual(hold_range_for_bucket(lo, hi, 9), ranges[-1])
        self.assertEqual(hold_range_for_bucket(0.1, 0.1, 2), (0.1, 0.1))


class RopePulsePlannerTests(unittest.TestCase):
    def _simulate(self, start_x: float, target_x: float, velocity: float, glide: float, *, seed: int = 7,
                  max_pulses: int = 8, min_sec=0.06, max_sec=0.35, tol=0.25, candidates=(1.0, 2.0, 3.0), rope_x=43.58):
        """合成实机特征：按住≈velocity*dt位移 + 松键固定滑行 glide；小地图世界x量化到1mm格。"""
        planner = RopePulsePlanner(initial_gain_mm_s=6.5, rng=random.Random(seed))
        wx = float(start_x)
        history = []
        last = None
        for _ in range(max_pulses):
            sign = 1 if target_x > wx else -1
            dur = planner.plan_duration(
                abs(target_x - wx), sign, min_sec=min_sec, max_sec=max_sec,
                last_duration_sec=None if last is None else last[1],
                last_move_mm=None if last is None else last[2],
                last_direction_sign=None if last is None else last[0],
            )
            self.assertTrue(min_sec - 1e-9 <= dur <= max_sec + 1e-9)
            final_raw = wx + sign * (velocity * dur + glide)
            wx_new = 0.58 + round(final_raw - 0.58)       # 地面world.x约1mm格(实机读数如41.58/42.58/44.58)
            moved = abs(wx_new - wx)
            history.append((sign, dur, moved, dur * 1000.0, wx, wx_new))
            planner.observe(sign, dur, moved)
            wx = wx_new
            last = (sign, dur, moved)
            side = -1 if target_x < rope_x else 1     # 目标站位在绳哪侧；途中可跨过绳，按目标侧实测离绳距
            gap = (wx - rope_x) * side
            if gap > 0 and any(abs(gap - g) <= tol + 1e-9 for g in candidates):
                break
        return wx, history

    def test_pulse_model_updates_effective_gain_per_direction_and_ignores_zero_movement(self):
        p = RopePulsePlanner(initial_gain_mm_s=6.5, rng=random.Random(1))
        before = p.gain(-1)
        after = p.observe(-1, 0.30, 2.4)
        self.assertAlmostEqual(after, 0.62 * before + 0.38 * 8.0, places=6)
        self.assertEqual(p.gain(1), 6.5, "left/right增益分开学习")
        self.assertEqual(p.observe(-1, 0.20, 0.0), after, "没移动的脉冲不污染增益")
        self.assertAlmostEqual(p.observe(-1, 0.20, 0.10), after, places=6)

    def test_old_full_speed_long_hold_would_overshoot_but_bounded_pulses_converge_to_candidate_gap(self):
        # 实机失败同形：从49.58出发目标离绳2mm（41.58格）。旧长按0.6~1.3s每次移动4~9mm跨过窄带。
        old_wx = 49.58 - (6.5 * 1.25 + 0.5)
        self.assertLess(old_wx, 41.33, "旧长按会一次冲过左侧候选格下界(离绳3.25mm)")
        for start in (49.58, 60.58, 47.58, 36.58, 38.58):
            for velocity, glide in ((6.5, 0.5), (7.0, 0.2), (6.0, 0.8)):
                wx, hist = self._simulate(start, 41.58, velocity, glide)
                gap = 43.58 - wx
                self.assertTrue(any(abs(gap - g) <= 0.25 + 1e-9 for g in (1.0, 2.0, 3.0)), (start, velocity, glide, wx, gap, hist))
                self.assertLessEqual(len(hist), 8)
                self.assertLessEqual(max(h[3] for h in hist), 350.0 + 1e-6)
                self.assertGreaterEqual(min(h[3] for h in hist), 60.0 - 1e-6)

    def test_large_glide_still_stays_bounded_and_does_not_repeat_zero_progress_short_pulse(self):
        # 大滑行(1.0mm)下允许更多收敛步，但每步有限、不越界；若某步量化位移为0，同方向下一脉冲应更长。
        wx, hist = self._simulate(49.58, 41.58, 6.5, 1.0, max_pulses=8)
        gap = 43.58 - wx
        self.assertTrue(any(abs(gap - g) <= 0.25 + 1e-9 for g in (1.0, 2.0, 3.0)), (wx, gap, hist))
        p = RopePulsePlanner(initial_gain_mm_s=6.5, rng=random.Random(4))
        d1 = p.plan_duration(0.4, -1, min_sec=0.06, max_sec=0.35, last_duration_sec=0.18, last_move_mm=0.0, last_direction_sign=-1)
        self.assertGreaterEqual(d1, 0.18 * 1.35 * 0.94)
        # 抖动后仍严格夹在配置脉冲范围内。
        for seed in range(30):
            q = RopePulsePlanner(rng=random.Random(seed))
            d = q.plan_duration(99.0, 1, min_sec=0.06, max_sec=0.35)
            self.assertTrue(0.06 <= d <= 0.35)


class RopeLaunchConfigTests(unittest.TestCase):
    def test_launch_and_pulse_defaults_and_validation(self):
        from navigator import NavigatorConfig
        c = NavigatorConfig()
        self.assertEqual(c.rope_sweep_gap_candidates_mm, (1.0, 2.0, 3.0))
        self.assertEqual(c.rope_sweep_gap_tol_mm, 0.25)
        self.assertEqual((c.rope_align_pulse_min_sec, c.rope_align_pulse_max_sec, c.rope_align_pulse_gap_sec), (0.06, 0.35, 0.25))
        self.assertEqual((c.rope_align_max_pulses, c.rope_mirror_after_failures, c.rope_align_attempt_timeout_sec), (10, 2, 5.5))
        self.assertEqual((c.rope_hang_confirm_sec, c.rope_recover_confirm_samples, c.rope_recover_land_y_tol_mm), (0.20, 2, 0.60))
        self.assertEqual(c.rope_launch_explore_epsilon, 0.15)
        bad = (
            {"rope_sweep_gap_candidates_mm": ()}, {"rope_sweep_gap_candidates_mm": (0.0,)},
            {"rope_sweep_gap_candidates_mm": (1.0, 1.0)}, {"rope_sweep_gap_candidates_mm": ("1",)},
            {"rope_sweep_gap_tol_mm": 0.0}, {"rope_align_pulse_min_sec": 0.0},
            {"rope_align_pulse_min_sec": 0.3, "rope_align_pulse_max_sec": 0.1}, {"rope_align_pulse_gap_sec": -0.1},
            {"rope_align_max_pulses": 0}, {"rope_align_max_pulses": True},
            {"rope_mirror_after_failures": 0}, {"rope_launch_explore_epsilon": 1.1},
            {"rope_align_attempt_timeout_sec": 0.0},
        )
        for kw in bad:
            with self.assertRaises(ValueError, msg=kw):
                NavigatorConfig(**kw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
