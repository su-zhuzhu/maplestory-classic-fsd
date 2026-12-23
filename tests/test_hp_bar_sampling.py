# -*- coding: utf-8 -*-
"""无 ID 新血条学习采样：严格口径、一次 D 一个样本、多血条共存不污染邻格、丢弃而非 MISS。"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
from hp_bar_sampling import HpBarSampler, SampleBar, SampleBox, SamplingConfig  # noqa: E402


FOOT = (683.0, 456.0)          # 玩家脚底屏幕像素
TARGET = SampleBox(713.0, 396.0, 773.0, 456.0, platform_id="p1")   # dx=+60, dy=0 -> bucket(3,0)
BAR_NEAR_TARGET = SampleBar(723.0, 380.0, 40.0, 8.0)


class HpBarSamplingTests(unittest.TestCase):
    def setUp(self):
        self.grid = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        self.s = HpBarSampler(self.grid, SamplingConfig(confirm_window_sec=0.50, target_lost_grace_sec=0.16))

    def _open(self, t=1.02, direction="right", target=TARGET, pid="p1"):
        self.s.observe_frame(t - 0.02, [], [target])
        return self.s.on_d_key_down(t, target_platform_id=pid, direction=direction, player_feet=FOOT)

    def test_real_d_press_pre_no_bar_post_new_bar_is_hit_recorded_in_target_feet_bucket(self):
        self.assertTrue(self._open(t=1.02))
        self.assertTrue(self.s.busy)
        # 按键后目标框略移动（无 ID；仅同平台空间邻域跟随），血条在目标附近首次出现
        moved = SampleBox(716.0, 396.0, 776.0, 456.0, platform_id="p1")
        out = self.s.observe_frame(1.06, [BAR_NEAR_TARGET], [moved])
        self.assertEqual(len(out), 1)
        o = out[0]
        self.assertTrue(o.hit)
        self.assertEqual(o.bucket, (3, 0))
        self.assertEqual((o.dx_px, o.dy_px), (60.0, 0.0))
        self.assertEqual((self.grid.total_hits, self.grid.total_attempts), (1, 1))
        self.assertFalse(self.s.busy)
        # 之后同条血条移动/缩短/消失/再出现都不再二次计分
        for k, bars in enumerate(([SampleBar(740, 380, 30, 8)], [], [BAR_NEAR_TARGET])):
            self.assertEqual(self.s.observe_frame(1.10 + k * 0.04, bars, [moved]), [])
        self.assertEqual(self.grid.total_attempts, 1)

    def test_pre_press_existing_bar_near_target_discards_whole_press_no_attempt(self):
        self.s.observe_frame(1.00, [BAR_NEAR_TARGET], [TARGET])
        self.assertFalse(self.s.on_d_key_down(1.02, target_platform_id="p1", direction="right", player_feet=FOOT))
        self.assertFalse(self.s.busy)
        self.assertEqual(self.s.discarded[-1].reason, "bar_already_present_before_press")
        self.assertEqual(self.grid.total_attempts, 0)
        self.assertEqual(self.s.observe_frame(1.06, [BAR_NEAR_TARGET], [TARGET]), [])

    def test_valid_press_window_elapsed_without_new_bar_only_attempts_increments(self):
        self.assertTrue(self._open(t=1.02))
        # 旧帧（抓取早于 D down）不能当按后证据/也不能让窗口倒退丢弃
        self.assertEqual(self.s.observe_frame(1.00, [BAR_NEAR_TARGET], [TARGET]), [])
        self.assertTrue(self.s.busy)
        outs = []
        for t in (1.08, 1.16, 1.24, 1.32, 1.40, 1.48, 1.54):
            outs.extend(self.s.observe_frame(t, [], [TARGET]))
        self.assertEqual(len(outs), 1)
        self.assertFalse(outs[0].hit)
        self.assertEqual(outs[0].reason, "window_elapsed_without_new_bar")
        cell = self.grid.cell(3, 0)
        self.assertEqual((cell.hits, cell.attempts, cell.failures), (0, 1, 1))
        self.assertEqual(self.s.outcomes[0].bucket, (3, 0))

    def test_coexisting_other_bars_do_not_pollute_other_or_target_buckets(self):
        other_old = SampleBar(900.0, 380.0, 40.0, 8.0)
        other_new_far = SampleBar(905.0, 360.0, 40.0, 8.0)
        # 按前目标附近无条，但画面别处已有共存旧条 -> 仍合法
        self.s.observe_frame(1.00, [other_old], [TARGET])
        self.assertTrue(self.s.on_d_key_down(1.02, target_platform_id="p1", direction="right", player_feet=FOOT))
        # 按后远处别的怪冒新条（群攻/其它共存），目标附近没有 -> 不算本目标 HIT
        self.assertEqual(self.s.observe_frame(1.08, [other_old, other_new_far], [TARGET]), [])
        # 目标附近也首次出现新条 -> 只给被选目标格一个 HIT，尝试仍只 +1
        bars = [other_old, other_new_far, BAR_NEAR_TARGET]
        out = self.s.observe_frame(1.12, bars, [TARGET])
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].hit)
        self.assertEqual([(c.ix, c.iy, c.hits, c.attempts) for c in self.grid.cells()], [(3, 0, 1, 1)])

    def test_only_far_new_bars_for_selected_target_is_nonhit_when_window_ends(self):
        self.assertTrue(self._open(t=1.02))
        far_new = SampleBar(900.0, 360.0, 40.0, 8.0)
        outs = []
        for t in (1.08, 1.16, 1.24, 1.32, 1.40, 1.48, 1.54):
            outs.extend(self.s.observe_frame(t, [far_new], [TARGET]))
        self.assertEqual(len(outs), 1)
        self.assertFalse(outs[0].hit)
        self.assertEqual([(c.ix, c.iy, c.hits, c.attempts) for c in self.grid.cells()], [(3, 0, 0, 1)])

    def test_target_vicinity_lost_beyond_grace_discards_not_miss(self):
        self.assertTrue(self._open(t=1.02))
        self.s.observe_frame(1.08, [], [])                 # 目标框短暂漏检，宽限内
        self.s.observe_frame(1.12, [], [])
        out = self.s.observe_frame(1.30, [], [])           # 从 last_seen=1.02 起 >0.16 -> 丢弃
        self.assertEqual(out, [])
        self.assertFalse(self.s.busy)
        self.assertEqual(self.s.discarded[-1].reason, "target_vicinity_lost")
        self.assertEqual(self.grid.total_attempts, 0)

    def test_other_platform_or_other_direction_candidates_never_enter_sample(self):
        left_near = SampleBox(620.0, 396.0, 680.0, 456.0, platform_id="p1")   # dx=-33 左更近
        other_platform = SampleBox(600.0, 396.0, 660.0, 456.0, platform_id="p2")
        self.s.observe_frame(1.00, [], [left_near, other_platform, TARGET])
        self.assertTrue(self.s.on_d_key_down(1.02, target_platform_id="p1", direction="right", player_feet=FOOT))
        trial = self.s._active
        self.assertEqual(trial.direction, "right", "同平台且提示方向一侧有候选时优先该侧")
        self.assertEqual(trial.bucket, (3, 0), "选同方向最近目标，不选另一平台 dx=-33")
        self.assertEqual(trial.dx_px, 60.0)

    def test_hint_wrong_side_is_overridden_by_latest_same_platform_target_and_dy_sign_matters(self):
        # 只有右侧同平台目标，提示 left 也必须覆盖为 right
        self.assertTrue(self._open(t=1.02, direction="left"))
        self.assertEqual(self.s._active.direction, "right")
        self.s.reset()
        # 目标在头顶上方 dy<0 -> 独立负 iy 格；dx=-45 -> ix=2
        above = SampleBox(608.0, 306.0, 668.0, 366.0, platform_id="p1")  # cx638 dx=-45; y2=366 dy=-90
        self.s.observe_frame(2.00, [], [above])
        self.assertTrue(self.s.on_d_key_down(2.02, target_platform_id="p1", direction="right", player_feet=FOOT))
        trial = self.s._active
        self.assertEqual(trial.direction, "left")
        self.assertEqual(trial.bucket, (2, -5))
        self.assertEqual((trial.dx_px, trial.dy_px), (-45.0, -90.0))

    def test_one_d_press_one_sample_active_trial_blocks_overlapping_press(self):
        self.assertTrue(self._open(t=1.02))
        self.assertTrue(self.s.busy)
        self.s.observe_frame(1.06, [], [TARGET])
        self.assertFalse(self.s.on_d_key_down(1.10, target_platform_id="p1", direction="right", player_feet=FOOT),
                         "上一有效试验未结束时的另一次 D 按下不产生第二个样本")
        out = self.s.observe_frame(1.16, [BAR_NEAR_TARGET], [TARGET])
        self.assertEqual(len(out), 1)
        self.assertEqual(self.grid.total_attempts, 1)

    def test_no_fresh_frame_or_no_same_platform_target_returns_false(self):
        self.assertFalse(self.s.on_d_key_down(1.02, target_platform_id="p1", direction="right", player_feet=FOOT))
        self.assertEqual(self.grid.total_attempts, 0)
        other = SampleBox(713.0, 396.0, 773.0, 456.0, platform_id="p2")
        self.s.observe_frame(2.00, [], [other])
        self.assertFalse(self.s.on_d_key_down(2.02, target_platform_id="p1", direction="right", player_feet=FOOT))


class HpBarSamplingTargetGuardTests(unittest.TestCase):
    """main 的 D-down 采样目标必须同时通过 Attack 资格过滤与已授权方向，不能抓包络外/反向怪。"""

    def _box(self, dx: float) -> SampleBox:
        return SampleBox(FOOT[0] + dx - 30.0, FOOT[1] - 60.0, FOOT[0] + dx + 30.0, FOOT[1], platform_id="p1")

    def _sampler(self):
        g = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        return HpBarSampler(g, SamplingConfig(confirm_window_sec=0.50)), g

    def test_far_only_candidate_filtered_out_discards_press_no_trial_no_grid_write(self):
        s, g = self._sampler()
        far = self._box(300.0)
        s.observe_frame(1.00, [], [far])
        ok = s.on_d_key_down(1.02, target_platform_id="p1", direction="right", player_feet=FOOT,
                             target_filter=lambda dx, dy: abs(dx) <= 240.0 and abs(dy) <= 80.0, strict_direction=True)
        self.assertFalse(ok)
        self.assertFalse(s.busy)
        self.assertEqual(s.discarded[-1].reason, "no_eligible_target_in_attack_envelope")
        self.assertEqual(g.total_attempts, 0)

    def test_filtered_candidates_prefer_authorized_direction_even_if_opposite_side_is_nearer(self):
        s, g = self._sampler()
        far, near_right, left = self._box(300.0), self._box(180.0), self._box(-30.0)
        s.observe_frame(1.00, [], [far, left, near_right])
        ok = s.on_d_key_down(1.02, target_platform_id="p1", direction="right", player_feet=FOOT,
                             target_filter=lambda dx, dy: abs(dx) <= 240.0 and abs(dy) <= 80.0, strict_direction=True)
        self.assertTrue(ok)
        trial = s._active
        self.assertEqual((trial.direction, trial.dx_px, trial.dy_px, trial.bucket), ("right", 180.0, 0.0, (9, 0)))

    def test_strict_direction_without_same_side_eligible_target_discards_not_flip_left(self):
        s, g = self._sampler()
        left = self._box(-40.0)
        s.observe_frame(1.00, [], [left])
        ok = s.on_d_key_down(1.02, target_platform_id="p1", direction="right", player_feet=FOOT,
                             target_filter=lambda dx, dy: abs(dx) <= 240.0 and abs(dy) <= 80.0, strict_direction=True)
        self.assertFalse(ok)
        self.assertFalse(s.busy)
        self.assertEqual(s.discarded[-1].reason, "no_eligible_target_on_authorized_direction")
        self.assertEqual(g.total_attempts, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
