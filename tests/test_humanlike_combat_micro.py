# -*- coding: utf-8 -*-
"""非精准平地战斗微循环：实测重尾 Burst、负间隔交叉键重叠、短促位移及主循环接线约束（纯离线）。"""
from __future__ import annotations

import math
import random
import statistics as st
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig, KeyTimeline, MotionComposer  # noqa: E402
from humanlike_timing import BoundedBeta, BurstRhythm, BurstRhythmConfig  # noqa: E402
from keyboard_executor import timeline_to_events  # noqa: E402


class BurstRhythmTests(unittest.TestCase):
    def test_length_distribution_is_empirical_heavy_tail_not_capped_at_three(self):
        r = BurstRhythm(rng=random.Random(20261228))
        lens = [r.sample_length() for _ in range(40000)]
        self.assertTrue(1 <= min(lens) and max(lens) <= 41)
        self.assertGreaterEqual(max(lens), 30, "长连拍尾部必须保留")
        self.assertAlmostEqual(st.mean(lens), 3.13, delta=0.12)
        self.assertEqual(st.median(lens), 2)
        self.assertAlmostEqual(sum(1 <= x <= 3 for x in lens) / len(lens), 637 / 790, delta=0.015)
        self.assertGreater(len([x for x in lens if x > 3]) / len(lens), 0.185)
        for length in (1, 2, 3, 4):
            expected = {1: 339, 2: 133, 3: 165, 4: 47}[length] / 790
            self.assertAlmostEqual(lens.count(length) / len(lens), expected, delta=0.012)
        # 上限可配置：超过上限的尾并入上限，仍绝不产生 > 上限的值。
        capped = [r.sample_length(max_length=3) for _ in range(4000)]
        self.assertTrue(all(1 <= x <= 3 for x in capped))
        self.assertGreater(capped.count(3) / len(capped), 0.28)

    def test_timing_channels_match_measured_bounds_and_moments_without_global_rng(self):
        state_before = random.getstate()
        r = BurstRhythm(rng=random.Random(77), config=BurstRhythmConfig())
        cfg = r.config
        iv = [r.sample_onset_interval() for _ in range(30000)]
        self.assertTrue(cfg.onset_interval.lo - 1e-12 <= min(iv) and max(iv) <= cfg.onset_interval.hi + 1e-12)
        self.assertAlmostEqual(st.mean(iv), 0.1619, delta=0.0015)
        self.assertAlmostEqual(st.pstdev(iv), 0.0194, delta=0.0015)
        self.assertTrue(0.158 <= st.median(iv) <= 0.163)
        lead = [r.sample_move_lead() for _ in range(30000)]
        self.assertTrue(0.060 - 1e-12 <= min(lead) and max(lead) <= 0.400 + 1e-12)
        self.assertAlmostEqual(st.mean(lead), 0.179, delta=0.004)
        overlap = [r.sample_overlap() for _ in range(30000)]
        self.assertTrue(0.003 - 1e-12 <= min(overlap) and max(overlap) <= 0.110 + 1e-12)
        self.assertAlmostEqual(st.mean(overlap), 0.0396, delta=0.002)
        self.assertTrue(0.032 <= st.median(overlap) <= 0.041)
        post = [r.sample_micro_move_hold() for _ in range(30000)]
        self.assertTrue(0.220 - 1e-12 <= min(post) and max(post) <= 0.300 + 1e-12)
        self.assertAlmostEqual(st.mean(post), 0.264, delta=0.002)
        self.assertAlmostEqual(st.pstdev(post), 0.019, delta=0.003)
        rest = [r.sample_round_rest() for _ in range(30000)]
        self.assertTrue(0.300 - 1e-12 <= min(rest) and max(rest) <= 1.600 + 1e-12)
        self.assertGreater(st.pstdev(rest), 0.25)
        self.assertEqual(random.getstate(), state_before, "BurstRhythm 只用注入 RNG")

    def test_config_rejects_invalid_counts_probabilities_and_strength(self):
        bad = (
            {"length_counts": ()}, {"max_burst_length": 0}, {"length_counts": ((0, 3),)},
            {"length_counts": ((1, 0),)}, {"move_while_attack_probability": 1.2},
            {"micro_move_probability": -0.1}, {"min_same_key_gap_sec": 0.0},
            {"onset_interval": "not-beta"},
        )
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                BurstRhythmConfig(**kw)
        with self.assertRaises(ValueError):
            BurstRhythm(strength=1.5)
        with self.assertRaises(ValueError):
            BurstRhythm(rng=random.Random(0)).sample_length(max_length=0)


class CombatBurstTimelineTests(unittest.TestCase):
    def _comp(self, seed: int = 7) -> MotionComposer:
        return MotionComposer(HumanlikeConfig(), random.Random(seed))

    def test_precision_true_stays_single_tap_and_refuses_burst_or_overlap(self):
        comp = self._comp(1)
        cfg = comp.cfg
        plan = comp.plan_combat_burst(5.0, attack_key="d", direction=DIR_RIGHT, precision=True)
        self.assertEqual([(h.key, h.tag) for h in plan.holds], [("d", "burst_attack")])
        self.assertEqual(plan.holds[0].start, 5.0)
        self.assertTrue(cfg.attack_pulse_range_sec[0] - 1e-12 <= plan.holds[0].duration <= cfg.attack_pulse_range_sec[1] + 1e-12)
        for kw in ({"count": 2}, {"move_overlap": True}, {"micro_move": True}):
            with self.assertRaises(ValueError):
                comp.plan_combat_burst(5.0, attack_key="d", direction=DIR_RIGHT, precision=True, **kw)

    def test_stationary_burst_uses_measured_cadence_and_never_overlaps_same_key(self):
        comp = self._comp(11)
        cfg = comp.cfg
        plan = comp.plan_combat_burst(2.0, attack_key="d", direction=None, count=12, precision=False)
        taps = sorted((h for h in plan.holds if h.tag == "burst_attack"), key=lambda h: h.start)
        self.assertEqual(len(taps), 12)
        self.assertEqual({h.key for h in plan.holds}, {"d"}, "静止连拍不得凭空产生方向键")
        self.assertEqual(taps[0].start, 2.0)
        ibis = []
        for prev, cur in zip(taps, taps[1:]):
            self.assertGreaterEqual(cur.start - prev.end, 0.015 - 1e-12, "同一 D 键必须先松开再按下")
            ibi = cur.start - prev.start
            ibis.append(ibi)
            self.assertTrue(0.125 - 1e-12 <= ibi <= 0.260, ibi)   # 间隔下界125ms；保底松键只可能把极少数上推
        for h in taps:
            self.assertTrue(cfg.attack_pulse_range_sec[0] - 1e-12 <= h.duration <= cfg.attack_pulse_range_sec[1] + 1e-12)
        events, origin, duration = timeline_to_events(plan)
        self.assertEqual(origin, 2.0)
        self.assertEqual([e.key for e in events if e.down], ["d"] * 12)
        self.assertAlmostEqual(duration, max(h.end for h in taps) - 2.0, places=12)
        # 大样本的计划 IBI 中心贴近实测 160–162ms。
        many = [comp.plan_combat_burst(0.0, attack_key="d", direction=None, count=20, precision=False) for _ in range(1)]
        starts = sorted(h.start for h in many[0].holds)
        self.assertTrue(0.135 <= st.mean([b - a for a, b in zip(starts, starts[1:])]) <= 0.190)

    def test_move_while_attack_direction_already_held_then_released_before_attack_key(self):
        comp = self._comp(7)
        cfg = comp.cfg
        plan = comp.plan_combat_burst(10.0, attack_key="d", direction=DIR_RIGHT, count=4, precision=False,
                                      move_overlap=True, micro_move=False)
        self.assertFalse(plan.overlaps("right", "d") is False, "必须存在方向键先按住、D 在其间按下的真实重叠")
        taps = sorted((h for h in plan.holds if h.tag == "burst_attack"), key=lambda h: h.start)
        moves = [h for h in plan.holds if h.key == "right"]
        self.assertEqual(len(moves), 1)
        self.assertEqual(len(taps), 4)
        m = moves[0]
        self.assertEqual(m.start, 10.0)
        lead = taps[0].start - m.start
        self.assertTrue(cfg.attack_pulse_range_sec[0] > 0)
        self.assertTrue(comp.bursts.config.move_lead_before_attack.lo - 1e-12 <= lead <= comp.bursts.config.move_lead_before_attack.hi + 1e-12)
        self.assertLess(m.start, taps[0].start, "方向键先下，D 后下（正的下键顺序）")
        self.assertLess(taps[0].start, m.end, "D 按下时方向键已按住")
        # 方向键在其中一拍内先松，D 继续按到该拍结束：方向 up 早于该拍 D up，是交叉键重叠而非同刻同步。
        active_taps = [h for h in taps if h.start < m.end]
        last_active = active_taps[-1]
        self.assertLessEqual(m.end, last_active.end + 1e-12)
        self.assertLess(m.end, last_active.end - 1e-4)
        self.assertGreaterEqual(m.end - last_active.start, comp.bursts.config.overlap_duration.lo - 1e-12)
        self.assertLessEqual(m.end - last_active.start, comp.bursts.config.overlap_duration.hi + 1e-12)
        events, _origin, _duration = timeline_to_events(plan)
        right_down = next(e.offset for e in events if e.key == "right" and e.down)
        right_up = next(e.offset for e in events if e.key == "right" and not e.down)
        d_downs = [e.offset for e in events if e.key == "d" and e.down]
        d_ups = [e.offset for e in events if e.key == "d" and not e.down]
        self.assertLess(right_down, d_downs[0])
        self.assertLess(d_downs[0], right_up)
        idx = max(i for i, t in enumerate(d_downs) if t < right_up)
        self.assertLess(right_up, d_ups[idx], "方向键先松开，D 仍保持按下")

    def test_attack_to_move_rollover_is_true_negative_gap_and_micro_move_duration(self):
        cfg_burst = BurstRhythmConfig()
        checked = 0
        for seed in range(12):
            comp = self._comp(seed)
            plan = comp.plan_combat_burst(1.0, attack_key="d", direction=DIR_LEFT, count=1, precision=False,
                                          move_overlap=False, micro_move=True)
            taps = [h for h in plan.holds if h.tag == "burst_attack"]
            micro = [h for h in plan.holds if h.tag == "burst_micro_move"]
            self.assertEqual((len(taps), len(micro)), (1, 1))
            d, m = taps[0], micro[0]
            self.assertEqual(d.start, 1.0)
            self.assertEqual(m.key, "left")
            self.assertLess(m.start, d.end, "下一键(left down)必须早于上一键(D up)：负间隔重叠")
            self.assertGreaterEqual(d.start, 1.0)
            self.assertLessEqual(d.end - m.start, cfg_burst.overlap_duration.hi + 1e-12)
            self.assertGreaterEqual(d.end - m.start, cfg_burst.overlap_duration.lo - 1e-12)
            post = m.end - d.end
            self.assertTrue(cfg_burst.micro_move_hold.lo - 1e-12 <= post <= cfg_burst.micro_move_hold.hi + 1e-12,
                            f"D 松开后纯位移 {post*1000:.1f}ms 必须在实测 220–300ms 内")
            events, origin, duration = timeline_to_events(plan)
            self.assertEqual(origin, 1.0)
            downs = [(e.offset, e.key) for e in events if e.down]
            ups = [(e.offset, e.key) for e in events if not e.down]
            self.assertEqual([k for _, k in downs], ["d", "left"])
            d_down = downs[0][0]; d_up = next(t for t, k in ups if k == "d"); left_down = downs[1][0]; left_up = next(t for t, k in ups if k == "left")
            self.assertTrue(d_down <= left_down < d_up < left_up)
            gap_prev_up_to_next_down = left_down - d_up
            self.assertLess(gap_prev_up_to_next_down, 0.0)
            self.assertAlmostEqual(-gap_prev_up_to_next_down, d.end - m.start, places=12)
            checked += 1
        self.assertEqual(checked, 12)

    def test_moving_burst_with_micro_extends_single_direction_hold_instead_of_double_down(self):
        # 构造首拍即方向覆盖全部拍且同时触发微移：同一方向键只能一段 Hold，延到 D 松开之后。
        found = False
        for seed in range(200):
            comp = self._comp(seed)
            plan = comp.plan_combat_burst(0.0, attack_key="d", direction=DIR_RIGHT, count=1, precision=False,
                                          move_overlap=True, micro_move=True)
            right = plan.spans("right")
            self.assertEqual(len(right), 1, "同一方向键不得重叠成两个 down")
            last_d_end = max(h.end for h in plan.holds if h.tag == "burst_attack")
            self.assertGreater(right[0].end, last_d_end, "微移时方向键必须继续按住到 D 松开之后")
            post = right[0].end - last_d_end
            self.assertTrue(comp.bursts.config.micro_move_hold.lo - 1e-12 <= post <= comp.bursts.config.micro_move_hold.hi + 1e-12)
            found = True
        self.assertTrue(found)

    def test_auto_probabilities_mirror_data_and_forced_parameters_validate(self):
        comp = self._comp(123)
        n = 12000
        moved = micro = 0
        for _ in range(n):
            plan = comp.plan_combat_burst(0.0, attack_key="d", direction=DIR_RIGHT, precision=False)
            holds = plan.holds
            if any(h.tag == "burst_move_while_attack" for h in holds):
                moved += 1
            last_d_end = max(h.end for h in holds if h.tag == "burst_attack")
            if any(h.key == "right" and h.end > last_d_end + 1e-9 for h in holds):
                micro += 1
            for h in holds:
                self.assertGreater(h.end, h.start)
                self.assertEqual(math.isfinite(h.start) and math.isfinite(h.end), True)
        self.assertAlmostEqual(moved / n, 0.713, delta=0.03)
        self.assertAlmostEqual(micro / n, 0.024, delta=0.012)
        c2 = self._comp(5)
        for kw in ({"attack_key": ""}, {"attack_key": "right", "direction": DIR_RIGHT, "move_overlap": True},
                   {"attack_key": "d", "count": 0, "precision": False}, {"attack_key": "d", "count": True, "precision": False},
                   {"attack_key": "d", "move_overlap": True, "direction": None, "precision": False},
                   {"attack_key": "d", "micro_move": True, "direction": None, "precision": False},
                   {"attack_key": "d", "direction": "up", "precision": False},
                   {"attack_key": "d", "move_overlap": "yes", "precision": False}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                c2.plan_combat_burst(0.0, **kw)

    def test_large_sample_onset_interval_and_duration_match_human_anchors(self):
        comp = self._comp(2026)
        # 单 burst 内相邻 D onset 的实测锚点：中位160.1、均值161.9、SD19.4。
        # 由于脉冲(计划45–155ms)偶尔接近随机间隔下界，保底松键会把极少数间隔推高，统计仍应贴近。
        starts = []; durs = []
        for _ in range(4000):
            plan = comp.plan_combat_burst(0.0, attack_key="d", direction=None, count=4, precision=False)
            taps = sorted((h for h in plan.holds if h.tag == "burst_attack"), key=lambda h: h.start)
            starts.extend(b.start - a.start for a, b in zip(taps, taps[1:]))
            durs.extend(h.duration for h in taps)
        self.assertTrue(0.155 <= st.median(starts) <= 0.166, st.median(starts))
        self.assertTrue(0.158 <= st.mean(starts) <= 0.172, st.mean(starts))
        self.assertTrue(0.017 <= st.pstdev(starts) <= 0.025, st.pstdev(starts))
        self.assertTrue(0.085 <= st.mean(durs) <= 0.094, st.mean(durs))
        self.assertTrue(0.016 <= st.pstdev(durs) <= 0.021, st.pstdev(durs))

    def test_main_wires_burst_only_on_flat_real_ground_and_suppresses_hp_sampling(self):
        src = (SCRIPTS / "main.py").read_text(encoding="utf-8")
        self.assertIn("composer.plan_combat_burst(0.0, attack_key=active_binding.key, direction=hint, precision=False)", src)
        self.assertIn("burst_state[\"sampling_suppressed\"] = True", src)
        self.assertIn("if burst_state[\"sampling_suppressed\"]:", src)
        self.assertIn("burst_state[\"sampling_suppressed\"] = False", src)
        self.assertIn("ex.grounded_real_platform_id(world_now) is None", src)
        self.assertIn("str(plat.id) == TEMP_PLATFORM_ID", src)
        self.assertIn("ex.macro_active or ex.on_rope", src)
        self.assertIn("HUMANLIKE_BURST_FLAT_Y_TOL", src)
        self.assertIn("executor.play_async(plan, cancel_event=ev)", src)
        self.assertIn("本轮不写单刀命中采样", src)
        # 精准单刀路径必须仍在 else 分支里保留 play_attack_async / AttackRhythm，不因新增分支丢失。
        self.assertIn("executor.play_attack_async(attack_key=active_binding.key", src)
        self.assertIn("attack_rhythm.on_attack_started(now)", src)


if __name__ == "__main__":
    unittest.main()
