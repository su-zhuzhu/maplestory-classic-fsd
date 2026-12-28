# -*- coding: utf-8 -*-
"""名字牌丢失脱困离线回归：整轮同向随机动作串、五种原子动作KeyTimeline、低频节拍、配置校验与main接线。不抓屏/不发真实键。"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import math
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import config as root_cfg  # noqa: E402
from anchor_recovery import (  # noqa: E402
    ACTIONS, BIAS_LEFT, BIAS_RIGHT, BIASES, DOWN_JUMP, LEFT_JUMP, LEFT_MOVE, RIGHT_JUMP, RIGHT_MOVE,
    AnchorRecoveryConfig, AnchorRecoveryPlanner, RecoveryAttempt,
)
from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig, MotionComposer  # noqa: E402


def make_planner(seed: int = 7, *, strength: float = 1.0, cfg: AnchorRecoveryConfig | None = None):
    hcfg = HumanlikeConfig(humanize_strength=strength)
    rng = random.Random(seed)
    composer = MotionComposer(hcfg, rng)
    planner = AnchorRecoveryPlanner(composer, hcfg, cfg, rng=rng)
    return planner, composer, hcfg, rng


def collect_round(planner: AnchorRecoveryPlanner, *, max_calls: int = 10) -> list[RecoveryAttempt]:
    out: list[RecoveryAttempt] = []
    for _ in range(max_calls):
        out.append(planner.next_attempt())
        if out[-1].round_end:
            break
    return out


class AnchorRecoveryRoundPolicyTests(unittest.TestCase):
    def test_each_round_is_six_same_bias_actions_with_move_and_jump_guaranteed_and_no_opposite(self):
        patterns: set[tuple[str, str]] = set()
        seen_bias = set()
        down_counts = []
        for seed in range(100):
            planner, _c, _h, _r = make_planner(seed)
            first = collect_round(planner)
            second = collect_round(planner)
            for rnd in (first, second):
                self.assertEqual(len(rnd), 6)
                self.assertEqual([a.index for a in rnd], [1, 2, 3, 4, 5, 6])
                self.assertEqual(len({a.round_no for a in rnd}), 1)
                bias = rnd[0].bias
                self.assertIn(bias, BIASES)
                self.assertEqual(len({a.bias for a in rnd}), 1)
                planned = rnd[0].planned_round_actions
                self.assertEqual(len(planned), 6)
                self.assertTrue(all(a.planned_round_actions == planned for a in rnd))
                self.assertEqual(tuple(a.action for a in rnd), planned)
                if bias == BIAS_LEFT:
                    allowed = {LEFT_MOVE, LEFT_JUMP, DOWN_JUMP}
                    forbidden = {RIGHT_MOVE, RIGHT_JUMP}
                    self.assertIn(LEFT_MOVE, planned)
                    self.assertIn(LEFT_JUMP, planned)
                else:
                    allowed = {RIGHT_MOVE, RIGHT_JUMP, DOWN_JUMP}
                    forbidden = {LEFT_MOVE, LEFT_JUMP}
                    self.assertIn(RIGHT_MOVE, planned)
                    self.assertIn(RIGHT_JUMP, planned)
                self.assertTrue(set(planned) <= allowed, planned)
                self.assertFalse(set(planned) & forbidden, planned)
                self.assertGreaterEqual(planned.count(DOWN_JUMP), 0)
                self.assertLessEqual(planned.count(DOWN_JUMP), 4)
                self.assertTrue(set(planned) <= set(ACTIONS))
                seen_bias.add(bias)
                down_counts.append(planned.count(DOWN_JUMP))
            self.assertEqual(first[0].round_no, 1)
            self.assertEqual(second[0].round_no, 2)
            patterns.add((first[0].bias, second[0].bias))
        self.assertEqual(seen_bias, {BIAS_LEFT, BIAS_RIGHT})
        # 下一轮独立重随机：四种跨轮组合都应出现，绝非固定交替。
        self.assertEqual(patterns, {("left", "left"), ("left", "right"), ("right", "left"), ("right", "right")})
        self.assertIn(0, down_counts, "纯下跳是可选随机动作，某些轮可以没有")
        self.assertGreater(max(down_counts), 0)

    def test_action_strings_vary_between_seeds_and_same_action_may_repeat(self):
        sequences = set()
        had_repeat = False
        for seed in range(30):
            planner, _c, _h, _r = make_planner(seed)
            planned = collect_round(planner)[0].planned_round_actions
            sequences.add(planned)
            if any(planned[i] == planned[i + 1] for i in range(len(planned) - 1)):
                had_repeat = True
        self.assertGreater(len(sequences), 10, "不能是固定模板")
        self.assertTrue(had_repeat, "允许同一动作连续重复，不人为交替")

    def test_optional_forced_bias_only_for_calibration_and_normal_calls_stay_random(self):
        planner, _c, _h, _r = make_planner(9)
        first = planner.next_attempt(force_bias="left")
        self.assertEqual(first.bias, "left")
        rest = [planner.next_attempt() for _ in range(5)]
        self.assertTrue(all(x.bias == "left" for x in [first] + rest))
        # 强制参数只在开新轮时生效；轮内后续调用即使不传也保持该轮同向。
        right_round = [planner.next_attempt(force_bias="right") for _ in range(6)]
        self.assertTrue(all(x.bias == "right" for x in right_round))
        with self.assertRaises(ValueError):
            planner.next_attempt(force_bias="up")

    def test_deterministic_with_injected_rng_and_reset_clears_round_state(self):
        a, _ca, _ha, _ra = make_planner(123)
        b, _cb, _hb, _rb = make_planner(123)
        ra = collect_round(a)
        rb = collect_round(b)
        self.assertEqual([(x.bias, x.action, x.planned_round_actions, round(x.duration_sec, 9), round(x.quiet_after_sec, 9)) for x in ra],
                         [(x.bias, x.action, x.planned_round_actions, round(x.duration_sec, 9), round(x.quiet_after_sec, 9)) for x in rb])
        self.assertEqual(a.round_no, 1)
        self.assertEqual(a.remaining_actions, ())
        a.next_attempt()
        self.assertEqual(a.round_no, 2)
        self.assertGreaterEqual(len(a.remaining_actions), 0)
        a.reset()
        self.assertEqual((a.round_no, a.bias, a.planned_actions, a.remaining_actions), (0, None, (), ()))
        a.reset()   # 幂等
        fresh = a.next_attempt()
        self.assertEqual((fresh.round_no, fresh.index), (1, 1))
        self.assertEqual(len(fresh.planned_round_actions), 6)


class AnchorRecoveryTimelineTests(unittest.TestCase):
    def _samples(self, strength: float = 1.0, seeds: range = range(30)):
        samples = []
        for seed in seeds:
            planner, _c, hcfg, _r = make_planner(seed, strength=strength)
            for _ in range(18):          # 三轮覆盖重复动作与轮末
                samples.append((planner.next_attempt(), hcfg))
        return samples

    def test_only_five_action_names_and_all_three_action_families_are_exercised(self):
        self.assertEqual(set(ACTIONS), {LEFT_MOVE, RIGHT_MOVE, LEFT_JUMP, RIGHT_JUMP, DOWN_JUMP})
        self.assertFalse(any("up" in a or "climb" in a or "down_left" in a or "down_right" in a for a in ACTIONS))
        counts = Counter(a.action for a, _h in self._samples())
        self.assertEqual(set(counts), set(ACTIONS))
        self.assertTrue(all(n > 3 for n in counts.values()), counts)

    def test_move_is_single_direction_key_random_duration_in_range(self):
        durations = {BIAS_LEFT: [], BIAS_RIGHT: []}
        for attempt, hcfg in self._samples(strength=1.0):
            if attempt.action not in (LEFT_MOVE, RIGHT_MOVE):
                continue
            tl = attempt.timeline
            expected_key = hcfg.key_left if attempt.action == LEFT_MOVE else hcfg.key_right
            self.assertEqual([h.key for h in tl.holds], [expected_key])
            hold = tl.holds[0]
            self.assertEqual((hold.start, hold.end, hold.tag), (0.0, attempt.duration_sec, "anchor_recovery_move"))
            self.assertGreaterEqual(attempt.duration_sec, 0.24 - 1e-12)
            self.assertLessEqual(attempt.duration_sec, 0.55 + 1e-12)
            self.assertEqual((tl.takeoff_time, tl.landing_time), (None, None))
            self.assertAlmostEqual(attempt.duration_sec, hold.end, places=12)
            durations[attempt.bias].append(attempt.duration_sec)
        for side, vals in durations.items():
            self.assertGreater(len(vals), 5)
            self.assertGreater(max(vals) - min(vals), 0.08, f"{side}移动时长应随机而不是固定160ms窄抖动")
            self.assertTrue(all(0.24 - 1e-12 <= v <= 0.55 + 1e-12 for v in vals))

    def test_diagonal_jump_is_direction_plus_space_only_with_direction_covering_airborne(self):
        for attempt, hcfg in self._samples(strength=1.0):
            if attempt.action not in (LEFT_JUMP, RIGHT_JUMP):
                continue
            dir_key = hcfg.key_left if attempt.action == LEFT_JUMP else hcfg.key_right
            tv = [h for h in attempt.timeline.holds if h.key == hcfg.key_jump]
            dv = [h for h in attempt.timeline.holds if h.key == dir_key]
            self.assertEqual(set(h.key for h in attempt.timeline.holds), {dir_key, hcfg.key_jump})
            self.assertNotIn("up", {h.key for h in attempt.timeline.holds})
            self.assertNotIn("down", {h.key for h in attempt.timeline.holds})
            self.assertEqual(len(tv), 1)
            self.assertEqual(len(dv), 1)
            direction_hold, jump_tap = dv[0], tv[0]
            self.assertEqual(direction_hold.start, 0.0)
            self.assertEqual(direction_hold.tag, "run_jump_direction")
            self.assertAlmostEqual(direction_hold.end, attempt.duration_sec, places=12)
            self.assertAlmostEqual(attempt.duration_sec, max(h.end for h in attempt.timeline.holds), places=12)
            self.assertGreater(jump_tap.start, direction_hold.start, "先按住方向再点Space")
            self.assertGreaterEqual(jump_tap.start, attempt.timeline.takeoff_time - 1e-12)
            self.assertLessEqual(jump_tap.end, direction_hold.end + 1e-12, "Space完整落在持续按方向/滞空区间内")
            self.assertGreater(jump_tap.end, jump_tap.start)
            self.assertIn(jump_tap.tag, ("jump_tap", "jump_tap_while_up_held"))
            self.assertGreater(direction_hold.end, 0.45, "方向键应覆盖起跳与滞空，不是只点一下")
            self.assertEqual(attempt.timeline.holds, sorted(attempt.timeline.holds, key=lambda h: (h.start, h.end)))

    def test_pure_down_jump_is_down_plus_space_only_and_space_contained_in_down_hold(self):
        checked = 0
        for strength in (1.0, 0.0):
            for attempt, hcfg in self._samples(strength=strength, seeds=range(15)):
                if attempt.action != DOWN_JUMP:
                    continue
                checked += 1
                keys = {h.key for h in attempt.timeline.holds}
                self.assertEqual(keys, {"down", hcfg.key_jump})
                self.assertNotIn(hcfg.key_left, keys)
                self.assertNotIn(hcfg.key_right, keys)
                self.assertNotIn("up", keys)
                down = [h for h in attempt.timeline.holds if h.key == "down"]
                taps = [h for h in attempt.timeline.holds if h.key == hcfg.key_jump]
                self.assertEqual((len(down), len(taps)), (1, 1))
                self.assertEqual((down[0].start, down[0].tag), (0.0, "anchor_recovery_down_hold"))
                self.assertAlmostEqual(down[0].end, attempt.duration_sec, places=12)
                self.assertEqual(taps[0].tag, "anchor_recovery_down_jump_tap")
                self.assertGreaterEqual(taps[0].start, 0.0)
                self.assertGreater(taps[0].end, taps[0].start)
                self.assertLessEqual(taps[0].end, down[0].end + 1e-12, "Space必须完整包含在Down长按里")
                # 新标定：down 按住是短主成分(0.15–0.47s,83%)+长尾成分(0.49–1.55s,17%)的混合。
                lo, hi = hcfg.down_hold_range_sec
                self.assertGreaterEqual(down[0].end, float(lo) - 1e-9)
                if strength > 0:
                    self.assertLessEqual(down[0].end, float(hcfg.down_hold_long_range_sec[1]) + 1e-9)
                else:
                    self.assertLessEqual(down[0].end, float(hi) + 1e-9)
                # down 已按住时叠的 space 用更短的 down_jump_tap；strength=0 旧分支仍用整体 jump_tap。
                jlo, jhi = hcfg.down_jump_tap_range_sec if strength > 0 else (0.0, 1.0)
                self.assertGreater(taps[0].end - taps[0].start, 0.0)
                if strength > 0:
                    self.assertGreaterEqual(taps[0].end - taps[0].start, float(jlo) - 1e-9)
                    self.assertLessEqual(taps[0].end - taps[0].start, float(jhi) + 1e-9)
        self.assertGreater(checked, 10)

    def test_timeline_bounds_duration_and_pacing_keep_low_frequency_six_then_cooldown(self):
        planner, _c, _h, _r = make_planner(42)
        cfg = planner.cfg
        quiet_first5 = []
        t = float(cfg.initial_passive_sec)
        rounds_seen = []
        for global_i in range(18):
            attempt = planner.next_attempt()
            self.assertTrue(all(h.end > h.start >= 0.0 for h in attempt.timeline.holds))
            self.assertAlmostEqual(attempt.duration_sec, max(h.end for h in attempt.timeline.holds), places=12)
            self.assertGreater(attempt.duration_sec, 0.0)
            if attempt.index < cfg.round_attempts:
                self.assertFalse(attempt.round_end)
                self.assertGreaterEqual(attempt.quiet_after_sec, cfg.gap_min_sec - 1e-12)
                self.assertLessEqual(attempt.quiet_after_sec, cfg.gap_max_sec + 1e-12)
                quiet_first5.append(attempt.quiet_after_sec)
            else:
                self.assertTrue(attempt.round_end)
                self.assertEqual(attempt.quiet_after_sec, cfg.cooldown_sec)
                self.assertEqual((attempt.round_no, attempt.index), (len(rounds_seen) + 1, cfg.round_attempts))
                rounds_seen.append((attempt.round_no, attempt.bias, t))
            t = t + attempt.duration_sec + attempt.quiet_after_sec
        self.assertEqual(len(rounds_seen), 3)
        self.assertGreater(max(quiet_first5) - min(quiet_first5), 0.02, "轮内静默也应随机")
        # 相邻两轮首动作之间的时间 = 第6动作时长 + 8s冷却 + 下一轮动作自己的时长差；6次各动作不相交。
        self.assertEqual([x[0] for x in rounds_seen], [1, 2, 3])
        for (_, _b1, _t1), (_, _b2, t2) in zip(rounds_seen, rounds_seen[1:]):
            self.assertGreater(t2 - _t1, cfg.cooldown_sec + 6 * 0.1, "轮间必须经过长静默8s，不能提前发下一轮")
        self.assertEqual(cfg.round_attempts, 6)


class AnchorRecoveryConfigTests(unittest.TestCase):
    def test_defaults_and_root_config_are_centralized(self):
        c = AnchorRecoveryConfig()
        self.assertEqual((c.initial_passive_sec, c.round_attempts, c.gap_min_sec, c.gap_max_sec,
                          c.cooldown_sec, c.move_hold_min_sec, c.move_hold_max_sec),
                         (0.8, 6, 0.8, 1.2, 8.0, 0.24, 0.55))
        self.assertEqual(root_cfg.ANCHOR_RECOVERY_INITIAL_PASSIVE_SEC, c.initial_passive_sec)
        self.assertEqual(root_cfg.ANCHOR_RECOVERY_ROUND_ATTEMPTS, c.round_attempts)
        self.assertEqual(root_cfg.ANCHOR_RECOVERY_GAP_MIN_SEC, c.gap_min_sec)
        self.assertEqual(root_cfg.ANCHOR_RECOVERY_GAP_MAX_SEC, c.gap_max_sec)
        self.assertEqual(root_cfg.ANCHOR_RECOVERY_COOLDOWN_SEC, c.cooldown_sec)
        self.assertEqual(root_cfg.ANCHOR_RECOVERY_MOVE_HOLD_MIN_SEC, c.move_hold_min_sec)
        self.assertEqual(root_cfg.ANCHOR_RECOVERY_MOVE_HOLD_MAX_SEC, c.move_hold_max_sec)

    def test_invalid_config_rejected(self):
        bads = [
            {"round_attempts": 1}, {"round_attempts": 0}, {"round_attempts": True}, {"round_attempts": 6.0},
            {"initial_passive_sec": -0.1}, {"initial_passive_sec": float("nan")},
            {"gap_min_sec": 0.0}, {"gap_min_sec": 1.5, "gap_max_sec": 1.0}, {"gap_max_sec": float("inf")},
            {"cooldown_sec": 0.0}, {"cooldown_sec": float("nan")},
            {"move_hold_min_sec": 0.0}, {"move_hold_min_sec": 0.6, "move_hold_max_sec": 0.5},
            {"move_hold_max_sec": float("inf")}, {"move_hold_min_sec": True},
        ]
        for kw in bads:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                AnchorRecoveryConfig(**kw)
        self.assertEqual(AnchorRecoveryConfig(round_attempts=2).round_attempts, 2)
        self.assertEqual(AnchorRecoveryConfig(initial_passive_sec=0.0).initial_passive_sec, 0.0)


class MainRecoveryWiringSourceTests(unittest.TestCase):
    def test_main_uses_random_same_round_planner_and_removes_fixed_alternation(self):
        src = (ROOT / "scripts" / "main.py").read_text(encoding="utf-8")
        self.assertIn("from anchor_recovery import AnchorRecoveryConfig, AnchorRecoveryPlanner", src)
        self.assertIn("recovery_cfg = AnchorRecoveryConfig(", src)
        self.assertIn("recovery_planner = AnchorRecoveryPlanner(composer, hcfg, recovery_cfg)", src)
        self.assertIn("attempt = recovery_planner.next_attempt()", src)
        self.assertIn("job_future = executor.play_async(attempt.timeline)", src)
        self.assertGreaterEqual(src.count("recovery_planner.reset()"), 2, "恢复与重新丢失都要清空轮次状态")
        self.assertIn("ANCHOR_RECOVER_ROUND round={attempt.round_no}", src)
        self.assertIn("action={attempt.action} duration_ms=", src)
        self.assertIn("anchor_recovery_next_at = now + float(attempt.duration_sec) + float(attempt.quiet_after_sec)", src)
        self.assertIn("本轮完成 -> 随后停发按键长静默", src)
        # 旧的固定左右交替/160ms轻推路径必须移除，避免与新逻辑并存。
        for old in ("anchor_recovery_dir", "anchor_recovery_round_attempts", "_plan_move(", "MOVE_PULSE_SEC",
                    "ANCHOR_RECOVERY_MAX_CONSECUTIVE", "低频轻推 {direction}"):
            self.assertNotIn(old, src, old)
        self.assertNotIn("ANCHOR_RECOVERY_PULSE_SEC", src)
        for name in ("INITIAL_PASSIVE_SEC", "ROUND_ATTEMPTS", "GAP_MIN_SEC", "GAP_MAX_SEC", "COOLDOWN_SEC",
                     "MOVE_HOLD_MIN_SEC", "MOVE_HOLD_MAX_SEC"):
            self.assertIn(f"cfg.ANCHOR_RECOVERY_{name}", src)


if __name__ == "__main__":
    unittest.main()
