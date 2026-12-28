# -*- coding: utf-8 -*-
"""有界拟人化时序离线验证：分布边界/形状、组合键错开、D 节拍去聚类、抓绳脉冲/停顿软化与 strength=0 回滚。"""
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

from humanlike_control import DIR_LEFT, DIR_RIGHT, GaussianJitter, HumanlikeConfig, KeyTimeline, MotionComposer  # noqa: E402
from humanlike_timing import (  # noqa: E402
    AttackRhythm, AttackRhythmConfig, BoundedBeta, BoundedBetaMixture, BurstRhythm, BurstRhythmConfig, MotorTimingModel, TimingProfile, stagger_simultaneous_onsets,
)
from keyboard_executor import timeline_to_events  # noqa: E402
from navigator import NavigatorConfig  # noqa: E402
from navigator.execution import NavigationExecutor  # noqa: E402
from navigator.rope_launch import RopePulsePlanner  # noqa: E402


def _down_gaps_sec(timeline: KeyTimeline) -> list[float]:
    events, _origin, _duration = timeline_to_events(timeline)
    downs = [e.offset for e in events if e.down]
    return [b - a for a, b in zip(downs, downs[1:])]


def _dummy_executor(hcfg: HumanlikeConfig, seed: int) -> NavigationExecutor:
    ex = object.__new__(NavigationExecutor)        # 只调用纯时间线构造函数，不触发导航状态/地图
    ex.hcfg = hcfg
    ex.cfg = NavigatorConfig()
    ex.rng = random.Random(seed)
    ex.composer = MotionComposer(hcfg, ex.rng)
    return ex


class BoundedDistributionTests(unittest.TestCase):
    def test_real_data_calibrated_defaults_fit_measured_anchors_and_keep_bounds(self):
        """默认锚点来自 data/v2/sessions 真人按键重标定；计划值比钩子实测低约10ms松键余量。"""
        cfg = HumanlikeConfig()
        self.assertEqual(float(cfg.humanize_strength), 1.0)
        # 旧字段保留原值做兼容/strength=0 回滚。
        self.assertEqual((cfg.attack_pulse_sec, cfg.jump_tap_sec, cfg.attack_interval_sec), (0.06, 0.08, 0.42))
        self.assertEqual(cfg.attack_pulse_range_sec, (0.045, 0.155))
        self.assertEqual(cfg.attack_pulse_shape, (3.24, 4.94))
        self.assertEqual(cfg.jump_tap_range_sec, (0.075, 0.255))
        self.assertEqual(cfg.down_jump_tap_range_sec, (0.070, 0.165))
        self.assertEqual(cfg.down_hold_range_sec, (0.150, 0.470))
        self.assertEqual(cfg.down_hold_long_range_sec, (0.490, 1.550))
        self.assertEqual(cfg.down_hold_long_probability, 0.17)
        self.assertEqual(cfg.chord_stagger_sec, (0.010, 0.035))     # 仍只为机器人同刻去同步，不冒充实测负间隔
        m = MotorTimingModel(rng=random.Random(12345))
        d = [m.sample_attack_pulse() for _ in range(30000)]
        sp = [m.sample_jump_tap() for _ in range(30000)]
        dj = [m.sample_down_jump_tap() for _ in range(30000)]
        dh = [m.sample_down_hold() for _ in range(30000)]
        for values, (lo, hi) in ((d, cfg.attack_pulse_range_sec), (sp, cfg.jump_tap_range_sec),
                                 (dj, cfg.down_jump_tap_range_sec)):
            self.assertGreaterEqual(min(values), lo - 1e-12)
            self.assertLessEqual(max(values), hi + 1e-12)
            self.assertLess(min(values), lo + (hi - lo) * 0.15)
            self.assertGreater(max(values), hi - (hi - lo) * 0.15)
            self.assertFalse(all(math.isclose(v, values[0], abs_tol=1e-9) for v in values))
        # D 点按：实测均值98.4/SD20.3；计划端均值≈88.6、SD≈18ms，CV≈0.20（旧SD仅10ms）。
        self.assertTrue(0.085 <= st.mean(d) <= 0.092, st.mean(d))
        self.assertTrue(0.083 <= st.median(d) <= 0.092, st.median(d))
        self.assertGreater(st.pstdev(d), 0.016, "离散度应接近真人，不再退化成±几毫秒窄带")
        self.assertGreater(st.pstdev(d) / st.mean(d), 0.17)
        # space 普通点按：实测均值150.4/SD33.3；计划端均值≈141、中位≈138、CV≈0.235（旧均值172偏慢）。
        self.assertTrue(0.137 <= st.mean(sp) <= 0.145, st.mean(sp))
        self.assertTrue(0.133 <= st.median(sp) <= 0.143, st.median(sp))
        self.assertGreater(st.pstdev(sp), 0.028)
        self.assertLess(min(sp), 0.085)
        self.assertGreater(max(sp), 0.240)
        # down+space 的跳按更短：实测均值123.5/SD19.6；计划均值≈113.6。
        self.assertTrue(0.109 <= st.mean(dj) <= 0.118, st.mean(dj))
        self.assertTrue(0.016 <= st.pstdev(dj) <= 0.023)
        self.assertLess(max(dj), 0.169)
        # down 按住：混合分布整体均值≈388ms、SD≈231ms、CV≈0.60,两个成分都真实出现。
        self.assertTrue(0.375 <= st.mean(dh) <= 0.402, st.mean(dh))
        self.assertTrue(0.300 <= st.median(dh) <= 0.340, st.median(dh))
        self.assertGreater(st.pstdev(dh), 0.210)
        self.assertGreater(st.pstdev(dh) / st.mean(dh), 0.54)
        short = [v for v in dh if cfg.down_hold_range_sec[0] <= v <= cfg.down_hold_range_sec[1]]
        long = [v for v in dh if cfg.down_hold_long_range_sec[0] <= v <= cfg.down_hold_long_range_sec[1]]
        self.assertEqual(len(short) + len(long), len(dh), "每个样本必须落在两个成分之一")
        self.assertAlmostEqual(len(long) / len(dh), cfg.down_hold_long_probability, delta=0.012)
        self.assertGreater(max(long), 1.40)
        # 不是全区间均匀分布：D靠近中位的密度明显高于两端边缘带。
        lo, hi = cfg.attack_pulse_range_sec
        central = sum(lo + (hi - lo) * 0.30 <= v <= lo + (hi - lo) * 0.70 for v in d) / len(d)
        edge = sum(v <= lo + (hi - lo) * 0.10 or v >= hi - (hi - lo) * 0.10 for v in d) / len(d)
        self.assertGreater(central, edge * 2.0)

    def test_mixture_and_distribution_validation_rejects_invalid_components(self):
        beta = BoundedBeta(0.1, 0.2, 1.5, 2.0)
        with self.assertRaises(ValueError):
            BoundedBetaMixture(())
        with self.assertRaises(ValueError):
            BoundedBetaMixture(((0.0, beta),))
        with self.assertRaises(ValueError):
            BoundedBetaMixture(((-1.0, beta),))
        with self.assertRaises(ValueError):
            BoundedBetaMixture(((float("nan"), beta),))
        with self.assertRaises(ValueError):
            BoundedBetaMixture(((1.0, "not-a-beta"),))
        mix = BoundedBetaMixture(((2.0, BoundedBeta(0.1, 0.2, 2.0, 2.0)), (1.0, BoundedBeta(0.5, 0.8, 2.0, 2.0))))
        self.assertAlmostEqual(sum(w for w, _ in mix.components), 1.0)
        self.assertEqual((mix.lo, mix.hi), (0.1, 0.8))
        rng = random.Random(7)
        vals = [mix.sample(rng) for _ in range(5000)]
        self.assertTrue(all(0.1 <= v <= 0.8 for v in vals))
        self.assertTrue(any(v <= 0.2 for v in vals) and any(v >= 0.5 for v in vals))

    def test_injected_rng_is_reproducible_bounded_and_does_not_touch_global_random(self):
        state_before = random.getstate()
        a = MotorTimingModel(rng=random.Random(99))
        b = MotorTimingModel(rng=random.Random(99))
        c = MotorTimingModel(rng=random.Random(100))
        seq_a = [a.sample("attack_pulse") for _ in range(20)] + [a.sample("jump_tap") for _ in range(20)] + [a.sample("chord_stagger") for _ in range(20)]
        seq_b = [b.sample("attack_pulse") for _ in range(20)] + [b.sample("jump_tap") for _ in range(20)] + [b.sample("chord_stagger") for _ in range(20)]
        seq_c = [c.sample("attack_pulse") for _ in range(20)] + [c.sample("jump_tap") for _ in range(20)] + [c.sample("chord_stagger") for _ in range(20)]
        self.assertEqual(seq_a, seq_b)
        self.assertNotEqual(seq_a, seq_c)
        self.assertEqual(random.getstate(), state_before, "模型只用注入RNG，不读写全局随机")
        profile = TimingProfile()
        for seed in range(50):
            m = MotorTimingModel(profile=profile, rng=random.Random(seed))
            for _ in range(500):
                x = m.sample("attack_pulse"); y = m.sample("jump_tap"); z = m.sample("chord_stagger"); w = m.sample("down_hold")
                self.assertTrue(profile.attack_pulse.lo <= x <= profile.attack_pulse.hi)
                self.assertTrue(profile.jump_tap.lo <= y <= profile.jump_tap.hi)
                self.assertTrue(profile.down_hold.lo <= w <= profile.down_hold.hi)
                self.assertTrue(profile.chord_stagger.lo <= z <= profile.chord_stagger.hi)
                self.assertTrue(-1.0 <= m._tempo["attack_pulse"] <= 1.0)

    def test_config_validation_rejects_invalid_ranges_shapes_and_strength(self):
        bad = (
            {"attack_pulse_range_sec": (0.1, 0.05)}, {"attack_pulse_range_sec": (0.0, 0.1)},
            {"jump_tap_range_sec": (0.1,)}, {"down_hold_range_sec": (0.8, 0.3)}, {"down_hold_shape": (1.0, 0.0)},
            {"chord_stagger_sec": (float("nan"), 0.03)},
            {"attack_pulse_shape": (0.0, 1.0)}, {"jump_tap_shape": (1.0, -2.0)},
            {"humanize_strength": -0.1}, {"humanize_strength": 1.1}, {"humanize_strength": float("nan")},
        )
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                HumanlikeConfig(**kw)
        with self.assertRaises(ValueError):
            BoundedBeta(0.02, 0.01, 1.0, 1.0)
        with self.assertRaises(ValueError):
            MotorTimingModel(rng=random.Random(0), strength=2.0)
        with self.assertRaises(ValueError):
            MotorTimingModel(rng=random.Random(0)).sample("nope")


class ChordStaggerTests(unittest.TestCase):
    def test_generic_stagger_shifts_whole_holds_only_and_preserves_durations(self):
        tl = KeyTimeline()
        tl.add("right", 0.0, 0.5, "dir")
        tl.add("space", 0.0, 0.12, "jump")
        tl.add("d", 0.0, 0.08, "atk")
        before = {h.key: h.duration for h in tl.holds}
        gaps = iter([0.011, 0.034, 0.020])
        stagger_simultaneous_onsets(tl, lambda: next(gaps))
        spans = {h.key: h for h in tl.holds}
        self.assertEqual(spans["right"].start, 0.0)
        self.assertAlmostEqual(spans["d"].start, 0.011)      # 未在语义序中的键按字母序：d 在 space 前
        self.assertAlmostEqual(spans["space"].start, 0.011 + 0.034)
        for key, duration in before.items():
            self.assertAlmostEqual(spans[key].duration, duration, msg=key)
        self.assertEqual(tl.spans("space")[0].end, spans["space"].start + 0.12)
        # 已经错开>2ms的不属于同刻按下，不重复平移。
        tl2 = KeyTimeline(); tl2.add("up", 0.0, 1.0); tl2.add("right", 0.02, 0.5)
        stagger_simultaneous_onsets(tl2, lambda: 0.03)
        self.assertEqual([(h.key, h.start) for h in tl2.holds], [("up", 0.0), ("right", 0.02)])

    def test_composer_chords_stagger_10_to_35ms_with_bounded_space_hold(self):
        cfg = HumanlikeConfig()
        for seed in range(120):
            comp = MotionComposer(cfg, random.Random(seed))
            # 扫掠抓绳：Up 先下；方向相对 Up、space 相对方向各 10–35ms；space Hold 新范围；各键自身时长保持。
            sweep = comp.plan_sweep_grab(0.0, DIR_LEFT, up_hold_sec=5.0, dir_hold_min_sec=0.10, dir_hold_max_sec=0.18)
            up, left, space = sweep.spans("up")[0], sweep.spans("left")[0], sweep.spans("space")[0]
            self.assertEqual((up.start, up.end), (0.0, 5.0))
            self.assertTrue(0.010 - 1e-9 <= left.start - up.start <= 0.035 + 1e-9, (seed, left.start))
            self.assertTrue(0.010 - 1e-9 <= space.start - left.start <= 0.035 + 1e-9, (seed, space.start - left.start))
            self.assertEqual(sweep.takeoff_time, left.start)
            self.assertTrue(0.10 - 1e-9 <= left.duration <= 0.18 + 1e-9)
            self.assertTrue(cfg.jump_tap_range_sec[0] - 1e-9 <= space.duration <= cfg.jump_tap_range_sec[1] + 1e-9)
            self.assertLessEqual(space.end, up.end)
            self.assertIn("up", sweep.keys_down_at(space.start + 1e-5))
            self.assertIn("left", sweep.keys_down_at(space.start + 1e-5))
            self.assertIn("space", sweep.keys_down_at(space.start + 1e-5))
            self.assertNotIn("space", sweep.keys_down_at(left.start + 1e-5))
            self.assertGreaterEqual(min(_down_gaps_sec(sweep)), 0.010 - 1e-9)
            # 原地跳抓：Up 先下，Space 10–35ms 后；Space Hold 新范围；Up 全程覆盖。
            climb = comp.plan_jump_climb(0.5, up_hold_sec=5.0)
            up, jump = climb.spans("up")[0], climb.spans("space")[0]
            self.assertEqual(up.start, 0.5)
            self.assertTrue(0.85 * 5.0 <= up.duration <= 1.15 * 5.0 + 1e-9)
            self.assertTrue(0.010 - 1e-9 <= jump.start - up.start <= 0.035 + 1e-9)
            self.assertTrue(cfg.jump_tap_range_sec[0] - 1e-9 <= jump.duration <= cfg.jump_tap_range_sec[1] + 1e-9)
            self.assertLessEqual(jump.end, up.end)
            # 带方向持续按住的连续出招：方向先下，首刀错开10–35ms，脉冲为新 D 范围。
            burst = comp.plan_attack_burst(1.0, count=2, attack_key="d", direction=DIR_RIGHT)
            right, ds = burst.spans("right")[0], burst.spans("d")
            self.assertTrue(0.010 - 1e-9 <= ds[0].start - right.start <= 0.035 + 1e-9)
            for hold in ds:
                self.assertTrue(cfg.attack_pulse_range_sec[0] - 1e-9 <= hold.duration <= cfg.attack_pulse_range_sec[1] + 1e-9)

    def test_execution_jump_and_drop_timelines_have_random_stagger_and_canonical_events_no_sub_10ms_down(self):
        cfg = HumanlikeConfig()
        jump_gaps = []; drop_gaps = []; jump_holds = []; drop_holds = []; down_holds = []
        for seed in range(200):
            ex = _dummy_executor(cfg, seed)
            jump = ex._jump_timeline(DIR_RIGHT)
            right, space = jump.spans("right")[0], jump.spans("space")[0]
            gap = space.start - right.start
            jump_gaps.append(gap)
            self.assertTrue(0.010 - 1e-9 <= gap <= 0.035 + 1e-9, (seed, gap))
            self.assertEqual(right.start, 0.0)
            self.assertEqual(right.duration, float(ex.cfg.hold_max_sec))
            self.assertTrue(cfg.jump_tap_range_sec[0] - 1e-9 <= space.duration <= cfg.jump_tap_range_sec[1] + 1e-9)
            jump_holds.append(space.duration)
            events, _o, _d = timeline_to_events(jump)
            downs = [e for e in events if e.down]
            self.assertEqual([e.key for e in downs], ["right", "space"])
            self.assertGreaterEqual(downs[1].offset - downs[0].offset, 0.010 - 1e-9)

            drop = ex._drop_timeline()
            down, sp = drop.spans("down")[0], drop.spans("space")[0]
            dg = sp.start - down.start
            drop_gaps.append(dg)
            self.assertTrue(0.010 - 1e-9 <= dg <= 0.035 + 1e-9, (seed, dg))
            self.assertEqual(down.start, 0.0)
            self.assertTrue(min(cfg.down_hold_range_sec[0], cfg.down_hold_long_range_sec[0]) - 1e-9 <= down.duration
                            <= max(cfg.down_hold_range_sec[1], cfg.down_hold_long_range_sec[1]) + 1e-9)
            self.assertTrue(cfg.down_jump_tap_range_sec[0] - 1e-9 <= sp.duration <= cfg.down_jump_tap_range_sec[1] + 1e-9)
            self.assertTrue(0.010 - 1e-9 <= dg <= 0.035 + 1e-9, "space 必须完全落在 down 按住期间且保持10–35ms错开")
            self.assertGreaterEqual(sp.start, down.start)
            self.assertLessEqual(sp.end, down.end, "space 必须完全落在 down 按住期间")
            drop_holds.append(sp.duration)
            down_holds.append(down.duration)
            events, _o, _d = timeline_to_events(drop)
            downs = [e for e in events if e.down]
            self.assertEqual([e.key for e in downs], ["down", "space"])
            self.assertGreaterEqual(downs[1].offset - downs[0].offset, 0.010 - 1e-9)
            self.assertAlmostEqual(downs[1].offset - downs[0].offset, dg, places=9)
            self.assertLessEqual(events[-1].offset, down.duration + 1e-9)
        self.assertGreater(max(jump_gaps) - min(jump_gaps), 0.015, "错开量应随机分布而不是固定中点")
        self.assertGreater(max(drop_gaps) - min(drop_gaps), 0.015)
        self.assertGreater(max(jump_holds) - min(jump_holds), 0.08)
        self.assertGreater(max(drop_holds) - min(drop_holds), 0.08)
        self.assertGreaterEqual(st.pstdev(jump_holds) / st.mean(jump_holds), 0.20)
        self.assertGreaterEqual(st.pstdev(drop_holds) / st.mean(drop_holds), 0.15)   # down+space 较短跳按实测CV≈0.16
        self.assertGreaterEqual(st.pstdev(down_holds) / st.mean(down_holds), 0.50)   # 实测重尾双成分 CV≈0.60
        self.assertGreater(max(down_holds) - min(down_holds), 1.00)

    def test_strength_zero_restores_legacy_simultaneous_timeline_and_old_pulse_ranges(self):
        legacy = HumanlikeConfig(humanize_strength=0.0, jitter_fraction=0.0)
        comp = MotionComposer(legacy, random.Random(7))
        sweep = comp.plan_sweep_grab(0.0, DIR_RIGHT, up_hold_sec=5.0, dir_hold_min_sec=0.10, dir_hold_max_sec=0.18)
        self.assertEqual(sweep.spans("right")[0].start, sweep.spans("space")[0].start)
        self.assertAlmostEqual(sweep.spans("space")[0].duration, 0.08)
        beat = comp.plan_attack_burst(1.0, count=1, attack_key="d")
        self.assertAlmostEqual(beat.spans("d")[0].duration, 0.06)
        ex = _dummy_executor(legacy, 7)
        jump = ex._jump_timeline(DIR_RIGHT)
        self.assertEqual(jump.spans("right")[0].start, jump.spans("space")[0].start)
        drop = ex._drop_timeline()
        self.assertGreater(drop.spans("space")[0].start - drop.spans("down")[0].start, 0.035)   # 旧 down 提前量约60ms


class AttackRhythmTests(unittest.TestCase):
    def test_rearm_and_dwells_are_bounded_zero_inflated_and_effective_but_slower_only_bounded(self):
        r = AttackRhythm(rng=random.Random(2026))
        cfg = r.config
        rearm = [r.sample_rearm() for _ in range(20000)]
        self.assertTrue(cfg.rearm.lo - 1e-12 <= min(rearm) <= max(rearm) <= cfg.rearm.hi + 1e-12)
        self.assertTrue(0.43 <= st.median(rearm) <= 0.49, st.median(rearm))
        self.assertGreater(st.pstdev(rearm), 0.075)
        for hit in (True, False):
            vals = [r._sample_dwell(hit) for _ in range(30000)]
            dist = cfg.hit_dwell if hit else cfg.miss_dwell
            imm = cfg.hit_immediate if hit else cfg.miss_immediate
            self.assertGreaterEqual(min(vals), min(dist.lo, imm[0]) - 1e-12)
            self.assertLessEqual(max(vals), max(dist.hi, imm[1]) + 1e-12)
            prob = cfg.hit_delay_probability if hit else cfg.miss_delay_probability
            immediate_share = sum(v <= 0.02 for v in vals) / len(vals)
            self.assertTrue((1.0 - prob) * 0.9 <= immediate_share <= (1.0 - prob) * 1.1 + 0.02, (hit, immediate_share))
            delayed = [v for v in vals if v >= dist.lo - 1e-12]
            self.assertTrue(delayed and all(dist.lo - 1e-12 <= v <= dist.hi + 1e-12 for v in delayed))
            self.assertGreater(st.mean(vals) / (dist.lo + dist.hi), 0.15)

    def test_ready_waits_for_later_of_rearm_and_post_outcome_dwell_and_reset_clears(self):
        r = AttackRhythm(rng=random.Random(3))
        rearm_at = r.on_attack_started(10.0)
        self.assertAlmostEqual(rearm_at, r._rearm_at)
        self.assertFalse(r.ready(10.0))
        dwell = r.note_trial_outcome(10.31, hit=False)
        expected = max(rearm_at, 10.31 + dwell)
        self.assertAlmostEqual(r.next_allowed_at(), expected)
        self.assertFalse(r.ready(expected - 1e-4))
        self.assertTrue(r.ready(expected))
        r.reset()
        self.assertEqual(r.next_allowed_at(), 0.0)
        self.assertTrue(r.ready(0.0))

    @staticmethod
    def _simulate(seed: int, *, humanized: bool, n: int = 4000, hit_prob: float = 0.82):
        """合成固定50fps主循环 + 55%采样窗：82%早期HIT(0.26s)、16%拖到0.61s未命中/丢弃、2%立即拒绝。"""
        rng = random.Random(seed)
        gauss = GaussianJitter(0.15, 0.5)
        rhythm = AttackRhythm(rng=random.Random(seed + 777), strength=1.0 if humanized else 0.0) if humanized else None
        frame = 0.02
        t = 1.0
        gaps = []
        for _ in range(n):
            if humanized:
                rearm_at = rhythm.on_attack_started(t)
                roll = rng.random()
                if roll < hit_prob:
                    resolved = t + 0.07 + 0.26
                    rhythm.note_trial_outcome(resolved, hit=True)
                    allowed = max(rearm_at, rhythm.next_allowed_at())
                elif roll < 0.98:
                    resolved = t + 0.07 + 0.61
                    rhythm.note_trial_outcome(resolved, hit=False)
                    allowed = max(rearm_at, rhythm.next_allowed_at())
                else:
                    allowed = rearm_at
            else:
                rearm_at = t + max(0.2, 0.42 * gauss.factor(rng))
                roll = rng.random()
                resolved = 0.0 if roll >= 0.98 else t + 0.07 + (0.26 if roll < hit_prob else 0.61)
                allowed = max(rearm_at, resolved)
            nxt = math.ceil((allowed - 1.0) / frame - 1e-12) * frame + 1.0     # 下一主循环帧才准入
            gaps.append(nxt - t)
            t = nxt
        return gaps

    def test_cadence_declusters_fixed_window_peak_without_large_throughput_loss(self):
        old = self._simulate(11, humanized=False)
        new = self._simulate(11, humanized=True)
        def modal_share(gaps, width=0.025):
            bins = {}
            for g in gaps:
                k = int(g / width)
                bins[k] = bins.get(k, 0) + 1
            return max(bins.values()) / len(gaps), max(bins, key=bins.get) * width
        old_mode, old_at = modal_share(old)
        new_mode, new_at = modal_share(new)
        self.assertGreater(old_mode, 0.25, (old_mode, old_at))
        self.assertLess(new_mode, old_mode * 0.5, (old_mode, old_at, new_mode, new_at))
        self.assertGreater(st.pstdev(new), st.pstdev(old) * 1.25)
        # 重装均值略增、加入短/长停留：合成活动连发平均间隔只小幅变慢（目标≤约+10%）。
        ratio = st.mean(new) / st.mean(old)
        self.assertTrue(0.95 <= ratio <= 1.13, ratio)
        self.assertTrue(all(0.29 <= g <= 1.10 for g in new), (min(new), max(new)))
        # 两侧都没有往 busy 窗口塞额外按键：模拟每轮只发一刀；真实主循环仍保留 not sampler.busy。
        self.assertEqual(len(new), 4000)
        src = (SCRIPTS / "main.py").read_text(encoding="utf-8")
        self.assertIn("and now >= next_attack_at and attack_rhythm.ready(now) and not sampler.busy", src)
        self.assertIn("attack_rhythm.note_trial_outcome(float(o.resolved_at), hit=bool(o.hit))", src)


class RopePulseSofteningTests(unittest.TestCase):
    def test_plan_duration_no_longer_masses_at_exact_max_and_stays_bounded(self):
        p = RopePulsePlanner(rng=random.Random(123))
        vals = [p.plan_duration(99.0, 1, min_sec=0.06, max_sec=0.35) for _ in range(5000)]
        self.assertTrue(all(0.06 - 1e-12 <= v <= 0.35 + 1e-12 for v in vals))
        self.assertEqual(sum(abs(v - 0.35) < 1e-9 for v in vals), 0)
        self.assertLess(max(vals), 0.35)
        self.assertGreater(st.pstdev(vals), 0.012)
        self.assertGreater(max(vals) - min(vals), 0.04)
        self.assertLess(min(vals), 0.30)
        self.assertGreater(max(vals), 0.335)
        # 旧行为 strength=0：大位移全部硬夹在350ms，保留一键回退。
        legacy = RopePulsePlanner(rng=random.Random(123), humanize_strength=0.0)
        old = [legacy.plan_duration(99.0, 1, min_sec=0.06, max_sec=0.35) for _ in range(500)]
        self.assertTrue(all(v == 0.35 for v in old))
        small = [p.plan_duration(0.4, -1, min_sec=0.06, max_sec=0.35) for _ in range(300)]
        self.assertTrue(all(0.06 <= v <= 0.35 for v in small))

    def test_soft_pauses_are_bounded_right_skewed_and_legacy_zero_strength_exact(self):
        t = TimingProfile()
        m = MotorTimingModel(rng=random.Random(55))
        for kind, base, scale in (("align_gap", 0.25, t.align_gap_scale), ("release_pause", 0.08, t.release_pause_scale),
                                  ("retry_pause", 0.30, t.retry_pause_scale)):
            vals = [m.sample_pause(kind, base) for _ in range(15000)]
            self.assertGreaterEqual(min(vals), base * scale.lo - 1e-12)
            self.assertLessEqual(max(vals), base * scale.hi + 1e-12)
            self.assertGreater(st.pstdev(vals), base * 0.03)
            self.assertNotAlmostEqual(min(vals), max(vals))
        legacy = MotionComposer(HumanlikeConfig(humanize_strength=0.0), random.Random(1))
        self.assertEqual(legacy.sample_pause("align_gap", 0.25), 0.25)
        self.assertEqual(legacy.sample_pause("release_pause", 0.08), 0.08)
        self.assertEqual(legacy.sample_chord_stagger(), 0.0)


if __name__ == "__main__":
    unittest.main()
