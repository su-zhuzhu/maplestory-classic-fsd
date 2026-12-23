# -*- coding: utf-8 -*-
"""二维分桶命中率（Beta-Binomial + UCB）核心验证：无 track_id、无 MISS 字段、只存 hits/attempts。"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hit_rate_grid import HitRateConfig, HitRateGrid, bucket_of  # noqa: E402


def cfg(**kw):
    kw.setdefault("persist_path", None)
    return HitRateConfig(**kw)


class HitRateGridTests(unittest.TestCase):
    def test_bucket_uses_player_feet_origin_abs_dx_shared_and_signed_dy_separate(self):
        c = cfg(cell_width_px=20.0, cell_height_px=20.0)
        self.assertEqual(bucket_of(0.0, 0.0, c), (0, 0))
        self.assertEqual(bucket_of(60.0, 5.0, c), (3, 0))
        self.assertEqual(bucket_of(-60.0, 5.0, c), (3, 0), "水平左右对称共享样本")
        self.assertEqual(bucket_of(60.0, -5.0, c), (3, -1), "dy 负方向独立于正方向")
        self.assertEqual(bucket_of(60.0, 5.0, c), (3, 0))
        self.assertEqual(bucket_of(-39.9, -20.0, c), (1, -1))
        with self.assertRaises(ValueError):
            bucket_of(float("nan"), 0.0, c)

    def test_only_hits_and_attempts_stored_failures_derived_and_beta_posterior(self):
        g = HitRateGrid(cfg(alpha0=1.0, beta0=1.0, ucb_weight=0.5, reliable_min_attempts=5), load=False)
        g.record(-60.0, 0.0, hit=False)
        g.record(62.0, 3.0, hit=True)
        g.record(61.0, 19.0, hit=False)
        # |dx|≈60 -> ix=3, dy∈[0,20) -> iy=0；左右/小幅位置都进同一格
        cell = g.cell(3, 0)
        self.assertEqual((cell.hits, cell.attempts, cell.failures), (1, 3, 2))
        self.assertEqual(len(g.cells()), 1, "不存 MISS 字段/不产生单独 MISS 格子")
        est = g.estimate(60.0, 0.0)
        a, b = 1.0 + 1, 1.0 + (3 - 1)
        mean = a / (a + b)
        self.assertAlmostEqual(est.mean, mean)
        self.assertAlmostEqual(est.ucb, mean + 0.5 * math.sqrt(mean * (1 - mean) / (a + b + 1)))
        self.assertFalse(est.reliable, "3 次 < reliable_min_attempts=5")
        g.record(60.0, 0.0, hit=True)
        self.assertFalse(g.estimate(60.0, 0.0).reliable)
        g.record(60.0, 0.0, hit=True)
        self.assertTrue(g.estimate(60.0, 0.0).reliable, "5 次有效测试才标记可靠")

    def test_ucb_is_uncertainty_bonus_unknown_optimistic_and_shrinks_with_attempts(self):
        g = HitRateGrid(cfg(alpha0=1.0, beta0=1.0, ucb_weight=0.5), load=False)
        unknown = g.estimate(200.0, 40.0)
        self.assertEqual(unknown.attempts, 0)
        self.assertAlmostEqual(unknown.mean, 0.5)
        self.assertGreater(unknown.ucb, unknown.mean, "未知格有不确定性奖励，供单一 score 探索")
        for _ in range(10):
            g.record(200.0, 40.0, hit=False)
        missed = g.estimate(200.0, 40.0)
        self.assertLess(missed.ucb, unknown.ucb)
        self.assertLess(missed.ucb, missed.mean + 0.5 * math.sqrt(unknown.mean * (1 - unknown.mean) / 3.0))
        self.assertLess(missed.mean, 0.5)
        g2 = HitRateGrid(cfg(), load=False)
        g2.record(20.0, -20.0, hit=True)
        self.assertGreater(g2.estimate(20.0, -20.0).mean, 0.5)
        self.assertNotEqual(g2.estimate(20.0, 20.0).attempts, 1, "上下不共享")

    def test_json_roundtrip_and_grid_size_semantic_guard(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "grid.json"
            g = HitRateGrid(cfg(persist_path=path, reliable_min_attempts=6), load=False)
            g.record(60.0, 0.0, hit=True)
            g.record(60.0, 0.0, hit=False)
            g.record(140.0, 45.0, hit=True)
            self.assertTrue(g.save(), g.last_save_error)
            h = HitRateGrid(cfg(persist_path=path, reliable_min_attempts=6))
            self.assertEqual([(c.ix, c.iy, c.hits, c.attempts) for c in h.cells()],
                             [(c.ix, c.iy, c.hits, c.attempts) for c in g.cells()])
            # 格子尺寸变了旧统计不能直接混入：忽略并提示
            j = HitRateGrid(cfg(persist_path=path, cell_width_px=30.0))
            self.assertEqual(j.cells(), ())
            self.assertTrue(j.load_warnings)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            HitRateConfig(cell_width_px=0.0)
        with self.assertRaises(ValueError):
            HitRateConfig(reliable_min_attempts=0)
        with self.assertRaises(ValueError):
            HitRateConfig(ucb_weight=-1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
