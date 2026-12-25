# -*- coding: utf-8 -*-
"""二维分桶命中率（Beta-Binomial + UCB）核心验证：无 track_id、无 MISS 字段、只存 hits/attempts。"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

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
            self.assertEqual(g.preview_path, path.with_suffix(".jpg"))
            self.assertTrue(g.save(), g.last_save_error)
            # JSON 成功落盘的同一次 save 必须同步生成同名 JPG 技能范围预览，且不留临时文件。
            jpg = path.with_suffix(".jpg")
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["grid.jpg", "grid.json"])
            raw_jpg = jpg.read_bytes()
            self.assertTrue(raw_jpg.startswith(b"\xff\xd8\xff") and raw_jpg.endswith(b"\xff\xd9"))
            from PIL import Image
            with Image.open(jpg) as im:
                self.assertEqual((im.format, im.mode), ("JPEG", "RGB"))
                self.assertGreater(im.size[0], 800)
                self.assertGreater(im.size[1], 500)
            h = HitRateGrid(cfg(persist_path=path, reliable_min_attempts=6))
            self.assertEqual([(c.ix, c.iy, c.hits, c.attempts) for c in h.cells()],
                             [(c.ix, c.iy, c.hits, c.attempts) for c in g.cells()])
            # 格子尺寸变了旧统计不能直接混入：忽略并提示
            j = HitRateGrid(cfg(persist_path=path, cell_width_px=30.0))
            self.assertEqual(j.cells(), ())
            self.assertTrue(j.load_warnings)

    def test_preview_generation_handles_empty_and_reliable_cells_and_refreshes_on_each_save(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_json = root / "empty" / "hit_rate_grid.json"
            g0 = HitRateGrid(HitRateConfig(persist_path=empty_json, reliable_min_attempts=3), load=False)
            self.assertTrue(g0.save(), g0.last_save_error)
            jpg0 = empty_json.with_suffix(".jpg")
            self.assertTrue(jpg0.is_file() and empty_json.is_file())
            with Image.open(jpg0) as im:
                im.verify()
            first_bytes = jpg0.read_bytes()
            # 再加入命中/未命中/达到可靠阈值的格：save 必须重新渲染（同一路径被刷新），且仍同时有 JSON。
            g0.record(65.0, 5.0, hit=True)
            g0.record(65.0, 5.0, hit=True)
            g0.record(65.0, 5.0, hit=True)       # attempts=3 >= reliable_min 3 -> 粗框
            g0.record(130.0, -35.0, hit=False)  # 上方未命中
            g0.record(185.0, 25.0, hit=True)
            self.assertTrue(g0.save(), g0.last_save_error)
            second_bytes = jpg0.read_bytes()
            self.assertNotEqual(second_bytes, first_bytes, "每次 JSON 写入都应刷新 JPG 内容")
            self.assertTrue(second_bytes.startswith(b"\xff\xd8\xff"))
            self.assertEqual(sorted(p.name for p in jpg0.parent.iterdir()), ["hit_rate_grid.jpg", "hit_rate_grid.json"])
            self.assertEqual(json.loads(empty_json.read_text(encoding="utf-8"))["cells"][0]["attempts"], 3)

    def test_preview_failure_reports_error_but_keeps_valid_json_and_memory_only_writes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "hit_rate_grid.json"
            g = HitRateGrid(HitRateConfig(persist_path=path), load=False)
            g.record(60.0, 0.0, hit=True)
            import hit_rate_preview
            with mock.patch.object(hit_rate_preview, "render_hit_rate_preview", side_effect=RuntimeError("disk jam")):
                self.assertFalse(g.save())
            self.assertIn("JPG 预览生成失败", g.last_save_error)
            self.assertIn("disk jam", g.last_save_error)
            self.assertTrue(path.is_file(), "JPG 失败不应回滚已经原子写好的 JSON")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["cells"][0]["hits"], 1)
            self.assertFalse(path.with_suffix(".jpg").exists())
            with tempfile.TemporaryDirectory() as td2:
                mem = HitRateGrid(HitRateConfig(persist_path=None), load=False)
                self.assertIsNone(mem.preview_path)
                self.assertTrue(mem.save())
                self.assertEqual(list(Path(td2).iterdir()), [])

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            HitRateConfig(cell_width_px=0.0)
        with self.assertRaises(ValueError):
            HitRateConfig(reliable_min_attempts=0)
        with self.assertRaises(ValueError):
            HitRateConfig(ucb_weight=-1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
