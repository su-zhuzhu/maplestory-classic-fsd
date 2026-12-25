# -*- coding: utf-8 -*-
"""build_init_map 离线测试：只用内存合成 RGBA/掩码与临时目录，不抓屏、不发送按键。"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_init_map as bc  # noqa: E402


def _alpha_image(alpha: np.ndarray) -> np.ndarray:
    """仅 alpha 有意义的 4 通道 BGRA 合成图（颜色通道不参与冷启动前景判定）。"""
    rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    rgba[..., 3] = alpha
    return rgba


class ColdStartForegroundAndSolidTests(unittest.TestCase):
    def test_alpha_threshold_is_strictly_greater_than_40(self):
        alpha = np.array([[0, 40, 41, 128, 255]], dtype=np.uint8)
        rgba = _alpha_image(alpha)
        before = rgba.copy()
        fg = bc.alpha_foreground(rgba)
        self.assertEqual(fg.dtype, np.uint8)
        self.assertEqual(fg.shape, alpha.shape)
        self.assertEqual(fg.tolist(), [[0, 0, 255, 255, 255]])
        np.testing.assert_array_equal(rgba, before)

    def test_solid_cleanup_keeps_thick_body_and_drops_thin_or_small_artifacts(self):
        h, w = 420, 640
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[190:230, 100:300] = 255             # 200x40 厚实体：保留，并作为 global median 基准
        mask[260:300, 40:64] = 255               # 宽 24：面积/厚度够但宽度不足
        mask[330:350, 100:140] = 255             # 40x20：面积 800 < 900
        mask[300:308, 350:620] = 255             # 270x8：太薄，distance 厚度门槛淘汰
        mask[150:250, 360:364] = 255             # 4px 细竖柱：横向开运算抹掉
        mask[150:152, 360:520] = 255             # 2px 细扶手：开运算抹掉
        original = mask.copy()
        clean, info = bc.extract_clean_mask(mask)
        np.testing.assert_array_equal(mask, original)  # fg_raw 只读
        ys, xs = np.nonzero(clean)
        self.assertTrue(len(xs) > 0)
        self.assertGreaterEqual(int(xs.min()), 100)
        self.assertLessEqual(int(xs.max()), 299)
        self.assertGreaterEqual(int(ys.min()), 190)
        self.assertLessEqual(int(ys.max()), 229)
        self.assertEqual(info["solid_components_kept"], 1)
        self.assertEqual(info["final_components"], 1)
        self.assertLess(info["clean_pixels"], info["solid_after_open_pixels"])
        self.assertGreaterEqual(info["solid_failed_area"], 1)
        self.assertGreaterEqual(info["solid_failed_width"], 1)
        self.assertGreaterEqual(info["solid_failed_max_thin"], 1)

    def test_short_vertical_runs_are_removed_per_column(self):
        mask = np.zeros((30, 8), dtype=np.uint8)
        mask[2:9, 1] = 255        # 长 7：保留（闭区间 2..8）
        mask[12:18, 1] = 255      # 长 6：同一列也要剔除
        mask[5:12, 4] = 255       # 另一列长 7：保留
        out, removed_runs, removed_px = bc._keep_long_vertical_runs(mask, bc.ColdMapConfig().min_solid_run_px)
        self.assertEqual((removed_runs, removed_px), (1, 6))
        self.assertEqual(out[2:9, 1].tolist(), [255] * 7)
        self.assertFalse(np.any(out[12:18, 1]))
        self.assertEqual(out[5:12, 4].tolist(), [255] * 7)


class ColdStartEdgeTrackingTests(unittest.TestCase):
    def _synthetic_clean(self):
        h, w = 140, 180
        clean = np.zeros((h, w), dtype=np.uint8)
        gap = {40, 41, 42}
        for x in range(10, 100):
            if x in gap:
                continue
            ya = 28 + x // 4                 # 缓升草皮：每个非断口列一个 8px 厚竖段
            yb = 92                          # 同一列第二层平台也必须各自成线
            clean[ya:ya + 8, x] = 255
            clean[yb:yb + 8, x] = 255
        clean[40:48, 130:151] = 255          # 只有 21 列：短轨迹应丢弃
        return clean

    def test_multiple_runs_per_column_gap_bridge_and_short_track_drop(self):
        cfg = bc.ColdMapConfig()
        clean = self._synthetic_clean()
        tracks, info = bc.trace_upper_edges(clean, cfg)
        self.assertEqual(info["tracks_too_short_dropped"], 1)
        self.assertEqual(len(tracks), 2)
        for tr in tracks:
            xs = [p[0] for p in tr]
            self.assertEqual(len(tr), 87)     # 90 列 - 3 列断口，MAX_GAP=4 接续
            self.assertTrue(all(b > a for a, b in zip(xs, xs[1:])))
            self.assertTrue(all(x - y <= 4 for x, y in zip(xs, xs[1:])))
        upper = [tr for tr in tracks if tr[0][1] < 80][0]
        upper_map = dict(upper)
        self.assertEqual(upper_map[39], 28 + 39 // 4)
        self.assertEqual(upper_map[43], 28 + 43 // 4)   # 断口右侧第一个点由同一条轨迹接上

    def test_smoothing_interpolates_simplifies_and_clamps_to_canvas(self):
        cfg = bc.ColdMapConfig()
        pts = [(x, float(60 + 0.2 * x + (2 if x % 7 == 0 else 0))) for x in range(10, 111)]
        pts = [p for p in pts if p[0] not in (50, 51)]
        poly = bc.smooth_platform_track(pts, cfg, height=140)
        self.assertIsNotNone(poly)
        self.assertGreaterEqual(len(poly), 2)
        self.assertLess(len(poly), len(pts))
        xs = [p[0] for p in poly]
        self.assertEqual((xs[0], xs[-1]), (10, 110))
        self.assertTrue(all(b > a for a, b in zip(xs, xs[1:])))
        self.assertTrue(all(0 <= p[1] <= 139 for p in poly))

        # 端点附近 savgol 有负向过冲时必须夹回合法像素行。
        clamp_pts = [(x, float(max(0, 2 - 0.25 * x))) for x in range(0, 40)]
        clamped = bc.smooth_platform_track(clamp_pts, cfg, height=50)
        self.assertIsNotNone(clamped)
        self.assertTrue(all(0 <= p[1] <= 49 for p in clamped))
        self.assertIsNone(bc.smooth_platform_track([(0, 1), (1, 2)], cfg, height=50))

    def test_traced_platforms_are_strictly_increasing_polylines(self):
        polylines, info = bc.trace_and_smooth_platforms(self._synthetic_clean())
        self.assertEqual(len(polylines), 2)
        self.assertEqual(info["polylines"], 2)
        self.assertEqual(info["tracks_degenerate_dropped"], 0)
        for poly in polylines:
            xs = [p[0] for p in poly]
            self.assertTrue(all(b > a for a, b in zip(xs, xs[1:])))
            self.assertTrue(all(0 <= p[1] <= 139 for p in poly))


class ColdStartRopeTests(unittest.TestCase):
    @staticmethod
    def _canvas():
        return np.zeros((300, 320), dtype=np.uint8)

    def test_isolated_rope_with_knot_gap_is_extracted(self):
        fg = self._canvas()
        fg[60:100, 148:152] = 255       # 绳结：上下两段之间留 2px 缺口，竖向闭运算 (1,5) 桥接
        fg[102:180, 148:152] = 255
        original = fg.copy()
        ropes, info = bc.extract_ropes(fg)
        np.testing.assert_array_equal(fg, original)
        self.assertEqual(len(ropes), 1)
        self.assertGreaterEqual(info["candidate_components"], 1)
        self.assertEqual(ropes[0]["x"], 150)
        self.assertEqual(ropes[0]["y_top"], 60)
        self.assertEqual(ropes[0]["y_bottom"], 179)
        self.assertGreaterEqual(ropes[0]["y_bottom"] - ropes[0]["y_top"] + 1, 50)

    def test_rope_rejected_when_below_has_solid_or_sides_are_not_hollow(self):
        # 正下方 12px 内有踩踏实体：候选绳底 179，下面 185..201 是 raw 横向平台。
        fg_below = self._canvas()
        fg_below[80:180, 148:152] = 255
        fg_below[185:201, 100:220] = 255
        ropes, info = bc.extract_ropes(fg_below)
        self.assertEqual(ropes, [])
        self.assertGreaterEqual(info["failed_below_clear"], 1)

        # 下方 65% 高度两侧 ±22px（扣除自身 ±5）堆前景：镂空占比超标。
        fg_sides = self._canvas()
        fg_sides[80:180, 148:152] = 255
        fg_sides[120:180, 128:142] = 255  # 落在左侧带 5<|dx|<=22 内
        ropes, info = bc.extract_ropes(fg_sides)
        self.assertEqual(ropes, [])
        self.assertGreaterEqual(info["failed_sides"], 1)

    def test_short_wide_or_near_boundary_candidates_are_not_ropes(self):
        fg = self._canvas()
        fg[80:120, 48:52] = 255          # 高 40 < 50
        fg[80:180, 240:255] = 255        # 宽 15 > 14（仍不足以被 19px 横向开运算当宽实体抹掉）
        fg[80:180, 8:12] = 255           # 距左边界 8px <= 20
        ropes, info = bc.extract_ropes(fg)
        self.assertEqual(ropes, [])
        self.assertGreaterEqual(info["failed_height"], 1)
        self.assertGreaterEqual(info["failed_width"], 1)
        self.assertGreaterEqual(info["failed_margin"], 1)


class ColdStartDocumentTests(unittest.TestCase):
    H, W = 220, 460

    @classmethod
    def _synthetic_rgba(cls):
        alpha = np.zeros((cls.H, cls.W), dtype=np.uint8)
        alpha[120:150, 40:230] = 255     # 190x30 厚草皮/平台
        alpha[20:100, 360:364] = 255     # x=360..363，高 80 的孤立细绳
        return _alpha_image(alpha)

    def test_document_contract_deterministic_ids_and_provenance(self):
        rgba = self._synthetic_rgba()
        before = rgba.copy()
        doc, stats = bc.build_init_document(rgba, "测试地图", "测试地图.webp")
        np.testing.assert_array_equal(rgba, before)
        self.assertEqual(doc["schema_version"], 1)
        self.assertEqual(doc["map_name"], "测试地图")
        self.assertEqual(doc["coord_space"], "webp_px")
        self.assertEqual(doc["image"], {"file": "测试地图.webp", "width": self.W, "height": self.H})
        self.assertEqual(len(doc["platforms"]), 1)
        p = doc["platforms"][0]
        self.assertEqual((p["id"], p["source"], p["verified"]), ("up0", "v6_cold_start", False))
        self.assertEqual((p["x_min"], p["x_max"]), (40, 229))
        self.assertEqual(len(p["polyline"]), 2)
        self.assertEqual([q[1] for q in p["polyline"]], [120, 120])
        self.assertEqual(len(doc["ropes"]), 1)
        r = doc["ropes"][0]
        self.assertEqual({k: r[k] for k in ("id", "source", "verified", "x", "y_top", "y_bottom")}, {
            "id": "ur0", "source": "v6_cold_start", "verified": False, "x": 362, "y_top": 20, "y_bottom": 99,
        })
        self.assertEqual((stats["platforms_final"], stats["ropes_final"]), (1, 1))
        self.assertEqual(json.loads(json.dumps(doc, ensure_ascii=False)), doc)
        again, _ = bc.build_init_document(rgba, "测试地图", "测试地图.webp")
        self.assertEqual(again, doc)
        self.assertNotIn("calibration", doc)

    def test_calibration_is_normalized_embedded_and_preserved_on_rerun(self):
        rgba = self._synthetic_rgba()
        cal = {"webp_px_per_minimap_px": 16, "minimap_origin_abs": [9, 64], "canvas_offset": [3, -8]}
        doc, _ = bc.build_init_document(rgba, "测试地图", "测试地图.webp", calibration=cal)
        self.assertEqual(doc["calibration"], {
            "version": 1, "webp_px_per_minimap_px": 16.0, "minimap_origin_abs": [9.0, 64.0], "canvas_offset": [3, -8],
        })
        for bad in ({"webp_px_per_minimap_px": 0, "minimap_origin_abs": [0, 0]},
                    {"webp_px_per_minimap_px": 16}, {"webp_px_per_minimap_px": 16, "minimap_origin_abs": [1, float("nan")]}):
            with self.assertRaises(ValueError):
                bc.build_init_document(rgba, "测试地图", "测试地图.webp", calibration=bad)
        parsed = bc.parse_calibration_arg(json.dumps(cal))
        self.assertEqual(parsed["minimap_origin_abs"], [9.0, 64.0])

    def test_known_map_gets_factory_calibration_without_cli_flag_so_init_only_cold_start_works(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            images = d / "images"; images.mkdir()
            webp = images / "魔法密林北郊.webp"          # 不带 --calibration-json、目录里也没有旧 init 文档
            ok, buf = cv2.imencode(".webp", self._synthetic_rgba(), [cv2.IMWRITE_WEBP_QUALITY, 100])
            self.assertTrue(ok)
            buf.tofile(str(webp))
            doc, _stats, json_path = bc.write_init_outputs(webp, out_dir=d / "init_maps")
            self.assertEqual(doc["calibration"], {
                "version": 1, "webp_px_per_minimap_px": 16.0, "minimap_origin_abs": [9.0, 64.0], "canvas_offset": [3, -8],
            })
            self.assertEqual(json.loads(json_path.read_text(encoding="utf-8"))["calibration"], doc["calibration"])
            # 未知地图没有出厂值、没传显式标定 -> 不伪造坐标；仅生成无 calibration 的底图。
            unknown = images / "未知地图.webp"
            buf.tofile(str(unknown))
            doc_u, _s, _j = bc.write_init_outputs(unknown, out_dir=d / "init_maps")
            self.assertNotIn("calibration", doc_u)
            # 显式标定仍优先于出厂值。
            override = {"webp_px_per_minimap_px": 8, "minimap_origin_abs": [1, 2]}
            doc_o, _s, _j = bc.write_init_outputs(webp, out_dir=d / "init_maps", calibration=override)
            self.assertEqual((doc_o["calibration"]["webp_px_per_minimap_px"], doc_o["calibration"]["minimap_origin_abs"]), (8.0, [1.0, 2.0]))

    def test_write_outputs_json_only_keeps_existing_learned_json_and_never_writes_html(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            images, learned_dir, init_dir = d / "images", d / "learned_maps", d / "init_maps"
            images.mkdir(); learned_dir.mkdir()
            webp = images / "测试地图.webp"
            ok, buf = cv2.imencode(".webp", self._synthetic_rgba(), [cv2.IMWRITE_WEBP_QUALITY, 100])
            self.assertTrue(ok)
            buf.tofile(str(webp))
            learned = learned_dir / "测试地图.json"
            sentinel = '{"learned": true}\n'
            learned.write_text(sentinel, encoding="utf-8")
            cal = {"webp_px_per_minimap_px": 16.0, "minimap_origin_abs": [9.0, 64.0], "canvas_offset": [3, -8]}
            doc, stats, json_path = bc.write_init_outputs(webp, calibration=cal, out_dir=init_dir)
            self.assertEqual(json_path.name, "测试地图.json")
            self.assertEqual(json_path.parent, init_dir)
            self.assertEqual(sorted(p.name for p in init_dir.iterdir()), ["测试地图.json"], "init 构建器只写 JSON，不生成任何 HTML")
            self.assertFalse(list(init_dir.glob("*.html")))
            self.assertEqual(learned.read_text(encoding="utf-8"), sentinel)
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, doc)
            self.assertEqual(loaded["calibration"]["minimap_origin_abs"], [9.0, 64.0])
            self.assertEqual([p["id"] for p in loaded["platforms"]], ["up0"])
            self.assertEqual([r["id"] for r in loaded["ropes"]], ["ur0"])
            self.assertEqual((stats["platforms_final"], stats["ropes_final"]), (1, 1))
            # 再次运行不传 calibration：沿用 init_maps/<图>.json 里已有的标定，而不是丢失或写进 learned。
            again, _s2, json_path2 = bc.write_init_outputs(webp, out_dir=init_dir)
            self.assertEqual(json_path2, json_path)
            self.assertEqual(json.loads(json_path2.read_text(encoding="utf-8"))["calibration"], doc["calibration"])
            self.assertEqual(learned.read_text(encoding="utf-8"), sentinel)
            self.assertEqual(sorted(p.name for p in learned_dir.iterdir()), ["测试地图.json"])
            self.assertEqual(sorted(p.name for p in init_dir.iterdir()), ["测试地图.json"])

    def test_real_magic_forest_asset_contract(self):
        asset = ROOT / "data" / "maps" / "images" / "魔法密林北郊.webp"
        if not asset.is_file():
            self.skipTest("真实高清底图未提供")
        doc, _stats = bc.build_init_document(bc.load_rgba_webp(asset), asset.stem, asset.name)
        w, h = doc["image"]["width"], doc["image"]["height"]
        self.assertEqual((w, h), (1917, 2020))
        self.assertGreater(len(doc["platforms"]), 0)
        self.assertGreater(len(doc["ropes"]), 0)
        seen = set()
        for i, p in enumerate(doc["platforms"]):
            self.assertEqual(p["id"], f"up{i}")
            self.assertEqual((p["source"], p["verified"]), ("v6_cold_start", False))
            pts = p["polyline"]
            self.assertGreaterEqual(len(pts), 2)
            xs = [q[0] for q in pts]
            self.assertTrue(all(b > a for a, b in zip(xs, xs[1:])))
            self.assertEqual((p["x_min"], p["x_max"]), (xs[0], xs[-1]))
            self.assertTrue(all(0 <= q[0] < w and 0 <= q[1] < h for q in pts))
            seen.add(p["id"])
        for i, r in enumerate(doc["ropes"]):
            self.assertEqual(r["id"], f"ur{i}")
            self.assertEqual((r["source"], r["verified"]), ("v6_cold_start", False))
            self.assertNotIn(r["id"], seen)
            self.assertTrue(0 < r["x"] < w)
            self.assertGreaterEqual(r["y_top"], 0)
            self.assertLess(r["y_bottom"], h)
            self.assertGreater(r["y_bottom"], r["y_top"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
