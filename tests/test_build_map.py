# -*- coding: utf-8 -*-
"""build_map.py 三阶段管线离线测试：init/learned 只写 JSON、融合 up/ur 编号、单 HTML 三视图、默认调用两构建器。"""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
import json
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_map as fm  # noqa: E402
from navigator import load_map  # noqa: E402

CAL = {"webp_px_per_minimap_px": 10.0, "minimap_origin_abs": [5.0, 20.0], "canvas_offset": [3, -8]}


def _init_doc(cal=CAL):
    """合成 init：scale=10 origin=(5,20) -> mx=5+X/10, my=20+Y/10；未验证 ID 一律 up<数字>/ur<数字>。

    up0 : X=100..500 -> mx=15..55, Y=320 -> my=52（位于 learned 下方 2px，应被中段覆盖并切两段）
    up1 : mx=65..75, my=52（与 learned 不相交，整条回退）
    up2 : mx=15..55, my=58（比 learned 低 8px，超出窄带，不得误吞）
    up3 : mx=35..45, my=48（在 learned 上方，不得误吞）
    ur0 : mx=30, my=50..60；与 learned r0 水平/纵向匹配 -> 整根取代
    ur1 : mx=45, my=70..80；x 太远 -> 回退
    ur2 : mx=30.4, my=100..110；x 很近但纵向净间隙 42px -> 不得匹配
    """
    doc = {
        "schema_version": 1, "map_name": "合成图", "coord_space": "webp_px",
        "image": {"file": "合成图.webp", "width": 800, "height": 1000},
        "platforms": [
            {"id": "up0", "source": "v6_cold_start", "verified": False, "x_min": 100, "x_max": 500, "polyline": [[100, 320], [500, 320]]},
            {"id": "up1", "source": "v6_cold_start", "verified": False, "x_min": 600, "x_max": 700, "polyline": [[600, 320], [700, 320]]},
            {"id": "up2", "source": "v6_cold_start", "verified": False, "x_min": 100, "x_max": 500, "polyline": [[100, 380], [500, 380]]},
            {"id": "up3", "source": "v6_cold_start", "verified": False, "x_min": 300, "x_max": 400, "polyline": [[300, 280], [400, 280]]},
        ],
        "ropes": [
            {"id": "ur0", "source": "v6_cold_start", "verified": False, "x": 250, "y_top": 300, "y_bottom": 400},
            {"id": "ur1", "source": "v6_cold_start", "verified": False, "x": 400, "y_top": 500, "y_bottom": 600},
            {"id": "ur2", "source": "v6_cold_start", "verified": False, "x": 254, "y_top": 800, "y_bottom": 900},
        ],
    }
    if cal is not None:
        doc["calibration"] = cal
    return doc


def _learned_doc():
    return {
        "map_name": "合成图", "coord_space": "minimap",
        "platforms": [{
            "id": "p0", "source": "learned", "verified": True, "x1": 20.0, "x2": 40.0, "y_min": 50.0, "y_max": 50.0,
            "is_slope": False, "points": [[20.0, 50.0], [40.0, 50.0]], "y": 50.0,
        }],
        "ropes": [{
            "id": "r0", "source": "learned", "verified": True, "mx": 30.4, "x": 30.4,
            "y_top": 49.0, "y_bottom": 58.0, "top_y": 49.0, "bottom_y": 58.0,
            "climb_top_y": 49.0, "climb_bottom_y": 58.0, "attach_top_y": 48.0, "attach_bottom_y": 61.0,
            "low_platform_id": "p0", "high_platform_id": "p0",
        }],
        "connectivity": {"version": 1, "params": {"jump_max_height_px": 75.0}, "edges": []},
    }


class FusionTests(unittest.TestCase):
    def test_calibration_forward_inverse(self):
        cal = fm.MinimapCalibration.from_document(_init_doc())
        self.assertEqual(cal.to_minimap(160, 320), (21.0, 52.0))
        self.assertEqual(cal.to_webp(21.0, 52.0), (160.0, 320.0))
        with self.assertRaises(ValueError):
            fm.MinimapCalibration.from_document({"calibration": {"webp_px_per_minimap_px": 0, "minimap_origin_abs": [0, 0]}})

    def test_verified_first_splits_covered_platform_and_fallback_ids_are_up_digits(self):
        learned = _learned_doc()
        doc, stats = fm.fuse_documents(_init_doc(), learned, map_name="合成图")
        self.assertEqual(doc["coord_space"], "minimap")
        by_id = {p["id"]: p for p in doc["platforms"]}
        self.assertEqual(set(by_id), {"p0", "up0", "up1", "up2", "up3", "up4"})
        self.assertTrue(all(re.fullmatch(r"up\d+", p["id"]) for p in doc["platforms"] if not p["verified"]))
        self.assertFalse(any(str(p["id"]).startswith("cold_") for p in doc["platforms"]))
        # 实测几何/ID/坐标原样保留，只补溯源。
        lp = by_id["p0"]
        self.assertEqual((lp["source"], lp["verified"], lp["origin_id"]), ("learned", True, "p0"))
        self.assertEqual(lp["points"], [[20.0, 50.0], [40.0, 50.0]])
        # init up0(mx15..55,my52) 仅被 learned [20,40] 覆盖：切成两段未验证回退 up0/up1，origin_id 仍指向 up0。
        left, right = by_id["up0"], by_id["up1"]
        self.assertEqual((left["source"], left["verified"], left["origin_id"]), ("v6_cold_start", False, "up0"))
        self.assertEqual(left["points"], [[15.0, 52.0], [20.0, 52.0]])
        self.assertEqual((right["source"], right["verified"], right["origin_id"]), ("v6_cold_start", False, "up0"))
        self.assertEqual(right["points"], [[40.0, 52.0], [55.0, 52.0]])
        # 其余未覆盖片段按最终成图顺序连续编号 up2..up4；origin_id 保留各自 init 来源。
        expected = {
            "up2": ("up1", 65.0, 75.0, 52.0, 52.0),
            "up3": ("up2", 15.0, 55.0, 58.0, 58.0),
            "up4": ("up3", 35.0, 45.0, 48.0, 48.0),
        }
        for pid, (origin, x1, x2, ymin, ymax) in expected.items():
            p = by_id[pid]
            self.assertEqual((p["source"], p["verified"], p["origin_id"]), ("v6_cold_start", False, origin))
            self.assertEqual((p["x1"], p["x2"], p["y_min"], p["y_max"]), (x1, x2, ymin, ymax))
        self.assertEqual((stats["learned_platforms"], stats["init_platforms"], stats["init_platforms_replaced"], stats["init_platforms_split"], stats["init_platforms_untouched"]), (1, 4, 0, 1, 3))
        self.assertEqual((stats["fallback_platforms"], stats["replaced_init_intervals"]), (5, 1))
        self.assertEqual(doc["fusion"]["policy"], "verified_first")
        self.assertEqual((doc["fusion"]["learned"], doc["fusion"]["fallback_init"]), (2, 7))

    def test_learned_rope_replaces_matching_init_rope_and_fallback_ids_are_ur_digits(self):
        doc, stats = fm.fuse_documents(_init_doc(), _learned_doc(), map_name="合成图")
        ropes = {r["id"]: r for r in doc["ropes"]}
        self.assertEqual(set(ropes), {"r0", "ur0", "ur1"})
        self.assertTrue(all(re.fullmatch(r"ur\d+", r["id"]) for r in doc["ropes"] if not r["verified"]))
        r0 = ropes["r0"]
        self.assertEqual((r0["source"], r0["verified"], r0["origin_id"]), ("learned", True, "r0"))
        self.assertEqual((r0["x"], r0["attach_top_y"], r0["attach_bottom_y"]), (30.4, 48.0, 61.0))
        self.assertEqual((stats["init_ropes"], stats["init_ropes_matched"], stats["fallback_ropes"]), (3, 1, 2))
        # ur0：未匹配回退，origin=init ur1
        r1 = ropes["ur0"]
        self.assertEqual((r1["source"], r1["verified"], r1["origin_id"]), ("v6_cold_start", False, "ur1"))
        self.assertEqual((r1["x"], r1["top_y"], r1["bottom_y"], r1["mx"], r1["y_top"], r1["climb_top_y"]), (45.0, 70.0, 80.0, 45.0, 70.0, 70.0))
        # ur1：origin=init ur2，水平仅差 0.4px 但纵向净间隙 42px，不得当作同一根绳。
        r2 = ropes["ur1"]
        self.assertEqual((r2["source"], r2["verified"], r2["origin_id"], r2["top_y"], r2["bottom_y"]), ("v6_cold_start", False, "ur2", 100.0, 110.0))

    def test_fused_document_recomputes_connectivity_and_load_map_accepts_it(self):
        doc, stats = fm.fuse_documents(_init_doc(), _learned_doc(), map_name="合成图")
        conn = doc["connectivity"]
        self.assertEqual(conn["version"], 1)
        self.assertEqual(stats["connectivity_source"], "recomputed_geometry")
        ids = {p["id"] for p in doc["platforms"]}
        rope_ids = {r["id"] for r in doc["ropes"]}
        for e in conn["edges"]:
            self.assertIn(e["from"], ids)
            self.assertIn(e["to"], ids)
            for rid in e.get("rope_ids", []):
                self.assertIn(rid, rope_ids)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "合成图.json"
            path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            md = load_map(path)
            self.assertEqual({p.id for p in md.platforms}, ids)
            self.assertIsNotNone(md.connectivity)
            # 未被实测的 init up2 (y=58) 对应最终回退 up3，与 learned p0(y=50) 是不同层，未被吞并。
            up3 = next(p for p in doc["platforms"] if p["id"] == "up3")
            self.assertEqual((up3["origin_id"], up3["verified"], up3["y_min"]), ("up2", False, 58.0))

    def test_init_only_converts_all_to_fallback_and_builds_geometry_graph(self):
        doc, stats = fm.fuse_documents(_init_doc(), None, map_name="合成图")
        self.assertEqual((stats["learned_platforms"], stats["fallback_platforms"], stats["fallback_ropes"]), (0, 4, 3))
        self.assertEqual([p["id"] for p in doc["platforms"]], ["up0", "up1", "up2", "up3"])
        self.assertEqual([r["id"] for r in doc["ropes"]], ["ur0", "ur1", "ur2"])
        self.assertTrue(all((p["source"], p["verified"]) == ("v6_cold_start", False) for p in doc["platforms"]))
        self.assertTrue(all((r["source"], r["verified"]) == ("v6_cold_start", False) for r in doc["ropes"]))
        self.assertEqual(stats["connectivity_source"], "recomputed_geometry")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "合成图.json"
            path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            md = load_map(path)
            self.assertEqual(len(md.platforms), 4)
            self.assertEqual(len(md.ropes), 3)

    def test_learned_only_passthrough_preserves_connectivity_and_marks_provenance(self):
        learned = _learned_doc()
        learned["connectivity"]["edges"].append({"from": "p0", "to": "p0", "kind": "MARKER", "evidence": "test"})
        doc, stats = fm.fuse_documents(None, learned, map_name="合成图")
        self.assertEqual(doc["connectivity"], learned["connectivity"])
        self.assertEqual(stats["connectivity_source"], "learned_passthrough")
        self.assertEqual((stats["fallback_platforms"], stats["fallback_ropes"], stats["init_platforms"]), (0, 0, 0))
        self.assertEqual((doc["platforms"][0]["source"], doc["platforms"][0]["verified"], doc["platforms"][0]["origin_id"]), ("learned", True, "p0"))
        self.assertEqual((doc["ropes"][0]["source"], doc["ropes"][0]["verified"], doc["ropes"][0]["origin_id"]), ("learned", True, "r0"))
        self.assertEqual(doc["fusion"]["fallback_init"], 0)

    def test_missing_calibration_refuses_init_only_and_degrades_to_learned_when_possible(self):
        no_cal = _init_doc(cal=None)
        with self.assertRaises(ValueError):
            fm.fuse_documents(no_cal, None, map_name="合成图")
        doc, stats = fm.fuse_documents(no_cal, _learned_doc(), map_name="合成图")
        self.assertEqual(len(stats["warnings"]), 1)
        self.assertIn("calibration", stats["warnings"][0])
        self.assertEqual({p["id"] for p in doc["platforms"]}, {"p0"})
        self.assertEqual({r["id"] for r in doc["ropes"]}, {"r0"})
        self.assertEqual(doc["fusion"]["fallback_init"], 0)
        self.assertEqual(stats["connectivity_source"], "learned_passthrough")
        with self.assertRaises(ValueError):
            fm.fuse_documents(None, None, map_name="合成图")


class FusionCliTests(unittest.TestCase):
    def _dirs(self, td):
        root = Path(td)
        init_dir, learned_dir, out_dir = root / "init_maps", root / "learned_maps", root / "maps"
        init_dir.mkdir(); learned_dir.mkdir()
        (init_dir / "合成图.json").write_text(json.dumps(_init_doc(), ensure_ascii=False), encoding="utf-8")
        (learned_dir / "合成图.json").write_text(json.dumps(_learned_doc(), ensure_ascii=False), encoding="utf-8")
        return init_dir, learned_dir, out_dir

    @staticmethod
    def _package(page: str) -> dict:
        m = re.search(r"^const MAP_PACKAGE = (.*);\s*$", page, re.M)
        assert m is not None
        return json.loads(m.group(1))

    def test_cli_bundles_three_maps_in_one_html_and_writes_maps_json(self):
        with tempfile.TemporaryDirectory() as td:
            init_dir, learned_dir, out_dir = self._dirs(td)
            # learned-only 地图也应进入并集（HTML 只有合成图/自学习图两种真实可用数据）
            (learned_dir / "仅实测.json").write_text(json.dumps(_learned_doc(), ensure_ascii=False), encoding="utf-8")
            rc = fm.main(["--skip-builders", "--init-dir", str(init_dir), "--learned-dir", str(learned_dir), "--out-dir", str(out_dir),
                          "--images-dir", str(out_dir / "images")])
            self.assertEqual(rc, 0)
            # 中间构建器不产生 HTML；build_map 只向 maps 输出 <图>.json + <图>.html。
            self.assertEqual({p.name for p in init_dir.iterdir()}, {"合成图.json"})
            self.assertEqual({p.name for p in learned_dir.iterdir()}, {"合成图.json", "仅实测.json"})
            self.assertEqual({p.name for p in out_dir.glob("*.json")}, {"合成图.json", "仅实测.json"})
            self.assertEqual({p.name for p in out_dir.glob("*.html")}, {"合成图.html", "仅实测.html"})
            self.assertEqual(list(out_dir.glob("*_preview.html")), [])

            page = (out_dir / "合成图.html").read_text(encoding="utf-8")
            self.assertIn("<title>合成图 · 地图预览</title>", page)
            self.assertIn("const MAP_PACKAGE = ", page)
            for marker in ("原图叠加核查", "function drawOverlay", "function drawSpatial", "function drawLayered", "function drawMatrix", "地图三视图",
                           "function fitStageBox", "id=\"stageBox\"", "overflow-y: auto", "height: 100vh"):
                self.assertIn(marker, page)
            # 三视图导航并入顶部 header，不再是独立一行 nav。
            header_html = page.split("</header>", 1)[0]
            self.assertIn('id="modeBar"', header_html)
            self.assertEqual(page.count('id="modeBar"'), 1)
            self.assertNotIn('</header>\n<nav class="mode-bar"', page)
            for gone in ("__MAP_DATA__", "__MAP_TITLE__", "__FUSED_DATA__", "__COLD_DATA__"):
                self.assertNotIn(gone, page)
            pkg = self._package(page)
            self.assertEqual((pkg["title"], pkg["default_mode"]), ("合成图", "fused"))
            self.assertEqual([(m["key"], m["label"], m["source"]) for m in pkg["modes"]], [
                ("fused", "合成图", "maps/合成图.json"),
                ("init", "底图", "init_maps/合成图.json"),
                ("learned", "自学习图", "learned_maps/合成图.json"),
            ])
            fused, init, learned = [m["data"] for m in pkg["modes"]]
            # 合成图数据 = maps/合成图.json + fused 标记/淡化原图(55%)+坐标逆变换
            on_disk = json.loads((out_dir / "合成图.json").read_text(encoding="utf-8"))
            self.assertEqual({k: fused[k] for k in on_disk}, on_disk)
            self.assertEqual(fused["mode"], "fused")
            self.assertEqual((fused["preview"]["background"]["opacity"], fused["preview"]["background"]["src"]), (0.5, "images/合成图.webp"))
            self.assertEqual(fused["preview"]["background"]["transform"], {"webp_px_per_minimap_px": 10.0, "origin_x": 5.0, "origin_y": 20.0})
            self.assertIn("up0", {p["id"] for p in fused["platforms"]})
            # 底图数据 = init_maps/合成图.json 原样字段 + init 标记/原图叠加(82%)，不含 learned 或 connectivity
            expected_init = _init_doc()
            for k, v in expected_init.items():
                self.assertEqual(init[k], v)
            self.assertEqual(set(init), set(expected_init) | {"mode", "preview"})
            self.assertEqual(init["coord_space"], "webp_px")
            self.assertEqual(init["mode"], "init")
            self.assertNotIn("connectivity", init)
            self.assertEqual((init["preview"]["background"]["src"], init["preview"]["background"]["opacity"]), ("images/合成图.webp", 0.5))
            self.assertNotIn("transform", init["preview"]["background"])
            self.assertEqual({p["source"] for p in init["platforms"]}, {"v6_cold_start"})
            self.assertEqual(len(learned["platforms"]), 1)
            # 自学习图数据 = learned_maps/合成图.json + learned 标记，无背景；默认真实空间叠加图
            self.assertEqual(learned["mode"], "learned")
            self.assertEqual(learned["platforms"], _learned_doc()["platforms"])
            self.assertIsNone(learned["preview"]["background"])
            self.assertNotIn("v6_cold_start", {p["source"] for p in learned["platforms"]})

            dark_page = (out_dir / "仅实测.html").read_text(encoding="utf-8")
            dark_pkg = self._package(dark_page)
            self.assertEqual([m["key"] for m in dark_pkg["modes"]], ["fused", "learned"])
            self.assertIsNone(dark_pkg["modes"][0]["data"]["preview"]["background"])
            self.assertNotIn("__MAP_DATA__", dark_page)

    def test_cli_failure_on_uncalibrated_init_without_learned(self):
        with tempfile.TemporaryDirectory() as td:
            init_dir, learned_dir, out_dir = self._dirs(td)
            (init_dir / "合成图.json").write_text(json.dumps(_init_doc(cal=None), ensure_ascii=False), encoding="utf-8")
            (learned_dir / "合成图.json").unlink()
            rc = fm.main(["合成图", "--skip-builders", "--init-dir", str(init_dir), "--learned-dir", str(learned_dir), "--out-dir", str(out_dir), "--no-preview"])
            self.assertEqual(rc, 1)
            self.assertFalse((out_dir / "合成图.json").exists())

    def test_refresh_inputs_calls_init_then_learned_json_builders_without_preview_flags(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            images, init_dir = root / "images", root / "init_maps"
            recordings, learned_dir = root / "recordings", root / "learned_maps"
            images.mkdir(); recordings.mkdir()
            (images / "图.webp").write_bytes(b"x")
            (recordings / "图.jsonl").write_text("{}\n", encoding="utf-8")
            calls = []

            def fake_run(cmd, check=False):
                calls.append(list(cmd))
                return SimpleNamespace(returncode=0)

            with mock.patch.object(fm.subprocess, "run", side_effect=fake_run):
                ok = fm.refresh_inputs(images_dir=images, init_dir=init_dir, recordings_dir=recordings, learned_dir=learned_dir)
            self.assertTrue(ok)
            self.assertEqual([Path(c[1]).name for c in calls], ["build_init_map.py", "build_learned_map.py"])
            self.assertEqual(calls[0][2:], [str(images), "--out-dir", str(init_dir)])
            self.assertEqual(calls[1][2:], [str(recordings), "--out-dir", str(learned_dir)])
            for c in calls:
                self.assertNotIn("--no-preview", c)
                self.assertFalse(any("preview" in str(x).lower() for x in c[2:]))

            calls.clear()
            with mock.patch.object(fm.subprocess, "run", side_effect=[SimpleNamespace(returncode=2), SimpleNamespace(returncode=0)]) as run:
                ok = fm.refresh_inputs(images_dir=images, init_dir=init_dir, recordings_dir=recordings, learned_dir=learned_dir)
            self.assertFalse(ok)
            self.assertEqual(run.call_count, 1, "init 阶段失败即中止，不再调用 learned 或融合覆盖成图")


if __name__ == "__main__":
    unittest.main(verbosity=2)
