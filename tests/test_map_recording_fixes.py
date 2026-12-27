# -*- coding: utf-8 -*-
"""地图录制修复离线回归：罗马数字地图名 OCR/规范化 + 实时预览长录制有界刷新（不抓屏/不发键/不写真实data）。"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_map as bm  # noqa: E402
import live_map_preview as lp  # noqa: E402
from minimap_name import MinimapNameReader, resolve_existing_map, sanitize_map_name, strip_roman_suffix  # noqa: E402


class RomanMapNameTests(unittest.TestCase):
    def test_sanitize_normalizes_roman_suffix_variants(self):
        for raw in ("东部岩山 Ⅱ", "东部岩山Ⅱ", "东部岩山 Ⅱ ", "东部岩山 II", "东部岩山II", "东部岩山 ii"):
            self.assertEqual(sanitize_map_name(raw), "东部岩山Ⅱ", raw)
        self.assertEqual(sanitize_map_name("东部岩山 Ⅲ"), "东部岩山Ⅲ")
        self.assertEqual(sanitize_map_name("东部岩山Ⅳ"), "东部岩山Ⅳ")
        self.assertEqual(strip_roman_suffix("东部岩山 Ⅱ"), "东部岩山")
        # 既有规则不变：去掉空格、感叹号恢复数字1、删除文件名非法字符、普通地图名不受影响
        self.assertEqual(sanitize_map_name(" 射手 训练场 1 "), "射手训练场1")
        self.assertEqual(sanitize_map_name("射手训练场!"), "射手训练场1")
        self.assertEqual(sanitize_map_name("彩虹村东郊平原"), "彩虹村东郊平原")
        self.assertEqual(sanitize_map_name("魔法密林北郊"), "魔法密林北郊")
        self.assertEqual(sanitize_map_name('a/b:c*?"<>|'), "abc")
        self.assertIsNone(sanitize_map_name("   "))
        self.assertIsNone(sanitize_map_name(None))

    def test_ocr_existing_asset_unchanged_no_extra_suffix(self):
        try:
            import cv2
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"cv2 unavailable: {exc}")
        im = cv2.imread(str(ROOT / "assets" / "full.png"))
        if im is None:
            self.skipTest("asset unavailable")
        reader = MinimapNameReader()
        self.assertEqual(reader.read(im), "彩虹村东郊平原")
        self.assertEqual(reader.last_diagnostics.get("trailing_px"), 0.0)
        self.assertNotIn("roman_recovery", reader.last_diagnostics, "普通地图不应触发额外集成OCR恢复")

    def test_ocr_recovers_missed_roman_numeral_on_synthetic_titles(self):
        import cv2
        import numpy as np
        try:
            from PIL import Image, ImageDraw, ImageFont
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"Pillow unavailable: {exc}")
        fonts = [Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/simhei.ttf")]
        if not any(p.is_file() for p in fonts):
            self.skipTest("no Windows CJK font for synthetic OCR test")
        reader = MinimapNameReader()
        cases = [("东部岩山 Ⅱ", "东部岩山Ⅱ"), ("东部岩山Ⅱ", "东部岩山Ⅱ")]
        tested = 0
        for font_path in fonts:
            if not font_path.is_file():
                continue
            font = ImageFont.truetype(str(font_path), 14)
            for text, expect in cases:
                img = Image.new("RGB", (300, 74), (20, 30, 40))
                ImageDraw.Draw(img).text((50, 45), text, font=font, fill=(230, 230, 230))
                frame = np.zeros((768, 1366, 3), dtype=np.uint8)
                frame[:74, :300] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                self.assertEqual(reader.read(frame), expect, f"font={font_path.name} text={text!r} diag={reader.last_diagnostics}")
                tested += 1
        self.assertGreaterEqual(tested, 2)

    def test_resolve_existing_map_with_roman_name(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "东部岩山Ⅱ.json").write_text("{}", encoding="utf-8")
            self.assertEqual(resolve_existing_map(d, "东部岩山 Ⅱ")[1].name, "东部岩山Ⅱ.json")
            self.assertEqual(resolve_existing_map(d, "东部岩山Ⅱ")[0], "东部岩山Ⅱ")
            # 旧OCR漏尾罗马数字但仅有一个前缀候选时仍能匹配已有地图
            self.assertEqual(resolve_existing_map(d, "东部岩山")[1].name, "东部岩山Ⅱ.json")


class LivePreviewLongRecordingTests(unittest.TestCase):
    @staticmethod
    def _records(count: int, t0: float = 0.0, x0: float = 20.0, y: float = 40.0) -> list[dict]:
        return [{"t": round(t0 + i * 0.04, 4), "mx": round(x0 + i * 0.4, 4), "my": y, "ax": 700.0, "ay": 400.0, "keys": ["right"]}
                for i in range(count)]

    def test_live_model_incremental_points_and_bounded_geometry_window(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "long.jsonl"
            p.write_text("", encoding="utf-8")
            window = 120
            model = lp.LiveMapModel(p, 0, "演示图", geometry_window_frames=window)
            model.load_baseline()
            records = self._records(360)
            infer_sizes: list[int] = []
            real_infer = model._infer

            def spy(frames):
                infer_sizes.append(len(frames))
                return real_infer(frames)

            model._infer = spy  # type: ignore[method-assign]
            with open(p, "a", encoding="utf-8", newline="\n") as fh:
                for i in range(0, len(records), 30):
                    for r in records[i:i + 30]:
                        fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
                    fh.flush()
                    self.assertTrue(model.poll())
            snap = model.snapshot()
            # 轨迹/当前点是全会话实时累计（黄点永远取最新原始点）
            self.assertEqual(snap.new_points[-1], (records[-1]["mx"], records[-1]["my"]))
            self.assertEqual(len(snap.new_points), len(records))
            self.assertEqual(snap.new_lines, len(records))
            self.assertEqual(snap.new_frames, len(records))
            self.assertEqual(snap.geometry_frames, window)
            self.assertEqual(snap.new_t_range, (records[0]["t"], records[-1]["t"]))
            # 几何推断帧数始终 <= 窗口，不随累计录制时长增长
            self.assertEqual(max(infer_sizes), window)
            self.assertEqual(infer_sizes, [min(window, i + 30) for i in range(0, len(records), 30)])
            self.assertEqual(len(model._frame_buffer), window)
            self.assertGreaterEqual(len(snap.new_platforms), 1)

    def test_incremental_poll_keeps_idle_skipped_expansion_across_chunks(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "idle.jsonl"
            p.write_text("", encoding="utf-8")
            model = lp.LiveMapModel(p, 0, "演示图", geometry_window_frames=100)
            model.load_baseline()
            rows = [
                {"t": 0.0, "mx": 20.0, "my": 40.0, "ax": 700.0, "ay": 400.0, "keys": []},
                {"t": 0.4, "mx": 20.0, "my": 40.0, "ax": 700.0, "ay": 400.0, "keys": [], "idle_skipped": 9},
                {"t": 0.44, "mx": 20.2, "my": 40.0, "ax": 700.0, "ay": 400.0, "keys": ["right"]},
            ]
            with open(p, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rows[0]) + "\n"); fh.flush(); self.assertTrue(model.poll())
                fh.write(json.dumps(rows[1]) + "\n"); fh.flush(); self.assertTrue(model.poll())
                s = model.snapshot()
                self.assertEqual(s.new_lines, 2)
                self.assertEqual(s.new_frames, 11)       # 1 physical + idle_skipped 9 restored + 1 physical
                fh.write(json.dumps(rows[2]) + "\n"); fh.flush(); self.assertTrue(model.poll())
                self.assertEqual(model.snapshot().new_lines, 3)
            # 解析上下文不产生重复 raw point
            self.assertEqual(len(model.snapshot().new_points), 3)


if __name__ == "__main__":
    unittest.main()
