# -*- coding: utf-8 -*-
"""小地图地图名 OCR / 文件名规范化 / 自动匹配离线测试（只读已有素材，不抓屏）。"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from minimap_name import MinimapNameReader, resolve_existing_map, sanitize_map_name  # noqa: E402


class MinimapNameTests(unittest.TestCase):
    def test_sanitize_removes_ocr_spaces_and_filename_illegal_chars(self):
        self.assertEqual(sanitize_map_name(" 射手 训练场 1 "), "射手训练场1")
        self.assertEqual(sanitize_map_name("射手训练场!"), "射手训练场1")
        self.assertEqual(sanitize_map_name("射手训练场！ "), "射手训练场1")
        self.assertEqual(sanitize_map_name("彩虹村东郊平原"), "彩虹村东郊平原")
        self.assertEqual(sanitize_map_name('a/b:c*?"<>|'), "abc")
        self.assertIsNone(sanitize_map_name("   "))
        self.assertIsNone(sanitize_map_name(None))

    def test_ocr_reads_lower_title_line_as_map_name_from_existing_asset(self):
        try:
            import cv2
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"cv2 unavailable: {exc}")
        im = cv2.imread(str(ROOT / "assets" / "full.png"))
        if im is None:
            self.skipTest("asset unavailable")
        reader = MinimapNameReader()
        name = reader.read(im)
        self.assertEqual(reader.error, None)
        self.assertEqual(name, "彩虹村东郊平原", f"last_error={reader.last_error}")
        self.assertIsNone(reader.read(None))

    def test_resolve_existing_map_exact_prefix_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "射手训练场1.json").write_text("{}", encoding="utf-8")
            self.assertEqual(resolve_existing_map(d, "射手训练场1")[1].name, "射手训练场1.json")
            # OCR漏掉尾数字且只有一个前缀候选 -> 自动用已有地图文件
            self.assertEqual(resolve_existing_map(d, "射手训练场")[1].name, "射手训练场1.json")
            name, path = resolve_existing_map(d, "不存在的图")
            self.assertEqual(name, "不存在的图")
            self.assertFalse(path.is_file())
            (d / "射手训练场2.json").write_text("{}", encoding="utf-8")
            # 前缀不再唯一 -> 不瞎猜，返回原名的期望路径
            self.assertFalse(resolve_existing_map(d, "射手训练场")[1].is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
