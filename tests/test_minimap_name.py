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

    def test_roman_ocr_confusion_uses_unique_same_base_suffixed_map_as_canonical(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            canonical = d / "东部岩山Ⅱ.json"
            canonical.write_text("{}", encoding="utf-8")
            # OCR 常漏后缀或把 Ⅱ/Ⅲ 的竖笔读成单竖笔Ⅰ；库中同基础罗马后缀地图只有Ⅱ -> 消歧到库中规范名。
            for ocr in ("东部岩山", "东部岩山 Ⅰ", "东部岩山Ⅰ", "东部岩山I", "东部岩山 Ⅱ", "东部岩山II"):
                name, path = resolve_existing_map(d, ocr)
                self.assertEqual((name, path), ("东部岩山Ⅱ", canonical), ocr)
            # 明确读到另一个后缀Ⅲ：可能是尚未录制的新地图，不能因为库里只有Ⅱ就强行改配成Ⅱ。
            name, path = resolve_existing_map(d, "东部岩山Ⅲ")
            self.assertEqual(name, "东部岩山Ⅲ")
            self.assertFalse(path.is_file())

    def test_multiple_roman_candidates_stay_uncertain_and_never_average_or_pick_one(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for suffix in ("Ⅱ", "Ⅲ"):
                (d / f"东部岩山{suffix}.json").write_text("{}", encoding="utf-8")
            # 只有基础名或单竖笔Ⅰ：同基础罗马候选有两个，无法判断真实地图 -> 不确定，不返回任何 JSON。
            for ocr in ("东部岩山", "东部岩山 Ⅰ", "东部岩山I"):
                name, path = resolve_existing_map(d, ocr)
                self.assertEqual(name, sanitize_map_name(ocr))
                self.assertIsNone(path, ocr)
            # 明确读到Ⅱ/Ⅲ且库中确有同名文件：精确命中仍可用。
            self.assertEqual(resolve_existing_map(d, "东部岩山Ⅱ")[1].name, "东部岩山Ⅱ.json")
            self.assertEqual(resolve_existing_map(d, "东部岩山 Ⅲ")[1].name, "东部岩山Ⅲ.json")
            # 明确读到库中不存在的罗马后缀：不猜测去匹配Ⅱ或Ⅲ，按缺少该地图返回预期路径。
            name4, path4 = resolve_existing_map(d, "东部岩山Ⅳ")
            self.assertEqual(name4, "东部岩山Ⅳ")
            self.assertFalse(path4.is_file())
            # 即使库中后来恰好有Ⅰ，OCR 的Ⅰ仍可能是Ⅱ/Ⅲ误读，多候选下也不能凭同名精确文件猜测。
            (d / "东部岩山Ⅰ.json").write_text("{}", encoding="utf-8")
            self.assertEqual(resolve_existing_map(d, "东部岩山Ⅰ"), ("东部岩山Ⅰ", None))

    def test_unique_roman_database_does_not_hijack_other_base_or_numeric_suffix_rules(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "东部岩山Ⅱ.json").write_text("{}", encoding="utf-8")
            (d / "射手训练场1.json").write_text("{}", encoding="utf-8")
            # 不同基础地名不参与消歧。
            self.assertEqual(resolve_existing_map(d, "西部岩山Ⅰ"), ("西部岩山Ⅰ", d / "西部岩山Ⅰ.json"))
            # 数字后缀的既有唯一前缀规则保持。
            self.assertEqual(resolve_existing_map(d, "射手训练场")[1].name, "射手训练场1.json")
            self.assertEqual(resolve_existing_map(d, "射手训练场1")[1].name, "射手训练场1.json")
            # 多个数字候选时仍不猜测。
            (d / "射手训练场2.json").write_text("{}", encoding="utf-8")
            name, path = resolve_existing_map(d, "射手训练场")
            self.assertEqual(name, "射手训练场")
            self.assertFalse(path.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
