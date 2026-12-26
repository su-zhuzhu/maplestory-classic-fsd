# -*- coding: utf-8 -*-
"""名字牌初始化器的离线核心回归：入口门面、默认参考资产、字形可见性、真名判定与模板落盘。"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _path in (ROOT, SCRIPTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import init  # noqa: E402
import init_nameplate as impl  # noqa: E402


class _FakeOcr:
    def __init__(self, text: str = "SU猪猪", score: float = 0.99) -> None:
        self.text, self.score = text, score
        self.shapes: list[tuple[int, ...]] = []

    def __call__(self, image):
        self.shapes.append(tuple(image.shape))
        return [([(0, 0), (100, 0), (100, 30), (0, 30)], self.text, self.score)]


class NameplateInitCoreTests(unittest.TestCase):
    def test_entrypoint_is_thin_facade_and_exports_only_public_api(self):
        self.assertIs(init.main, impl.main)
        self.assertIs(init.CausalInitConfig, impl.CausalInitConfig)
        self.assertEqual(init.__all__, impl.__all__)
        self.assertFalse(any(name.startswith("_") for name in init.__all__))
        facade = (ROOT / "scripts" / "init.py").read_text(encoding="utf-8")
        self.assertNotIn("nameplate_legacy", facade)
        self.assertNotIn("glyph_gray_min", (ROOT / "scripts" / "init_nameplate.py").read_text(encoding="utf-8"))

    def test_default_clean_reference_asset_loads_and_matches_itself(self):
        path = ROOT / "assets" / "clean_reference.webp"
        self.assertTrue(path.is_file())
        self.assertEqual(path.read_bytes()[:4], b"RIFF")
        cfg = impl.CausalInitConfig()
        fake = _FakeOcr("SU 猪猪")
        reference = impl.load_clean_reference("SU猪猪", fake, cfg)
        self.assertEqual(reference.name, "SU猪猪")
        self.assertEqual(reference.source, str(path))
        self.assertEqual(reference.image_bgr.shape, (15, 42, 3))
        self.assertEqual(reference.glyph_bounds, (0, 8, 17, 29, 42))
        self.assertEqual(reference.glyph_polarity, "bright")
        self.assertEqual(int(reference.glyph_mask.sum()), 157)
        self.assertEqual(fake.shapes, [], "默认参考资产免OCR；它只作字形门控参考，不冒充实机模板")
        mean_iou, min_iou, glyphs, offset, _mask = impl.compare_visibility_patch(reference.image_bgr, reference, cfg)
        self.assertAlmostEqual(mean_iou, 1.0)
        self.assertAlmostEqual(min_iou, 1.0)
        self.assertEqual(glyphs, [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(offset, (0, 0))
        # 被完全抹平/遮住的文字不应当通过可见性门控。
        blank = np.zeros_like(reference.image_bgr)
        self.assertEqual(impl.compare_visibility_patch(blank, reference, cfg)[:2], (0.0, 0.0))

    def test_reference_rejects_wrong_name_or_missing_file(self):
        cfg = impl.CausalInitConfig()
        with self.assertRaises(FileNotFoundError):
            impl.load_clean_reference("OtherHero", _FakeOcr("OtherHero"), cfg)
        with self.assertRaises(FileNotFoundError):
            impl.load_clean_reference("SU猪猪", _FakeOcr(), cfg, ROOT / "assets" / "missing.webp")
        # 显式 --clean-reference：先OCR核对参考图角色名与HUD真名，再提取字形。
        path = ROOT / "assets" / "clean_reference.webp"
        self.assertEqual(impl.load_clean_reference("SU猪猪", _FakeOcr("SU猪猪"), cfg, path).source, str(path.resolve()))
        with self.assertRaises(ValueError):
            impl.load_clean_reference("SU猪猪", _FakeOcr("别人名字"), cfg, path)

    def test_name_band_requires_equal_length_hud_match_and_never_uses_position_or_medal(self):
        cfg = impl.CausalInitConfig()
        band = lambda box, text: impl.NameplateTextCandidate(impl.TextBand(tuple(box), text, 0.99))
        match, reason = impl.choose_name_band("SU猪猪", [band((500, 448, 550, 463), "SU猪猪")], cfg)
        self.assertEqual(reason, "ocr_name_match")
        self.assertEqual(match.band.text, "SU猪猪")
        # 等长替换1字可容忍（HUD OCR同样可能出错）。
        fuzzy, reason = impl.choose_name_band("Hero", [band((500, 448, 550, 463), "H3ro")], cfg)
        self.assertEqual(reason, "ocr_name_match")
        self.assertEqual(fuzzy.band.text, "H3ro")
        # 截断前缀、单字碎片：遮挡，不可保存截断模板。
        for truncated in ("SU猪", "猪"):
            chosen, why = impl.choose_name_band("SU猪猪", [band((500, 448, 550, 463), truncated)], cfg)
            self.assertIsNone(chosen)
            self.assertEqual(why, "occluded_or_truncated_text")
        # 勋章/公会名即便位于最靠上位置，也不是身份依据。
        for unrelated in ("*新手冒险家勋章", "某某公会"):
            chosen, why = impl.choose_name_band("SU猪猪", [band((482, 467, 573, 479), unrelated)], cfg)
            self.assertIsNone(chosen)
            self.assertEqual(why, "local_ocr_name_mismatch")

    def test_text_core_crop_and_atomic_png_save(self):
        cfg = impl.CausalInitConfig(template_shrink_px=1)
        frame = np.zeros((80, 120, 3), np.uint8)
        frame[20:44, 30:90] = (30, 140, 220)
        frame[28:36, 36:84] = (250, 250, 250)
        core, xywh = impl.crop_text_core_template(frame, (30, 20, 90, 44), cfg)
        self.assertEqual(xywh, (31, 21, 58, 22))
        np.testing.assert_array_equal(core, frame[21:43, 31:89])
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "nameplate.png"
            ok, error, backup = impl.save_initialized_template(core, target, backup=True)
            self.assertTrue(ok, error)
            self.assertIsNone(backup)
            np.testing.assert_array_equal(cv2.imdecode(np.fromfile(str(target), dtype=np.uint8), cv2.IMREAD_COLOR), core)
            self.assertEqual([p.name for p in Path(td).iterdir()], ["nameplate.png"])


if __name__ == "__main__":
    unittest.main()
