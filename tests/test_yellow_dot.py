# -*- coding: utf-8 -*-
"""MinimapYellowDotProvider 核心验证：面积/形状优先、遮挡不瞬移、静态装饰严格触发。只读合成帧，不抓屏。"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from navigator import MinimapYellowDotProvider, locate_minimap_roi  # noqa: E402

try:
    import cv2
    import numpy as np
except Exception:  # pragma: no cover
    cv2 = np = None


def _frame(*dots):
    im = np.zeros((768, 1366, 3), dtype=np.uint8)    # 默认小地图 ROI(6,72,144,87) 内放候选
    for x, y, r, color in dots:
        cv2.circle(im, (int(x), int(y)), int(r), color, -1)
    return im


def _panel_frame(width, height, dot):
    """按游戏小地图面板的白/蓝灰边框画不同宽高的合成内框，黄点画在真实客户区像素位置。"""
    im = np.zeros((768, 1366, 3), dtype=np.uint8)
    left, top = 6, 72
    xr, bottom = left + width, top + height
    im[top:bottom, left:xr] = (48, 52, 52)                     # 中性深色地图底
    white, separator = (255, 255, 255), (153, 119, 85)       # BGR：#ffffff / #557799
    im[top - 1, 1:xr + 3] = white
    im[top - 1, 2] = separator
    im[top - 1, xr + 3] = separator
    im[top - 1, xr + 4] = white
    im[top:bottom + 2, left - 3:left] = white
    im[top:bottom + 2, xr:xr + 3] = white
    im[bottom:bottom + 2, left - 3:xr + 3] = white
    im[top:bottom, xr + 3] = separator                         # 右侧蓝灰分隔线 + 外白边
    im[top:bottom, xr + 4] = white
    cv2.circle(im, (int(dot[0]), int(dot[1])), 3, (0, 230, 250), -1)
    return im


@unittest.skipIf(cv2 is None, "cv2/numpy unavailable")
class YellowDotCoreTests(unittest.TestCase):
    def test_area_shape_priority_and_hard_area_penalty(self):
        p = MinimapYellowDotProvider()
        true = (60, 120, 3, (0, 230, 250))
        big_bright_decoy = (110, 110, 5, (0, 255, 255))          # 更亮但面积约81>45、又大又不圆 -> 重扣
        self.assertEqual(p.detect_dot(_frame(true, big_bright_decoy)), (60.0, 120.0), p.format_debug())
        self.assertEqual(p.detect_dot(_frame((60, 120, 1, (0, 255, 255)))), None)   # 面积<6
        self.assertEqual(p.last_status, "occluded_no_candidate", p.format_debug())
        self.assertEqual(p.detect_dot(_frame((125, 145, 5, (0, 255, 255)))), None)  # 面积>45
        self.assertEqual(p.last_status, "occluded_no_candidate", p.format_debug())

    def test_bottom_true_dot_uses_bright_core_even_when_relaxed_mask_touches_orange_terrain(self):
        # 对应实机底部：真点 y≈165（旧 ROI 止于158会整块裁掉）、被橙色干草/地形同块粘连、还有较暗静态黄装饰。
        p = MinimapYellowDotProvider()
        frame = _frame((112, 130, 3, (0, 170, 200)),          # 较暗圆装饰，只能走 relaxed
                       (128, 165, 3, (0, 230, 250)),          # 真黄点：高饱和亮黄核心
                       (133, 165, 4, (0, 150, 200)))          # 与真点粘连的橙褐地形
        got = p.detect_dot(frame)
        self.assertIsNotNone(got, p.format_debug())
        self.assertAlmostEqual(got[0], 127.4, delta=1.0)
        self.assertAlmostEqual(got[1], 165.0, delta=0.8)
        chosen = next(c for c in p.last_debug["candidates"] if c["quality"] > 0.9)
        self.assertEqual(chosen["source"], "core", p.last_debug)

    def test_occlusion_with_far_yellow_decoy_holds_last_or_none_never_snaps(self):
        p = MinimapYellowDotProvider(hold_last_sec=0.30)
        good = _frame((60, 120, 3, (0, 230, 250)))
        far = _frame((125, 145, 3, (0, 230, 250)))              # 真点被挡，只剩远处亮黄装饰
        self.assertEqual(p.get_world_pos(good, 0.0).source, "minimap_yellow_dot")
        held = p.get_world_pos(far, 0.04)
        self.assertEqual((held.x, held.y, held.source), (60.0, 120.0, "minimap_yellow_dot_hold"))
        self.assertEqual(p.last_status, "occluded_jump")         # 远候选被最大跳转门控拒绝，未吸附
        self.assertIsNone(p.get_world_pos(far, 0.40))            # 超出保持期返回 None，仍不吸附远点
        self.assertEqual(p.last_status, "occluded_jump")

    def test_static_decoration_only_flagged_after_move_key_and_anchor_cumulative_gt_30px(self):
        p = MinimapYellowDotProvider()
        p.max_jump_base_px, p.max_jump_gate_px = 100.0, 200.0   # 放大跳转门控，单独验证静态装饰排除
        decoy = (85, 100, 3, (0, 170, 200))                       # 同形状但较暗的静态黄色装饰
        def true_at(x): return (x, 120, 3, (0, 230, 250))
        # 挂机：没有按方向移动键，即使锚点坐标变化也绝不拉黑
        for k in range(5):
            self.assertEqual(p.detect_dot(_frame(true_at(60), decoy), ax=683 + 10 * k, ay=434, held_keys=(), now=0.04 * k), (60.0, 120.0))
            self.assertEqual([c["static"] for c in p.last_debug["candidates"]], [False, False])
        for k in range(1, 7):                                    # 按住 right；真实黄点随角色右移，装饰停在(85,100)
            got = p.detect_dot(_frame(true_at(60 + 2 * k), decoy), ax=733 + 10 * k, ay=434, held_keys=("right",), now=0.2 + 0.04 * k)
            self.assertEqual(got, (60.0 + 2 * k, 120.0))
            dec = next(c for c in p.last_debug["candidates"] if c["x"] == 85.0)
            self.assertEqual(dec["static"], k >= 5, "累计位移10/20/30px时仍不排除，超过30px后才标记静态装饰")
        # 真点被遮：此时只剩已在移动期间确认的静态装饰，即使门控允许也临时排除 -> occluded，不乱吸
        only_decoy = _frame(decoy)
        self.assertIsNone(p.detect_dot(only_decoy, ax=800, ay=434, held_keys=("right",), now=0.50))
        self.assertEqual(p.last_status, "occluded_no_candidate")
        self.assertTrue(p.last_debug["candidates"][0]["static"])
        # 松开移动键：临时排除解除
        self.assertEqual(p.detect_dot(only_decoy, ax=800, ay=434, held_keys=(), now=0.54), (85.0, 100.0))
        self.assertFalse(p.last_debug["candidates"][0]["static"])

    def test_reference_magic_forest_north_detects_bottom_dot_inside_taller_narrower_panel(self):
        # 用户提供的实机截图（已裁成 1366x768 客户区）：小地图内框 125x120，黄点在底部 y≈181.6；
        # 旧固定框 (6,72,144,110) 止于 y=182，把 6x6 亮点截成 4x3 残片而误报缺失。
        frame = cv2.imread(str(ROOT / "assets" / "minimap_magic_forest_north.png"))
        self.assertIsNotNone(frame, "缺少回归截图 assets/minimap_magic_forest_north.png")
        self.assertEqual(frame.shape, (768, 1366, 3))
        self.assertEqual(locate_minimap_roi(frame), (6, 72, 125, 120))
        p = MinimapYellowDotProvider()
        pos = p.get_world_pos(frame, 0.0)
        self.assertIsNotNone(pos, p.format_debug())
        self.assertEqual(pos.source, "minimap_yellow_dot")
        self.assertAlmostEqual(pos.x, 30.58, delta=0.7)
        self.assertAlmostEqual(pos.y, 181.58, delta=0.7)
        self.assertEqual(p.last_debug["roi_source"], "minimap_frame")
        chosen = next(c for c in p.last_debug["candidates"] if c["quality"] > 0.8)
        self.assertEqual(chosen["source"], "core")
        self.assertEqual((chosen["area"], chosen["w"], chosen["h"]), (12, 6, 6), chosen)

    def test_each_frame_measures_its_own_panel_width_and_height(self):
        for width, height, dot in [(125, 120, (30, 181)), (144, 87, (25, 127)),
                                   (180, 64, (92, 124)), (96, 150, (52, 210))]:
            with self.subTest(panel=(width, height)):
                frame = _panel_frame(width, height, dot)
                self.assertEqual(locate_minimap_roi(frame), (6, 72, width, height))
                p = MinimapYellowDotProvider()
                got = p.detect_dot(frame)
                self.assertIsNotNone(got, p.format_debug())
                self.assertAlmostEqual(got[0], dot[0], delta=1.0, msg=p.format_debug())
                self.assertAlmostEqual(got[1], dot[1], delta=1.0, msg=p.format_debug())
                self.assertEqual(p.last_debug["roi"], (6, 72, width, height))
                self.assertEqual(p.last_debug["roi_source"], "minimap_frame")


if __name__ == "__main__":
    unittest.main(verbosity=2)
