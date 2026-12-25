# -*- coding: utf-8 -*-
"""分层地图推断回归：世界坐标跌落、弱瞬态轨迹、鲁棒合并、陡坡兜底（纯合成，不依赖真实录制）。"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_map as bm  # noqa: E402


def _camera_follow_fall_frames():
    """先在 y=40 走稳，再无 jump 坠落且屏幕 ay 到 430 后饱和不动，最后在 y=72 走稳。"""
    frames, t = [], 0.0

    def add(x, y, keys=("right",), ay=400.0, dt=0.04):
        nonlocal t
        frames.append(bm.RawFrame(round(t, 4), float(x), float(y), 700.0, round(float(ay), 2), frozenset(keys)))
        t += dt

    for i in range(55):
        add(10 + i * 0.4, 40.0)
    fall_ids = []
    ay = 380.0
    for i in range(1, 16):                         # 0.6s 连续坠落；ay 很快饱和在 430，看着像“站住”
        ay = min(430.0, ay + 25.0 if i <= 3 else 430.0)
        fall_ids.append(len(frames))
        add(32 + i * 0.4, 40.0 + i * 2.0, ay=ay)
    for i in range(70):
        add(40 + i * 0.4, 72.0, ay=430.0)
    return frames, fall_ids


class LayeredInferenceTests(unittest.TestCase):
    def test_world_y_fall_tail_is_passive_even_when_screen_ay_saturates(self):
        frames, fall_ids = _camera_follow_fall_frames()
        gi, states, info = bm.annotate_frame_actions(frames, [], bm.BuildConfig())
        self.assertTrue(info["ay_used_for_actions"], "该场景应使用 ay 路径，才能复现原缺陷条件")
        self.assertTrue(all(states[i] == bm.AIR_PASSIVE for i in fall_ids), [(i, frames[i].my, frames[i].ay, states[i]) for i in fall_ids])
        self.assertTrue(set(fall_ids).isdisjoint(set(gi)))
        platforms, _ropes, _ = bm.infer_map(frames)
        self.assertEqual([(p["y_min"], p["y_max"]) for p in platforms], [(40.0, 40.0), (72.0, 72.0)], platforms)

    def test_low_rate_world_slope_window_expands_only_when_asked(self):
        frames = [bm.RawFrame(i * 0.18, 50.0, i * 2.0, 700.0, 400.0, frozenset(["right"])) for i in range(6)]
        cfg = bm.BuildConfig()
        self.assertIsNone(bm._centered_slope(frames, 2, cfg.passive_ay_half_window_sec, "my"))
        v = bm._centered_slope(frames, 2, cfg.passive_ay_half_window_sec, "my", min_samples=4,
                               max_half=cfg.passive_my_max_half_window_sec)
        self.assertIsNotNone(v)
        self.assertAlmostEqual(v, 2.0 / 0.18, places=5)

    def test_three_frame_slip_blip_is_weak_track_not_platform(self):
        frames, t = [], 0.0
        for i in range(55):                           # 真实地面 y40
            frames.append(bm.RawFrame(round(t, 4), round(10 + i * 0.4, 2), 40.0, 700.0, 400.0, frozenset(["right"])))
            t += 0.04
        for i in range(3):                            # 类 p5：仅3帧、按左却右移下坠的瞬态
            frames.append(bm.RawFrame(round(t + 2.0 + i * 0.18, 4), round(50 + i * 2.0, 2), round(60 + i * 2.5, 2),
                                      700.0, 400.0 + i * 15, frozenset(["left"])))
        platforms, _ropes, info = bm.infer_map(frames)
        self.assertEqual(len(platforms), 1, platforms)
        self.assertEqual((platforms[0]["y_min"], platforms[0]["y_max"]), (40.0, 40.0))
        self.assertGreaterEqual(info["ignored_unqualified"], 1)

    def test_abrupt_downstep_splits_tail_that_is_too_weak_to_stand_alone(self):
        frames, t = [], 0.0
        for i in range(80):                           # 正常缓下坡
            frames.append(bm.RawFrame(round(t, 4), round(10 + i * 0.4, 2), round(50 + i * 0.03, 3), 700.0, 400.0, frozenset(["right"])))
            t += 0.04
        for i in range(4):                            # 一次突然向下3mm的失足尾段，4帧后停止录制
            frames.append(bm.RawFrame(round(t + i * 0.04, 4), 42.0 + i * 0.4, 55.4, 700.0, 420.0, frozenset(["left"])))
        tracks, dust = bm._ground_segments(frames, list(range(len(frames))), bm.BuildConfig())
        self.assertEqual(len(tracks), 1, "尾段应被切开且因支撑不足被过滤")
        self.assertEqual(tracks[0][-1].my < 54.0, True)
        self.assertGreaterEqual(dust, 1)

    def test_robust_merge_accepts_endpoint_noise_but_rejects_systematic_offset(self):
        cfg = bm.BuildConfig()
        a = [(float(x), 0.30 * x) for x in range(0, 31)]
        b = [(float(x), 0.30 * x) for x in range(0, 30)] + [(30.0, 10.6)]   # 仅最右端噪声高1.6mm
        self.assertGreater(abs(b[-1][1] - a[-1][1]), cfg.merge_overlap_y_tol_mm)
        self.assertTrue(bm._domains_compatible(a, b, cfg), "端点少量离群不应否决整段重复坡面")
        c = [(float(x), 0.30 * x + 1.30) for x in range(0, 31)]            # 整体偏高1.3mm：另一条表面
        self.assertFalse(bm._domains_compatible(a, c, cfg), "系统性偏移不得被鲁棒统计吞并")

    def test_final_grade_guard_rejects_near_vertical_ghost(self):
        cfg = bm.BuildConfig(max_platform_grade=0.85)
        # 让异常轨迹走真地面路径进入最终平台检查：缓慢向上折返的异常大坡度不应残留为平台。
        frames = [bm.RawFrame(i * 0.18, 10.0 + i * 0.3, 100.0 - i * 0.5, 700.0, 400.0, frozenset(["right"])) for i in range(20)]
        frames += [bm.RawFrame(4.0 + i * 0.18, 50.0, 100.0, 700.0, 400.0, frozenset(["right"])) for i in range(8)]
        platforms, _ropes, info = bm.infer_map(frames, cfg)
        self.assertTrue(all(abs(p["y_max"] - p["y_min"]) / max(1e-9, p["x2"] - p["x1"]) <= cfg.max_platform_grade + 1e-9 for p in platforms), platforms)
        self.assertGreaterEqual(info.get("steep_dropped", 0), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
