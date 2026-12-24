# -*- coding: utf-8 -*-
"""record_map / build_map 离线测试：不抓屏、不监听真实键盘、不发送按键；只在临时目录写合成日志/地图。"""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_map as bm  # noqa: E402
import record_map as rm  # noqa: E402
from navigator import Platform, load_map  # noqa: E402


def _rec(t, mx, my, keys=(), ax=700.0, ay=400.0, ropes=None):
    rec = {"t": round(t, 4), "mx": mx, "my": my, "ax": ax, "ay": ay, "keys": list(keys)}
    if ropes is not None:
        rec["ropes"] = list(ropes)          # 仅用于合成“旧录制兼容”测试；新采集不写此键
    return rec


def _write(tmp: Path, records, name="demo_20261222_120000.jsonl", raw_extra: str = "") -> Path:
    p = tmp / name
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    p.write_text("\n".join(lines) + "\n" + raw_extra, encoding="utf-8")
    return p


class RecordHelperTests(unittest.TestCase):
    def test_build_record_field_shape_and_null_policy(self):
        r = rm.build_record(1.25, None, None, ["up", "jump"])
        self.assertEqual(r, {"t": 1.25, "mx": None, "my": None, "ax": None, "ay": None, "keys": ["up", "jump"]})
        r2 = rm.build_record(2.0, (25.5, 127.5), (683.0, 434.0), ["right"])
        self.assertEqual((r2["mx"], r2["my"], r2["ax"], r2["ay"]), (25.5, 127.5, 683.0, 434.0))
        self.assertEqual(set(r2), {"t", "mx", "my", "ax", "ay", "keys"})
        self.assertNotIn("ropes", r2)

    def test_recorder_has_no_vision_model_or_rope_annotation_path(self):
        for name in ("load_rope_model", "ropes_from_detections", "detect_ropes"):
            self.assertFalse(hasattr(rm, name), name)
        src = (SCRIPTS / "record_map.py").read_text(encoding="utf-8")
        for token in ("vision as", "import vision", "YoloOnnxModel", "rope_model", "--no-yolo"):
            self.assertNotIn(token, src)
        with tempfile.TemporaryDirectory() as td:
            w = rm.MapRecordingWriter(Path(td) / "r.jsonl")
            rec = w.write(0.0, (25.5, 127.5), (683.0, 434.0), ["right"])
            w.close()
            self.assertEqual(set(rec), {"t", "mx", "my", "ax", "ay", "keys"})
            self.assertNotIn("ropes", json.loads((Path(td) / "r.jsonl").read_text(encoding="utf-8")))


class RecorderIdleGateTests(unittest.TestCase):
    def _drive(self, gate, samples):
        out = []
        for t, dot, anchor, keys in samples:
            skipped = gate.decide(t, dot, anchor, keys)
            out.append((t, skipped))
        return out

    def test_only_empty_keys_and_all_coordinates_unchanged_are_throttled(self):
        dt = 0.036
        gate = rm.IdleWriteGate(4.0, confirm_samples=2)
        dot, anchor = (25.0, 127.0), (683.0, 432.0)
        samples = [(i * dt, dot, anchor, []) for i in range(28)]            # 1s 静止
        samples += [(28 * dt, (25.5, 127.0), anchor, [])]                  # 仅世界 x 变
        samples += [(29 * dt, (25.5, 127.0), (684.0, 432.0), [])]          # 仅锚点 x 变
        samples += [(30 * dt, (25.5, 127.0), (684.0, 432.0), ["right"])]   # 仅按键出现
        samples += [(31 * dt, None, anchor, [])]                           # 黄点缺失
        samples += [(32 * dt, (25.5, 127.0), anchor, [])]                  # 恢复
        out = self._drive(gate, samples)
        written = [t for t, sk in out if sk is not None]
        self.assertEqual(out[0][1], 0)
        self.assertEqual(out[1][1], 0)
        idle_written = [t for t in written if t < 28 * dt - 1e-9]
        self.assertLess(len(idle_written), 10)
        self.assertTrue(all(b - a <= 0.29 for a, b in zip(idle_written, idle_written[1:])), idle_written)
        for t in (28 * dt, 29 * dt, 30 * dt, 31 * dt, 32 * dt):
            self.assertIsNotNone(out[round(t / dt)][1], f"change at {t:.3f} must write immediately")
        # 被略去的样本计数只挂在下一真实行；键/坐标变化行携带的是此前空闲的欠账。
        changed_skipped = out[28][1]
        self.assertGreaterEqual(changed_skipped, 1)
        self.assertEqual(out[29][1], 0)
        self.assertEqual(out[30][1], 0)
        self.assertEqual(out[31][1], 0)

    def test_reset_on_pause_makes_first_sample_write_again(self):
        gate = rm.IdleWriteGate(4.0)
        dot, anchor = (25.0, 127.0), (683.0, 432.0)
        samples = [(i * 0.036, dot, anchor, []) for i in range(20)]
        self._drive(gate, samples)
        gate.reset()
        self.assertEqual(gate.decide(1.0, dot, anchor, []), 0)

    def test_idle_compression_restores_same_frames_and_map(self):
        dt = 0.04
        samples = []
        for i in range(25):                                   # 静止 1s（含跳过帧）
            samples.append((i * dt, (10.0, 40.0), (700.0, 400.0), []))
        for i in range(25, 76):                               # 平稳右走 2s，绝不可略
            samples.append((i * dt, (round((10.0 + (i - 25) * 0.5) * 2) / 2, 40.0), (700.0, 400.0), ["right"]))
        for i in range(76, 101):                              # 松键后再静止
            samples.append((i * dt, (35.5, 40.0), (700.0, 400.0), []))
        for i in range(101, 111):                             # 无键被推动：坐标变，必须立即写
            samples.append((i * dt, (35.5 + (i - 100) * 0.5, 40.0), (700.0, 400.0), []))
        with tempfile.TemporaryDirectory() as td:
            full, packed = Path(td) / "full.jsonl", Path(td) / "packed.jsonl"
            wf, wp = rm.MapRecordingWriter(full), rm.MapRecordingWriter(packed)
            gate = rm.IdleWriteGate(4.0, confirm_samples=2)
            for t, dot, anchor, keys in samples:
                wf.write(t, dot, anchor, keys)
                sk = gate.decide(t, dot, anchor, keys)
                if sk is not None:
                    wp.write(t, dot, anchor, keys, idle_skipped=sk)
            wf.close(); wp.close()
            physical = packed.read_text(encoding="utf-8").splitlines()
            self.assertLess(len(physical), len(samples) * 0.75)
            self.assertTrue(any('"idle_skipped"' in line for line in physical))
            fa, sa = bm.load_frames(full)
            fb, sb = bm.load_frames(packed)
            self.assertEqual(len(fa), len(fb))
            self.assertGreater(sb["idle_restored_frames"], 0)
            for a, b in zip(fa, fb):
                self.assertAlmostEqual(a.t, b.t, places=9)
                self.assertEqual((a.mx, a.my, a.ax, a.ay, a.keys), (b.mx, b.my, b.ax, b.ay, b.keys))
            ma = bm.infer_map(fa); mb = bm.infer_map(fb)
            self.assertEqual(ma[0], mb[0])
            self.assertEqual(ma[1], mb[1])
            self.assertEqual(ma[2], mb[2])


class EvidencePriorityTests(unittest.TestCase):
    @staticmethod
    def _walk(frames, t0, x0, x1, y, *, speed=10.0, dt=0.04):
        n = int(round((x1 - x0) / speed / dt)) + 1
        for i in range(n):
            x = round((x0 + speed * i * dt) * 2) / 2
            frames.append(bm.RawFrame(round(t0 + i * dt, 4), x, y, 700.0, 400.0, frozenset(["right"])))

    def test_later_walk_bridges_and_upgrades_fragments_to_one_continuous_platform(self):
        y = 40.0
        a = []; self._walk(a, 0.0, 10.0, 25.0, y)
        c = []; self._walk(c, 0.0, 35.0, 50.0, y)
        b = []; self._walk(b, 0.0, 28.0, 32.0, y)
        def combine(parts):
            out = []
            for k, part in enumerate(parts):
                off = 0.0 if not out else out[-1].t + 2.0
                out.extend(bm.RawFrame(round(f.t + off, 4), f.mx, f.my, f.ax, f.ay, f.keys) for f in part)
            return out
        p_before, _, _ = bm.infer_map(combine([a, c]))
        self.assertEqual(len(p_before), 2, "未走过的空档不能由推断跨接")
        for order in ([a, c, b], [a, b, c], [b, a, c]):
            pl, _, info = bm.infer_map(combine(order))
            self.assertEqual(len(pl), 1, (order, pl))
            p = pl[0]
            self.assertFalse(p["is_slope"])
            self.assertEqual((p["x1"], p["x2"], p["y"]), (10.0, 50.0, y))
            self.assertEqual(p["points"], [[10.0, y], [50.0, y]])
            self.assertEqual(info["platforms"], 1)

    def test_same_x_different_height_layers_are_not_collapsed_by_interval_rule(self):
        frames = []; self._walk(frames, 0.0, 10.0, 40.0, 40.0)
        self._walk(frames, frames[-1].t + 2.0, 10.0, 40.0, 62.0)
        pl, _, _ = bm.infer_map(frames)
        self.assertEqual(sorted((p["x1"], p["x2"], p["y"]) for p in pl), [(10.0, 40.0, 40.0), (10.0, 40.0, 62.0)])

    def test_jump_contributes_only_observed_takeoff_landing_and_never_platform(self):
        low = {"id": "low", "x1": 0.0, "x2": 100.0, "y": 100.0, "points": [[0.0, 100.0], [100.0, 100.0]]}
        high = {"id": "high", "x1": 70.0, "x2": 110.0, "y": 60.0, "points": [[70.0, 60.0], [110.0, 60.0]]}
        # 手写状态验证提取器契约：只有 AIR_JUMP，不前处理成 GROUND；真实 infer_map 的 AIR_JUMP 样本不会进入拟合。
        fr = [bm.RawFrame(0.0, 80.0, 100.0, 700.0, 400.0, frozenset()),
              bm.RawFrame(0.04, 82.0, 95.0, 702.0, 392.0, frozenset(["right", "jump"])),
              bm.RawFrame(0.08, 84.0, 80.0, 704.0, 370.0, frozenset(["right"])),
              bm.RawFrame(0.12, 86.0, 70.0, 706.0, 355.0, frozenset(["right"])),
              bm.RawFrame(0.16, 88.0, 60.0, 708.0, 350.0, frozenset(["right"])),
              bm.RawFrame(0.20, 90.0, 60.0, 710.0, 350.0, frozenset(["right"]))]
        st = [bm.GROUND] + [bm.AIR_JUMP] * 4 + [bm.GROUND]
        obs, info = bm.extract_observed_jumps(fr, st, [low, high], bm.BuildConfig())
        self.assertEqual(len(obs), 1)
        self.assertEqual((obs[0]["from"], obs[0]["to"], obs[0]["kind"], obs[0]["direction"]), ("low", "high", "JUMP_UP", "right"))
        self.assertEqual((info["jump_resolved"], info["jump_same_platform"]), (1, 0))
        self.assertEqual(set(obs[0]), {"from", "to", "kind", "direction", "takeoff_ranges", "evidence"})
        # 落点平台还没有任何走路证据：只报告未解析，不造平台/边。
        obs2, info2 = bm.extract_observed_jumps(fr, st, [low], bm.BuildConfig())
        self.assertEqual(obs2, [])
        self.assertEqual(info2["jump_landing_unresolved"], 1)

    def test_observed_jump_overrides_inferred_ranges_where_it_happened(self):
        from navigator import NavigatorConfig, Platform, compute_platform_connectivity, map_data_from_document
        doc = {"platforms": [
            {"id": "low", "x1": 0.0, "x2": 120.0, "y": 100.0, "y_min": 100.0, "y_max": 100.0, "is_slope": False, "points": [[0.0, 100.0], [120.0, 100.0]]},
            {"id": "high", "x1": 0.0, "x2": 120.0, "y": 95.0, "y_min": 95.0, "y_max": 95.0, "is_slope": False, "points": [[0.0, 95.0], [120.0, 95.0]]},
        ], "ropes": []}
        md = map_data_from_document(doc, source="unit")
        cfg = NavigatorConfig()
        plain = compute_platform_connectivity(md, cfg)["edges"]
        inf = [e for e in plain if e["kind"] == "JUMP_UP" and e["from"] == "low" and e["to"] == "high" and e["direction"] == "right"]
        self.assertTrue(inf and inf[0]["takeoff_ranges"], plain)
        observed = [{"from": "low", "to": "high", "kind": "JUMP_UP", "direction": "right", "evidence": "observed_jump", "takeoff_ranges": [[20.0, 21.0]]}]
        edges = compute_platform_connectivity(md, cfg, observed_edges=observed)["edges"]
        obs = [e for e in edges if e.get("evidence") == "observed_jump"]
        self.assertEqual(len(obs), 1)
        self.assertEqual((obs[0]["takeoff_ranges"], obs[0]["direction"]), ([[20.0, 21.0]], "right"))
        remainder = [e for e in edges if e.get("evidence") == "inferred" and e["from"] == "low" and e["to"] == "high" and e["direction"] == "right"]
        for e in remainder:
            for lo, hi in e["takeoff_ranges"]:
                self.assertTrue(hi <= 20.0 + 1e-9 or lo >= 21.0 - 1e-9, ((lo, hi), "观察覆盖的起跳范围不得再输出几何猜测"))
        inferred_all = [q for e in remainder for q in e["takeoff_ranges"]]
        original_all = [q for e in inf for q in e["takeoff_ranges"]]
        self.assertTrue(inferred_all, "观察未覆盖的范围仍可保留并明确标为推断")
        self.assertLess(sum(b - a for a, b in inferred_all), sum(b - a for a, b in original_all))


class RopeFreeCollectionTests(unittest.TestCase):
    def test_legacy_rope_keys_are_ignored_byte_for_byte_in_inferred_frames(self):
        legacy = {"t": 1.0, "mx": 31.0, "my": 35.0, "ax": 705.0, "ay": 400.0, "keys": ["up"],
                  "ropes": [{"cx": 706.0, "w": 16.0, "y1": 12.0, "y2": 130.0}]}
        clean = {k: v for k, v in legacy.items() if k != "ropes"}
        with tempfile.TemporaryDirectory() as td:
            a = _write(Path(td), [legacy], name="legacy.jsonl")
            b = _write(Path(td), [clean], name="clean.jsonl")
            fa, sa = bm.load_frames(a)
            fb, sb = bm.load_frames(b)
        self.assertEqual(fa, fb)
        self.assertEqual(sa, sb)
        self.assertFalse(hasattr(fa[0], "ropes"))

    def test_only_complete_two_platform_traversal_emits_rope_without_visual_fields(self):
        low = {"id": "low", "x1": 0.0, "x2": 100.0, "y": 40.0, "points": [[0.0, 40.0], [100.0, 40.0]]}
        high = {"id": "high", "x1": 0.0, "x2": 100.0, "y": 32.0, "points": [[0.0, 32.0], [100.0, 32.0]]}
        c = bm.BuildConfig()
        only_one_end = [{"mx": 52.0, "y_top": 33.5, "y_bottom": 39.5, "anchors": [(52.0, 40.0)]}]
        both_same = [{"mx": 52.0, "y_top": 33.5, "y_bottom": 39.5, "anchors": [(52.0, 40.0), (60.0, 40.0)]}]
        self.assertEqual(bm.build_ropes(only_one_end, [low, high], c), [])
        self.assertEqual(bm.build_ropes(both_same, [low, high], c), [])
        both = [{"mx": 52.0, "y_top": 33.5, "y_bottom": 39.5, "anchors": [(52.0, 40.0), (55.0, 32.0)]},
                {"mx": 70.0, "y_top": 33.5, "y_bottom": 39.5, "anchors": [(70.0, 40.0)]}]
        ropes = bm.build_ropes(both, [low, high], c)
        self.assertEqual(len(ropes), 1)
        r = ropes[0]
        self.assertEqual((r["id"], r["x"], r["y_top"], r["y_bottom"]), ("r0", 52.0, 33.5, 39.5))
        self.assertEqual((r["low_platform_id"], r["high_platform_id"]), ("low", "high"))
        self.assertEqual((r["attach_top_y"], r["attach_bottom_y"]), (32.0, 40.0))
        self.assertFalse({"visual_top_y", "visual_bottom_y", "avg_yolo_w", "needs_jump_grab", "launch_jump"} & set(r))

    def test_checked_in_map_comes_from_traversal_without_visual_rope_fields(self):
        doc = json.loads((ROOT / "data" / "maps" / "魔法密林北郊.json").read_text(encoding="utf-8"))
        self.assertEqual(len(doc["ropes"]), 3)
        gone = {"visual_top_y", "visual_bottom_y", "avg_yolo_w", "needs_jump_grab", "launch_jump"}
        expected = {
            "r0": (21.5, "p6", "p4", (111.37, 123.37)),
            "r1": (43.67, "p16", "p15", (165.58, 180.58)),
            "r2": (90.55, "p16", "p15", (164.29, 178.58)),
        }
        for r in doc["ropes"]:
            x, low, high, attach = expected[r["id"]]
            self.assertEqual((r["x"], r["low_platform_id"], r["high_platform_id"]), (x, low, high))
            self.assertEqual((r["attach_top_y"], r["attach_bottom_y"]), attach)
            self.assertEqual((r["y_top"], r["y_bottom"], r["top_y"], r["bottom_y"]),
                             (r["climb_top_y"], r["climb_bottom_y"], r["climb_top_y"], r["climb_bottom_y"]))
            self.assertFalse(gone & set(r))
        climb_edges = [e for e in doc["connectivity"]["edges"] if str(e["kind"]).startswith("CLIMB")]
        self.assertEqual({(e["from"], e["to"], e["kind"], tuple(e["rope_ids"])) for e in climb_edges},
                         {("p6", "p4", "CLIMB_UP", ("r0",)), ("p4", "p6", "CLIMB_DOWN", ("r0",)),
                          ("p16", "p15", "CLIMB_UP", ("r1", "r2")), ("p15", "p16", "CLIMB_DOWN", ("r1", "r2"))})


class BuildMapTests(unittest.TestCase):
    def test_flat_plus_traversal_rope_has_no_visual_fields(self):
        dt = 0.04
        cfg = bm.BuildConfig()
        frames = []
        t = 0.0
        for i in range(101):                         # 下层平地 y=40, mx 10->50, 10px/s
            frames.append(bm.RawFrame(round(t, 4), round((10 + 10 * t) * 2) / 2, 40.0, 700.0, 400.0, frozenset(["right"] if i else [])))
            t += dt
        tb = t
        for _ in range(26):                          # 按住 up 纯稳态爬升 mx=52, my 40->34 (约6mm/s)
            u = min(1.0, (t - tb) / 1.0)
            my = round((40 - 6 * u) * 2) / 2
            frames.append(bm.RawFrame(round(t, 4), 52.0, my, 703.0, 400.0, frozenset(["up"])))
            t += dt
        frames.append(bm.RawFrame(round(t, 4), 52.0, 34.0, 703.0, 400.0, frozenset()))
        t += dt
        t0 = t
        for _ in range(101):                         # 上层平地 y=34, mx 52->100
            frames.append(bm.RawFrame(round(t, 4), round(min(100.0, 52 + 12 * (t - t0)) * 2) / 2, 34.0, 700.0, 400.0, frozenset(["right"])))
            t += dt
        platforms, ropes, info = bm.infer_map(frames, cfg)
        flats = [p for p in platforms if not p["is_slope"]]
        self.assertEqual(len(flats), 2)
        self.assertEqual(sorted((p["y_min"], p["x1"], p["x2"]) for p in flats), [(34.0, 52.0, 100.0), (40.0, 10.0, 50.0)])
        self.assertTrue(all(p["y_min"] == p["y_max"] and p["is_slope"] is False and len(p["points"]) == 2 for p in flats))
        self.assertEqual(len(ropes), 1)
        r = ropes[0]
        self.assertAlmostEqual(r["mx"], 52.0)
        # 无视觉标注：可爬范围就是实际走过的稳定爬升 y，兼容别名指向同一范围；拓扑来自上下接地。
        self.assertGreaterEqual(r["climb_top_y"], 34.0)
        self.assertLessEqual(r["climb_bottom_y"], 39.5)
        self.assertEqual((r["y_top"], r["y_bottom"]), (r["climb_top_y"], r["climb_bottom_y"]))
        self.assertEqual((r["x"], r["top_y"], r["bottom_y"]), (52.0, r["y_top"], r["y_bottom"]))
        self.assertLess(r["climb_bottom_y"], r["attach_bottom_y"])       # 纯爬升帧不含接地等待帧
        self.assertEqual((r["low_platform_id"], r["high_platform_id"]), ("p1", "p0"))
        self.assertEqual((r["attach_bottom_y"], r["attach_top_y"]), (40.0, 34.0))
        for gone in ("visual_top_y", "visual_bottom_y", "needs_jump_grab", "avg_yolo_w", "launch_jump"):
            self.assertNotIn(gone, r)
        self.assertGreaterEqual(info["qualified_seeds"], 2)
        self.assertGreaterEqual(info["stable_episodes"], 2)

    def test_rope_merge_close_x_keeps_max_coverage_without_visual_stats(self):
        runs = [bm.RopeRun(52.0, 30.0, 40.0, {1, 2}, [(51.0, 40.0), (52.0, 29.0)]),
                bm.RopeRun(53.2, 28.0, 41.0, {5}, [(53.0, 42.0)]),
                bm.RopeRun(70.0, 10.0, 25.0, {8}, [])]
        merged = bm.merge_rope_runs(runs, bm.BuildConfig())
        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(merged[0]["mx"], 52.6)
        self.assertEqual((merged[0]["y_top"], merged[0]["y_bottom"]), (28.0, 41.0))
        self.assertEqual(merged[0]["anchors"], [(51.0, 40.0), (52.0, 29.0), (53.0, 42.0)])
        self.assertTrue(all(not any(k.startswith("visual") or "yolo" in k or k == "widths" for k in m) for m in merged))

    def test_gentle_monotone_slope_is_fitted_as_ordered_polyline(self):
        dt = 0.04
        frames = []
        for i in range(206):                         # 缓坡 y=40+0.25*(x-10)（旧算法会因y持续变化全部丢弃）
            t = i * dt
            x = min(90.0, 10 + 10 * t)
            y = 40 + 0.25 * (x - 10)
            frames.append(bm.RawFrame(round(t, 4), round(x * 2) / 2, round(y * 2) / 2, 700.0, 400.0, frozenset(["right"])))
        platforms, _ropes, info = bm.infer_map(frames)
        self.assertEqual(len(platforms), 1, platforms)
        p = platforms[0]
        self.assertTrue(p["is_slope"])
        self.assertEqual((p["x1"], p["x2"]), (10.0, 90.0))
        pts = p["points"]
        self.assertAlmostEqual(p["y_min"], 40.1, delta=0.5)
        self.assertEqual(p["y_max"], max(q[1] for q in pts))
        self.assertAlmostEqual(p["y"], bm._poly_y_at(pts, 50.0), delta=0.02)
        self.assertGreater(len(pts), 20, "斜坡必须保留按x分箱后的完整有序折线")
        self.assertTrue(all(pts[i + 1][0] > pts[i][0] for i in range(len(pts) - 1)))
        self.assertEqual(p["y_min"], min(q[1] for q in pts))
        self.assertEqual(p["y_max"], max(q[1] for q in pts))
        # 内部点贴合真实坡面；端点因轻量[1,2,1]平滑可略向内收
        for x in (20.0, 35.0, 50.0, 70.0, 85.0):
            self.assertAlmostEqual(bm._poly_y_at(pts, x), 40 + 0.25 * (x - 10), delta=0.45)
        self.assertEqual((info["slopes"], info["flats"]), (1, 0))

    def test_jump_arc_is_never_ground_and_same_flat_surface_merges_across_landing(self):
        dt = 0.04
        frames = []

        def add(t, x, y, keys=(), ay=400.0):
            frames.append(bm.RawFrame(round(t, 4), float(x), float(y), 700.0, ay, frozenset(keys)))

        t = 0.0
        for _ in range(61):                          # 平地 y40 x10->34
            add(t, round((10 + 10 * t) * 2) / 2, 40, ("right",))
            t += dt
        tj = t
        air_ids = []
        while t - tj < 0.70:                         # 跳跃抛物线（y变化）不能形成平台，也不能扩展平地边界
            u = t - tj
            # 与实机一致：jump 只在起跳初段按住~0.12s，之后松开；仍必须一直判为空中直到落地稳定
            keys = ("right", "jump") if u < 0.12 else ("right",)
            air_ids.append(len(frames))
            add(t, round((34 + 6 * u / 0.70) * 2) / 2, round((40 - 12 * (4 * u * (0.70 - u)) / 0.49) * 2) / 2, keys)
            t += dt
        for _ in range(30):                          # 落在x40继续走的短地面段：与起跳前同一 y(x) 平面 -> 合并
            add(t, round((40 + 10 * (t - tj - 0.70)) * 2) / 2, 40, ("right",))
            t += dt
        gi, states, _act = bm.annotate_frame_actions(frames, [], bm.BuildConfig())
        self.assertTrue(all(i not in set(gi) for i in air_ids), "整个跳跃弧线（含松键后的下落）必须剔除")
        self.assertTrue(any(states[i] == bm.AIR_JUMP for i in air_ids if frames[i].keys == frozenset(["right"])))
        platforms, _ropes, info = bm.infer_map(frames)
        # 起跳沿到落地确认之间的空中帧全部剔除：只留下起跳前的地面与确认落地后的地面两条平地；
        # 被剔除弧线里的 x=34..42/y!=40 绝不参与任何平台或边界扩展。
        self.assertEqual(len(platforms), 2, platforms)
        self.assertEqual([(p["is_slope"], p["y_min"], p["y_max"], p["x1"], p["x2"]) for p in platforms],
                         [(False, 40.0, 40.0, 10.0, 34.0), (False, 40.0, 40.0, 42.0, 52.0)])
        self.assertTrue(all(p["points"] == [[p["x1"], 40.0], [p["x2"], 40.0]] for p in platforms))
        self.assertEqual(info["flats"], 2)

    def test_knockback_freefall_and_vertical_frames_do_not_make_platforms(self):
        dt = 0.04
        frames = []

        def add(t, x, y, keys=("right",)):
            frames.append(bm.RawFrame(round(t, 4), round(x * 2) / 2, round(y * 2) / 2, 700.0, 400.0, frozenset(keys)))

        t = 0.0
        for _ in range(66):                          # 原平台 y40 走2.6s
            add(t, 10 + 8 * t, 40.0)
            t += dt
        tk = t
        while t - tk < 0.90:                         # 被怪击飞/斜向抛落：向上再向下、同时水平移动；无 jump 键
            u = (t - tk) / 0.90
            add(t, 31 + 10 * u, 40 - 9 * math.sin(math.pi * u) + 17 * u)
            t += dt
        tl = t
        for _ in range(80):                          # 落到下层 y57 稳定走3.2s
            add(t, 41 + 4 * (t - tl), 57.0)
            t += dt
        platforms, _ropes, info = bm.infer_map(frames)
        self.assertEqual([(p["y_min"], p["y_max"]) for p in platforms], [(40.0, 40.0), (57.0, 57.0)], platforms)
        self.assertTrue(all(p["is_slope"] is False and len(p["points"]) == 2 for p in platforms))
        self.assertTrue(all(abs(p["y"] - 48.5) > 3.0 for p in platforms), "击飞/下落轨迹不能成为新平台")
        self.assertEqual(info["qualified_seeds"], 2)

    def test_noise_fragments_and_missing_or_bad_lines(self):
        recs = []
        t = 0.0
        for _ in range(60):                          # 合法平地 y40 持续2.36s x变化
            recs.append(_rec(t, round((10 + 8 * t) * 2) / 2, 40.0, ("right",)))
            t += 0.04
        recs.append(_rec(t, None, None, ("right",)))
        recs.append({"t": t + 0.04, "mx": 31.0, "my": None, "keys": ["right"]})
        recs.append(_rec(t + 0.08, 100.0, 60.0, ("right",)))        # 仅1帧误触
        recs.append(_rec(t + 0.12, 100.5, 60.0, ("right",)))        # 0.04s 短碎片，不能自己成为平台也不能附着到y40
        for k in range(5):                                            # 0.2s 零x跨度站立，不是新平台
            recs.append(_rec(t + 0.2 + 0.04 * k, 80.0, 70.0, ()))
        with tempfile.TemporaryDirectory() as td:
            p = _write(Path(td), recs, raw_extra="{broken json}\n")
            frames, stats = bm.load_frames(p)
            self.assertEqual(stats["bad_lines"], 1)
            self.assertEqual(stats["missing_dot"], 2)
            platforms, ropes, info = bm.infer_map(frames)
            self.assertEqual(len(platforms), 1, platforms)
            p0 = platforms[0]
            self.assertEqual((p0["y_min"], p0["y_max"], p0["is_slope"]), (40.0, 40.0, False))
            self.assertLess(p0["x1"], p0["x2"])
            self.assertEqual(ropes, [])
            self.assertEqual(len(platforms), 1)
            self.assertGreaterEqual(info["ignored_unqualified"], 1)

    def test_cli_writes_map_json_preview_and_navigator_can_load(self):
        dt = 0.04
        recs = []
        t = 0.0
        for _ in range(80):                          # 平地 + 纯垂直绳段
            recs.append(_rec(t, round((10 + 8 * t) * 2) / 2, 40.0, ("right",)))
            t += dt
        tb = t
        for _ in range(26):
            u = min(1.0, (t - tb) / 1.0)
            my = round((40 - 8 * u) * 2) / 2
            # 新采集只有位置/锚点/按键；爬升只写实际走过的世界轨迹，没有视觉框。
            recs.append(_rec(t, 31.0, my, ("up",), ax=705.0))
            t += dt
        t_upper = t
        for _ in range(80):                          # 爬到上层后离开绳并稳定走动：提供另一端平台锚点
            recs.append(_rec(t, round((31.0 + 8 * (t - t_upper)) * 2) / 2, 32.0, ("right",), ax=705.0))
            t += dt
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inp = _write(tmp, recs, name="测试坡_20261222_120000.jsonl")
            out_dir = tmp / "maps"
            r = subprocess.run([sys.executable, str(SCRIPTS / "build_map.py"), str(inp), "--out-dir", str(out_dir)], capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr[:500])
            json_path = out_dir / "测试坡.json"
            html_path = out_dir / "测试坡_preview.html"
            self.assertTrue(json_path.is_file())
            self.assertTrue(html_path.is_file() and html_path.stat().st_size > 15000)
            self.assertFalse((out_dir / "测试坡_preview.png").exists(), "不再生成 PNG 预览")
            page = html_path.read_text(encoding="utf-8")
            self.assertTrue(page.startswith("<!DOCTYPE html>"))
            self.assertIn("测试坡 · 平台连通性多种视图对比", page)
            self.assertIn("真实空间叠加图", page)
            self.assertIn("分层拓扑有向图", page)
            doc = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["map_name"], "测试坡")
            self.assertEqual(doc["coord_space"], "minimap")
            self.assertEqual(len(doc["platforms"]), 2)
            self.assertEqual(len(doc["ropes"]), 1)
            rope = doc["ropes"][0]
            self.assertEqual((rope["y_top"], rope["y_bottom"], rope["top_y"], rope["bottom_y"]),
                             (rope["climb_top_y"], rope["climb_bottom_y"], rope["climb_top_y"], rope["climb_bottom_y"]))
            self.assertEqual(rope["attach_bottom_y"], 40.0)
            self.assertGreaterEqual(rope["climb_top_y"], 32.0)
            self.assertLess(rope["climb_bottom_y"], rope["attach_bottom_y"])
            for gone in ("visual_top_y", "visual_bottom_y", "needs_jump_grab", "avg_yolo_w", "launch_jump"):
                self.assertNotIn(gone, rope)
            self.assertTrue(all("ropes" not in json.loads(line) for line in inp.read_text(encoding="utf-8").splitlines()))
            # 平台/绳子定稿后连通图已由 build_map 写入产物；Navigator 加载即得到权威图，不在 init 现场建。
            self.assertIn("connectivity", doc)
            self.assertEqual(doc["connectivity"]["version"], 1)
            self.assertIsInstance(doc["connectivity"]["edges"], list)
            self.assertEqual(doc["connectivity"]["params"]["jump_max_height_px"], 75.0)
            # 直接交给 navigator.load_map：可爬范围来自轨迹，接地拓扑仍显式保留。
            md = load_map(json_path)
            self.assertIsInstance(md.platforms[0], Platform)
            self.assertIsNotNone(md.connectivity)
            lower = next(pf for pf in md.platforms if pf.y == 40.0)
            upper = next(pf for pf in md.platforms if pf.y == 32.0)
            self.assertEqual((lower.x1, lower.x2), (10.0, 35.5))
            self.assertGreaterEqual(upper.x1, 30.0)
            rp = md.ropes[0]
            self.assertEqual((rp.x, rp.top_y, rp.bottom_y, rp.attach_bottom_y),
                             (31.0, rope["climb_top_y"], rope["climb_bottom_y"], 40.0))
            kinds = {(e["from"], e["to"], e["kind"]) for e in doc["connectivity"]["edges"] if e["kind"].startswith("CLIMB")}
            self.assertEqual(kinds, {(lower.id, upper.id, "CLIMB_UP"), (upper.id, lower.id, "CLIMB_DOWN")})


    def test_preview_html_is_self_contained_and_embeds_final_map_for_all_views(self):
        import re
        doc = json.loads((ROOT / "data" / "maps" / "魔法密林北郊.json").read_text(encoding="utf-8"))
        conn = doc.get("connectivity")
        self.assertIsInstance(conn, dict)
        self.assertGreater(len(conn.get("edges") or []), 0)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "preview.html"
            bm.render_preview([], doc["platforms"], doc["ropes"], out, title="魔法密林北郊", connectivity=conn)
            page = out.read_text(encoding="utf-8")
        self.assertNotIn("__MAP_DATA__", page)
        self.assertNotIn("__MAP_TITLE__", page)
        self.assertNotRegex(page, r"<script[^>]+src=|<link[^>]+href=|@import|url\(['\"]?https?://")
        m = re.search(r"^const MAP_DATA = (.*);\s*$", page, re.M)
        self.assertIsNotNone(m)
        embedded = json.loads(m.group(1))
        self.assertEqual(embedded, doc)
        # 四个视图并存；真实空间、分层有向图均由注入数据动态渲染，不含 demo 的魔法密林硬编码坐标。
        for marker in ("1. 真实空间叠加图", "邻接矩阵", "3. 分层拓扑有向图", "纯平台/绳子骨架",
                       "function drawSpatial", "function drawLayered", "const _bounds =", "const _gridStep =",
                       "observed_jump", "inferred"):
            self.assertIn(marker, page)
        self.assertNotIn("p14 / p15 高度贴合易抖动", page)
        self.assertNotIn("const minX = 6, maxX = 132", page)
        # HTML 转义与脚本闭合安全：任意地图名不能注入标签或提前结束 data script。
        with tempfile.TemporaryDirectory() as td:
            evil = Path(td) / "evil.html"
            bm.render_preview([], doc["platforms"], doc["ropes"], evil, title="</script><b>x&y</b>", connectivity=conn)
            text = evil.read_text(encoding="utf-8")
        self.assertIn("<title>&lt;/script&gt;&lt;b&gt;x&amp;y&lt;/b&gt;", text)
        self.assertEqual(text.count("</script>"), 1)

    def test_no_bottom_floor_connectivity_guess_two_walked_ends_stay_separate(self):
        """删除底部连通推断：即使中间有绳底落在同层，也只输出实际持续2s走过的左右两段平地，不跨空档造整条底地板。"""
        dt = 0.04
        frames = []

        def add(t, x, y, keys):
            frames.append(bm.RawFrame(round(t, 4), float(x), float(y), 700.0, 400.0, frozenset(keys)))

        t = 0.0
        while t < 2.40:                              # 底部左端稳定走动 2.4s
            add(t, 29.5 + 4.0 * t, 157.2, ("right",))
            t += dt
        t += 3.0
        tu = t
        while t - tu < 1.60:                         # 下降前确实站在上层平台走动，提供高端锚点
            add(t, 80.5 + 5.0 * (t - tu), 143.5, ("right",))
            t += dt
        t += 0.20
        tb = t
        drop = 8.0
        duration = drop / 6.0                        # 稳态下降约6mm/s（纯垂直，不是地面帧）
        while t - tb < duration:
            u = (t - tb) / duration
            add(t, 80.5, 143.5 + drop * u, ("down",))
            t += dt
        t += 0.20                                    # 落地后短停即继续走，仍满足锚点连续性
        tr = t
        while t - tr < 2.40:                         # 底部右端稳定走动 2.4s
            u = (t - tr) / 2.40
            add(t, 126.5 - 15.0 * u, 157.2, ("left",))
            t += dt
        pl, ropes, info = bm.infer_map(frames)
        bottom = sorted([(p["x1"], p["x2"], p["y_min"], p["y_max"]) for p in pl if p["y_min"] > 156.5])
        self.assertEqual(len(bottom), 2, pl)
        self.assertAlmostEqual(bottom[0][0], 29.5, delta=0.1)
        self.assertAlmostEqual(bottom[0][1], 39.1, delta=0.6)
        self.assertAlmostEqual(bottom[1][0], 111.5, delta=0.6)
        self.assertAlmostEqual(bottom[1][1], 126.5, delta=0.1)
        self.assertTrue(all(y1 == y2 == 157.2 for _x1, _x2, y1, y2 in bottom))
        self.assertGreater(bottom[1][0] - bottom[0][1], 60.0, "中间未走过的空档必须保持断开")
        self.assertTrue(all(p["is_slope"] is False for p in pl))
        self.assertNotIn("bottom_floor", info)
        self.assertEqual(len(ropes), 1)
        self.assertGreaterEqual(ropes[0]["climb_top_y"], 143.5)
        self.assertLessEqual(ropes[0]["climb_top_y"], 145.0)
        self.assertGreater(ropes[0]["climb_bottom_y"], 150.5)
        self.assertLessEqual(ropes[0]["climb_bottom_y"], 152.0)
        self.assertEqual((ropes[0]["attach_top_y"], ropes[0]["attach_bottom_y"]), (143.5, 157.2))
        self.assertNotEqual(ropes[0]["low_platform_id"], ropes[0]["high_platform_id"])

    def test_no_args_batch_builds_every_jsonl_in_recordings_dir_and_skips_subdirs(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            rec_dir = data_dir / "recordings"
            (rec_dir / "_invalid").mkdir(parents=True)
            for name, y0 in (("甲图", 40.0), ("乙图", 50.0)):
                recs = []
                t = 0.0
                for _ in range(70):
                    recs.append(_rec(t, round((10 + 6 * t) * 2) / 2, y0, ("right",)))
                    t += 0.04
                _write(rec_dir, recs, name=f"{name}.jsonl")
            _write(rec_dir / "_invalid", [_rec(0.0, 10.0, 20.0)], name="不应生成.jsonl")
            buf = io.StringIO()
            argv = ["build_map.py"]  # 无 input 参数
            with mock.patch.object(bm.cfg, "DATA_DIR", data_dir), mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
                rc = bm.main()
            log = buf.getvalue()
            self.assertEqual(rc, 0, log)
            maps = sorted(p.name for p in (data_dir / "maps").glob("*.json"))
            self.assertEqual(maps, ["乙图.json", "甲图.json"])
            self.assertTrue((data_dir / "maps" / "甲图_preview.html").is_file())
            self.assertTrue((data_dir / "maps" / "乙图_preview.html").is_file())
            self.assertEqual(list((data_dir / "maps").glob("*.png")), [], "批处理也不再写预览 PNG")
            self.assertFalse((data_dir / "maps" / "不应生成.json").exists())
            self.assertIn("批量完成", log)
            # 指定目录等价于该目录全部（忽略子目录）；显式单文件仍可用
            self.assertEqual([p.name for p in bm.discover_recordings(rec_dir)], ["乙图.jsonl", "甲图.jsonl"])
            self.assertEqual([p.name for p in bm.discover_recordings(rec_dir / "乙图.jsonl")], ["乙图.jsonl"])
            self.assertEqual(bm.discover_recordings(rec_dir / "不存在.jsonl"), [])

    def test_batch_mode_rejects_name_override(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            rec_dir = data_dir / "recordings"
            rec_dir.mkdir(parents=True)
            _write(rec_dir, [_rec(0.0, 10.0, 40.0)], name="a.jsonl")
            _write(rec_dir, [_rec(0.0, 10.0, 40.0)], name="b.jsonl")
            err = io.StringIO()
            with mock.patch.object(bm.cfg, "DATA_DIR", data_dir), mock.patch.object(sys, "argv", ["build_map.py", "--name", "x"]), contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    bm.main()
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("--name", err.getvalue())


class PlatformPolylineCompatTests(unittest.TestCase):
    """navigator.Platform 的最小兼容升级：points 读取 + y_at 线性插值，无 points 退化固定 y。"""

    def test_platform_y_at_interpolates_and_legacy_fixed_y(self):
        legacy = Platform("old", 0.0, 10.0, 5.0)
        self.assertIsNone(legacy.points)
        self.assertEqual([legacy.y_at(x) for x in (-3.0, 0.0, 2.5, 10.0, 99.0)], [5.0] * 5)
        slope = Platform("s", 0.0, 10.0, 5.0, points=((0.0, 0.0), (4.0, 8.0), (10.0, 20.0)))
        self.assertEqual(slope.points, ((0.0, 0.0), (4.0, 8.0), (10.0, 20.0)))
        self.assertEqual(slope.y_at(0.0), 0.0)
        self.assertEqual(slope.y_at(2.0), 4.0)
        self.assertEqual(slope.y_at(4.0), 8.0)                 # 折线顶点
        self.assertEqual(slope.y_at(7.0), 14.0)                # 第二段线性插值
        self.assertEqual(slope.y_at(-5.0), 0.0)                # 范围外钳制端点
        self.assertEqual(slope.y_at(50.0), 20.0)
        self.assertEqual((slope.x1, slope.x2, slope.y), (0.0, 10.0, 5.0))   # 其余字段/用法不变

    def test_platform_rejects_bad_points_without_touching_legacy(self):
        with self.assertRaises(ValueError):
            Platform("bad", 0.0, 10.0, 1.0, points=((0.0, 1.0),))
        with self.assertRaises(ValueError):
            Platform("bad", 0.0, 10.0, 1.0, points=((0.0, 1.0), (0.0, 2.0)))
        with self.assertRaises(ValueError):
            Platform("bad", 0.0, 10.0, 1.0, points=((0.0, float("nan")), (1.0, 2.0)))
        with self.assertRaises(ValueError):
            Platform("bad", 0.0, 10.0, 1.0).y_at(float("inf"))

    def test_load_map_reads_points_and_points_only_slope(self):
        doc = {"platforms": [
            {"id": "flat", "x1": 0.0, "x2": 5.0, "y_min": 3.0, "y_max": 3.0, "is_slope": False, "points": [[0.0, 3.0], [5.0, 3.0]], "y": 3.0},
            {"id": "slope", "x1": 10.0, "x2": 20.0, "y_min": 40.0, "y_max": 60.0, "is_slope": True,
             "points": [[10.0, 40.0], [14.0, 44.0], [20.0, 60.0]]},          # 新格式可无 y：取中点插值作兼容锚
            {"id": "legacy", "x1": 30.0, "x2": 40.0, "y": 7.0},             # 旧地图无 points
        ], "ropes": []}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            md = load_map(p)
        by = {q.id: q for q in md.platforms}
        self.assertEqual(by["flat"].points, ((0.0, 3.0), (5.0, 3.0)))
        self.assertEqual(by["flat"].y_at(2.5), 3.0)
        self.assertEqual(by["slope"].points, ((10.0, 40.0), (14.0, 44.0), (20.0, 60.0)))
        self.assertEqual(by["slope"].y_at(12.0), 42.0)
        self.assertEqual(by["slope"].y_at(17.0), 52.0)
        self.assertEqual((by["slope"].x1, by["slope"].x2), (10.0, 20.0))
        self.assertAlmostEqual(by["slope"].y, 44.0 + (60.0 - 44.0) * (15.0 - 14.0) / 6.0)   # x=15 在第二段插值
        self.assertIsNone(by["legacy"].points)
        self.assertEqual(by["legacy"].y_at(33.0), 7.0)


class RealRecordingGroundMapAcceptanceTests(unittest.TestCase):
    """魔法密林北郊.jsonl 实机录制验收：仅离线读日志/计算，不抓屏、不碰键。"""

    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "data" / "recordings" / "魔法密林北郊.jsonl"
        cls.frames, cls.stats = bm.load_frames(cls.path)
        cls.cfg = bm.BuildConfig()
        cls.runs = bm.detect_rope_runs(cls.frames, cls.cfg)
        cls.ground_idx, cls.states, cls.act = bm.annotate_frame_actions(cls.frames, cls.runs, cls.cfg)
        cls.platforms, cls.ropes, cls.info = bm.infer_map(cls.frames, cls.cfg)
        cls.by_id = {p["id"]: p for p in cls.platforms}
        cls.ground_set = set(cls.ground_idx)

    def _ids_between(self, t0, t1):
        return [i for i, f in enumerate(self.frames) if t0 - 1e-9 <= f.t <= t1 + 1e-9]

    def test_states_partition_and_only_ground_enters_fit(self):
        n = len(self.frames)
        self.assertEqual(n, len(self.states))
        self.assertEqual(self.act["ground_frames"], len(self.ground_idx))
        self.assertEqual(self.act["ground_frames"] + self.act["jump_frames"] + self.act["rope_frames"]
                         + self.act["passive_frames"] + self.act["self_motion_frames"], n)
        self.assertEqual(self.info["platforms"], len(self.platforms))
        self.assertTrue(set(self.ground_idx) <= set(range(n)))
        self.assertTrue(all(self.states[i] == bm.GROUND for i in self.ground_idx))
        self.assertTrue(all(self.states[i] != bm.GROUND for i in range(n) if i not in self.ground_set))
        self.assertGreater(self.act["rope_frames"], 200)
        self.assertGreater(self.act["jump_frames"], 300)
        self.assertGreater(self.act["passive_frames"], 50)
        self.assertGreater(self.act["self_motion_frames"], 100)

    def test_active_jump_stays_airborne_after_key_release_and_downjump_covered(self):
        # 这些区间里 jump 已松开（键位仅剩 right/left/down 或无键），但角色仍在上升/顶点/下落。
        released_after_air = [(73.781, 74.141), (83.221, 83.561), (109.914, 109.994),
                              (115.313, 115.553), (154.141, 154.441), (202.713, 203.033)]
        for t0, t1 in released_after_air:
            ids = self._ids_between(t0, t1)
            self.assertTrue(ids, (t0, t1))
            self.assertTrue(all("jump" not in self.frames[i].keys for i in ids), (t0, t1))
            self.assertTrue(all(i not in self.ground_set for i in ids), f"松键后仍在空中却被当地面: {t0}..{t1}")
            self.assertTrue(all(self.states[i] in (bm.AIR_JUMP, bm.ROPE) for i in ids))
        # down+jump: 按下沿起（含短暂停留、松开后上升再坠落、落地确认）全部非地面。
        for t0, t1 in [(189.633, 190.100), (195.395, 196.070), (197.073, 197.713),
                       (200.273, 200.753), (202.595, 203.033), (203.393, 204.233)]:
            ids = self._ids_between(t0, t1)
            self.assertTrue(ids)
            self.assertTrue(all(i not in self.ground_set for i in ids), f"down+jump 窗口漏帧: {t0}..{t1}")
            self.assertTrue(all(self.states[i] == bm.AIR_JUMP for i in ids), (t0, t1))

    def test_rope_climb_entry_steady_top_and_hang_are_all_non_ground(self):
        climbs = [(19.741, 21.541), (23.701, 25.301), (53.381, 53.861), (55.581, 57.381),
                  (63.662, 65.781), (175.899, 177.421), (211.074, 212.753)]
        for t0, t1 in climbs:
            ids = self._ids_between(t0, t1)
            self.assertTrue(ids)
            self.assertTrue(all(i not in self.ground_set for i in ids), f"爬绳帧漏剔除: {t0}..{t1}")
            self.assertTrue(all(self.states[i] in (bm.ROPE, bm.AIR_JUMP) for i in ids))
        # up+jump 抓绳/加速进入与到顶 left+up/right+up 均归 ROPE；松手后的离绳下落归 AIR_JUMP。
        rope_ids = [i for i, st in enumerate(self.states) if st == bm.ROPE]
        self.assertTrue(any("jump" in self.frames[i].keys for i in rope_ids), "抓绳加速进入帧应覆盖")
        for t in (21.461, 57.301, 65.701, 177.381):
            i = min(range(len(self.frames)), key=lambda q: abs(self.frames[q].t - t))
            self.assertEqual(self.states[i], bm.ROPE, (t, self.states[i]))
        # 录制最后停在绳上且已松开 up：仍属未结束的抓绳/攀爬复合态，不得当作地面站立平台。
        tail = self._ids_between(211.95, self.frames[-1].t)
        self.assertTrue(tail and all(i not in self.ground_set for i in tail))
        self.assertTrue(all(self.states[i] in (bm.ROPE, bm.AIR_JUMP) for i in tail))
        self.assertFalse(any(p["x1"] > 90.0 and p["x2"] - p["x1"] < 0.2 for p in self.platforms))

    def test_five_suspected_passive_flights_and_natural_falls_are_removed(self):
        # info 中应恰为：5段疑似击飞 + 走落(32s) + 地面小坎急坠(171s) 共7段被动/坠落。
        got = [tuple(round(v, 2) for v in ep) for ep in self.act["passive_episodes"]]
        self.assertEqual(len(got), 7, got)
        expected_seed_span = [(22.94, 23.34), (31.94, 32.38), (86.54, 86.74), (101.83, 102.35),
                              (150.82, 150.94), (171.26, 171.38), (174.86, 175.18)]
        self.assertEqual(len(got), len(expected_seed_span))
        for (a, b), (e0, e1) in zip(got, expected_seed_span):
            self.assertLessEqual(a, e0 + 1e-6, (got, expected_seed_span))
            self.assertGreaterEqual(b, e1 - 1e-6, (got, expected_seed_span))
        # 五段疑似击飞的完整轨迹（包含无输入自移的起飞前段与右/左键仍在按的滞空段）。
        flights = [(22.94, 23.34), (86.38, 86.82), (101.83, 102.43), (150.67, 151.10), (174.82, 175.21)]
        for t0, t1 in flights:
            ids = self._ids_between(t0, t1)
            self.assertTrue(ids)
            self.assertTrue(all(i not in self.ground_set for i in ids), f"疑似击飞漏剔除: {t0}..{t1}")
            self.assertTrue(all(self.states[i] in (bm.AIR_PASSIVE, bm.SELF_MOTION) for i in ids), (t0, t1))
        # 走落/自然下坠与小坎急坠无 jump 键也不得当地面。
        for t0, t1 in [(31.95, 32.40), (171.27, 171.41)]:
            ids = self._ids_between(t0, t1)
            self.assertTrue(ids and all(self.states[i] == bm.AIR_PASSIVE for i in ids), (t0, t1))
        # 纯无输入自移段（如 109.23..109.47 的漂移）不参与拟合。
        ids = self._ids_between(109.24, 109.46)
        self.assertTrue(ids and all(self.states[i] == bm.SELF_MOTION for i in ids))

    def test_platform_schema_polyline_invariants_and_navigator_roundtrip(self):
        self.assertEqual(len(self.platforms), 10)
        required = {"id", "x1", "x2", "y_min", "y_max", "is_slope", "points"}
        ids = [p["id"] for p in self.platforms]
        self.assertEqual(ids, [f"p{i}" for i in range(len(ids))])
        for p in self.platforms:
            self.assertTrue(required <= set(p), p.keys())
            self.assertIsInstance(p["is_slope"], bool)
            pts = p["points"]
            self.assertGreaterEqual(len(pts), 2)
            self.assertTrue(all(len(q) == 2 and all(math.isfinite(v) for v in q) for q in pts))
            self.assertTrue(all(pts[i + 1][0] > pts[i][0] for i in range(len(pts) - 1)), p["id"])
            self.assertEqual((p["x1"], p["x2"]), (pts[0][0], pts[-1][0]))
            self.assertEqual(p["y_min"], min(q[1] for q in pts))
            self.assertEqual(p["y_max"], max(q[1] for q in pts))
            self.assertLessEqual(p["y_min"], p["y_max"])
            if p["is_slope"]:
                self.assertGreater(len(pts), 2, "斜坡必须保留完整有序折线点")
                self.assertGreater(p["y_max"] - p["y_min"], self.cfg.flat_y_range_mm)
                self.assertAlmostEqual(p["y"], bm._poly_y_at(pts, (p["x1"] + p["x2"]) / 2.0), delta=0.011)
            else:
                self.assertEqual(len(pts), 2)
                self.assertEqual(pts[0][1], pts[1][1])
        self.assertEqual((self.info["slopes"], self.info["flats"]), (10, 0))
        self.assertEqual(len(self.ropes), 3)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "map.json"
            path.write_text(json.dumps({"map_name": "t", "coord_space": "minimap", "platforms": self.platforms, "ropes": self.ropes}, ensure_ascii=False), encoding="utf-8")
            md = load_map(path)
        self.assertEqual(len(md.platforms), len(self.platforms))
        for raw, pf in zip(self.platforms, md.platforms):
            self.assertEqual(pf.id, raw["id"])
            self.assertEqual(pf.points, tuple(tuple(q) for q in raw["points"]))
            for x in (raw["x1"], (raw["x1"] + raw["x2"]) / 2.0, raw["x2"]):
                self.assertAlmostEqual(pf.y_at(x), bm._poly_y_at(raw["points"], x), places=9)
                if raw["x1"] <= x <= raw["x2"]:
                    self.assertAlmostEqual(pf.y_at(x), bm._poly_y_at(raw["points"], x), places=9)

    def test_bottom_p10_to_p14_merge_into_one_continuous_slope(self):
        bottom = [p for p in self.platforms if p["x1"] < 12.0 and p["x2"] > 124.0]
        self.assertEqual(len(bottom), 1, self.platforms)
        b = bottom[0]
        self.assertTrue(b["is_slope"])
        self.assertAlmostEqual(b["x1"], 10.58, delta=0.1)
        self.assertAlmostEqual(b["x2"], 125.86, delta=0.1)
        self.assertGreater(len(b["points"]), 80, "覆盖整条长坡的密集有序折线")
        # 旧 p10~p14 的 x 位置全部落在同一条连续折线上，且 y(x) 随 x 整体平滑下降（世界 y 向上）。
        for x in (15.0, 36.58, 56.58, 85.58, 111.69, 120.27):
            self.assertTrue(b["x1"] <= x <= b["x2"])
        self.assertAlmostEqual(bm._poly_y_at(b["points"], 10.58), 180.58, delta=0.15)
        self.assertAlmostEqual(bm._poly_y_at(b["points"], 125.86), 172.63, delta=0.35)
        self.assertGreater(b["y_max"] - b["y_min"], 8.0)
        # 平滑后相邻点的跳变受控，不是把原始噪声逐点折线原样输出
        pts = b["points"]
        steps = [abs(pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
        self.assertLess(max(steps), 1.2)
        for x in (20.0, 45.0, 70.0, 100.0, 120.0):
            self.assertGreater(bm._poly_y_at(pts, x - 2.0), bm._poly_y_at(pts, x + 2.0) - 0.05)

    def test_p1_p2_p3_quantized_fragments_now_one_polyline(self):
        cover = []
        for p in self.platforms:
            if not (p["x1"] <= 82.5 and p["x2"] >= 89.6):
                continue
            pts = p["points"]
            if 101.0 <= bm._poly_y_at(pts, 83.7) <= 102.3 and 101.0 <= bm._poly_y_at(pts, 89.5) <= 102.5:
                cover.append(p)
        self.assertEqual(len(cover), 1, [(p["id"], p["x1"], p["x2"]) for p in cover])
        p = cover[0]
        self.assertTrue(p["is_slope"])
        self.assertLessEqual(p["x1"], 81.29)
        self.assertGreaterEqual(p["x2"], 90.53)
        self.assertGreaterEqual(len(p["points"]), 20)
        # 整段连续、不再有 y≈101.75/102.6 的多个窄碎平台
        narrow = [q for q in self.platforms if q["is_slope"] is False and q["y_min"] > 101.0 and q["y_max"] < 103.0]
        self.assertEqual(narrow, [])
        slopes_near = [q for q in self.platforms if q["x1"] > 80.0 and q["x2"] < 92.0 and 101.0 < q["y_min"] < 103.0]
        self.assertEqual(slopes_near, [])

    def test_p6_region_is_pure_ground_ridge_not_downjump_airborne_tail(self):
        targets = [p for p in self.platforms if p["x1"] <= 81.0 and p["x2"] >= 90.0 and 131.5 < p["y_min"] < 133.5 and 134.5 < p["y_max"] < 137.0]
        self.assertEqual(len(targets), 1)
        p = targets[0]
        self.assertTrue(p["is_slope"])
        self.assertEqual((p["x1"], p["x2"]), (80.4, 90.69))
        self.assertNotAlmostEqual(p["x2"], 84.58, places=2)
        # t=195.51 起 down+jump 的竖直读数 my≈132.58 属于空中；地面拟合在 x=84.58 处应为坡面上的 133.5。
        air = self._ids_between(195.50, 195.66)
        self.assertTrue(air and all(i not in self.ground_set for i in air))
        self.assertTrue(all(abs(self.frames[i].my - 132.58) < 0.2 for i in air))
        air_xy = {(round(self.frames[i].mx, 2), round(self.frames[i].my, 2)) for i in air}
        self.assertIn((84.58, 132.58), air_xy)
        self.assertNotIn([84.58, 132.58], p["points"])
        self.assertGreater(p["y_at"](84.58) if callable(p.get("y_at")) else bm._poly_y_at(p["points"], 84.58), 133.0)
        # 只有真实地面行走的高 y 一侧能延伸到 x≈90.7（y≈135.8），不是空中 y132.58 被拉平扩展。
        self.assertGreater(bm._poly_y_at(p["points"], 84.58), 133.0)
        self.assertAlmostEqual(bm._poly_y_at(p["points"], 90.69), 135.84, delta=0.1)
        self.assertTrue(all(x < 83.0 for x, y in p["points"] if y <= 132.8))


if __name__ == "__main__":
    unittest.main(verbosity=2)
