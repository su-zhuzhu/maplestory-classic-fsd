# -*- coding: utf-8 -*-
"""东部岩山Ⅱ P3/P4/P5/P7 拓扑回归：慢速走落不污染地面，实测跳跃需 jump 键，P5 不得被 canonical 合并进 P3。"""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_map as bm  # noqa: E402
from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig  # noqa: E402
from navigator import (  # noqa: E402
    JUMP_UP, DROP_DOWN, MapData, NavigationExecutor, NavigatorConfig, Platform, TravelPlanner, WorldPos,
)
from navigator import map_data_from_document  # noqa: E402


RECORDING = ROOT / "data" / "recordings" / "东部岩山Ⅱ.jsonl"


class EastRuinsRecordedTopologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RECORDING.is_file():
            raise unittest.SkipTest("East recording fixture unavailable")
        cls.cfg = bm.BuildConfig()
        cls.frames, _stats = bm.load_frames(RECORDING)
        cls.runs = bm.detect_rope_runs(cls.frames, cls.cfg)
        cls.platforms, cls.info = bm.build_platforms(cls.frames, cls.runs, cls.cfg)
        cls.by_id = {p["id"]: p for p in cls.platforms}
        cls.observed, cls.jump_stats = bm.extract_observed_jumps(cls.frames, cls.info["_states"], cls.platforms, cls.cfg)

    def test_slow_walking_falls_are_passive_and_do_not_extend_p3_into_p5(self):
        # 150px/s旧阈值漏掉按住方向走出P3边缘的慢速走落，把下落/落在P5的帧混入P3尾端；80px/s应把三段都标为被动腾空。
        self.assertEqual(self.cfg.passive_ay_down_speed_px_s, 80.0)
        episodes = self.info["passive_episodes"]
        for probe in (144.40, 148.40, 155.80):
            self.assertTrue(any(a - 1e-6 <= probe <= b + 1e-6 for a, b in episodes), (probe, episodes))
        p3, p4, p5 = self.by_id["p3"], self.by_id["p4"], self.by_id["p5"]
        # P3是独立的上层长平台；其右端不再携带沿P5高度延伸的尾迹。P4/P5各自保留真实边界。
        self.assertLessEqual(p3["x2"], 93.0)
        self.assertLess(p3["y_max"], 132.6)
        self.assertGreater(p5["x2"] - p3["x2"], 5.0, "P5必须继续向右延伸到自己的右边界，不能被P3尾端吞没")
        self.assertAlmostEqual(p4["x1"], 98.63, places=2)
        self.assertAlmostEqual(p5["x1"], 80.86, places=2)
        self.assertAlmostEqual(p5["x2"], 100.43, places=2)
        # 两条真实平台在重叠x处高度仍明显不同，而不是同一条表面。
        p3_poly, p5_poly = p3["points"], p5["points"]
        self.assertLess(bm._poly_y_at(p3_poly, 89.27), 132.0)
        self.assertGreater(bm._poly_y_at(p5_poly, 89.27), 133.0)

    def test_observed_edges_require_active_jump_key_and_exclude_passive_falls_or_knockback(self):
        self.assertGreater(self.jump_stats["jump_without_key_rejected"], 0, "残留 AIR_JUMP 碎片未被登记为边")
        edges = {(e["from"], e["to"], e["kind"], e.get("direction")) for e in self.observed}
        # “跳跃按键”确认过的主动换层：P5向左/右跳，P4左跳P3，P3右跳P4，P3 active down+jump到P5。
        self.assertIn(("p5", "p3", JUMP_UP, DIR_LEFT), edges)
        self.assertIn(("p5", "p4", JUMP_UP, DIR_RIGHT), edges)
        self.assertIn(("p4", "p3", JUMP_UP, DIR_LEFT), edges)
        self.assertIn(("p3", "p4", JUMP_UP, DIR_RIGHT), edges)
        self.assertIn(("p3", "p5", DROP_DOWN, None), edges)
        # 以下全是无jump的走落/被动坠落，不得进入observed_jump。
        for forbidden in (("p3", "p6", DROP_DOWN, None), ("p4", "p5", DROP_DOWN, None),
                          ("p5", "p6", DROP_DOWN, None), ("p6", "p7", DROP_DOWN, None),
                          ("p2", "p3", DROP_DOWN, None), ("p4", "p3", DROP_DOWN, None)):
            self.assertNotIn(forbidden, edges)
        # P3→P5只能由主动down+jump或明示inferred出现；P5→P3仅有主动JUMP_UP方向，不存在逆向DROP_DOWN observed。
        self.assertNotIn(("p3", "p5", JUMP_UP, DIR_RIGHT), edges)
        self.assertNotIn(("p5", "p3", DROP_DOWN, None), edges)

    def test_built_and_loaded_map_keep_p5_independent_r3_ends_at_p5_and_dismount_goes_right(self):
        import json
        raw_path = ROOT / "data" / "maps" / "东部岩山Ⅱ.json"
        self.assertTrue(raw_path.is_file())
        before = raw_path.read_bytes()
        raw = json.loads(before.decode("utf-8"))
        self.assertEqual(raw["ropes"][3]["high_platform_id"], "p5")
        md = map_data_from_document(raw)
        self.assertEqual([p.id for p in md.platforms], ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"])
        from navigator import load_map, canonicalize_map
        canon = load_map(raw_path)
        self.assertEqual(raw_path.read_bytes(), before)
        self.assertEqual(canon.platform_aliases, {pid: pid for pid in ("p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7")})
        self.assertIn("p5", {p.id for p in canon.platforms})
        self.assertEqual({p.id for p in canonicalize_map(md).platforms}, {p.id for p in md.platforms})
        r3 = next(r for r in canon.ropes if r.id == "r3")
        self.assertEqual((r3.low_platform_id, r3.high_platform_id), ("p7", "p5"))
        self.assertIn("p5", {src for src, _dst in canon.connectivity})
        self.assertTrue(any(e["kind"] == JUMP_UP and e.get("evidence") == "observed_jump" for e in canon.connectivity[("p5", "p3")]))
        self.assertTrue(any(e["kind"] == JUMP_UP and e.get("evidence") == "observed_jump" for e in canon.connectivity[("p5", "p4")]))
        self.assertTrue(any(e["kind"] == JUMP_UP and e.get("evidence") == "observed_jump" for e in canon.connectivity[("p4", "p3")]))
        # 到顶在P5 x≈89.27：应朝P5中心右侧走，而不是朝被误并的P3中心（约58.97）往左走出P5左边界。
        c = NavigatorConfig()
        p5 = next(p for p in canon.platforms if p.id == "p5")
        p3 = next(p for p in canon.platforms if p.id == "p3")
        planner = TravelPlanner(canon, c, random.Random(1))
        ex = NavigationExecutor(canon, c, planner=planner, hcfg=HumanlikeConfig(humanize_strength=0.0), rng=random.Random(1))
        self.assertEqual(p5.id, "p5")
        self.assertLess(89.27, p5.center_x)
        self.assertEqual(ex._direction_into_platform(p5, 89.27), DIR_RIGHT)
        self.assertTrue(ex._landed_on(p5, WorldPos(89.60, 133.46, "minimap_yellow_dot")))
        self.assertFalse(ex._landed_on(p3, WorldPos(89.60, 133.46, "minimap_yellow_dot")), "站在P5高度不能被误认成落到上层P3")
        plan = planner.plan(next(p for p in canon.platforms if p.id == "p7"), 89.27, p5, 0.0)
        self.assertIsNotNone(plan)
        self.assertEqual((plan.steps[0].kind, plan.steps[0].rope_id, plan.steps[0].dst_id), ("CLIMB_UP", "r3", "p5"))


class CanonicalizationSafetyTests(unittest.TestCase):
    def test_true_duplicate_fragment_still_merges_in_memory(self):
        from navigator import canonicalize_map
        long = Platform("L", 0.0, 100.0, 100.0, points=((0.0, 100.0), (100.0, 100.0)))
        frag = Platform("F", 40.0, 80.0, 100.4, points=((40.0, 100.4), (80.0, 100.4)))
        md = canonicalize_map(MapData((long, frag), (), None))
        self.assertEqual(md.platform_aliases["F"], "L")
        self.assertEqual([p.id for p in md.platforms], ["L"])

    def test_tail_outlier_cannot_hide_behind_low_mean_height_difference(self):
        from navigator import canonicalize_map
        # 长者尾端下弯靠近短平台：mean≈1.0mm(<2.13旧平均门槛)但最大差4mm；独立近层必须保留。
        long = Platform("L", 0.0, 100.0, 100.0, points=((0.0, 100.0), (90.0, 100.0), (100.0, 104.0)))
        short = Platform("S", 80.0, 100.0, 100.0, points=((80.0, 100.0), (100.0, 100.0)))
        md = canonicalize_map(MapData((long, short), (), None))
        self.assertEqual(md.platform_aliases, {"L": "L", "S": "S"})

    def test_observed_transition_vetoes_merge_even_for_identical_geometry(self):
        from navigator import canonicalize_map
        long = Platform("L", 0.0, 100.0, 100.0, points=((0.0, 100.0), (100.0, 100.0)))
        frag = Platform("F", 40.0, 80.0, 100.0, points=((40.0, 100.0), (80.0, 100.0)))
        conn = {("F", "L"): ({"kind": JUMP_UP, "direction": "right", "takeoff_ranges": ((45.0, 50.0),), "evidence": "observed_jump"},)}
        md = canonicalize_map(MapData((long, frag), (), conn))
        self.assertEqual(md.platform_aliases, {"L": "L", "F": "F"}, "有实测换层边就不可能同一平台")
        # 只有未实测的 inferred 不能冒充否决证据；完全重合的表面仍可合并。
        conn_inf = {("F", "L"): ({"kind": JUMP_UP, "direction": "right", "takeoff_ranges": ((45.0, 50.0),), "evidence": "inferred"},)}
        md2 = canonicalize_map(MapData((long, frag), (), conn_inf))
        self.assertEqual(md2.platform_aliases["F"], "L")


class ObservedJumpKeyGateTests(unittest.TestCase):
    def _frames(self, air_keys):
        F = bm.RawFrame
        return [
            F(0.00, 50.0, 100.0, 500.0, 400.0, frozenset({"right"})),
            F(0.04, 100.0, 92.0, 550.0, 380.0, frozenset(air_keys)),
            F(0.08, 250.0, 80.0, 620.0, 360.0, frozenset({"right"})),
            F(0.12, 250.0, 80.0, 650.0, 360.0, frozenset()),
        ]

    def test_air_jump_without_jump_key_is_rejected(self):
        low = {"id": "low", "x1": 0.0, "x2": 100.0, "y": 100.0, "points": [[0.0, 100.0], [100.0, 100.0]]}
        high = {"id": "high", "x1": 200.0, "x2": 300.0, "y": 80.0, "points": [[200.0, 80.0], [300.0, 80.0]]}
        cfg = bm.BuildConfig()
        states = [bm.GROUND, bm.AIR_JUMP, bm.AIR_JUMP, bm.GROUND]
        obs, stats = bm.extract_observed_jumps(self._frames({"right"}), states, [low, high], cfg)
        self.assertEqual(obs, [])
        self.assertEqual(stats["jump_without_key_rejected"], 1)
        # 真正按下 jump 的主动跳才产生有向 observed_jump 边，方向取实际按住的右方向。
        obs2, stats2 = bm.extract_observed_jumps(self._frames({"right", "jump"}), states, [low, high], cfg)
        self.assertEqual(len(obs2), 1)
        self.assertEqual((obs2[0]["from"], obs2[0]["to"], obs2[0]["kind"], obs2[0]["direction"], obs2[0]["evidence"]),
                         ("low", "high", JUMP_UP, "right", "observed_jump"))
        self.assertEqual(stats2["jump_resolved"], 1)
        # down+jump 首帧同时含jump与down，归主动DROP_DOWN而非普通走落。
        obs3, _ = bm.extract_observed_jumps(self._frames({"down", "jump"}), states, [low, high], cfg)
        self.assertEqual((obs3[0]["kind"], obs3[0]["evidence"]), (DROP_DOWN, "observed_jump"))
        # AIR_PASSIVE（击飞/自然走落）从未进入observed_jump统计。
        obs4, stats4 = bm.extract_observed_jumps(self._frames(set()), [bm.GROUND, bm.AIR_PASSIVE, bm.AIR_PASSIVE, bm.GROUND], [low, high], cfg)
        self.assertEqual((obs4, stats4["jump_episodes"]), ([], 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
