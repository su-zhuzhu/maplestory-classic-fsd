# -*- coding: utf-8 -*-
"""地图表面碎片 canonical 化、未访问探索与可解释负分。仅离线临时地图/内存网格，不改 data/。"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from navigator import (  # noqa: E402
    DROP_DOWN, INTENT_ATTACK, INTENT_MOVE, INTENT_PATROL, INTENT_TRANSITION, NavigatorConfig, Platform,
    WorldPos, load_map,
)
from navigator.map_data import _monster_platform  # noqa: E402
from navigator.utility import UtilityDecider, classify_monsters  # noqa: E402
from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402


MAP_PATH = ROOT / "data" / "maps" / "魔法密林北郊.json"


def cfg(**kw):
    base = dict(px_per_mm_x=1.0, px_per_mm_y=1.0, feet_offset_y_px=0.0, same_platform_y_tol_mm=2.84)
    base.update(kw)
    return NavigatorConfig(**base)


def grid():
    return HitRateGrid(HitRateConfig(persist_path=None), load=False)


class Box:
    def __init__(self, dx: float = 0.0, dy: float = 0.0, w: float = 30.0, h: float = 30.0) -> None:
        fx, fy = 500.0 + dx, 400.0 + dy
        self.x1, self.x2, self.y2, self.y1 = fx - w / 2.0, fx + w / 2.0, fy, fy - h


class MapCanonicalizationTests(unittest.TestCase):
    def test_actual_map_merges_only_overlapping_fragments_in_memory_and_preserves_source_file(self):
        before = MAP_PATH.read_bytes()
        md = load_map(MAP_PATH)
        self.assertEqual(MAP_PATH.read_bytes(), before, "只读加载/规范化不得改写原始地图 JSON")
        # 实际几何：p13 完全落在 p12 表面；p9 与 p10 近表面匹配更稳（p9 不满足被 p5 全覆盖/低误差），故归 p10 而非 p5。
        self.assertEqual(md.platform_aliases.get("p13"), "p12")
        self.assertEqual(md.platform_aliases.get("p9"), "p10")
        ids = {p.id for p in md.platforms}
        self.assertEqual(ids, {"p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p10", "p11", "p12", "p14"})
        for keep in ("p7", "p8", "p14", "p5", "p10", "p12"):
            self.assertEqual(md.platform_aliases.get(keep), keep, f"真实独立/近层平台 {keep} 不得被误合并")
        self.assertEqual(len(md.raw_platforms), 15, "原始平台保留作只读诊断")
        self.assertIsNotNone(md.connectivity)
        total = 0
        for (src, dst), edges in md.connectivity.items():
            self.assertNotEqual(src, dst, "合并后自环边必须删除")
            self.assertIn(src, ids)
            self.assertIn(dst, ids)
            seen = set()
            for edge in edges:
                total += 1
                key = (edge["kind"], repr(sorted((k, repr(v)) for k, v in edge.items())))
                self.assertNotIn(key, seen, "同端点的完全重复边必须去重")
                seen.add(key)
        self.assertLess(total, 87)
        self.assertEqual(total, sum(len(v) for v in md.connectivity.values()))

    def test_monster_on_original_p9_or_p13_surface_is_stably_owned_by_canonical_root(self):
        md = load_map(MAP_PATH)
        c = NavigatorConfig(feet_offset_y_px=0.0)     # 测试里 Box 脚底就在 anchor y=400，便于直接喂世界脚底点
        by = {p.id: p for p in md.platforms}
        # p9 折线上原本 raw 最近邻明确为 p9 的点；规范化后归其根 p10，并保留 raw_platform 诊断。
        for x, y, root, raw in ((35.31, 146.29, "p10", "p9"), (36.43, 147.35, "p10", "p9"),
                                (68.0, 158.55, "p12", "p13")):
            cands = classify_monsters((Box(),), anchor=(500.0, 400.0), world=WorldPos(x, y),
                                      current_platform=by[root], platforms=md.platforms, cfg=c,
                                      raw_platforms=md.raw_platforms, platform_aliases=md.platform_aliases)
            self.assertEqual(len(cands), 1, (x, y))
            self.assertEqual((cands[0].platform_id, cands[0].raw_platform_id), (root, raw))
        # 碎片 id 不再是可选 canonical 平台/规划端点。
        self.assertEqual(_monster_platform(md.platforms, 68.0, 158.55, c).id, "p12")
        self.assertNotIn("p9", by)
        self.assertNotIn("p13", by)

    def test_canonical_same_platform_monster_positive_and_breakdown_explains_net(self):
        md = load_map(MAP_PATH)
        c = NavigatorConfig(feet_offset_y_px=0.0)
        p10 = next(p for p in md.platforms if p.id == "p10")
        d = UtilityDecider(grid(), c, md)
        dec = d.decide(0.0, anchor=(500.0, 400.0), world=WorldPos(35.31, 146.29), monsters=(Box(),),
                       current_platform=p10, facing="left")
        item = next(it for it in dec.scores if it.kind == "monster")
        self.assertEqual((item.target_platform_id, item.dx_px, item.dy_px), ("p10", 0.0, 0.0))
        self.assertIn("route=same", item.detail)
        self.assertIn("raw_platform=p9->p10", item.detail)
        self.assertGreater(item.score, 0.0, "归回同一真实平台后近怪不再被错扣整段换层路线")
        self.assertEqual(dec.intent, INTENT_ATTACK)
        kv = dict(tok.split("=", 1) for tok in item.detail.split() if "=" in tok)
        self.assertAlmostEqual(float(kv["reward"]) - float(kv["walk"]) - float(kv["turn"]) + float(kv["trend"]) + float(kv["continuity"]) + float(kv["group_bonus"]), item.score, places=1)
        self.assertAlmostEqual(float(kv["net"]), item.score, places=1)
        self.assertAlmostEqual(float(kv["walk"]), float(kv["path"]) + float(kv["dest"]), places=1)


class ExplorationAndNegativeScoreTests(unittest.TestCase):
    def _visited_map(self):
        p0 = Platform("p0", 0.0, 400.0, 100.0)
        p1 = Platform("p1", 0.0, 400.0, 100.0)      # 仅作目标节点，坐标不用于同层归属
        p2 = Platform("p2", 0.0, 400.0, 100.0)
        md = type("MD", (), {"platforms": (p0, p1, p2), "ropes": (), "raw_platforms": (), "platform_aliases": {},
                              "connectivity": {("p0", "p1"): ({"kind": DROP_DOWN, "drop_ranges": ((90.0, 110.0),)},),
                                               ("p0", "p2"): ({"kind": DROP_DOWN, "drop_ranges": ((90.0, 110.0),)},)}})()
        return p0, p1, p2, md

    def test_unvisited_beats_stale_revisit_and_completed_platform_excluded_during_cooldown(self):
        from navigator import MapData
        p0, p1, p2, stub = self._visited_map()
        md = MapData(stub.platforms, (), stub.connectivity)
        c = cfg(exploration_reward_px=260.0, explore_unvisited_bonus_px=120.0,
                explore_revisit_max_reward_px=300.0, explore_stale_full_sec=40.0)
        d = UtilityDecider(grid(), c, md)
        # p1 已有效访问并刚离开：仍冷却，不生成探索项；p2从未访问=380，p0当前排除。
        d.note_visited("p1")
        d.observe_presence(0.0, "p1")
        d.observe_presence(1.0, "p0")
        d.note_visited("p0", now=1.0)  # 当前平台已完成；测试只比较其他平台探索项
        dec = d.decide(10.0, anchor=(50.0, 60.0), world=WorldPos(100.0, 100.0), monsters=(), current_platform=p0, facing="right")
        explore = {it.target_platform_id: it for it in dec.scores if it.kind == "patrol_platform"}
        self.assertEqual(set(explore), {"p2"}, "冷却中的已访问平台不进入纯探索候选")
        self.assertAlmostEqual(explore["p2"].walk_cost, 32.0, places=6)
        self.assertAlmostEqual(explore["p2"].score, 348.0, places=6)
        self.assertIn("unvisited raw_cost=80.0 factor=0.4 charged_cost=32.0 reward=380.0", explore["p2"].detail)
        self.assertEqual((dec.intent, dec.target_platform_id), (INTENT_TRANSITION, "p2"), "未访问高优先")
        # p1 冷却结束但仍未到陈旧满额：恢复部分价值，低于从未访问的 p2。
        dec2 = d.decide(23.0, anchor=(50.0, 60.0), world=WorldPos(100.0, 100.0), monsters=(), current_platform=p0, facing="right")
        revisit = {it.target_platform_id: it for it in dec2.scores if it.kind == "patrol_platform"}
        self.assertEqual(set(revisit), {"p1", "p2"})
        # dt=23s: reward=300*(23-15)/(40-15)=96; charged=32 => net64。
        self.assertAlmostEqual(revisit["p1"].score, 64.0, places=6)
        self.assertTrue(revisit["p1"].detail.startswith("stale raw_cost=80.0 factor=0.4 charged_cost=32.0"))
        self.assertGreater(revisit["p2"].score, revisit["p1"].score)
        # 全部完成且在刚离开后冷却：只剩0分本地 PATROL，不会被迫重访。
        d.note_visited("p2")
        d.observe_presence(16.0, "p2")
        d.observe_presence(17.0, "p0")
        d.invalidate_commitment()
        dec3 = d.decide(17.0, anchor=(50.0, 60.0), world=WorldPos(100.0, 100.0), monsters=(), current_platform=p0, facing="right")
        explore3 = {it.target_platform_id: it for it in dec3.scores if it.kind == "patrol_platform"}
        self.assertNotIn("p2", explore3, "刚离开的已完成平台在冷却中不进入纯探索候选")
        self.assertLess(explore3["p1"].score, 0.0, "冷却后刚开始恢复的负净分不能胜过本地巡逻")
        self.assertEqual((dec3.intent, dec3.target_platform_id, dec3.score), (INTENT_PATROL, "p0", 0.0))
    def test_same_platform_near_monster_positive_beats_patrol_while_cross_platform_low_posterior_can_be_negative(self):
        from navigator import MapData
        p0 = Platform("p0", 0.0, 400.0, 100.0)
        # 下方远目标：必须走到 x=300 才能跳/下，落点后再走回目标 x=140，总路程远。
        p1 = Platform("p1", 0.0, 400.0, 140.0)
        md = MapData((p0, p1), (), {("p0", "p1"): ({"kind": DROP_DOWN, "drop_ranges": ((300.0, 310.0),)},)})
        c = cfg(same_platform_y_tol_mm=3.0)
        # 近的同平台目标 (dx=40,dy0) 未知格高收益正分。
        same = UtilityDecider(grid(), c, md).decide(
            0.0, anchor=(500.0, 400.0), world=WorldPos(100.0, 100.0), monsters=(Box(40.0, 0.0),),
            current_platform=p0, facing="right")
        item_same = max((it for it in same.scores if it.kind == "monster"), key=lambda it: it.score)
        self.assertEqual((item_same.target_platform_id, item_same.detail.split(" gate=")[1].split()[0]), ("p0", "attack_ok"))
        self.assertGreater(item_same.score, 800.0)
        self.assertEqual(same.intent, INTENT_ATTACK)
        kv = dict(tok.split("=", 1) for tok in item_same.detail.split() if "=" in tok)
        self.assertAlmostEqual(float(kv["reward"]) - float(kv["walk"]) - float(kv["turn"]) + float(kv["trend"]) + float(kv["continuity"]) + float(kv["group_bonus"]), item_same.score, places=1)
        # 异平台目标：相对偏移 dx=40,dy=40 的格被真实 miss 学低；reward 降后整段换层 walk 使其净分为负。
        g = grid()
        for _ in range(20):
            g.record(40.0, 40.0, hit=False)
        d = UtilityDecider(g, c, md)
        # 当前 p0 世界(100,100)，屏幕脚底(500,400)；怪脚底(540,440) -> 世界(140,140) = p1 表面。
        dec = d.decide(0.0, anchor=(500.0, 400.0), world=WorldPos(100.0, 100.0), monsters=(Box(40.0, 40.0),),
                       current_platform=p0, facing="right")
        item = next(it for it in dec.scores if it.kind == "monster")
        self.assertEqual(item.target_platform_id, "p1")
        self.assertLess(item.score, 0.0, "负分来自异平台长路线 + 低后验收益，而非同层近怪")
        self.assertEqual((dec.intent, dec.target_platform_id), (INTENT_PATROL, "p0"), "负收益怪不驱动出招/换层，单列表由 PATROL 0分胜出")
        self.assertIn("route=graph", item.detail)
        self.assertIn("hops=1", item.detail)
        kv = dict(tok.split("=", 1) for tok in item.detail.split() if "=" in tok)
        self.assertGreater(float(kv["reward"]), 0.0)
        self.assertAlmostEqual(float(kv["path"]), 280.0, places=1)       # 从 x100 走到 x300 + 下跳80
        self.assertAlmostEqual(float(kv["dest"]), 160.0, places=1)        # 落点 x300 后走回目标世界 x140
        self.assertAlmostEqual(float(kv["walk"]), 440.0, places=1)
        self.assertAlmostEqual(float(kv["reward"]) - float(kv["walk"]) - float(kv["turn"]) + float(kv["trend"]) + float(kv["continuity"]) + float(kv["group_bonus"]), item.score, places=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
