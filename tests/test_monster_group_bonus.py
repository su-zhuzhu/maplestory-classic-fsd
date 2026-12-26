# -*- coding: utf-8 -*-
"""跨平台群怪收益：递减加权/封顶/只影响跨平台选择/可压过下行空层探索（离线）。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from humanlike_control import DIR_RIGHT  # noqa: E402
from navigator import INTENT_ATTACK, INTENT_TRANSITION, MapData, NavigatorConfig, Platform, UtilityDecider, WorldPos  # noqa: E402
from navigator.routing import EdgePlan, RoutePlan  # noqa: E402


ANCHOR = (500.0, 400.0)
WORLD = WorldPos(100.0, 100.0)


def cfg(**kw):
    base = dict(px_per_mm_x=1.0, px_per_mm_y=1.0, feet_offset_y_px=0.0, same_platform_y_tol_mm=3.0,
                decision_period_sec=0.20, decision_switch_confirm_sec=0.15, decision_switch_margin=10.0,
                attack_reward_px=1500.0, walk_cost_px_per_px=1.0, turn_penalty_px=40.0,
                movement_trend_bonus_px=25.0, patrol_baseline_score=0.0, cross_platform_attack_enabled=False,
                drop_cost_px=80.0, jump_cost_px=90.0, climb_up_cost_px=120.0, climb_down_cost_px=100.0)
    base.update(kw)
    return NavigatorConfig(**base)


class FixedGrid:
    """按屏幕 dx 精确指定 UCB（mean/attempts 齐全，不写磁盘）。"""
    def __init__(self, ucb_by_dx, default_ucb=0.4):
        self.ucb_by_dx = dict(ucb_by_dx)
        self.default_ucb = float(default_ucb)

    def estimate(self, dx, dy):
        ucb = float(self.ucb_by_dx.get(round(float(dx)), self.default_ucb))
        return SimpleNamespace(ucb=ucb, mean=0.8, attempts=10, reliable=True, ix=int(float(dx) // 20), iy=int(float(dy) // 20))


class Box:
    def __init__(self, dx, dy=-40.0):
        fx, fy = 500.0 + float(dx), 400.0 + float(dy)
        self.x1, self.x2, self.y2, self.y1 = fx - 8.0, fx + 8.0, fy, fy - 30.0


class StubPlanner:
    by_id = {}

    def __init__(self, routes):
        self.routes = routes

    def plan(self, cur, wx, target, now):
        spec = self.routes.get((cur.id, target.id))
        if spec is None:
            return None
        cost, kind, direction, landing = spec
        edge = EdgePlan(kind, cur.id, target.id, cost, 0.0, 0.0, direction=direction, landing_x=landing)
        return RoutePlan(float(cost), (edge,), target.id)


def kv(item):
    return dict(tok.split("=", 1) for tok in item.detail.split() if "=" in tok)


class MonsterGroupBonusTests(unittest.TestCase):
    def _upper(self):
        p0 = Platform("p0", 0.0, 400.0, 100.0)
        p1 = Platform("p1", 0.0, 400.0, 60.0)
        p2 = Platform("p2", 0.0, 400.0, 140.0)
        md = MapData((p0, p1, p2), (), {})
        planner = StubPlanner({("p0", "p1"): (500.0, "CLIMB_UP", DIR_RIGHT, 110.0),
                               ("p0", "p2"): (80.0, "DROP_DOWN", DIR_RIGHT, 100.0)})
        planner.by_id = {"p0": p0, "p1": p1, "p2": p2}
        return p0, p1, p2, md, planner

    def test_secondary_monsters_use_sorted_ucb_reward_decaying_weights(self):
        p0, p1, _p2, md, planner = self._upper()
        # 屏幕dy=-40 -> 世界y=60=p1。UCB依次 .6/.45/.3/.2，攻击收益1500 -> 900/675/450/300。
        g = FixedGrid({10: 0.6, 30: 0.45, 50: 0.3, 70: 0.2})
        c = cfg(attack_reward_px=1500.0, monster_group_weights=(0.5, 0.25, 0.125),
                monster_group_bonus_cap_px=1000.0)
        d = UtilityDecider(g, c, md, planner=planner)
        dec = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=tuple(Box(dx) for dx in (70, 10, 50, 30)),
                       current_platform=p0, facing=DIR_RIGHT)
        mons = [it for it in dec.scores if it.kind == "monster"]
        self.assertEqual(len(mons), 4)
        # 最高收益怪自身按完整单怪分计入；其余 675*.5 + 450*.25 + 300*.125 = 487.5，未封顶。
        expected = 675.0 * 0.5 + 450.0 * 0.25 + 300.0 * 0.125
        self.assertAlmostEqual(expected, 487.5, places=6)
        for it in mons:
            self.assertEqual(it.target_platform_id, "p1")
            self.assertAlmostEqual(float(kv(it)["group_bonus"]), expected, places=6)
            self.assertEqual(int(kv(it)["group_n"]), 4)
            self.assertAlmostEqual(float(kv(it)["continuity"]), 0.0, places=6)
            self.assertEqual(it.direction, DIR_RIGHT)
        top = max(mons, key=lambda it: it.score)
        # 主要怪：900-路500-落点步行0=400；加487.5=887.5。
        self.assertAlmostEqual(top.score, 900.0 - 500.0 + expected, places=6)
        self.assertEqual((dec.intent, dec.target_platform_id), (INTENT_TRANSITION, "p1"), "奖励帮上层进入单列表竞争，不直接出招")
        # 关闭群怪奖励：单怪原分不变，证明加成是独立增量而非改了单怪成本/收益。
        d0 = UtilityDecider(g, cfg(attack_reward_px=1500.0, monster_group_weights=()), md, planner=planner)
        dec0 = d0.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=tuple(Box(dx) for dx in (10, 30, 50, 70)),
                         current_platform=p0, facing=DIR_RIGHT)
        top0 = max((it for it in dec0.scores if it.kind == "monster"), key=lambda it: it.score)
        self.assertAlmostEqual(top0.score, 400.0, places=6)
        self.assertEqual(float(kv(top0)["group_bonus"]), 0.0)
        self.assertEqual(int(kv(top0)["group_n"]), 0)

    def test_bonus_capped_and_current_platform_never_gets_group_bonus(self):
        p0, p1, _p2, md, planner = self._upper()
        g = FixedGrid({20: 0.9, 30: 0.8, 10: 0.8, 40: 0.7, 50: 0.6, 60: 0.5}, default_ucb=0.8)
        d = UtilityDecider(g, cfg(attack_reward_px=1500.0), md, planner=planner)
        current_mons = tuple(Box(dx, dy=0.0) for dx in (20, 30))  # 世界y=100，当前p0
        remote_mons = tuple(Box(dx, dy=-40.0) for dx in (10, 40, 50, 60))  # p1四只
        dec = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=current_mons + remote_mons,
                       current_platform=p0, facing=DIR_RIGHT, moving_direction=DIR_RIGHT)
        cur_items = [it for it in dec.scores if it.kind == "monster" and it.target_platform_id == "p0"]
        remote_items = [it for it in dec.scores if it.kind == "monster" and it.target_platform_id == "p1"]
        self.assertEqual(len(cur_items), 2)
        # 当前平台怪不受群怪奖励，且原 ATTACK 路由/门控保持；高分近怪仍可直接打。
        for it in cur_items:
            self.assertEqual(float(kv(it)["group_bonus"]), 0.0)
            self.assertEqual(int(kv(it)["group_n"]), 0)
            self.assertIn("route=same", it.detail)
        self.assertTrue(any(it.p_mean is not None for it in cur_items))
        self.assertEqual((dec.intent, dec.target_platform_id), (INTENT_ATTACK, "p0"))
        # p1第二只起原始贡献=(.5*1200+.25*1050+.125*900)=972.5，被单平台上限300截断。
        self.assertGreater(1200.0 * 0.5 + 1050.0 * 0.25 + 900.0 * 0.125, 300.0)
        for it in remote_items:
            self.assertAlmostEqual(float(kv(it)["group_bonus"]), 300.0, places=6)
            self.assertEqual(int(kv(it)["group_n"]), 4)
            self.assertIn("route=graph", it.detail)
        # 关闭后近处p0高分怪仍选ATTACK，跨层怪的路程仍真实500+落点后步行，未拿探索折扣。
        d0 = UtilityDecider(g, cfg(attack_reward_px=1500.0, monster_group_weights=()), md, planner=planner)
        dec0 = d0.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=current_mons + remote_mons,
                         current_platform=p0, facing=DIR_RIGHT, moving_direction=DIR_RIGHT)
        self.assertEqual((dec0.intent, dec0.target_platform_id), (INTENT_ATTACK, "p0"))
        r0 = next(it for it in dec0.scores if it.kind == "monster" and it.target_platform_id == "p1" and abs(it.dx_px - 10.0) < 1e-6)
        r1 = next(it for it in remote_items if abs(it.dx_px - 10.0) < 1e-6)
        self.assertAlmostEqual(r1.walk_cost, r0.walk_cost, places=6)
        self.assertAlmostEqual(r1.score - r0.score, 300.0, places=6, msg="唯一差别就是群怪加成")

    def test_many_low_score_upper_monsters_beat_unvisited_empty_lower_without_changing_attack_gate(self):
        p0, p1, p2, md, planner = self._upper()
        g = FixedGrid({10: 0.4, 30: 0.4, 50: 0.4})  # 每只预期收益600，上层爬绳真实路500→单只仅100
        common = dict(attack_reward_px=1500.0, exploration_reward_px=260.0, explore_unvisited_bonus_px=140.0,
                      explore_revisit_max_reward_px=300.0, monster_group_bonus_cap_px=300.0)
        upper = tuple(Box(dx, dy=-40.0) for dx in (10, 30, 50))  # 屏幕dy=-40 -> 世界y=60=p1上的三只低分怪
        # 无群怪：上层最高单怪100 vs 下层空平台未访问探索400-0.4*80=368 → 往下跳。
        off = UtilityDecider(g, cfg(monster_group_weights=(), **common), md, planner=planner)
        dec_off = off.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=upper, current_platform=p0, facing=DIR_RIGHT)
        off_m = [it for it in dec_off.scores if it.kind == "monster"]
        off_ex = {it.target_platform_id: it for it in dec_off.scores if it.kind == "patrol_platform"}
        self.assertAlmostEqual(max(it.score for it in off_m), 100.0, places=6)
        self.assertAlmostEqual(off_ex["p2"].score, 368.0, places=6)
        self.assertEqual((dec_off.intent, dec_off.target_platform_id), (INTENT_TRANSITION, "p2"))
        # 默认群怪：额外两只贡献(.5+.25)*600=450，受上限300 → 上层最佳100+300=400 > 下层368 → 选择上爬。
        on = UtilityDecider(g, cfg(**common), md, planner=planner)
        dec_on = on.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=upper, current_platform=p0, facing=DIR_RIGHT)
        on_ex = {it.target_platform_id: it for it in dec_on.scores if it.kind == "patrol_platform"}
        on_p1 = [it for it in dec_on.scores if it.kind == "monster" and it.target_platform_id == "p1"]
        for it in on_p1:
            self.assertAlmostEqual(float(kv(it)["group_bonus"]), 300.0, places=6)
            self.assertEqual(int(kv(it)["group_n"]), 3)
        self.assertAlmostEqual(max(it.score for it in on_p1), 400.0, places=6)
        self.assertAlmostEqual(on_ex["p2"].score, 368.0, places=6, msg="探索/真实爬绳路线成本不被群怪功能改动")
        self.assertEqual((dec_on.intent, dec_on.target_platform_id), (INTENT_TRANSITION, "p1"))
        self.assertEqual([it.walk_cost for it in on_p1], [500.0, 520.0, 540.0], "怪物仍付真实路程，未乘探索0.4")
        # 只决定跨层目标；到达前/后仍走原执行，ATTACK 资格未被群怪加成绕过：低均值远怪仍是 TRANSITION。
        self.assertEqual(dec_on.intent, INTENT_TRANSITION)
        self.assertNotEqual(dec_on.intent, INTENT_ATTACK)

    def test_stats_are_current_frame_only_and_unreachable_platform_not_counted(self):
        p0, p1, p2, md, planner = self._upper()
        # p2 也放怪，但桩规划无路：不可达不能参与群怪计数/拿加成。
        planner.routes.pop(("p0", "p2"), None)
        g = FixedGrid({10: 0.6, 30: 0.45}, default_ucb=0.4)
        d = UtilityDecider(g, cfg(attack_reward_px=1500.0, monster_group_bonus_cap_px=1000.0), md, planner=planner)
        # 两只可达p1怪 + 一只在不可达p2的怪；后者不得增加p1群怪计数/奖励。
        dec = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(10, -40.0), Box(30, -40.0), Box(10, 40.0)), current_platform=p0, facing=DIR_RIGHT)
        p1_items = [it for it in dec.scores if it.kind == "monster" and it.target_platform_id == "p1"]
        self.assertTrue(p1_items)
        self.assertAlmostEqual(float(kv(p1_items[0])["group_bonus"]), 0.5 * 675.0, places=6)
        self.assertEqual(int(kv(p1_items[0])["group_n"]), 2)
        # 下一帧空场没有历史怪计数，不凭空带群怪奖励。
        d.invalidate_commitment()
        empty = d.decide(0.2, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=p0, facing=DIR_RIGHT)
        self.assertFalse(any(it.kind == "monster" for it in empty.scores))
        # 上层单独一只时没有额外奖励。
        d.invalidate_commitment()
        solo = d.decide(0.4, anchor=ANCHOR, world=WORLD, monsters=(Box(10, -40.0),), current_platform=p0, facing=DIR_RIGHT)
        it = next(x for x in solo.scores if x.kind == "monster")
        self.assertEqual(float(kv(it)["group_bonus"]), 0.0)
        self.assertEqual(int(kv(it)["group_n"]), 1)


class MonsterGroupConfigTests(unittest.TestCase):
    def test_weight_and_cap_validation(self):
        invalid = (
            dict(monster_group_weights="abc"), dict(monster_group_weights=(-0.1,)), dict(monster_group_weights=(1.1,)),
            dict(monster_group_weights=(float("nan"),)), dict(monster_group_weights=(0.5, 0.75)),
            dict(monster_group_weights=(0.25, 0.25, 0.5)), dict(monster_group_weights=(True,)),
            dict(monster_group_bonus_cap_px=-1.0), dict(monster_group_bonus_cap_px=float("inf")),
        )
        for kw in invalid:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                cfg(**kw)
        self.assertEqual(cfg(monster_group_weights=()).monster_group_weights, ())
        self.assertEqual(cfg(monster_group_weights=(0.0, 0.0), monster_group_bonus_cap_px=0.0).monster_group_bonus_cap_px, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
