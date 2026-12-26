# -*- coding: utf-8 -*-
"""探索陈旧度/有效访问/探索路程折算回归（离线，不读实机）。"""
from __future__ import annotations

from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
from humanlike_control import DIR_LEFT, DIR_RIGHT  # noqa: E402
from navigator import (  # noqa: E402
    DROP_DOWN, INTENT_PATROL, INTENT_TRANSITION, MapData, Navigator, NavigatorConfig, Observation,
    Platform, UtilityDecider, WorldPos,
)
from navigator.observation import Observation as Obs  # noqa: E402
from navigator.routing import EdgePlan, RoutePlan  # noqa: E402


FRESH = "minimap_yellow_dot"


def cfg(**kw):
    base = dict(px_per_mm_x=1.0, px_per_mm_y=1.0, feet_offset_y_px=0.0, same_platform_y_tol_mm=3.0,
                decision_period_sec=0.20, decision_switch_confirm_sec=0.15, decision_switch_margin=10.0,
                attack_reward_px=1500.0, walk_cost_px_per_px=1.0, turn_penalty_px=40.0,
                movement_trend_bonus_px=25.0, patrol_baseline_score=0.0, cross_platform_attack_enabled=False,
                drop_cost_px=80.0, jump_cost_px=90.0, climb_up_cost_px=120.0, climb_down_cost_px=100.0)
    base.update(kw)
    return NavigatorConfig(**base)


def grid():
    return HitRateGrid(HitRateConfig(persist_path=None), load=False)


def flat_map(*pids):
    ps = tuple(Platform(pid, 0.0, 400.0, 100.0) for pid in pids)
    return MapData(ps, (), {("p0", pid): ({"kind": DROP_DOWN, "drop_ranges": ((100.0, 110.0),)},) for pid in pids if pid != "p0"})


class Box:
    def __init__(self, dx: float, dy: float) -> None:
        fx, fy = 500.0 + dx, 400.0 + dy
        self.x1, self.x2, self.y2, self.y1 = fx - 20.0, fx + 20.0, fy, fy - 40.0


ANCHOR = (500.0, 400.0)
WORLD = WorldPos(100.0, 100.0)


def explore_by_pid(decision):
    return {it.target_platform_id: it for it in decision.scores if it.kind == "patrol_platform"}


class VisitStateTests(unittest.TestCase):
    def test_brief_touch_is_incomplete_excluded_in_cooldown_then_prioritized_high(self):
        md = flat_map("p0", "p1", "p2")
        d = UtilityDecider(grid(), cfg(), md)
        # P4式短暂踩点 0.38s，随后回到 p0；离开时从最后真实在场帧起算冷却。
        for t in (0.0, 0.20, 0.38):
            d.observe_presence(t, "p1")
        d.observe_presence(0.50, "p0")
        st = d._visits["p1"]
        self.assertTrue(st.touched)
        self.assertFalse(st.completed)
        self.assertAlmostEqual(st.dwell_sec, 0.38, places=6)
        self.assertAlmostEqual(st.last_left_at, 0.38, places=6)
        d.note_visited("p0", now=0.50)  # 当前平台已完成，排除它的误干扰；p1仍旧短暂踩点未完成
        dec = d.decide(5.0, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=d.planner.by_id["p0"], facing=DIR_RIGHT)
        self.assertNotIn("p1", explore_by_pid(dec), "短暂踩点刚离开仍在冷却")
        self.assertEqual((dec.intent, dec.target_platform_id), (INTENT_TRANSITION, "p2"), "冷却p1不挡从未访问的p2")
        d.invalidate_commitment()
        dec2 = d.decide(15.50, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=d.planner.by_id["p0"], facing=DIR_RIGHT)
        item = explore_by_pid(dec2)["p1"]
        self.assertTrue(item.detail.startswith("incomplete "))
        self.assertIn("reward=720.0", item.detail)
        # 未收尾的访问恢复到与从未访问相同的720优先，明显高于普通已完成560封顶；不会立刻秒回。
        self.assertGreaterEqual(item.score, explore_by_pid(dec2)["p2"].score)
        # 真正回来需重新累计2秒；此前不完成，也不把离开的15秒空档计入停留。
        d.observe_presence(20.0, "p1")
        d.observe_presence(21.0, "p1")
        self.assertFalse(d._visits["p1"].completed)
        self.assertAlmostEqual(d._visits["p1"].dwell_sec, 1.38, places=6)
        d.observe_presence(22.0, "p1")
        self.assertTrue(d._visits["p1"].completed)
        self.assertIn("p1", d._visited)

    def test_exploration_waits_for_dwell_but_monster_can_still_pull_away_early(self):
        p1 = Platform("p1", 0.0, 400.0, 100.0)
        p2 = Platform("p2", 0.0, 400.0, 140.0)
        # p1初始、已有2秒有效访问；p2未访问。先让p2处于未访问高收益，p1刚成为当前平台尚未完成。
        d = UtilityDecider(grid(), cfg(), MapData((p1, p2), (), {("p1", "p2"): ({"kind": DROP_DOWN, "drop_ranges": ((100.0, 110.0),)},)}))
        d.observe_presence(0.0, "p1")
        d.observe_presence(0.5, "p1")
        self.assertFalse(any(it.kind == "patrol_platform" for it in d.decide(0.5, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=p1, facing=DIR_RIGHT).scores),
                         "尚未完成停留时不因别的探索项立刻离开")
        # 有怪时仍是原来的 monster 项：不会被探索停留门挡住；同平台怪(世界x150,y100)在屏幕dx=50,dy0。
        m = Box(50.0, 0.0)
        d.invalidate_commitment()
        with_mon = d.decide(0.5, anchor=ANCHOR, world=WORLD, monsters=(m,), current_platform=p1, facing=DIR_RIGHT, moving_direction=DIR_RIGHT)
        self.assertEqual((with_mon.intent, with_mon.target_platform_id), ("ATTACK", "p1"))
        d.observe_presence(1.5, "p1")
        d.observe_presence(2.0, "p1")
        self.assertTrue(d._visits["p1"].completed)
        d.invalidate_commitment()
        after = d.decide(2.0, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=p1, facing=DIR_RIGHT)
        self.assertTrue(any(it.target_platform_id == "p2" for it in after.scores if it.kind == "patrol_platform"))
        self.assertEqual((after.intent, after.target_platform_id), (INTENT_TRANSITION, "p2"))

    def test_observation_gaps_and_reset_do_not_accrue_dwell(self):
        d = UtilityDecider(grid(), cfg(), flat_map("p0", "p1", "p2"))
        d.observe_presence(0.0, "p1")
        d.observe_presence(0.5, "p1")
        d.observe_absence()
        d.observe_presence(20.0, "p1")
        d.observe_presence(20.5, "p1")
        self.assertAlmostEqual(d._visits["p1"].dwell_sec, 1.0, places=6)
        self.assertFalse(d._visits["p1"].completed)
        # 暂停关闭在场段；恢复后重新起累计，不把100秒暂停当停留。
        d.reset()
        d.observe_presence(120.0, "p1")
        self.assertAlmostEqual(d._visits["p1"].dwell_sec, 1.0, places=6)
        d.observe_presence(120.5, "p1")
        self.assertAlmostEqual(d._visits["p1"].dwell_sec, 1.5, places=6)
        # 短暂空档已记录离场；冷却仍阻止纯探索立刻回踩。
        d.observe_presence(120.7, "p2")
        self.assertAlmostEqual(d._visits["p1"].last_left_at, 120.5, places=6)
        dec = d.decide(125.0, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=d.planner.by_id["p2"], facing=DIR_RIGHT)
        self.assertNotIn("p1", explore_by_pid(dec))

    def test_completed_reward_linear_ramp_cooldown_and_all_recent_selects_patrol(self):
        d = UtilityDecider(grid(), cfg(), flat_map("p0", "p1", "p2", "p3"))
        for pid in ("p0", "p1"):
            d.note_visited(pid, now=0.0)
        p0 = d.planner.by_id["p0"]

        def raw(t):
            d.invalidate_commitment()
            return d.decide(t, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=p0, facing=DIR_RIGHT)

        for t in (0.0, 14.999):
            self.assertNotIn("p1", explore_by_pid(raw(t)), f"冷却未结束 t={t}")
        at15 = explore_by_pid(raw(15.0))
        self.assertIn("p1", at15)
        self.assertIn("stale ", at15["p1"].detail)
        self.assertIn("reward=0.0", at15["p1"].detail)
        self.assertAlmostEqual(at15["p1"].score, -32.0, places=6)
        mid = explore_by_pid(raw(37.5))["p1"]
        self.assertAlmostEqual(mid.score, 280.0 - 32.0, places=6)
        full = explore_by_pid(raw(60.0))["p1"]
        self.assertAlmostEqual(full.score, 560.0 - 32.0, places=6)
        self.assertIn("dt=60.00s", full.detail)
        later = explore_by_pid(raw(600.0))["p1"]
        self.assertAlmostEqual(later.score, 560.0 - 32.0, places=6, msg="陈旧度封顶，不无限增长")
        self.assertGreater(explore_by_pid(raw(600.0))["p3"].score, later.score, "从未访问720仍高于陈旧封顶560")
        # 整个地图刚逛完/全在冷却：不生成任何可胜探索项，留在当前层 PATROL。
        for pid in ("p0", "p1", "p2", "p3"):
            d.note_visited(pid, now=50.0)
        all_recent = raw(51.0)
        self.assertFalse(any(it.kind == "patrol_platform" for it in all_recent.scores), all_recent.scores)
        self.assertEqual((all_recent.intent, all_recent.target_platform_id, all_recent.score), (INTENT_PATROL, "p0", 0.0))


class CostIsolationTests(unittest.TestCase):
    def test_explore_factor_does_not_touch_monster_score_or_real_route_in_cooldown(self):
        # 让 p1 在下方40mm（屏幕dy=40），p2只作为已访问冷却中的探索平台。
        ps = (Platform("p0", 0.0, 400.0, 100.0), Platform("p1", 0.0, 400.0, 140.0), Platform("p2", 120.0, 300.0, 200.0))
        md = MapData(ps, (), {("p0", "p1"): ({"kind": DROP_DOWN, "drop_ranges": ((100.0, 110.0),)},),
                              ("p0", "p2"): ({"kind": DROP_DOWN, "drop_ranges": ((100.0, 110.0),)},)})
        results = []
        for factor in (1.0, 0.4):
            c = cfg(explore_route_cost_factor=factor, explore_revisit_max_reward_px=560.0)
            d = UtilityDecider(grid(), c, md)
            d.note_visited("p2", now=10.0)
            raw_cost_before = d.planner.plan(ps[0], 100.0, ps[1], 11.0).cost_px
            dec = d.decide(11.0, anchor=ANCHOR, world=WORLD, monsters=(Box(50.0, 40.0),), current_platform=ps[0], facing=DIR_RIGHT)
            self.assertEqual((dec.intent, dec.target_platform_id), (INTENT_TRANSITION, "p1"))
            mon = next(it for it in dec.scores if it.kind == "monster")
            self.assertEqual(raw_cost_before, d.planner.plan(ps[0], 100.0, ps[1], 11.0).cost_px, "探索折扣不改真实路线成本")
            self.assertFalse(any(it.target_platform_id == "p2" for it in dec.scores if it.kind == "patrol_platform"), "探索冷却不影响怪")
            results.append((mon.score, mon.walk_cost, mon.detail, dec.score))
        self.assertEqual(results[0], results[1], "factor改变前后怪物项/最终决策完全一致")
        self.assertAlmostEqual(results[0][1], 130.0, places=6, msg="怪: 下跳80+落点走到怪50=真实130，不打折")
        self.assertEqual(float(dict(t.split("=", 1) for t in results[0][2].split() if "=" in t)["group_bonus"]), 0.0)

    def test_uniform_discount_preserves_drop_bias_but_stale_upper_can_overtake(self):
        p0 = Platform("p0", 0.0, 400.0, 100.0)
        pdown = Platform("pdown", 0.0, 400.0, 140.0)
        pup = Platform("pup", 0.0, 400.0, 60.0)
        md = MapData((p0, pdown, pup), (), None)

        class StubPlanner:
            def __init__(self):
                self.by_id = {"p0": p0, "pdown": pdown, "pup": pup}

            def plan(self, cur, wx, target, now):
                if target.id == "pdown":
                    edge = EdgePlan(DROP_DOWN, "p0", "pdown", 0.0, 80.0, 0.0, direction=DIR_RIGHT)
                else:
                    edge = EdgePlan("CLIMB_UP", "p0", "pup", 110.0, 120.0, 0.0, direction=DIR_RIGHT, rope_id="r0")
                return RoutePlan(edge.cost_px, (edge,), target.id)

        planner = StubPlanner()
        d = UtilityDecider(grid(), cfg(), md, planner=planner)
        dec = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=p0, facing=DIR_RIGHT)
        items = explore_by_pid(dec)
        self.assertAlmostEqual(items["pdown"].walk_cost, 32.0, places=6)
        self.assertAlmostEqual(items["pup"].walk_cost, 92.0, places=6)
        self.assertAlmostEqual(items["pdown"].score - items["pup"].score, 60.0, places=6,
                               msg="原路差150，按0.4折后差60；等价值仍下行更便宜")
        self.assertEqual((dec.intent, dec.target_platform_id), (INTENT_TRANSITION, "pdown"))
        # 上层已陈旧满额560，下层刚恢复87.11：恢复价值差足以抵消折后路差，上层才会上行。
        d.note_visited("pup", now=0.0)
        d.note_visited("pdown", now=38.0)
        d.invalidate_commitment()
        dec2 = d.decide(60.0, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=p0, facing=DIR_RIGHT)
        items2 = explore_by_pid(dec2)
        self.assertAlmostEqual(items2["pup"].score, 560.0 - 92.0, places=6)
        self.assertAlmostEqual(items2["pdown"].score, 560.0 * ((22.0 - 15.0) / 45.0) - 32.0, places=6)
        self.assertGreater(items2["pup"].score, items2["pdown"].score)
        self.assertEqual((dec2.intent, dec2.target_platform_id), (INTENT_TRANSITION, "pup"))

    def test_log_scenario_p7_cooldown_prevents_immediate_reclimb_and_unfinished_p4_returns(self):
        p6, p7, p4 = Platform("p6", 0.0, 200.0, 100.0), Platform("p7", 0.0, 200.0, 180.0), Platform("p4", 0.0, 100.0, 40.0)
        md = MapData((p6, p7, p4), (), None)

        class StubPlanner:
            by_id = {"p6": p6, "p7": p7, "p4": p4}

            def plan(self, cur, wx, target, now):
                # 近似实机：下跳仅80；上绳/跳上需额外路程；回P4 146。仅作评分反例，不执行。
                raw = {"p7": 80.0, "p6": 230.0, "p4": 146.0}[target.id]
                kind = DROP_DOWN if raw == 80.0 else "CLIMB_UP"
                edge = EdgePlan(kind, cur.id, target.id, raw, 0.0, 0.0, direction=DIR_RIGHT)
                return RoutePlan(raw, (edge,), target.id)

        d = UtilityDecider(grid(), cfg(), md, planner=StubPlanner())
        d.note_visited("p6")
        # P7 已有效访问，于 t=-1 离开回到 P6。
        d.note_visited("p7")
        d.observe_presence(-1.0, "p7")
        # P4 只踩了0.38秒，在 t=-5.82 离开；随后去过P7，最终t=0落在P6。
        d.observe_presence(-6.20, "p4")
        d.observe_presence(-5.82, "p4")
        d.observe_presence(-1.0, "p7")
        d.observe_presence(0.0, "p6")
        dec = d.decide(4.0, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=p6, facing=DIR_RIGHT)
        self.assertNotIn("p7", explore_by_pid(dec), "P7刚离开5秒仍冷却，不能再每4秒回爬")
        self.assertNotIn("p4", explore_by_pid(dec), "P4短暂踩点刚离开也不立刻秒回")
        self.assertEqual((dec.intent, dec.target_platform_id), (INTENT_PATROL, "p6"), "无合适目标则留P6本地巡逻")
        d.invalidate_commitment()
        dec2 = d.decide(16.0, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=p6, facing=DIR_RIGHT)
        items = explore_by_pid(dec2)
        self.assertIn("p4", items, "P4未完成且冷却已过，恢复最高优先")
        self.assertTrue(items["p4"].detail.startswith("incomplete "))
        self.assertIn("reward=720.0", items["p4"].detail)
        self.assertLess(items["p7"].score, items["p4"].score, "P7刚恢复少量价值，输给未完成的P4")
        self.assertEqual((dec2.intent, dec2.target_platform_id), (INTENT_TRANSITION, "p4"))


class NavigatorPresenceTests(unittest.TestCase):
    def test_navigator_only_counts_fresh_grounded_real_platform_and_reset_closes_interval(self):
        pa = Platform("pA", 0.0, 400.0, 100.0)
        md = MapData((pa,), (), {})
        c = cfg(exploration_reward_px=0.0, explore_unvisited_bonus_px=0.0, explore_revisit_max_reward_px=0.0)
        nav = Navigator(md, grid=grid(), config=c, rng=random.Random(3))
        fresh = lambda t: Obs(now=t, anchor=ANCHOR, world=WorldPos(100.0, 100.0, FRESH), monsters=())
        nav.update(fresh(0.0))
        self.assertEqual(nav.executor.grounded_real_platform_id(WorldPos(100.0, 100.0, FRESH)), "pA")
        for t in (0.5, 1.0, 1.5):
            nav.update(fresh(t))
            self.assertFalse(nav.decider._visits["pA"].completed)
        # 非小地图新鲜来源、绳上/换层阶段都不是接地停留；随后恢复也不补计空档。
        self.assertIsNone(nav.executor.grounded_real_platform_id(WorldPos(100.0, 100.0, "screen_local")))
        nav.update(Obs(now=1.75, anchor=ANCHOR, world=WorldPos(100.0, 100.0, "screen_local"), monsters=()))
        saved_phase = nav.executor.phase
        nav.executor.phase = "ROPE_ALIGN"
        self.assertIsNone(nav.executor.grounded_real_platform_id(WorldPos(100.0, 100.0, FRESH)))
        nav.executor.phase = saved_phase
        self.assertAlmostEqual(nav.decider._visits["pA"].dwell_sec, 1.5, places=6)
        nav.update(fresh(2.0))
        self.assertAlmostEqual(nav.decider._visits["pA"].dwell_sec, 1.5, places=6, msg="空档不补计停留")
        self.assertFalse(nav.decider._visits["pA"].completed)
        nav.update(fresh(2.25))
        self.assertAlmostEqual(nav.decider._visits["pA"].dwell_sec, 1.75, places=6)
        self.assertFalse(nav.decider._visits["pA"].completed)
        nav.update(fresh(2.5))
        self.assertTrue(nav.decider._visits["pA"].completed)
        # reset关闭在场段且保留完成记忆；恢复后的新在场段不会把暂停间隔记成停留。
        nav.reset()
        self.assertEqual(nav.decider._visits["pA"].last_left_at, 2.5)
        self.assertTrue(nav.decider._visits["pA"].completed)
        nav.update(fresh(100.0))
        self.assertAlmostEqual(nav.decider._visits["pA"].dwell_sec, 2.0, places=6)
        self.assertEqual(nav.decider._presence_pid, "pA", "恢复后的首次新鲜接地观测只重开在场段")
        nav.update(fresh(100.5))
        self.assertAlmostEqual(nav.decider._visits["pA"].dwell_sec, 2.0, places=6, msg="已完成后不再累计停留")
        # 未完成平台：reset后必须重新起算，100秒暂停不能直接凑满2秒。
        nav2 = Navigator(md, grid=grid(), config=c, rng=random.Random(4))
        nav2.update(fresh(0.0))
        nav2.update(fresh(0.5))
        self.assertAlmostEqual(nav2.decider._visits["pA"].dwell_sec, 0.5, places=6)
        nav2.reset()
        nav2.update(fresh(100.5))
        self.assertAlmostEqual(nav2.decider._visits["pA"].dwell_sec, 0.5, places=6)
        self.assertFalse(nav2.decider._visits["pA"].completed)
        nav2.update(fresh(101.0))
        self.assertAlmostEqual(nav2.decider._visits["pA"].dwell_sec, 1.0, places=6)
        self.assertFalse(nav2.decider._visits["pA"].completed)


class ConfigValidationTests(unittest.TestCase):
    def test_exploration_config_rejects_invalid_ranges(self):
        invalid = (
            dict(explore_route_cost_factor=0.0), dict(explore_route_cost_factor=-0.1), dict(explore_route_cost_factor=1.01),
            dict(explore_stale_full_sec=15.0), dict(explore_stale_full_sec=10.0), dict(explore_stale_full_sec=float("nan")),
            dict(explore_visit_min_dwell_sec=0.0), dict(explore_visit_min_dwell_sec=-1.0),
            dict(explore_revisit_cooldown_sec=-1.0), dict(explore_revisit_max_reward_px=-1.0),
            dict(explore_revisit_max_reward_px=720.1),
        )
        for kw in invalid:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                cfg(**kw)
        ok = cfg(explore_route_cost_factor=1.0, explore_revisit_cooldown_sec=0.0, explore_stale_full_sec=0.1,
                 explore_revisit_max_reward_px=720.0, explore_visit_min_dwell_sec=0.1)
        self.assertEqual(ok.explore_route_cost_factor, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
