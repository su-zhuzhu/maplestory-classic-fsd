# -*- coding: utf-8 -*-
"""main 内置实时叠加层语义：独立预览不能替代真实 main；分数取实际原始项，行动取已提交/正在执行的意图。"""
from __future__ import annotations

from pathlib import Path
import random
import sys
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from navigator import (  # noqa: E402
    DROP_DOWN, Decision, FightIntent, INTENT_ATTACK, INTENT_MOVE, INTENT_PATROL, INTENT_TRANSITION,
    MapData, NavigatorConfig, Observation, Platform, ScoreItem, TravelPlanner, WorldPos,
)
from debug_overlay import LiveOverlayPresenter  # noqa: E402
import debug_overlay as renderer  # noqa: E402
from vision import Detection  # noqa: E402


def cfg(**kw):
    base = dict(px_per_mm_x=1.0, px_per_mm_y=1.0, feet_offset_y_px=0.0, same_platform_y_tol_mm=3.0,
                attack_reward_px=1500.0)
    base.update(kw)
    return NavigatorConfig(**base)


ANCHOR = (500.0, 400.0)
WORLD = WorldPos(100.0, 100.0)
P0 = Platform("p0", 0.0, 400.0, 100.0)
P1 = Platform("p1", 0.0, 400.0, 140.0)


def mon(dx: float, dy: float, conf: float) -> Detection:
    fx, fy = ANCHOR[0] + dx, ANCHOR[1] + dy
    return Detection("monster", conf, fx - 30.0, fy - 60.0, fx + 30.0, fy)


def item(dx: float, score: float, *, pid: str = "p0", direction: str | None = None, wy: float = 100.0) -> ScoreItem:
    d = direction or ("right" if dx >= 0 else "left")
    return ScoreItem(kind="monster", score=score, target_platform_id=pid, direction=d, dx_px=dx, dy_px=0.0,
                     walk_cost=abs(dx), target_world_x=100.0 + dx, target_world_y=wy)


def nav_stub(*, items=(), planner=None, current=P0, macro=False, final_id=None, cfg_obj=None):
    planner = planner or TravelPlanner(MapData((P0,), (), None), cfg_obj or cfg())
    return types.SimpleNamespace(
        planner=planner, current_platform=current, platforms=tuple(planner.by_id.values()),
        decider=types.SimpleNamespace(last_items=tuple(items)), macro_active=macro,
        executing_transition_target_id=final_id, patrol_direction=None, cfg=cfg_obj or cfg(),
    )


class LiveOverlayPresenterTests(unittest.TestCase):
    def test_attack_border_uses_actual_fight_intent_not_raw_highest_score(self):
        c = cfg()
        right = item(60.0, 900.0, direction="right")       # 实际获准出招、分数较低
        left = item(-60.0, 1200.0, direction="left")      # 原始分数更高但不是获准方向
        dets = (mon(60.0, 0.0, 0.93), mon(-60.0, 0.0, 0.87))
        nav = nav_stub(items=(right, left), cfg_obj=c)
        step = types.SimpleNamespace(
            decision=Decision(intent=INTENT_ATTACK, target_platform_id="p0", direction="right", score=900.0,
                              winner_kind="monster", scores=(right, left)),
            fight=FightIntent("attack", "p0", "right", 60.0, 0.0, score=900.0),
        )
        p = LiveOverlayPresenter()
        hint, route, screen, label = p._compute_action(navigator=nav, step=step, detections=dets,
                                                        player_center=ANCHOR, world=WORLD, nav_cfg=c, now=0.0)
        self.assertEqual(hint, (0, 900.0), "只标 FightIntent 实际指向的右怪，不标原始1200分左怪")
        self.assertIsNone(route)
        self.assertEqual((screen, label), ((), None))
        # 渲染层确实把实际目标变粗绿；标签是“当前帧置信度 · main last_items 原始 Utility 分数”。
        seen = []
        orig = renderer.MONSTER_LABEL_ANNOTATOR.annotate

        def spy(*args, **kwargs):
            seen.append(list(kwargs.get("labels") or []))
            return orig(*args, **kwargs)

        with mock.patch.object(renderer.MONSTER_LABEL_ANNOTATOR, "annotate", side_effect=spy):
            layer = p.render(width=1000, height=600, detections=dets, player_center=ANCHOR, world=WORLD,
                             bars=(), navigator=nav, step=step, nav_cfg=c, now=0.0)
        self.assertEqual(seen, [["0.93 · 900.0 · 60.0", "0.87 · 1200.0 · 60.0"]])
        col = renderer.ATTACK_HINT_BGR
        green = (layer[:, :, 0] == col[0]) & (layer[:, :, 1] == col[1]) & (layer[:, :, 2] == col[2]) & (layer[:, :, 3] == 255)
        self.assertGreater(int(green[330:415, 520:610].sum()), 250, "右怪粗绿框")
        self.assertEqual(int(green[:, 400:480].sum()), 0, "左怪即使原始分更高也不得变绿")

    def test_live_overlay_third_number_is_distance_cost_not_utility_total(self):
        c = cfg()
        attack = ScoreItem(kind="monster", score=880.0, target_platform_id="p0", direction="right",
                           dx_px=60.0, dy_px=0.0, walk_cost=60.0, p_mean=0.5, p_ucb=0.644337,
                           cell=(3, 0), reliable=False, attempts=0, target_world_x=160.0, target_world_y=100.0)
        dets = (mon(60.0, 0.0, 0.93),)
        nav = nav_stub(items=(attack,), cfg_obj=c)
        step = types.SimpleNamespace(
            decision=Decision(intent=INTENT_ATTACK, target_platform_id="p0", direction="right", score=880.0,
                              winner_kind="monster", scores=(attack,)),
            fight=FightIntent("attack", "p0", "right", 60.0, 0.0, score=880.0),
        )
        p = LiveOverlayPresenter()
        seen = []
        orig = renderer.MONSTER_LABEL_ANNOTATOR.annotate

        def spy(*args, **kwargs):
            seen.append(list(kwargs.get("labels") or []))
            return orig(*args, **kwargs)

        with mock.patch.object(renderer.MONSTER_LABEL_ANNOTATOR, "annotate", side_effect=spy):
            p.render(width=1100, height=600, detections=dets, player_center=ANCHOR, world=WORLD,
                     bars=(), navigator=nav, step=step, nav_cfg=c, now=0.0)
        self.assertEqual(seen, [["0.93 · 880.0 · 60.0"]], "第三项是距离成本walk_cost=60px，既不等于总分880，也不是命中收益906.5")

    def test_attack_decision_without_authorized_fight_shows_no_green_and_no_seek_route(self):
        c = cfg()
        right = item(60.0, 900.0)
        dets = (mon(60.0, 0.0, 0.93),)
        nav = nav_stub(items=(right,), cfg_obj=c)
        step = types.SimpleNamespace(
            decision=Decision(intent=INTENT_ATTACK, target_platform_id="p0", direction="right", score=900.0,
                              winner_kind="monster", scores=(right,)),
            fight=None,             # 最新帧复核失败/包络失效：执行层本帧不出招
        )
        p = LiveOverlayPresenter()
        hint, route, screen, label = p._compute_action(navigator=nav, step=step, detections=dets,
                                                        player_center=ANCHOR, world=WORLD, nav_cfg=c, now=0.0)
        self.assertEqual((hint, route, screen, label), (None, None, (), None))

    def test_seek_route_follows_committed_decision_during_hysteresis_not_raw_higher_challenger(self):
        c = cfg()
        old = item(60.0, 700.0, direction="right")       # main 当前仍承诺去寻的旧目标
        challenger = item(-60.0, 1200.0, direction="left")  # last_items 原始分已反超，但尚在确认窗
        dets = (mon(-60.0, 0.0, 0.87), mon(60.0, 0.0, 0.93))
        nav = nav_stub(items=(challenger, old), cfg_obj=c)
        p = LiveOverlayPresenter()
        held_step = types.SimpleNamespace(
            decision=Decision(intent=INTENT_MOVE, target_platform_id="p0", direction="right", score=700.0,
                              winner_kind="monster", scores=(old,)), fight=None)
        hint, route, screen, label = p._compute_action(navigator=nav, step=held_step, detections=dets,
                                                        player_center=ANCHOR, world=WORLD, nav_cfg=c, now=0.20)
        self.assertIsNone(hint)
        self.assertIsNotNone(route)
        self.assertEqual((route.target_world_x, route.target_score), (160.0, 700.0), "仍画已提交旧目标路线")
        self.assertTrue(screen and label.startswith("SEEK -> p0"))
        # main 确认窗满后真实提交新胜者：同一 presenter 立刻跟随到左侧1200分怪。
        switched_step = types.SimpleNamespace(
            decision=Decision(intent=INTENT_MOVE, target_platform_id="p0", direction="left", score=1200.0,
                              winner_kind="monster", scores=(challenger,)), fight=None)
        hint2, route2, _screen2, _label2 = p._compute_action(navigator=nav, step=switched_step, detections=dets,
                                                              player_center=ANCHOR, world=WORLD, nav_cfg=c, now=0.36)
        self.assertIsNone(hint2)
        self.assertIsNotNone(route2)
        self.assertEqual((route2.target_world_x, route2.target_score), (40.0, 1200.0))

    def test_local_patrol_draws_route_to_actual_edge_margin_and_reverses_with_executor(self):
        c = cfg()
        left = item(-60.0, 1200.0)
        dets = (mon(-60.0, 0.0, 0.87),)
        nav = nav_stub(items=(left,), cfg_obj=c)
        p = LiveOverlayPresenter()
        # 平台 p0 x=0..400，默认 patrol_edge_margin_mm 由配置决定；方向来自执行器保持键（到边已反向）。
        margin = min(float(c.patrol_edge_margin_mm), 400.0 * 0.25)
        right_margin = 400.0 - margin
        left_margin = margin
        for actual_dir, wx, expected_x in (("right", 100.0, right_margin), ("left", 100.0, left_margin)):
            nav.patrol_direction = actual_dir
            step = types.SimpleNamespace(
                decision=Decision(intent=INTENT_PATROL, target_platform_id="p0", direction=None, score=0.0,
                                  winner_kind="patrol", scores=(left,)), fight=None)
            hint, route, screen, label = p._compute_action(navigator=nav, step=step, detections=dets,
                                                            player_center=ANCHOR, world=WorldPos(float(wx), 100.0),
                                                            nav_cfg=c, now=0.0)
            self.assertIsNone(hint, "巡逻不是攻击")
            self.assertIsNotNone(route)
            self.assertEqual((route.target_platform_id, route.target_world_x, route.hops), ("p0", expected_x, 0))
            self.assertEqual(route.segments[0].kind, "WALK")
            self.assertEqual(label, f"PATROL p0 -> {actual_dir.upper()}")
            self.assertEqual(p.last_route_mode, "patrol_local")
            self.assertTrue(screen)
        # 到右边时执行器同帧反向：即使旧方向提示 right，也跟随实际保持键 left 画向平台左折返点。
        nav.patrol_direction = "left"
        step = types.SimpleNamespace(
            decision=Decision(intent=INTENT_PATROL, target_platform_id="p0", direction="right", score=0.0,
                              winner_kind="patrol", scores=(left,)), fight=None)
        _h, route, _s, label = p._compute_action(navigator=nav, step=step, detections=dets, player_center=ANCHOR,
                                                  world=WorldPos(right_margin + 1.0, 100.0), nav_cfg=c, now=0.0)
        self.assertEqual((route.target_world_x, label), (left_margin, "PATROL p0 -> LEFT"))

    def test_patrol_exploration_draws_downward_drop_route_not_seek_or_attack(self):
        c = cfg()
        p8 = Platform("p8", 98.8, 101.58, 139.57)
        p11 = Platform("p11", 63.53, 108.67, 150.19)
        md = MapData((p8, p11), (), {("p8", "p11"): ({"kind": DROP_DOWN, "drop_ranges": ((98.8, 101.58),)},)})
        planner = TravelPlanner(md, c, random.Random(3))
        patrol = ScoreItem(kind="patrol_platform", score=300.0, target_platform_id="p11", direction="right",
                           walk_cost=80.0, detail="unvisited cost=80.0")
        nav = nav_stub(items=(patrol,), planner=planner, current=p8, cfg_obj=c)
        step = types.SimpleNamespace(
            decision=Decision(intent=INTENT_TRANSITION, target_platform_id="p11", direction="right", score=300.0,
                              winner_kind="patrol_platform", scores=(patrol,)), fight=None)
        p = LiveOverlayPresenter()
        hint, route, screen, label = p._compute_action(navigator=nav, step=step, detections=(),
                                                        player_center=ANCHOR, world=WorldPos(100.0, 139.57),
                                                        nav_cfg=c, now=0.0)
        self.assertIsNone(hint)
        self.assertIsNotNone(route)
        self.assertEqual(p.last_route_mode, "patrol_transition")
        self.assertEqual(route.target_platform_id, "p11")
        self.assertEqual(route.hops, 1)
        moving = [seg.kind for seg in route.segments if seg.kind != "WALK" or len(seg.points) > 1]
        self.assertEqual(moving[:1], [DROP_DOWN], "第一步实际位移就是向下 DROP，不再无提示向下跳")
        self.assertTrue(label.startswith("PATROL -> p11 score=300.0"))
        self.assertNotIn("SEEK", label)
        self.assertTrue(screen and any(kind == DROP_DOWN for kind, _pts in screen))

    def test_active_macro_latches_original_transition_target_even_if_decider_later_changes(self):
        c = cfg()
        md = MapData((P0, P1), (), {("p0", "p1"): ({"kind": DROP_DOWN, "drop_ranges": ((90.0, 110.0),)},)})
        planner = TravelPlanner(md, c, random.Random(3))
        far = item(60.0, 1800.0, pid="p1", wy=140.0)     # 下方平台上的怪，世界脚底 x160,y140
        same = item(70.0, 1700.0, pid="p0", direction="right")
        nav = nav_stub(items=(same, far), planner=planner, current=P0, macro=True, final_id="p1", cfg_obj=c)
        p = LiveOverlayPresenter()
        step_start = types.SimpleNamespace(
            decision=Decision(intent=INTENT_TRANSITION, target_platform_id="p1", direction="right", score=1800.0,
                              winner_kind="monster", scores=(far,)), fight=None)
        hint, route, _screen, label = p._compute_action(navigator=nav, step=step_start, detections=(),
                                                         player_center=ANCHOR, world=WorldPos(100.0, 100.0),
                                                         nav_cfg=c, now=0.0)
        self.assertEqual((hint, p.latched_macro_target_id), (None, "p1"))
        self.assertIsNotNone(route)
        self.assertEqual((route.target_world_x, route.target_world_y), (160.0, 140.0))
        self.assertTrue(label.startswith("SEEK -> p1"))
        # 已经腾空/抓绳后决策层提交了同平台近怪 ATTACK/MOVE：执行器仍推进原换层，叠加层不能突然改画别的行动。
        changed = types.SimpleNamespace(
            decision=Decision(intent=INTENT_ATTACK, target_platform_id="p0", direction="right", score=1700.0,
                              winner_kind="monster", scores=(same,)),
            fight=FightIntent("attack", "p0", "right", 70.0, 0.0, score=1700.0),
        )
        hint2, route2, _screen2, label2 = p._compute_action(navigator=nav, step=changed, detections=(mon(70.0, 0.0, 0.9),),
                                                             player_center=ANCHOR, world=WorldPos(100.0, 100.0),
                                                             nav_cfg=c, now=0.12)
        self.assertIsNone(hint2, "宏执行中不显示会被忽略的绿色攻击框")
        self.assertIsNotNone(route2)
        self.assertEqual(route2.target_world_y, 140.0, "仍显示原换层最终目标，不改画同平台新怪")
        self.assertEqual(label2, label.replace("SEEK ->", "EXEC ->", 1), "决策已改投别的动作：旧宏只标 EXEC 正在收尾，不再声称 SEEK")
        self.assertEqual(p.last_route_mode, "exec")
        # 实际着陆/地面成功抢占后 macro_active=False：释放锁存，立即跟随新真实行动。
        nav.macro_active = False
        nav.executing_transition_target_id = None
        hint3, route3, _s3, _l3 = p._compute_action(navigator=nav, step=changed, detections=(mon(70.0, 0.0, 0.9),),
                                                     player_center=ANCHOR, world=WorldPos(100.0, 100.0),
                                                     nav_cfg=c, now=0.50)
        self.assertEqual(hint3, (0, 1700.0))
        self.assertIsNone(route3)
        self.assertIsNone(p.latched_macro_target_id)

    def test_reset_clears_diagnostic_macro_latch(self):
        p = LiveOverlayPresenter()
        p._macro_target_id = "p1"
        p._macro_item = item(60.0, 1800.0, pid="p1", wy=140.0)
        p.reset()
        self.assertIsNone(p.latched_macro_target_id)
        self.assertIsNone(p._macro_item)


class FailedTransitionReplanTests(unittest.TestCase):
    """日志 p4->p1 落错到 p7 / p11->p14 落回 p11：旧承诺必须当帧失效，不能自动按旧 final 续跳。"""

    def _map_and_nav(self):
        from hit_rate_grid import HitRateConfig, HitRateGrid
        from navigator import Navigator
        pa = Platform("pA", 0.0, 200.0, 100.0)
        pb = Platform("pB", 100.0, 200.0, 60.0)
        pc = Platform("pC", 0.0, 200.0, 140.0)
        md = MapData((pa, pb, pc), (), {
            ("pA", "pB"): ({"kind": "JUMP_UP", "direction": "right", "takeoff_ranges": ((140.0, 160.0),)},),
            ("pC", "pB"): ({"kind": "JUMP_UP", "direction": "right", "takeoff_ranges": ((100.0, 110.0),)},),
            ("pC", "pA"): ({"kind": DROP_DOWN, "drop_ranges": ((90.0, 110.0),)},),
        })
        g = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        c = cfg(decision_period_sec=0.20, decision_switch_confirm_sec=0.15, decision_switch_margin=10.0,
                # 本测只隔离“怪物 TRANSITION 失败后的承诺作废/重决策”，关闭纯探索收益，避免无怪时选中未访问平台。
                exploration_reward_px=0.0, explore_unvisited_bonus_px=0.0, explore_revisit_max_reward_px=0.0,
                failed_transition_cooldown_sec=180.0, land_min_air_sec=0.0)
        nav = Navigator(md, grid=g, config=c, rng=random.Random(3))
        nav.decider.note_visited("pB")
        return nav, pa, pb, pc, md, c

    def test_failed_monster_transition_invalidates_commitment_and_redecides_from_actual_platform(self):
        nav, pa, pb, pc, md, c = self._map_and_nav()
        # pB 上方平台有高分怪：玩家在 pA 世界(100,100)，屏幕锚点(500,400)。
        m = mon(60.0, -40.0, 0.95)      # 脚底屏幕(560,360) -> 世界(160,60)，属于 pB
        s0 = nav.update(Observation(now=0.0, anchor=ANCHOR, world=WorldPos(100.0, 100.0), monsters=(m,)))
        self.assertEqual((s0.decision.intent, s0.decision.target_platform_id), (INTENT_TRANSITION, "pB"))
        self.assertEqual(nav.executing_transition_target_id, "pB")
        old_cd = nav.decider._last_exploratory_attack_at
        visited_before = set(nav.decider._visited)
        # 在 Navigator.update 调用真实 executor.step 时让它完成一次真实失败收尾（更新实际平台、封锁边、递增信号、清宏）。
        def real_failure_step(obs, decision, now, *, keep_events=False):
            nav.executor._fail_macro(pb, WorldPos(100.0, 140.0), now, "jump_landed_off_target")
            return None, True, None, tuple(nav.executor.events)

        # 同帧 (now<period 不会自然到决策拍) 走 Navigator.update：必须立即作废旧承诺，从 pC 重新决策。
        # pA/pB 都已访问，新规则不奖励已访问探索，因此没有正分怪时应落到当前平台 PATROL，而不是旧 TRANSITION pB。
        with mock.patch.object(nav.executor, "step", side_effect=real_failure_step):
            s1 = nav.update(Observation(now=0.05, anchor=ANCHOR, world=WorldPos(100.0, 140.0), monsters=()))
        self.assertEqual(nav.executor.current_platform.id, "pC")
        self.assertTrue(nav.executor.planner.is_blocked("pA", "pB", "JUMP_UP", 0.05))
        self.assertEqual(nav.executor.transition_invalidations, 1)
        self.assertFalse(nav.executor.macro_active)
        self.assertTrue(any("TRANSITION_FAILED kind=JUMP_UP expected=pB actual=pC" in e for e in s1.events), s1.events)
        self.assertEqual((s1.decision.intent, s1.decision.target_platform_id), (INTENT_PATROL, "pC"))
        self.assertNotEqual(s1.decision.target_platform_id, "pB", "不能沿用失败前 pB 承诺")
        fail_i = next(i for i, e in enumerate(s1.events) if "TRANSITION_FAILED" in e)
        dec_i = next(i for i, e in enumerate(s1.events) if "][INFO][nav] DECISION" in e)
        self.assertLess(fail_i, dec_i, "失败后当帧立即重新决策，事件顺序可审计")
        self.assertEqual(nav.decider._last_exploratory_attack_at, old_cd, "作废承诺不得清未知格探索冷却")
        self.assertTrue(visited_before.issubset(nav.decider._visited), "visited 长期记忆保留")
        # 下一帧真实执行器执行新决策的本层 PATROL；绝不会出现旧 final=pB 的 pC->pB 自动续跳。
        s2 = nav.update(Observation(now=0.09, anchor=ANCHOR, world=WorldPos(100.0, 140.0), monsters=()))
        self.assertEqual((s2.decision.intent, s2.decision.target_platform_id), (INTENT_PATROL, "pC"))
        self.assertFalse(any("TRANSITION_START" in e or "pC->pB" in e or "final=pB" in e for e in s2.events), s2.events)




if __name__ == "__main__":
    unittest.main(verbosity=2)
