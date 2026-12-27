# -*- coding: utf-8 -*-
"""Utility 决策层核心：单列表可到达距离打分、UCB、软平台连续性、降频滞回、无 track_id。"""
from __future__ import annotations

from pathlib import Path
import math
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
    DROP_DOWN, INTENT_ATTACK, INTENT_MOVE, INTENT_PATROL, INTENT_TRANSITION,
    MapData, NavigatorConfig, Platform, UtilityDecider, WorldPos,
)


def make_cfg(**kw):
    base = dict(px_per_mm_x=1.0, px_per_mm_y=1.0, feet_offset_y_px=0.0, same_platform_y_tol_mm=3.0,
                decision_period_sec=0.20, decision_switch_confirm_sec=0.15, decision_switch_margin=10.0,
                attack_reward_px=1500.0, walk_cost_px_per_px=1.0, turn_penalty_px=40.0,
                movement_trend_bonus_px=25.0, patrol_baseline_score=0.0,
                drop_cost_px=80.0, jump_cost_px=90.0, climb_up_cost_px=120.0, climb_down_cost_px=100.0)
    base.update(kw)
    return NavigatorConfig(**base)


class Box:
    """当前帧无 ID 怪框：锚点 (500,400)，脚底=(500+dx,400+dy)，框宽高各 60。"""
    def __init__(self, dx: float, dy: float, w: float = 60.0, h: float = 60.0) -> None:
        fx, fy = 500.0 + dx, 400.0 + dy
        self.x1, self.x2, self.y2, self.y1 = fx - w / 2.0, fx + w / 2.0, fy, fy - h


ANCHOR = (500.0, 400.0)
WORLD = WorldPos(100.0, 100.0)
P0 = Platform("p0", 0.0, 400.0, 100.0)
P1LOW = Platform("p1", 0.0, 400.0, 140.0)


def grid():
    return HitRateGrid(HitRateConfig(persist_path=None), load=False)


class UtilityDeciderTests(unittest.TestCase):
    def test_single_scored_list_counts_reachable_distance_for_lower_platform_and_picks_same_layer(self):
        md = MapData((P0, P1LOW), (), {("p0", "p1"): ({"kind": DROP_DOWN, "drop_ranges": ((240.0, 260.0),)},)})
        d = UtilityDecider(grid(), make_cfg(cross_platform_attack_enabled=False), md)
        same = Box(150.0, 0.0)
        lower = Box(50.0, 40.0)
        dec = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(same, lower), current_platform=P0, facing=DIR_RIGHT)
        items = {it.kind + ":" + str(it.target_platform_id): it for it in dec.scores}
        mon = [it for it in dec.scores if it.kind == "monster"]
        self.assertEqual(len(mon), 2, "每只怪各一项，同一列表；不是 Attack/Transition 两个候选池")
        a = items["monster:p0"]
        b = items["monster:p1"]
        self.assertAlmostEqual(a.walk_cost, 150.0)
        # 下方平台不能只按屏幕直线距离：走到下跳点240(140px)+drop80+落点240走回怪x150(90px)=310
        self.assertAlmostEqual(b.walk_cost, 310.0)
        self.assertGreater(a.score, b.score)
        self.assertEqual(dec.intent, INTENT_ATTACK)
        self.assertEqual(dec.target_platform_id, "p0")
        self.assertEqual(dec.direction, DIR_RIGHT)
        # 同一列表还有保底 Patrol；没有任何 track/id 字段参与
        self.assertTrue(any(it.kind == "patrol" for it in dec.scores))

    def test_cheaper_reachable_route_on_other_platform_beats_farther_same_layer_and_yields_transition(self):
        md = MapData((P0, P1LOW), (), {("p0", "p1"): ({"kind": DROP_DOWN, "drop_ranges": ((90.0, 110.0),)},)})
        d = UtilityDecider(grid(), make_cfg(cross_platform_attack_enabled=False), md)
        dec = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(150.0, 0.0), Box(50.0, 40.0)), current_platform=P0, facing=DIR_RIGHT)
        lower = next(it for it in dec.scores if it.kind == "monster" and it.target_platform_id == "p1")
        same = next(it for it in dec.scores if it.kind == "monster" and it.target_platform_id == "p0")
        # drop80 落到 x=100 后再在目标平台走到怪 x=150：50px，总计130
        self.assertAlmostEqual(lower.walk_cost, 130.0)
        self.assertGreater(lower.score, same.score)
        self.assertEqual((dec.intent, dec.target_platform_id), (INTENT_TRANSITION, "p1"))

    def test_unreachable_platform_monster_is_not_a_valid_winner(self):
        md = MapData((P0, P1LOW), (), {("p0", "p1"): ({"kind": DROP_DOWN, "drop_ranges": ((300.0, 310.0),)},)})
        # 没有 p1 -> p0 反向边；从 P0 去 P1 可达，但反过来从 P1 的怪？用当前在 P1 且只有 P0 怪且无边验证不可达
        d = UtilityDecider(grid(), make_cfg(cross_platform_attack_enabled=False), md)
        world_p1 = WorldPos(100.0, 140.0)
        # 在 P1 放一只 P0 上方怪：没有上行边 -> 不可达 -> 不选它
        dec = d.decide(0.0, anchor=ANCHOR, world=world_p1, monsters=(Box(150.0, -40.0),), current_platform=P1LOW, facing=DIR_RIGHT)
        self.assertEqual(dec.intent, INTENT_PATROL)
        self.assertIsNone(dec.locked_platform_id)

    def test_turn_penalty_and_movement_trend_compensation_change_score_without_identity(self):
        md = MapData((P0,), (), None)
        # 面向左、目标在右且静止：需要转身 -> 扣 turn_penalty
        d_static = UtilityDecider(grid(), make_cfg(), md)
        s_static = d_static.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=P0, facing=DIR_LEFT).score
        # 面向左但玩家正向右移动（移动趋势向右）：无转身惩罚且获得顺向补偿 25
        d_moving = UtilityDecider(grid(), make_cfg(), md)
        s_moving = d_moving.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=P0, facing=DIR_LEFT, moving_direction=DIR_RIGHT).score
        self.assertAlmostEqual(s_moving - s_static, 40.0 + 25.0)

    def test_reliable_bad_cell_same_platform_yields_move_to_with_direction_hint(self):
        g = grid()
        for _ in range(8):
            g.record(60.0, 0.0, hit=False)      # 8次失败达到可靠门槛: mean=1/10=0.1 < 0.5
        d = UtilityDecider(g, make_cfg(), MapData((P0,), (), None))
        dec = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((dec.intent, dec.target_platform_id, dec.direction), (INTENT_MOVE, "p0", DIR_RIGHT))
        item = next(it for it in dec.scores if it.kind == "monster")
        self.assertTrue(item.reliable)
        self.assertLess(item.p_mean, 0.5)
        self.assertIn("gate=posterior_mean_low", item.detail)

    def test_ucb_unknown_cell_is_optimistically_tried_then_misses_lower_its_score(self):
        md = MapData((P0,), (), None)
        g = grid()
        d = UtilityDecider(g, make_cfg(), md)
        first = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(200.0, 0.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual(first.intent, INTENT_ATTACK, "未知格 UCB 高，单一 score 内自带探索，无 probe/explore 动作")
        s_before = next(it for it in first.scores if it.kind == "monster")
        self.assertFalse(s_before.reliable)
        for _ in range(4):
            g.record(200.0, 0.0, hit=False)
        # 4次失败仍不足可靠门槛：UCB下降但继续 ATTACK，不提前封锁。
        low = UtilityDecider(g, make_cfg(), md).decide(1.0, anchor=ANCHOR, world=WORLD, monsters=(Box(200.0, 0.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual(low.intent, INTENT_ATTACK)
        for _ in range(4):
            g.record(200.0, 0.0, hit=False)      # 累计8次，达到可靠样本数后才是可靠坏格
        d2 = UtilityDecider(g, make_cfg(), md)
        second = d2.decide(2.0, anchor=ANCHOR, world=WORLD, monsters=(Box(200.0, 0.0),), current_platform=P0, facing=DIR_RIGHT)
        s_after = next(it for it in second.scores if it.kind == "monster")
        self.assertLess(s_after.p_ucb, s_before.p_ucb)
        self.assertLess(s_after.score, s_before.score)
        self.assertTrue(s_after.reliable)
        self.assertEqual(second.intent, INTENT_MOVE, "达到可靠样本数且后验仍差 -> 封锁 ATTACK，改为 MOVE_TO")

    def test_all_visible_monsters_scored_without_hard_platform_lock_and_soft_hysteresis(self):
        md = MapData((P0, P1LOW), (), {("p0", "p1"): ({"kind": DROP_DOWN, "drop_ranges": ((90.0, 110.0),)},)})
        g = grid()
        # p1 高命中、p0 是达到可靠门槛的坏格 -> 首拍去 p1；但 p0 怪始终入列打分，没有硬锁过滤。
        for _ in range(8):
            g.record(60.0, 0.0, hit=False)
        for _ in range(5):
            g.record(50.0, 40.0, hit=True)
        # 关闭纯探索项干扰，专门验证旧 TRANSITION 目标消失后不是被硬锁留在 p1。
        d = UtilityDecider(g, make_cfg(exploration_reward_px=0.0, explore_unvisited_bonus_px=0.0, explore_revisit_max_reward_px=0.0,
                                       cross_platform_attack_enabled=False), md)
        other = Box(50.0, 40.0)
        same = Box(60.0, 0.0)
        first = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(same, other), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((first.intent, first.target_platform_id), (INTENT_TRANSITION, "p1"))
        self.assertIsNone(first.locked_platform_id)
        self.assertIsNone(d.locked_platform_id)
        self.assertTrue(any(it.kind == "monster" and it.target_platform_id == "p0" for it in first.scores))
        self.assertTrue(any(it.kind == "monster" and it.target_platform_id == "p1" for it in first.scores))
        # 下一拍 p1 怪闪烁消失：原始列表仍给 p0 怪打分（非硬过滤）；软连续性让旧 TRANSITION 在确认窗内先保持。
        held = d.decide(0.20, anchor=ANCHOR, world=WORLD, monsters=(same,), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((held.intent, held.target_platform_id), (INTENT_TRANSITION, "p1"))
        raw_p0 = next(it for it in d.last_items if it.kind == "monster" and it.target_platform_id == "p0")
        self.assertFalse(any(it.kind == "monster" and it.target_platform_id == "p1" for it in d.last_items))
        self.assertTrue(math.isfinite(raw_p0.score))
        # 确认窗满后采用新原始胜者，而不是继续被 p1 平台锁绑住。
        switched = d.decide(0.36, anchor=ANCHOR, world=WORLD, monsters=(same,), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((switched.intent, switched.target_platform_id), (INTENT_MOVE, "p0"))
        self.assertIsNone(d.locked_platform_id)

    def test_nearby_monster_on_other_platform_can_preempt_far_transition_after_soft_confirm(self):
        md = MapData((P0, P1LOW), (), {("p0", "p1"): ({"kind": DROP_DOWN, "drop_ranges": ((90.0, 110.0),)},)})
        g = grid()
        for _ in range(8):
            g.record(50.0, 40.0, hit=True)     # 下方平台远怪：高命中，首拍去 p1
            g.record(60.0, 0.0, hit=True)      # 同平台贴脸怪：同样高命中但路程更短
        d = UtilityDecider(g, make_cfg(decision_switch_confirm_sec=0.15, decision_switch_margin=10.0,
                                       cross_platform_attack_enabled=False), md)
        far = Box(50.0, 40.0)
        near = Box(60.0, 0.0)
        first = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(far,), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((first.intent, first.target_platform_id), (INTENT_TRANSITION, "p1"))
        # 去别台途中，当前平台近怪稳定可见：仍需短暂确认（防单帧抖动），确认后同一决策层直接切回打近怪。
        challenger = d.decide(0.20, anchor=ANCHOR, world=WORLD, monsters=(far, near), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((challenger.intent, challenger.target_platform_id), (INTENT_TRANSITION, "p1"))
        near_raw = max((it for it in d.last_items if it.kind == "monster"), key=lambda it: it.score)
        self.assertEqual(near_raw.target_platform_id, "p0")
        self.assertIn("gate=attack_ok", near_raw.detail)
        won = d.decide(0.36, anchor=ANCHOR, world=WORLD, monsters=(far, near), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((won.intent, won.target_platform_id, won.direction), (INTENT_ATTACK, "p0", DIR_RIGHT))
        self.assertIsNone(won.locked_platform_id)

    def test_no_platform_lock_across_monster_flicker_and_patrol_remains_fallback(self):
        md = MapData((P0,), (), None)
        d = UtilityDecider(grid(), make_cfg(), md)
        a = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((a.intent, a.target_platform_id), (INTENT_ATTACK, "p0"))
        self.assertIsNone(d.locked_platform_id)
        # 怪短暂漏检 0.3s：ATTACK 授权立即撤销改为 PATROL（不滞回续命出招），也不保留任何平台锁。
        held = d.decide(0.30, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual(held.intent, INTENT_PATROL)
        self.assertIsNone(d.locked_platform_id)
        at90 = d.decide(0.90, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=P0, facing=DIR_RIGHT)
        self.assertIsNone(d.locked_platform_id)
        self.assertEqual(at90.intent, INTENT_PATROL)
        final = d.decide(1.20, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual(final.intent, INTENT_PATROL)
        self.assertEqual(final.target_platform_id, "p0")

    def test_stale_attack_authorization_is_revoked_immediately_when_raw_becomes_move(self):
        g = grid()
        d = UtilityDecider(g, make_cfg(decision_period_sec=0.20, decision_switch_confirm_sec=0.15), MapData((P0,), (), None))
        a = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((a.intent, a.target_platform_id), (INTENT_ATTACK, "p0"))
        for _ in range(8):
            g.record(60.0, 0.0, hit=False)      # 8次失败成为可靠坏格 -> raw 立即变 MOVE_TO
        self.assertTrue(g.estimate(60.0, 0.0).reliable)
        switched = d.decide(0.20, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((switched.intent, switched.target_platform_id), (INTENT_MOVE, "p0"),
                         "ATTACK 授权不得靠 confirm 延迟续命：raw 不再合法时同一拍撤销")
        self.assertIsNone(switched.locked_platform_id)
        still = d.decide(0.34, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual(still.intent, INTENT_MOVE)

    def test_patrol_platform_exploration_items_in_same_list_when_no_current_monster(self):
        md = MapData((P0, P1LOW), (), {("p0", "p1"): ({"kind": DROP_DOWN, "drop_ranges": ((90.0, 110.0),)},)})
        cfg = make_cfg(exploration_reward_px=400.0, explore_unvisited_bonus_px=120.0, explore_revisit_max_reward_px=520.0)
        d = UtilityDecider(grid(), cfg, md)
        dec = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=P0, facing=DIR_RIGHT)
        self.assertTrue(any(it.kind == "patrol_platform" and it.target_platform_id == "p1" for it in dec.scores))
        self.assertEqual((dec.intent, dec.target_platform_id), (INTENT_TRANSITION, "p1"))

    def test_only_transient_target_memory_fields_added_and_old_tracking_contract_stays_removed(self):
        import dataclasses
        from navigator import Observation, Decision, ScoreItem, NavStep
        self.assertFalse(hasattr(Box(0, 0), "track_id"), "原始怪框仍不带 ID，ID 只由 Navigator 内的瞬态记忆挂接")
        names = {dc.__name__: {f.name for f in dataclasses.fields(dc)} for dc in (Observation, Decision, ScoreItem, NavStep)}
        # 2026-12-26 短时遮挡目标记忆只允许这些瞬态字段；旧注意力框/历史轨迹/血条跟踪/首次出现等仍不得回流。
        self.assertIn("target_track_id", names["Decision"])
        self.assertIn("memory_hold", names["Decision"])
        self.assertIn("track_id", names["ScoreItem"])
        self.assertIn("raw_monster_candidates", names["Observation"])
        allowed_track = {"Decision": {"target_track_id"}, "ScoreItem": {"track_id"}}
        for cls, fields in names.items():
            self.assertFalse(any("bubble" in n or n in ("observed", "hits", "first_seen", "predicted_tracks", "hp_bar_tracks") for n in fields), (cls, fields))
            self.assertFalse({n for n in fields if "track" in n} - allowed_track.get(cls, set()), (cls, fields))


class CommitmentInvalidationTests(unittest.TestCase):
    def test_invalidate_clears_only_transient_commitment_and_move_memory_keeps_learning_cooldown_visited(self):
        md = MapData((P0,), (), None)
        d = UtilityDecider(grid(), make_cfg(), md)
        first = d.decide(10.0, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual(first.intent, INTENT_ATTACK)
        self.assertEqual(d._last_exploratory_attack_at, 10.0)
        d.note_visited("p0")
        d._pending_key = ("MOVE_TO", "p0")
        d._pending_since = 10.1
        d._move_direction = DIR_RIGHT
        d._move_direction_platform = "p0"
        d._move_direction_since = 10.1
        d.invalidate_commitment()
        self.assertIsNone(d.committed)
        self.assertIsNone(d._pending_key)
        self.assertIsNone(d._pending_since)
        self.assertIsNone(d._move_direction)
        self.assertIsNone(d._move_direction_platform)
        self.assertIsNone(d._move_direction_since)
        # 长期状态不被误清：未知格全局探索冷却仍生效，visited 仍在。
        self.assertEqual(d._last_exploratory_attack_at, 10.0)
        self.assertIn("p0", d._visited)
        after = d.decide(10.05, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=P0, facing=DIR_RIGHT)
        raw = next(it for it in d.last_items if it.kind == "monster")
        self.assertIn("gate=unknown_cell_explore_cooldown", raw.detail)
        self.assertEqual(after.intent, INTENT_MOVE)
        self.assertEqual(d._last_exploratory_attack_at, 10.0)


class AttackGateTests(unittest.TestCase):
    WIDE = Platform("wide", 0.0, 1000.0, 100.0)

    def _decider(self, g=None, md=None, **cfg_kw):
        c = make_cfg(**cfg_kw)
        return UtilityDecider(g or grid(), c, md or MapData((self.WIDE,), (), None))

    def test_far_unknown_monster_outside_physical_envelope_only_yields_move_to_not_attack(self):
        # 430px 超出已知/未知通用物理包络400（名义宽800）-> 只靠近
        d = self._decider()
        dec = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(430.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual((dec.intent, dec.target_platform_id, dec.direction), (INTENT_MOVE, "wide", DIR_RIGHT))
        self.assertIn("gate=outside_attack_envelope", next(it for it in dec.scores if it.kind == "monster").detail)
        # 未知格仍收紧到240：250px 的 attempts==0 格也不准 ATTACK；先 MOVE_TO 靠近到包络内
        dmid = self._decider()
        mid = dmid.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(250.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(mid.intent, INTENT_MOVE)
        self.assertIn("gate=outside_unknown_attack_envelope", next(it for it in mid.scores if it.kind == "monster").detail)
        # 240 内未知格首拍仍可 ATTACK（乐观探索仍在 score 内，不另设 probe 动作）
        d2 = self._decider()
        near = d2.decide(1.0, anchor=ANCHOR, world=WORLD, monsters=(Box(230.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(near.intent, INTENT_ATTACK)
        self.assertIn("gate=attack_ok", next(it for it in near.scores if it.kind == "monster").detail)
        # 已有命中样本的远格 attempts>0：不受未知格240限制，可一直用到通用400包络
        g = grid()
        g.record(350.0, 0.0, hit=True)
        g.record(399.0, 0.0, hit=True)
        known = self._decider(g=g).decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(350.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(known.intent, INTENT_ATTACK)
        self.assertIn("gate=attack_ok", next(it for it in known.scores if it.kind == "monster").detail)
        far_known = self._decider(g=g).decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(399.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(far_known.intent, INTENT_ATTACK)
        self.assertEqual(next(it for it in far_known.scores if it.kind == "monster").cell, (19, 0))
        # 未知远格即使仍在通用包络内也不能试探
        far_unknown = self._decider().attack_target_eligible(390.0, 0.0, now=None)
        self.assertEqual(far_unknown, (False, "outside_unknown_attack_envelope"))

    def test_reliable_good_unlocks_unknown_exploration_from_cold_start_240_to_full_400_envelope(self):
        # 240px不是攻击距离上限，只是全新技能的冷启动探索半径。
        g7 = grid()
        for _ in range(7):
            g7.record(120.0, 0.0, hit=True)             # 7/7 仍不足 reliable_min_attempts=8 -> 还不算证明过技能
        self.assertFalse(g7.has_reliable_positive(0.5))
        self.assertEqual(self._decider(g=g7).attack_target_eligible(250.0, 0.0, now=None), (False, "outside_unknown_attack_envelope"))
        # 第8次命中 -> 格(6,0)成为可靠好格；技能不再“新”，未知格从240放宽到完整二维包络。
        g8 = grid()
        for _ in range(8):
            g8.record(120.0, 0.0, hit=True)
        self.assertTrue(g8.has_reliable_positive(0.5))
        d8 = self._decider(g=g8)
        for dx, dy in ((250.0, 0.0), (390.0, 0.0), (400.0, 0.0),
                       (390.0, 299.0), (-390.0, -300.0), (300.0, 300.0)):
            self.assertEqual(d8.attack_target_eligible(dx, dy, now=None), (True, "attack_ok"), (dx, dy))
            self.assertEqual(d8.grid.estimate(dx, dy).attempts, 0, "确为未学过的未知格")
        for dx, dy in ((400.1, 0.0), (250.0, 301.0), (250.0, -301.0), (450.0, 0.0)):
            self.assertEqual(d8.attack_target_eligible(dx, dy, now=None), (False, "outside_attack_envelope"), (dx, dy))
        # 真正决策：单只250px未知怪现在可首次 ATTACK，而不是只靠距离分观察却永远红框。
        dec = UtilityDecider(g8, make_cfg(), MapData((self.WIDE,), (), None)).decide(
            10.0, anchor=ANCHOR, world=WORLD, monsters=(Box(250.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual((dec.intent, dec.target_platform_id, dec.direction), (INTENT_ATTACK, "wide", DIR_RIGHT))
        item = next(it for it in dec.scores if it.kind == "monster")
        self.assertEqual((item.attempts, item.reliable, item.cell), (0, False, (12, 0)))
        self.assertIn("gate=attack_ok", item.detail)
        # 未知探索仍有全局3s冷却：同一决策器下一拍该远未知格不再连续承诺ATTACK；新决策器/冷却后恢复。
        d8b = UtilityDecider(g8, make_cfg(), MapData((self.WIDE,), (), None))
        first = d8b.decide(10.0, anchor=ANCHOR, world=WORLD, monsters=(Box(250.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(first.intent, INTENT_ATTACK)
        throttled = d8b.decide(10.2, anchor=ANCHOR, world=WORLD, monsters=(Box(250.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertIn("gate=unknown_cell_explore_cooldown", next(it for it in d8b.last_items if it.kind == "monster").detail)
        self.assertEqual(throttled.intent, INTENT_MOVE)
        d8c = UtilityDecider(g8, make_cfg(), MapData((self.WIDE,), (), None))
        later = d8c.decide(13.01, anchor=ANCHOR, world=WORLD, monsters=(Box(250.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(later.intent, INTENT_ATTACK)
        self.assertIn("gate=attack_ok", next(it for it in later.scores if it.kind == "monster").detail)

    def test_vertical_envelope_supports_300px_each_side_and_blocks_beyond(self):
        # 名义高600：上方300、下方300；未知格只收紧水平，不改变纵向可用范围。
        d = self._decider()
        for dx, dy, key in ((60.0, 299.0, (3, 14)), (60.0, -299.0, (3, -15)),
                            (100.0, 300.0, (5, 15)), (100.0, -300.0, (5, -15))):
            self.assertEqual(d.attack_target_eligible(dx, dy, now=None), (True, "attack_ok"), (dx, dy))
            self.assertEqual(d.grid.estimate(dx, dy).ix, key[0])
            self.assertEqual(d.grid.estimate(dx, dy).iy, key[1])
        for dx, dy in ((100.0, 300.1), (100.0, -300.1), (100.0, 320.0), (100.0, -320.0)):
            self.assertEqual(d.attack_target_eligible(dx, dy, now=None), (False, "outside_attack_envelope"), (dx, dy))
        # 陡坡让同一平台上的目标相对玩家脚底出现 dy=+320/-320：在真实 decide 中也必须只靠近。
        down_heights = Platform("down", 0.0, 300.0, 100.0, points=((0.0, 100.0), (100.0, 100.0), (200.0, 420.0), (300.0, 420.0)))
        dd = self._decider(md=MapData((down_heights,), (), None))
        dec = dd.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(100.0, 320.0),), current_platform=down_heights, facing=DIR_RIGHT)
        self.assertEqual(dec.intent, INTENT_MOVE)
        self.assertIn("gate=outside_attack_envelope", next(it for it in dec.scores if it.kind == "monster").detail)
        up_heights = Platform("up", 0.0, 300.0, 100.0, points=((0.0, 100.0), (100.0, 100.0), (200.0, -220.0), (300.0, -220.0)))
        du = self._decider(md=MapData((up_heights,), (), None))
        dec2 = du.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(100.0, -320.0),), current_platform=up_heights, facing=DIR_RIGHT)
        self.assertEqual(dec2.intent, INTENT_MOVE)
        self.assertIn("gate=outside_attack_envelope", next(it for it in dec2.scores if it.kind == "monster").detail)
        # 同一陡坡包络内（上/下各299px）是未知近格，应可 ATTACK。
        near_down = self._decider(md=MapData((Platform("d2", 0.0, 300.0, 100.0, points=((0.0, 100.0), (100.0, 100.0), (200.0, 399.0), (300.0, 399.0))),), (), None))
        self.assertEqual(near_down.decide(2.0, anchor=ANCHOR, world=WORLD, monsters=(Box(100.0, 299.0),), current_platform=near_down.platforms[0], facing=DIR_RIGHT).intent, INTENT_ATTACK)
        near_up = self._decider(md=MapData((Platform("u2", 0.0, 300.0, 100.0, points=((0.0, 100.0), (100.0, 100.0), (200.0, -199.0), (300.0, -199.0))),), (), None))
        self.assertEqual(near_up.decide(2.0, anchor=ANCHOR, world=WORLD, monsters=(Box(100.0, -299.0),), current_platform=near_up.platforms[0], facing=DIR_RIGHT).intent, INTENT_ATTACK)

    def test_hud_distance_cost_is_walk_cost_distinct_from_utility_total(self):
        # HUD第三个数“攻击距离分”取 ScoreItem.walk_cost（真实计入 Utility 的距离成本），不是 Utility 总分，也不另造新分数。
        far = self._decider().decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(250.0, 0.0),),
                                     current_platform=self.WIDE, facing=DIR_RIGHT)
        item_far = next(it for it in far.scores if it.kind == "monster")
        self.assertEqual(far.intent, INTENT_MOVE, "新技能尚无可靠好格：250px未知格仍超冷启动240")
        self.assertAlmostEqual(item_far.walk_cost, 250.0)
        self.assertAlmostEqual(item_far.score, 1500.0 * item_far.p_ucb - 250.0, places=6)
        self.assertNotAlmostEqual(item_far.score, item_far.walk_cost, msg="总分=收益-距离成本，不等于距离成本本身")
        proven = grid()
        for _ in range(8):
            proven.record(120.0, 0.0, hit=True)
        unlocked = self._decider(g=proven).decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(250.0, 0.0),),
                                                  current_platform=self.WIDE, facing=DIR_RIGHT)
        item_unlocked = next(it for it in unlocked.scores if it.kind == "monster")
        self.assertEqual(unlocked.intent, INTENT_ATTACK)
        self.assertAlmostEqual(item_unlocked.walk_cost, 250.0)
        self.assertNotAlmostEqual(item_unlocked.score, item_unlocked.walk_cost)
        bad_grid = grid()
        for _ in range(8):
            bad_grid.record(60.0, 0.0, hit=False)
        bad = self._decider(g=bad_grid).decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),),
                                               current_platform=self.WIDE, facing=DIR_RIGHT)
        item_bad = next(it for it in bad.scores if it.kind == "monster")
        self.assertEqual((bad.intent, item_bad.reliable, item_bad.attempts), (INTENT_MOVE, True, 8))
        self.assertAlmostEqual(item_bad.walk_cost, 60.0)
        self.assertNotAlmostEqual(item_bad.score, item_bad.walk_cost)

    def test_unknown_cell_attack_has_global_exploratory_cooldown_but_hit_samples_are_not_throttled(self):
        d = self._decider()
        target = Box(60.0, 0.0)
        first = d.decide(10.0, anchor=ANCHOR, world=WORLD, monsters=(target,), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(first.intent, INTENT_ATTACK)
        self.assertEqual(d._last_exploratory_attack_at, 10.0)
        # 冷却内：原始打分项已变 MOVE gate=explore_cooldown；滞回期间可短暂保留旧承诺但不再产生第二个探索承诺
        d.decide(10.20, anchor=ANCHOR, world=WORLD, monsters=(target,), current_platform=self.WIDE, facing=DIR_RIGHT)
        raw = next(it for it in d.last_items if it.kind == "monster")
        self.assertIn("gate=unknown_cell_explore_cooldown", raw.detail)
        # 期间即使靠近到另一未知格也受限（全局冷却）
        d.decide(11.00, anchor=ANCHOR, world=WORLD, monsters=(Box(40.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertIn("gate=unknown_cell_explore_cooldown", next(it for it in d.last_items if it.kind == "monster").detail)
        # 到 3.0s 后冷却解除，新未知格可再次探索
        d3 = self._decider()
        d3.decide(5.0, anchor=ANCHOR, world=WORLD, monsters=(target,), current_platform=self.WIDE, facing=DIR_RIGHT)
        later = d3.decide(8.05, anchor=ANCHOR, world=WORLD, monsters=(target,), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(later.intent, INTENT_ATTACK)
        self.assertIn("gate=attack_ok", next(it for it in d3.last_items if it.kind == "monster").detail)
        # 有命中样本的格子（attempts>0, mean=0.667）正常攻击，不消耗/不受未知探索冷却限制
        g = grid()
        g.record(60.0, 0.0, hit=True)
        d4 = self._decider(g=g)
        a = d4.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(target,), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(a.intent, INTENT_ATTACK)
        self.assertIsNone(d4._last_exploratory_attack_at)
        a2 = d4.decide(0.2, anchor=ANCHOR, world=WORLD, monsters=(target,), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(a2.intent, INTENT_ATTACK)
        self.assertIn("gate=attack_ok", next(it for it in d4.last_items if it.kind == "monster").detail)

    def test_low_sample_misses_keep_attacking_until_reliable_then_bad_cell_never_attacks(self):
        g = grid()
        g.record(60.0, 0.0, hit=False)                 # 1次尝试: Beta(1,2) mean=0.333，但样本不足8次，不是可靠坏格
        d = self._decider(g=g)
        dec = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(dec.intent, INTENT_ATTACK, "一次 Miss 不能永久封锁近处格，应继续积累到可靠样本数")
        item = next(it for it in dec.scores if it.kind == "monster")
        self.assertIn("gate=attack_ok", item.detail)
        self.assertFalse(item.reliable)
        for _ in range(6):
            g.record(60.0, 0.0, hit=False)             # attempts=7 仍不足可靠门槛
        self.assertEqual(g.estimate(60.0, 0.0).attempts, 7)
        self.assertFalse(g.estimate(60.0, 0.0).reliable)
        d7 = self._decider(g=g)
        dec7 = d7.decide(4.0, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(dec7.intent, INTENT_ATTACK)
        self.assertIn("gate=attack_ok", next(it for it in d7.last_items if it.kind == "monster").detail)
        self.assertTrue(d7.attack_target_eligible(60.0, 0.0, now=None)[0])
        # 第8次仍失败：达到 reliable_min_attempts=8，低后验才成为可靠坏格并封锁。
        g.record(60.0, 0.0, hit=False)                 # attempts=8 reliable, hits0 -> mean≈0.1
        self.assertTrue(g.estimate(60.0, 0.0).reliable)
        d2 = self._decider(g=g)
        dec2 = d2.decide(5.0, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(dec2.intent, INTENT_MOVE)
        self.assertIn("gate=posterior_mean_low", next(it for it in dec2.scores if it.kind == "monster").detail)
        # 即使冷却早已过去也不会把可靠坏格再当未知格探索；执行/采样复核回调也一致拒绝。
        d3 = self._decider(g=g)
        dec3 = d3.decide(100.0, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(dec3.intent, INTENT_MOVE)
        self.assertEqual(d3.attack_target_eligible(60.0, 0.0, now=None), (False, "posterior_mean_low"))
        self.assertFalse(d3.execution_attack_eligible(60.0, 0.0))

    def test_reliable_gate_uses_configured_min_attempts_and_reliably_good_cells_pass(self):
        # 门槛来自 HitRateConfig.reliable_min_attempts，而不是散落的魔法数。
        g5 = HitRateGrid(HitRateConfig(persist_path=None, reliable_min_attempts=5), load=False)
        for _ in range(4):
            g5.record(60.0, 0.0, hit=False)
        self.assertEqual(self._decider(g=g5).attack_target_eligible(60.0, 0.0, now=None), (True, "attack_ok"))
        g5.record(60.0, 0.0, hit=False)                # 第5次失败才可靠坏
        self.assertTrue(g5.estimate(60.0, 0.0).reliable)
        self.assertEqual(self._decider(g=g5).attack_target_eligible(60.0, 0.0, now=None), (False, "posterior_mean_low"))
        # 达到可靠样本数但命中率达到门槛的格子正常打，不能把“可靠”本身当坏格。
        good = grid()
        for _ in range(4):
            good.record(60.0, 0.0, hit=False)
        for _ in range(4):
            good.record(60.0, 0.0, hit=True)           # 4/8 -> 后验均值5/10=0.5，刚好通过
        est = good.estimate(60.0, 0.0)
        self.assertTrue(est.reliable)
        self.assertAlmostEqual(est.mean, 0.5)
        self.assertEqual(self._decider(g=good).attack_target_eligible(60.0, 0.0, now=None), (True, "attack_ok"))
        # 已尝试过的低样本远格(>240px)不属于未知格：可用通用400包络继续积累，不误受240封锁。
        far_low = grid()
        far_low.record(300.0, 0.0, hit=False)
        self.assertEqual(self._decider(g=far_low).attack_target_eligible(300.0, 0.0, now=None), (True, "attack_ok"))


class MoveDirectionHysteresisTests(unittest.TestCase):
    WIDE = Platform("wide_m", 0.0, 1000.0, 100.0)

    def _decider(self, g=None, **kw):
        return UtilityDecider(g or grid(), make_cfg(**kw), MapData((self.WIDE,), (), None))

    def test_min_hold_prevents_immediate_reverse_even_when_other_side_much_better(self):
        g = grid()
        for dx in (80.0, 300.0, 20.0):
            for _ in range(8):
                g.record(dx, 0.0, hit=False)  # 8次失败 -> 可靠坏格 -> 双方都导出 MOVE_TO（不是 ATTACK）
        # 初始：右80可靠坏格 vs 左300可靠坏格 -> 承诺 MOVE 右
        d = self._decider(g)
        first = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(80.0, 0.0), Box(-300.0, 0.0)),
                         current_platform=self.WIDE, facing=DIR_RIGHT, moving_direction=DIR_RIGHT)
        self.assertEqual((first.intent, first.direction), (INTENT_MOVE, DIR_RIGHT))
        self.assertEqual((d._move_direction, d._move_direction_since), (DIR_RIGHT, 0.0))
        # 0.20s：右侧目标已远到300(仍为可靠坏格)，左侧20很近的可靠坏格原始分高出>100；但保持不足0.5s -> 仍右
        at_020 = d.decide(0.20, anchor=ANCHOR, world=WORLD, monsters=(Box(300.0, 0.0), Box(-20.0, 0.0)),
                          current_platform=self.WIDE, facing=DIR_RIGHT, moving_direction=DIR_RIGHT)
        self.assertEqual((at_020.intent, at_020.direction), (INTENT_MOVE, DIR_RIGHT))
        self.assertIn("direction_hold:right", at_020.reason)
        self.assertEqual(d._move_direction_since, 0.0, "同向保持刷新不重置最小保持计时")
        raw_left = next(it for it in d.last_items if it.kind == "monster" and it.direction == DIR_LEFT)
        kept_right = next(it for it in d.last_items if it.kind == "monster" and it.direction == DIR_RIGHT)
        self.assertGreater(raw_left.score - kept_right.score, 100.0, "确实构成明显优势但被最小保持时间拦住")
        # 0.30s 仍不满 -> 保持右
        at_030 = d.decide(0.30, anchor=ANCHOR, world=WORLD, monsters=(Box(300.0, 0.0), Box(-20.0, 0.0)),
                          current_platform=self.WIDE, facing=DIR_RIGHT, moving_direction=DIR_RIGHT)
        self.assertEqual(at_030.direction, DIR_RIGHT)
        # 0.55s：保持>=0.5 且优势远超余量100 -> 准掉头，重置方向计时为0.55
        at_055 = d.decide(0.55, anchor=ANCHOR, world=WORLD, monsters=(Box(300.0, 0.0), Box(-20.0, 0.0)),
                          current_platform=self.WIDE, facing=DIR_RIGHT, moving_direction=DIR_RIGHT)
        self.assertEqual((at_055.intent, at_055.direction), (INTENT_MOVE, DIR_LEFT))
        self.assertEqual((d._move_direction, d._move_direction_since), (DIR_LEFT, 0.55))

    def test_reverse_margin_blocks_small_advantage_after_min_hold_until_advantage_reaches_100(self):
        g = grid()
        for dx in (50.0, 150.0, 220.0):
            for _ in range(8):
                g.record(dx, 0.0, hit=False)   # 8次失败 -> 可靠坏格 -> MOVE_TO
        d = self._decider(g)
        # t0：右50 vs 左150 -> 右更优，承诺右
        first = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(50.0, 0.0), Box(-150.0, 0.0)),
                         current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual((first.intent, first.direction), (INTENT_MOVE, DIR_RIGHT))
        # t=0.60 已过最小保持：左50比右150的净分高约60 < 100 -> 仍保持右
        held = d.decide(0.60, anchor=ANCHOR, world=WORLD, monsters=(Box(150.0, 0.0), Box(-50.0, 0.0)),
                        current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual(held.direction, DIR_RIGHT)
        self.assertIn("direction_hold:right", held.reason)
        self.assertIn("reverse_adv=", held.reason)
        # t=0.80：同一合适保持下 左50比右220净分高约130 >= 100 -> 允许掉头左
        turned = d.decide(0.80, anchor=ANCHOR, world=WORLD, monsters=(Box(220.0, 0.0), Box(-50.0, 0.0)),
                          current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual((turned.intent, turned.direction), (INTENT_MOVE, DIR_LEFT))
        self.assertEqual(d._move_direction_since, 0.80)

    def test_current_direction_has_no_candidate_allows_switch_even_before_min_hold(self):
        g = grid()
        for _ in range(8):
            g.record(60.0, 0.0, hit=False)     # 8次失败 -> 可靠坏格
        d = self._decider(g)
        first = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(60.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual((first.intent, first.direction), (INTENT_MOVE, DIR_RIGHT))
        # 右侧目标消失只剩左：当前方向无候选可保 -> 立即允许向左，不空等 min_hold
        left_only = d.decide(0.20, anchor=ANCHOR, world=WORLD, monsters=(Box(-60.0, 0.0),), current_platform=self.WIDE, facing=DIR_RIGHT)
        self.assertEqual((left_only.intent, left_only.direction), (INTENT_MOVE, DIR_LEFT))
        self.assertEqual((d._move_direction, d._move_direction_since), (DIR_LEFT, 0.20))

    def test_defaults_and_validation_cover_user_ranges(self):
        c = NavigatorConfig()
        self.assertGreaterEqual(c.move_direction_min_hold_sec, 0.4)
        self.assertLessEqual(c.move_direction_min_hold_sec, 0.6)
        self.assertGreaterEqual(c.move_direction_reverse_margin, 80.0)
        self.assertLessEqual(c.move_direction_reverse_margin, 120.0)
        with self.assertRaises(ValueError):
            NavigatorConfig(move_direction_min_hold_sec=-0.1)
        with self.assertRaises(ValueError):
            NavigatorConfig(move_direction_reverse_margin=-1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class CrossPlatformAttackTests(unittest.TestCase):
    """跨平台近距攻击：目标平台只表示怪物站位；资格仍只看同一(dx,dy)学习包络与后验。"""

    def _md(self, *, with_upper=False):
        ps = [Platform("p0", 0.0, 1000.0, 100.0), P1LOW] if not with_upper else [Platform("p0", 0.0, 1000.0, 100.0), P1LOW, Platform("p2", 500.0, 900.0, 142.0)]
        edges = {("p0", "p1"): ({"kind": DROP_DOWN, "drop_ranges": ((90.0, 110.0),)},)}
        if with_upper:
            edges[("p0", "p2")] = ({"kind": DROP_DOWN, "drop_ranges": ((390.0, 410.0),)},)
        return MapData(tuple(ps), (), edges)

    def test_known_close_cross_platform_cell_attacks_in_place_without_route_cost(self):
        g = grid()
        for _ in range(8):
            g.record(50.0, 40.0, hit=True)
        d = UtilityDecider(g, make_cfg(), self._md())
        dec = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(50.0, 40.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((dec.intent, dec.target_platform_id, dec.direction), (INTENT_ATTACK, "p1", DIR_RIGHT))
        item = next(it for it in dec.scores if it.kind == "monster")
        self.assertAlmostEqual(item.walk_cost, 50.0, msg="原地跨台攻击沿用abs(dx)瞄准成本，不加下跳/落点路线成本")
        self.assertIn("gate=attack_ok", item.detail)
        self.assertIn("cross=1", item.detail)
        self.assertIn("cost_mode=in_place_attack_cross", item.detail)

    def test_new_skill_far_unknown_cross_target_keeps_transition_then_near_can_become_attack(self):
        # 全新技能尚无可靠好格：300px未知格仍在冷启动240px之外 -> 只能寻路；走近到240内的未知近格才可首次ATTACK。
        g = grid()
        d = UtilityDecider(g, make_cfg(), self._md(with_upper=False))
        far = Box(300.0, 40.0)
        first = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(far,), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((first.intent, first.target_platform_id), (INTENT_TRANSITION, "p1"))
        self.assertIn("gate=outside_unknown_attack_envelope", next(it for it in first.scores if it.kind == "monster").detail)
        # 走近后同一只怪落到240内未知近格：目标未变，TRANSITION(T)立即切为原地ATTACK(T)，不等待margin/confirm。
        near = Box(50.0, 40.0)
        second = d.decide(0.20, anchor=ANCHOR, world=WORLD, monsters=(near,), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((second.intent, second.target_platform_id, second.direction), (INTENT_ATTACK, "p1", DIR_RIGHT))
        self.assertIn("gate=attack_ok", next(it for it in second.scores if it.kind == "monster").detail)
        self.assertTrue(second.reason.startswith("transition_to_inplace_attack old_target=p1 new_intent=ATTACK"), second.reason)

    def test_cross_platform_switch_to_different_target_keeps_confirm_hysteresis(self):
        g = grid()
        for _ in range(8):
            g.record(50.0, 40.0, hit=True)          # 可靠好格：技能已证明，近格/同偏移格可打
        for _ in range(9):
            g.record(240.0, 40.0, hit=True)
        for _ in range(10):
            g.record(240.0, 40.0, hit=False)       # 9中10空/共19次：可靠坏格但仍有一定收益，p1怪仍值得被寻路而非原地打
        self.assertTrue(g.estimate(240.0, 40.0).reliable)
        self.assertLess(g.estimate(240.0, 40.0).mean, 0.5)
        d = UtilityDecider(g, make_cfg(decision_switch_confirm_sec=0.15, decision_switch_margin=10.0,
                                       exploration_reward_px=300.0, explore_unvisited_bonus_px=60.0,
                                       explore_revisit_max_reward_px=200.0), self._md(with_upper=True))
        # 先在p0规划去p1（压低纯探索分，让仍有正收益的p1怪成为原始胜者）。
        first = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(240.0, 40.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((first.intent, first.target_platform_id), (INTENT_TRANSITION, "p1"))
        self.assertIn("gate=posterior_mean_low", next(it for it in first.scores if it.kind == "monster").detail)
        # 玩家走到另一位置：近处怪属于p2（不同目标），不能借用同目标快速通道；仍需确认窗。
        world2 = WorldPos(500.0, 100.0)
        p2near = Box(50.0, 40.0)
        challenge = d.decide(0.20, anchor=ANCHOR, world=world2, monsters=(p2near,), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((challenge.intent, challenge.target_platform_id), (INTENT_TRANSITION, "p1"))
        raw = max((it for it in d.last_items if it.kind == "monster"), key=lambda it: it.score)
        self.assertEqual(raw.target_platform_id, "p2")
        self.assertIn("in_place_attack_cross", raw.detail)
        won = d.decide(0.36, anchor=ANCHOR, world=world2, monsters=(p2near,), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((won.intent, won.target_platform_id), (INTENT_ATTACK, "p2"))

    def test_unknown_cross_keeps_low_sample_cell_until_reliable_and_shared_cell_affects_same_platform(self):
        g = grid()
        d = UtilityDecider(g, make_cfg(), self._md())
        first = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(50.0, 40.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((first.intent, first.target_platform_id), (INTENT_ATTACK, "p1"))
        self.assertTrue(first.reason.startswith("top:monster"))
        # 一次真实Miss后只有1次样本，均值虽低但还不是可靠坏格：仍继续 ATTACK 同一格，不换层也不封锁。
        g.record(50.0, 40.0, hit=False)
        d2 = UtilityDecider(g, make_cfg(), self._md())
        cross_again = d2.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(50.0, 40.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((cross_again.intent, cross_again.target_platform_id), (INTENT_ATTACK, "p1"))
        low_item = next(it for it in cross_again.scores if it.kind == "monster")
        self.assertIn("gate=attack_ok", low_item.detail)
        self.assertFalse(low_item.reliable)
        # dy=0 是另一格，不受该格低样本影响，正常 ATTACK。
        same_after = UtilityDecider(g, make_cfg(), self._md()).decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(50.0, 0.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual(same_after.intent, INTENT_ATTACK)
        # 继续失败到8次：成为可靠坏格；跨台与同平台共用同一格，资格都拒绝，跨台改回寻路 TRANSITION。
        for _ in range(7):
            g.record(50.0, 40.0, hit=False)
        self.assertLess(g.estimate(50.0, 40.0).mean, 0.5)
        self.assertTrue(g.estimate(50.0, 40.0).reliable)
        d3 = UtilityDecider(g, make_cfg(), self._md())
        cross_blocked = d3.decide(9.0, anchor=ANCHOR, world=WORLD, monsters=(Box(50.0, 40.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((cross_blocked.intent, cross_blocked.target_platform_id), (INTENT_TRANSITION, "p1"))
        self.assertIn("gate=posterior_mean_low", next(it for it in cross_blocked.scores if it.kind == "monster").detail)
        same_shared = UtilityDecider(g, make_cfg(), self._md()).attack_target_eligible(50.0, 40.0, now=None)
        self.assertEqual(same_shared, (False, "posterior_mean_low"))

    def test_unknown_cross_shares_global_explore_cooldown(self):
        g = grid()
        d = UtilityDecider(g, make_cfg(), self._md())
        first = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(50.0, 40.0),), current_platform=P0, facing=DIR_RIGHT, moving_direction=DIR_RIGHT)
        self.assertEqual((first.intent, first.target_platform_id), (INTENT_ATTACK, "p1"))
        self.assertTrue(d._last_exploratory_attack_at == 0.0)
        # 同一未知格探索后仍在冷却：下一拍资格门返回冷却原因，不再继续把未知跨台格当ATTACK。
        ok, why = d.attack_target_eligible(50.0, 40.0, now=0.10)
        self.assertEqual((ok, why), (False, "unknown_cell_explore_cooldown"))
        second = d.decide(0.10, anchor=ANCHOR, world=WORLD, monsters=(Box(50.0, 40.0),), current_platform=P0, facing=DIR_RIGHT, moving_direction=DIR_RIGHT)
        self.assertEqual((second.intent, second.target_platform_id), (INTENT_TRANSITION, "p1"))

    def test_unreachable_but_in_range_cross_target_still_attackable_and_flag_disables_feature(self):
        md = MapData((Platform("p0", 0.0, 1000.0, 100.0), P1LOW), (), None)       # 无任何可去p1的路线
        g = grid()
        for _ in range(8):
            g.record(50.0, 40.0, hit=True)
        on = UtilityDecider(g, make_cfg(), md).decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(50.0, 40.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertEqual((on.intent, on.target_platform_id), (INTENT_ATTACK, "p1"))
        off = UtilityDecider(g, make_cfg(cross_platform_attack_enabled=False), md).decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(Box(50.0, 40.0),), current_platform=P0, facing=DIR_RIGHT)
        self.assertNotEqual(off.intent, INTENT_ATTACK, "开关关闭必须完整回退：不可达异平台只给-inf，不选为ATTACK")
