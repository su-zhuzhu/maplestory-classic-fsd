# -*- coding: utf-8 -*-
"""怪物遮挡短时目标记忆 + 诊断埋点离线回归（纯合成框，不抓屏/不发键/不写盘）。

覆盖：同平台确认框关联/锚点移动、遮挡快照与恢复同ID、TTL到期新ID、reset清空、诊断原始分带聚合/序列上限、
Utility 只在无可见怪胜出时 memory_hold、ATTACK被保持时仍无 fight（不盲打）、可见怪优先、MOVE保持、过期恢复原规则。
"""
from __future__ import annotations

from pathlib import Path
import random
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig  # noqa: E402
from navigator import (  # noqa: E402
    INTENT_ATTACK, INTENT_MOVE, INTENT_PATROL, MapData, Navigator, NavigatorConfig, Observation, OccludedTarget,
    Platform, TargetMemory, UtilityDecider, WorldPos,
)
from navigator.target_memory import _MAX_NEAR_SCORES  # noqa: E402


ANCHOR = (500.0, 400.0)
WORLD = WorldPos(100.0, 100.0, "minimap_yellow_dot")
P0 = Platform("p0", 0.0, 400.0, 100.0)
P1 = Platform("p1", 0.0, 400.0, 140.0)


class Det:
    """锚点 (500,400) 下 foot=(500+dx,400+dy) 的合成怪框；仅测试用。"""
    def __init__(self, dx: float, dy: float = 0.0, conf: float = 0.9, w: float = 40.0, h: float = 60.0) -> None:
        cx, fy = ANCHOR[0] + float(dx), ANCHOR[1] + float(dy)
        self.cls_name = "monster"
        self.conf = float(conf)
        self.x1, self.y1, self.x2, self.y2 = cx - w / 2.0, fy - h, cx + w / 2.0, fy


def raw(x1: float, y1: float, x2: float, y2: float, score: float, source: str = "pre_nms"):
    return types.SimpleNamespace(x1=x1, y1=y1, x2=x2, y2=y2, score=score, source=source)


def make_cfg(**kw) -> NavigatorConfig:
    base = dict(px_per_mm_x=1.0, px_per_mm_y=1.0, feet_offset_y_px=0.0, same_platform_y_tol_mm=3.0,
                decision_period_sec=0.20, decision_switch_confirm_sec=0.15, decision_switch_margin=10.0,
                attack_reward_px=1500.0, walk_cost_px_per_px=1.0, turn_penalty_px=40.0,
                movement_trend_bonus_px=25.0, patrol_baseline_score=0.0,
                target_memory_ttl_sec=0.8)
    base.update(kw)
    return NavigatorConfig(**base)


def grid():
    return HitRateGrid(HitRateConfig(persist_path=None), load=False)


def make_navigator(cfg: NavigatorConfig | None = None, *, g=None) -> Navigator:
    md = MapData((P0,), (), None)
    return Navigator(md, grid=g if g is not None else grid(), config=cfg or make_cfg(),
                     hcfg=HumanlikeConfig(humanize_strength=0.0), rng=random.Random(7))


def observe(nav: Navigator, now: float, boxes=(), raw_candidates=(), *, anchor=ANCHOR):
    return nav.update(Observation(now=now, anchor=anchor, world=WORLD, monsters=tuple(boxes),
                                  raw_monster_candidates=tuple(raw_candidates)))


class TargetMemoryAssociationTests(unittest.TestCase):
    def test_confirmed_detections_keep_id_across_monster_and_anchor_motion(self):
        tm = TargetMemory(make_cfg())
        cfg = tm.cfg
        # t0：锚点500，怪中心550 -> 相对锚点 +50。
        b0 = types.SimpleNamespace(x1=530.0, y1=340.0, x2=570.0, y2=400.0, conf=0.91)
        from navigator import classify_monsters
        def feed(now, anchor, box, world=WORLD):
            cands = classify_monsters((box,), anchor=anchor, world=world, current_platform=P0, platforms=(P0,), cfg=cfg)
            self.assertEqual(len(cands), 1)
            tm.update(now, anchor, cands)
            return cands
        c0 = feed(0.0, (500.0, 400.0), b0)
        tid = tm.visible_track_ids[id(b0)]
        self.assertEqual((tid, tm.occluded), (1, ()))
        # t0.1：玩家锚点右移5px，怪世界位置没动 -> 绝对框仍550，但相对锚点从+50变+45，应关联同一轨。
        b1 = types.SimpleNamespace(x1=530.0, y1=340.0, x2=570.0, y2=400.0, conf=0.89)
        feed(0.1, (505.0, 400.0), b1)
        self.assertEqual(tm.visible_track_ids[id(b1)], tid)
        # t0.2：锚点再右移5px且怪自身向右10px -> 绝对中心560，相对锚点仍+50，同轨且累计命中。
        b2 = types.SimpleNamespace(x1=540.0, y1=340.0, x2=580.0, y2=400.0, conf=0.93)
        feed(0.2, (510.0, 400.0), b2)
        self.assertEqual(tm.visible_track_ids[id(b2)], tid)
        self.assertEqual(tm.tracks[0]["hits"], 3)
        self.assertFalse(tm.tracks[0]["occluded"])
        self.assertEqual(tm.occluded, ())

    def test_two_monsters_keep_separate_ids_and_cross_platform_never_matches(self):
        cfg = make_cfg()
        tm = TargetMemory(cfg)
        left, right = Det(-120.0), Det(120.0)
        cands = [types.SimpleNamespace(box=left, platform_id="p0"), types.SimpleNamespace(box=right, platform_id="p0")]
        tm.update(0.0, ANCHOR, cands)
        id_l, id_r = tm.visible_track_ids[id(left)], tm.visible_track_ids[id(right)]
        self.assertNotEqual(id_l, id_r)
        left2, right2 = Det(-116.0), Det(124.0)
        tm.update(0.1, ANCHOR, [types.SimpleNamespace(box=right2, platform_id="p0"),
                               types.SimpleNamespace(box=left2, platform_id="p0")])
        self.assertEqual(tm.visible_track_ids[id(left2)], id_l)
        self.assertEqual(tm.visible_track_ids[id(right2)], id_r)
        # 同一只左怪下一帧被归到另一平台：不能沿用旧轨，旧轨转 occluded，新平台确认框开新轨。
        left3 = Det(-116.0)
        tm.update(0.2, ANCHOR, [types.SimpleNamespace(box=right2, platform_id="p0"),
                               types.SimpleNamespace(box=left3, platform_id="p1")])
        self.assertNotEqual(tm.visible_track_ids[id(right2)], tm.visible_track_ids[id(left3)])
        self.assertEqual(len(tm.occluded), 1)
        self.assertEqual(tm.occluded[0].platform_id, "p0")


class TargetMemoryOcclusionTests(unittest.TestCase):
    def _visible_start(self, tm: TargetMemory, *, cfg=None):
        # 两次可见确认，向右移动 4px/0.1s，建立速度。
        for i, dx in enumerate((60.0, 64.0)):
            b = Det(dx, conf=0.90)
            tm.update(i * 0.1, ANCHOR, [types.SimpleNamespace(box=b, platform_id="p0")])
        tid = tm.visible_track_ids[id(b)]
        self.assertEqual(tid, 1)
        return tid

    def test_occluded_prediction_reacquire_same_id_and_diag_band_aggregation(self):
        tm = TargetMemory(make_cfg(), random.Random(1))
        tid = self._visible_start(tm)
        # 遮挡 5 帧：近预测框最高原始分 .65/.35/.15/.02/无；远处还有更高 .99 不得算进近框。
        scores = (0.65, 0.35, 0.15, 0.02, None)
        for k, score in enumerate(scores, start=2):
            now = k * 0.1
            raw_list = [raw(100.0, 100.0, 120.0, 160.0, 0.99)]   # 远处高分，与预测框无关
            if score is not None:
                raw_list.append(raw(540.0, 340.0, 600.0, 400.0, score))
            tm.update(now, ANCHOR, [], raw_candidates=raw_list)
            self.assertEqual(tm.visible_track_ids, {})
            self.assertEqual(len(tm.occluded), 1)
            occ = tm.occluded[0]
            self.assertEqual((occ.track_id, occ.platform_id, occ.missed_frames), (tid, "p0", k - 1))
            self.assertGreater(occ.predicted_box[2] - occ.predicted_box[0], 30.0)
            if k == 3:
                tm.note_hold(tid)       # 决策层本拍保持一次
        tm.note_hold(tid)
        # t=0.7 同轨在预测位置附近重新出现（上次确认t=.1中心564，速度已学，预测在576附近误差很小）。
        b_re = Det(76.0, conf=0.88)
        tm.update(0.7, ANCHOR, [types.SimpleNamespace(box=b_re, platform_id="p0")], raw_candidates=())
        self.assertEqual(tm.visible_track_ids[id(b_re)], tid, "TTL 内重现必须沿用同一瞬态 ID")
        self.assertEqual(tm.occluded, ())
        self.assertEqual((tm.tracks[0]["occluded"], tm.tracks[0]["hits"], tm.tracks[0]["last_conf"]), (False, 3, 0.88))
        s = tm.stats
        self.assertEqual((s["episodes"], s["reacquired"], s["expired"], s["aborted"]), (1, 1, 0, 0))
        self.assertEqual((s["occluded_frames"], s["hold_decisions"], s["gap_ms_max"]), (5, 2, 600))
        self.assertEqual([s[f"frames_{k}"] for k in ("ge_conf", "conf_030_050", "conf_010_030", "trace", "none")], [1, 1, 1, 1, 1])
        logs = tm.drain_logs()
        self.assertEqual([m.split()[0] for _l, m in logs], ["TARGET_OCCLUSION_START", "TARGET_MEMORY_HOLD", "TARGET_OCCLUSION_END"])
        start = logs[0][1]
        hold = logs[1][1]
        end = logs[2][1]
        self.assertIn("TARGET_MEMORY_HOLD track=1 platform=p0", hold)
        self.assertIn("occluded_for_ms=200.0", hold)
        self.assertIn("TARGET_OCCLUSION_START track=1 platform=p0 last_conf=0.900", start)
        self.assertIn("TARGET_OCCLUSION_END track=1 platform=p0 outcome=reacquired gap_ms=600.0 frames=5 hold_decisions=2", end)
        self.assertIn("raw_sources=pre_nms near_conf_max=0.650 near_scores=[0.650,0.350,0.150,0.020,0.000]", end)
        self.assertIn("bands ge_conf=1 conf_030_050=1 conf_010_030=1 trace=1 none=1", end)
        self.assertIn("reacquire_conf=0.880 reacquire_err_px=", end)
        self.assertNotIn("0.990", end, "远处最高原始分不得计入预测框邻域")
        self.assertIn("episodes=1 reacquired=1 expired=0 aborted=0 occluded_frames=5 hold_decisions=2", tm.summary())
        self.assertEqual(tm.drain_logs(), [])

    def test_ttl_expiry_removes_track_and_later_detection_gets_new_id(self):
        tm = TargetMemory(make_cfg(), random.Random(1))
        old = self._visible_start(tm)
        tm.update(0.2, ANCHOR, [])
        self.assertEqual(len(tm.occluded), 1)
        tm.update(0.79, ANCHOR, [])       # 小于 TTL.8：仍记住
        self.assertEqual([t.track_id for t in tm.occluded], [old])
        tm.update(0.95, ANCHOR, [])       # gap .85 > .8：到期移除
        self.assertEqual(tm.tracks, ())
        self.assertEqual(tm.occluded, ())
        self.assertEqual((tm.stats["expired"], tm.stats["reacquired"], tm.stats["aborted"]), (1, 0, 0))
        logs = tm.drain_logs()
        self.assertTrue(any("outcome=expired" in m and "track=1" in m for _l, m in logs), logs)
        b_new = Det(76.0, conf=0.9)
        tm.update(1.0, ANCHOR, [types.SimpleNamespace(box=b_new, platform_id="p0")])
        self.assertEqual(tm.visible_track_ids[id(b_new)], old + 1, "过期后重现是新轨道，不复用旧 ID")

    def test_reset_and_anchor_missing_abort_open_episode(self):
        tm = TargetMemory(make_cfg())
        self._visible_start(tm)
        tm.update(0.2, ANCHOR, [])
        self.assertEqual(tm.stats["episodes"], 0, "遮挡段结束前不提前计为完成")
        tm.reset("paused", 0.3)
        self.assertEqual((tm.tracks, tm.occluded, tm.visible_track_ids), ((), (), {}))
        s = tm.stats
        self.assertEqual((s["episodes"], s["aborted"], s["expired"], s["reacquired"], s["occluded_frames"]), (1, 1, 0, 0, 1))
        logs = tm.drain_logs()
        self.assertTrue(any("outcome=reset:paused" in m for _l, m in logs), logs)

        tm2 = TargetMemory(make_cfg())
        self._visible_start(tm2)
        tm2.update(0.2, ANCHOR, [])       # 已进入遮挡段
        tm2.update(0.3, None, [])         # 随后锚点失效 -> reset(anchor_missing)，未闭合段按 aborted 收尾
        self.assertEqual((tm2.tracks, tm2.occluded), ((), ()))
        self.assertEqual(tm2.stats["aborted"], 1)
        self.assertTrue(any("outcome=reset:anchor_missing" in m for _l, m in tm2.drain_logs()))

    def test_near_score_series_is_bounded_but_band_frames_still_counted(self):
        tm = TargetMemory(make_cfg(target_memory_ttl_sec=2.0))
        b = Det(60.0)
        tm.update(0.0, ANCHOR, [types.SimpleNamespace(box=b, platform_id="p0")])
        # 持续大于上限的遮挡帧（每帧有 .2 原始分）：序列只留前 _MAX_NEAR_SCORES 个，其余 dropped 计数；带帧数全算。
        for i in range(1, _MAX_NEAR_SCORES + 3):
            tm.update(i * 0.005, ANCHOR, [], raw_candidates=[raw(530.0, 340.0, 590.0, 400.0, 0.20)])
        tm.reset("done", (_MAX_NEAR_SCORES + 2) * 0.005)
        self.assertEqual(tm.stats["occluded_frames"], _MAX_NEAR_SCORES + 2)
        self.assertEqual(tm.stats["frames_conf_010_030"], _MAX_NEAR_SCORES + 2)
        end = next(m for _l, m in tm.drain_logs() if "TARGET_OCCLUSION_END" in m)
        self.assertIn(f"frames={_MAX_NEAR_SCORES + 2}", end)
        self.assertIn("series_dropped=2", end)
        series = end.split("near_scores=[", 1)[1].split("]", 1)[0].split(",")
        self.assertEqual(len(series), _MAX_NEAR_SCORES)

    def test_disabled_memory_keeps_legacy_behavior_and_no_diag(self):
        tm = TargetMemory(make_cfg(target_memory_enabled=False))
        b = Det(60.0)
        tm.update(0.0, ANCHOR, [types.SimpleNamespace(box=b, platform_id="p0")])
        tm.update(0.2, ANCHOR, [])
        self.assertEqual((tm.tracks, tm.occluded, tm.visible_track_ids), ((), (), {}))
        self.assertEqual(tm.stats["episodes"], 0)
        self.assertEqual(tm.drain_logs(), [])


class UtilityMemoryHoldTests(unittest.TestCase):
    def _occ(self, tid=1, platform="p0"):
        return OccludedTarget(tid, platform, 0.0, 0.2, 1, 0.9, (540.0, 340.0, 580.0, 400.0), (540.0, 340.0, 580.0, 400.0))

    def test_attack_commitment_is_held_without_visible_candidates_and_flag_clears_on_reappear(self):
        d = UtilityDecider(grid(), make_cfg(), MapData((P0,), (), None))
        b = Det(60.0)
        first = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(b,), current_platform=P0, facing=DIR_RIGHT,
                         track_ids={id(b): 1}, occluded_targets=())
        self.assertEqual((first.intent, first.target_track_id, first.memory_hold, first.direction), (INTENT_ATTACK, 1, False, DIR_RIGHT))
        self.assertEqual(next(it for it in first.scores if it.kind == "monster").track_id, 1)
        held = d.decide(0.20, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=P0, facing=DIR_RIGHT,
                        track_ids={}, occluded_targets=(self._occ(),))
        self.assertEqual((held.intent, held.target_platform_id, held.target_track_id, held.memory_hold, held.direction),
                         (INTENT_ATTACK, "p0", 1, True, DIR_RIGHT))
        self.assertIn("memory_hold: track=1", held.reason)
        self.assertEqual(held.scores, first.scores, "保持的是原承诺快照；occluded 没有作为新怪物项进入 scores")
        self.assertEqual([it.track_id for it in held.scores if it.kind == "monster"], [1])
        # 假框不同对象新 ID：重新可见后正常 raw commit，memory_hold=False 且挂上新 ID。
        b2 = Det(60.0, conf=0.88)
        back = d.decide(0.40, anchor=ANCHOR, world=WORLD, monsters=(b2,), current_platform=P0, facing=DIR_RIGHT,
                        track_ids={id(b2): 1}, occluded_targets=())
        self.assertFalse(back.memory_hold)
        self.assertEqual((back.target_track_id, back.winner_kind), (1, "monster"))

    def test_visible_other_monster_wins_during_occlusion_instead_of_old_memory(self):
        d = UtilityDecider(grid(), make_cfg(), MapData((P0,), (), None))
        b = Det(60.0)
        d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(b,), current_platform=P0, facing=DIR_RIGHT, track_ids={id(b): 1})
        other = Det(-40.0, conf=0.9)       # 同一平台 p0 左侧的另一只可见怪（dx=-40 -> world x=60 在平台内）
        out = d.decide(0.20, anchor=ANCHOR, world=WORLD, monsters=(other,), current_platform=P0, facing=DIR_RIGHT,
                       track_ids={id(other): 2}, occluded_targets=(self._occ(1),))
        self.assertFalse(out.memory_hold, "有可见怪成为 raw winner 时按现行规则处理，不被隐身旧目标挡住")
        self.assertEqual((out.winner_kind, out.target_track_id, out.direction), ("monster", 2, DIR_LEFT))
        self.assertTrue(any(it.kind == "monster" and it.track_id == 2 for it in out.scores))

    def test_move_commitment_keeps_old_direction_only_for_memory_hold(self):
        g = grid()
        for _ in range(8):
            g.record(60.0, 0.0, hit=False)       # 8次失败成为可靠坏格 -> raw 是 MOVE_TO 而非 ATTACK
        d = UtilityDecider(g, make_cfg(), MapData((P0,), (), None))
        b = Det(60.0)
        first = d.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(b,), current_platform=P0, facing=DIR_RIGHT, track_ids={id(b): 1})
        self.assertEqual((first.intent, first.winner_kind, first.direction, first.target_track_id), (INTENT_MOVE, "monster", DIR_RIGHT, 1))
        held = d.decide(0.20, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=P0, facing=DIR_RIGHT,
                        track_ids={}, occluded_targets=(self._occ(1),))
        self.assertEqual((held.intent, held.direction, held.winner_kind, held.memory_hold, held.target_track_id),
                         (INTENT_MOVE, DIR_RIGHT, "monster", True, 1))
        # 非怪物承诺（巡逻/探索）即使同平台有 occluded 轨也绝不触发记忆保持。
        d2 = UtilityDecider(grid(), make_cfg(exploration_reward_px=0.0, explore_unvisited_bonus_px=0.0, explore_revisit_max_reward_px=0.0),
                            MapData((P0,), (), None))
        patrol = d2.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=P0, facing=DIR_RIGHT,
                           track_ids={}, occluded_targets=(self._occ(1),))
        self.assertEqual((patrol.intent, patrol.memory_hold), (INTENT_PATROL, False))
        # 不同 track_id 的 occluded 也不匹配。
        d3 = UtilityDecider(g, make_cfg(), MapData((P0,), (), None))
        d3.decide(0.0, anchor=ANCHOR, world=WORLD, monsters=(b,), current_platform=P0, facing=DIR_RIGHT, track_ids={id(b): 1})
        other_occ = d3.decide(0.20, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=P0, facing=DIR_RIGHT,
                              track_ids={}, occluded_targets=(self._occ(7),))
        self.assertFalse(other_occ.memory_hold)
        # 不同 ID 不保持：走现行降频滞回，确认窗满后恢复原始巡逻，而不是继续旧 MOVE。
        reopened = d3.decide(0.36, anchor=ANCHOR, world=WORLD, monsters=(), current_platform=P0, facing=DIR_RIGHT,
                             track_ids={}, occluded_targets=(self._occ(7),))
        self.assertFalse(reopened.memory_hold)
        self.assertEqual(reopened.winner_kind, "patrol")


class NavigatorTargetMemoryTests(unittest.TestCase):
    def test_hidden_committed_monster_holds_decision_without_any_attack_fight_and_reacquires(self):
        nav = make_navigator()
        first = observe(nav, 0.0, [Det(60.0, conf=0.9)])
        self.assertEqual((first.decision.intent, first.decision.memory_hold, first.decision.target_track_id), (INTENT_ATTACK, False, 1))
        self.assertIsNotNone(first.fight, "可见合法目标时正常出招意图不受影响")
        for expected_holds, t in enumerate((0.20, 0.40), start=1):
            held = observe(nav, t, [])
            self.assertEqual((held.decision.intent, held.decision.target_platform_id, held.decision.target_track_id,
                              held.decision.memory_hold), (INTENT_ATTACK, "p0", 1, True))
            self.assertIsNone(held.fight, "ATTACK 被短时记忆保持时没有可见目标，绝不产生 fight/技能按键")
            self.assertNotEqual(held.command.kind if held.command is not None else None, "ATTACK")
            self.assertTrue(held.decision.memory_hold and "memory_hold: track=1" in held.decision.reason)
            self.assertEqual(nav.target_memory.stats["hold_decisions"], expected_holds)
        self.assertEqual(nav.target_memory.stats["hold_decisions"], 2)
        logs = nav.drain_target_memory_logs()
        self.assertEqual([m.split()[0] for _l, m in logs], ["TARGET_OCCLUSION_START", "TARGET_MEMORY_HOLD"])
        self.assertIn("intent=ATTACK", logs[1][1])
        self.assertIn("platform=p0", logs[1][1])
        self.assertIn("direction=right", logs[1][1])
        self.assertIn("raw_winner=patrol", logs[1][1])
        # 0.60s 重现：同 ID 接上，hold 结束，恢复可见怪物正常决策（未知格探索冷却使意图为 MOVE_TO，但不再是 memory_hold）。
        back = observe(nav, 0.60, [Det(60.0, conf=0.88)])
        self.assertFalse(back.decision.memory_hold)
        self.assertEqual((back.decision.winner_kind, back.decision.target_track_id), ("monster", 1))
        self.assertIn(back.decision.intent, (INTENT_ATTACK, INTENT_MOVE))
        if back.decision.intent == INTENT_ATTACK:
            self.assertIsNotNone(back.fight)
        ended = nav.drain_target_memory_logs()
        self.assertEqual(len(ended), 1)
        self.assertIn("outcome=reacquired", ended[0][1])
        self.assertIn("hold_decisions=2", ended[0][1])
        self.assertEqual(nav.target_memory.tracks[0]["hits"], 2)

    def test_memory_expires_then_original_patrol_or_switch_rule_returns(self):
        nav = make_navigator()
        self.assertEqual(observe(nav, 0.0, [Det(60.0)]).decision.intent, INTENT_ATTACK)
        for t in (0.2, 0.4, 0.6):
            self.assertTrue(observe(nav, t, []).decision.memory_hold)
        expired = observe(nav, 0.85, [])       # gap .85 > TTL .8
        self.assertFalse(expired.decision.memory_hold)
        self.assertEqual((expired.decision.winner_kind, expired.decision.intent), ("patrol", INTENT_PATROL))
        self.assertIsNone(expired.fight)
        self.assertEqual((nav.target_memory.stats["expired"], nav.target_memory.stats["reacquired"]), (1, 0))
        logs = nav.drain_target_memory_logs()
        self.assertTrue(any("outcome=expired" in m and "hold_decisions=3" in m for _l, m in logs), logs)
        # 到期后才出现的怪是新 ID，不再冒充旧目标；随后完全按现行降频滞回重新争胜，绝不能标成旧轨记忆保持。
        later_box = Det(60.0, conf=0.92)
        later = observe(nav, 0.90, [later_box])
        self.assertEqual(nav.target_memory.visible_track_ids[id(later_box)], 2)
        self.assertNotEqual(later.decision.target_track_id, 1)
        self.assertFalse(later.decision.memory_hold)
        observe(nav, 1.05, [Det(60.0, conf=0.92)])       # 可见怪 raw 胜出，进入现行切换确认窗
        later2 = observe(nav, 1.25, [Det(60.0, conf=0.92)])
        self.assertEqual((later2.decision.winner_kind, later2.decision.target_track_id, later2.decision.memory_hold),
                         ("monster", 2, False))

    def test_visible_other_target_and_move_hold_behavior_through_navigator(self):
        g = grid()
        for _ in range(8):
            g.record(60.0, 0.0, hit=False)       # 8次失败 -> 可靠坏格 -> MOVE_TO
        nav = make_navigator(g=g)
        first = observe(nav, 0.0, [Det(60.0)])
        self.assertEqual((first.decision.intent, first.decision.target_track_id, first.decision.memory_hold), (INTENT_MOVE, 1, False))
        self.assertEqual(first.command.kind if first.command is not None else None, "MOVE")
        held = observe(nav, 0.20, [])
        self.assertEqual((held.decision.intent, held.decision.direction, held.decision.memory_hold, held.decision.target_track_id),
                         (INTENT_MOVE, DIR_RIGHT, True, 1))
        self.assertIsNone(held.fight)
        # 遮挡期间另一只可见怪成为 raw winner：立刻摘掉 memory_hold，不再等旧目标。
        visible_other = observe(nav, 0.40, [Det(-40.0, conf=0.93)])
        self.assertFalse(visible_other.decision.memory_hold, "可见怪胜出后不得继续标成遮挡保持")
        self.assertEqual(visible_other.decision.winner_kind, "monster")
        self.assertTrue(any(it.kind == "monster" and it.track_id == 2 and it.direction == DIR_LEFT for it in nav.decider.last_items))
        # 之后只是既有的软承诺确认窗（非记忆保持）：满 confirm_sec 后切到眼前可见的新目标并正常出招。
        switched = observe(nav, 0.60, [Det(-40.0, conf=0.93)])
        self.assertFalse(switched.decision.memory_hold)
        self.assertEqual((switched.decision.winner_kind, switched.decision.direction, switched.decision.target_track_id),
                         ("monster", DIR_LEFT, 2))
        self.assertIsNotNone(switched.fight, "可见新目标的 ATTACK 不被旧隐身目标挡住")

    def test_navigator_reset_or_anchor_loss_clears_ephemeral_memory(self):
        nav = make_navigator()
        observe(nav, 0.0, [Det(60.0)])
        observe(nav, 0.2, [])
        self.assertEqual(len(nav.target_memory.occluded), 1)
        lost = nav.update(Observation(now=0.3, anchor=None, world=None, monsters=()))
        self.assertEqual((nav.target_memory.tracks, nav.target_memory.occluded), ((), ()))
        self.assertFalse(lost.decision.memory_hold if lost.decision is not None else False)
        self.assertEqual(nav.target_memory.stats["aborted"], 1)
        self.assertTrue(any("outcome=reset:anchor_lost" in m for _l, m in nav.drain_target_memory_logs()))
        # 恢复后是全新 ID。
        again = observe(nav, 0.5, [Det(60.0)])
        self.assertEqual(again.decision.target_track_id, 1)

    def test_preview_does_not_advance_memory_or_emit_logs(self):
        nav = make_navigator()
        observe(nav, 0.0, [Det(60.0)])
        before = (nav.target_memory.tracks, dict(nav.target_memory.visible_track_ids))
        pv = nav.preview_update(Observation(now=0.2, anchor=ANCHOR, world=WORLD, monsters=()))
        self.assertIsNone(pv.fight)
        self.assertEqual((nav.target_memory.tracks, nav.target_memory.visible_track_ids), before)
        self.assertEqual(nav.drain_target_memory_logs(), [])


class ProductionWiringSourceTests(unittest.TestCase):
    def test_main_uses_raw_only_for_diagnostics_and_never_for_attack_or_hp_sampling_inputs(self):
        # 当前环境缺 supervision，main 不可导入；只读源码验证生产接线，真实行为由上面的 Navigator/vision 测试覆盖。
        src = (ROOT / "scripts" / "main.py").read_text(encoding="utf-8")
        self.assertIn('target_log = get_logger("target")', src)
        self.assertIn('m.detect_with_raw(frame)', src)
        self.assertIn("raw_monster_candidates=tuple(raw_monster_candidates) if cfg.TARGET_MEMORY_DIAG_ENABLED else ()", src)
        self.assertIn("navigator.drain_target_memory_logs()", src)
        self.assertIn('TARGET_MEMORY_STATS {navigator.target_memory_summary}', src)
        self.assertIn('target_memory.reset("run_exit")', src)
        # 正式视觉框/血条/快照/出招方向复核仍只来自 monster_dets（当前帧 >=0.5 的正式 Detection）。
        self.assertIn("monster_dets = [d for d in detections if d.cls_name == \"monster\"]", src)
        self.assertIn("detect_hp_bars(frame, raw_boxes)", src)
        self.assertIn('raw_boxes = tuple(SampleBox(float(d.x1), float(d.y1), float(d.x2), float(d.y2)) for d in monster_dets)', src)
        self.assertIn("monsters_now = snap.get(\"monsters\", ())", src)
        self.assertIn("sample_boxes = tuple(SampleBox(float(c.box.x1), float(c.box.y1), float(c.box.x2), float(c.box.y2),", src)
        # 原始低分候选变量除了传给 Observation 诊断外，不得进入任何检测/采样/出招输入。
        self.assertEqual(src.count("raw_monster_candidates"), 4, "仅初始化、扩展原始候选、条件传 Observation（关键字+实参）；不进入正式检测/采样/出招")
        cfg_src = (ROOT / "config.py").read_text(encoding="utf-8")
        self.assertIn("TARGET_MEMORY_DIAG_ENABLED = True", cfg_src)
        self.assertIn("TARGET_MEMORY_DIAG_MIN_CONF = 0.01", cfg_src)


if __name__ == "__main__":
    unittest.main()
