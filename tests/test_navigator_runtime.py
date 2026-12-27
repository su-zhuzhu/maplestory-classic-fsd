# -*- coding: utf-8 -*-
"""执行层与决策节拍：决策降频/滞回、执行每帧持续、D 前一刻动态覆盖方向、同平台目标无 ID 重选。"""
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

import keyboard_executor as ke  # noqa: E402
from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
from humanlike_control import DIR_LEFT, DIR_RIGHT  # noqa: E402
from navigator import (  # noqa: E402
    INTENT_ATTACK, INTENT_MOVE, INTENT_PATROL, MapData, Navigator, NavigatorConfig, Observation, Platform, WorldPos,
    resolve_attack_direction,
)


def cfg(**kw):
    base = dict(px_per_mm_x=1.0, px_per_mm_y=1.0, feet_offset_y_px=0.0, same_platform_y_tol_mm=3.0,
                decision_period_sec=0.20, decision_switch_confirm_sec=0.15, decision_switch_margin=10.0,
                attack_reward_px=1500.0)
    base.update(kw)
    return NavigatorConfig(**base)


def grid():
    return HitRateGrid(HitRateConfig(persist_path=None), load=False)


ANCHOR = (500.0, 400.0)
WORLD = WorldPos(100.0, 100.0)
P0 = Platform("p0", 0.0, 400.0, 100.0)


class Box:
    def __init__(self, dx: float, dy: float = 0.0, w: float = 60.0, h: float = 60.0) -> None:
        fx, fy = ANCHOR[0] + dx, ANCHOR[1] + dy
        self.x1, self.x2, self.y2, self.y1 = fx - w / 2.0, fx + w / 2.0, fy, fy - h


class NavigatorCadenceTests(unittest.TestCase):
    def _nav(self, g):
        return Navigator(MapData((P0,), (), None), grid=g, config=cfg(), rng=random.Random(7))

    def test_decision_layer_downclocked_execution_layer_every_frame_keeps_attack_intent(self):
        g = grid()
        for _ in range(10):
            g.record(60.0, 0.0, hit=True)
        nav = self._nav(g)
        m = Box(60.0)
        s0 = nav.update(Observation(now=0.00, anchor=ANCHOR, world=WORLD, monsters=(m,)))
        self.assertEqual((s0.decision.intent, s0.decision.target_platform_id), (INTENT_ATTACK, "p0"))
        self.assertEqual(s0.decision.decided_at, 0.00)
        self.assertIsNotNone(s0.fight)
        self.assertEqual(s0.fight.direction, DIR_RIGHT)
        # 决策拍没到：不再调用决策层（decided_at 不变），但执行层每帧照常给 FightIntent
        for t in (0.04, 0.08, 0.12, 0.16):
            s = nav.update(Observation(now=t, anchor=ANCHOR, world=WORLD, monsters=(m,)))
            self.assertEqual(s.decision.decided_at, 0.00)
            self.assertIsNotNone(s.fight, "执行层原频率持续交出出招意图/命令，不等下一决策拍")
            self.assertEqual(s.decision.intent, INTENT_ATTACK)
        s_next = nav.update(Observation(now=0.20, anchor=ANCHOR, world=WORLD, monsters=(m,)))
        self.assertEqual(s_next.decision.decided_at, 0.20, "到决策拍才刷新")

    def test_move_hold_is_continuous_and_only_new_decision_can_change_direction(self):
        g = grid()
        for _ in range(8):
            g.record(60.0, 0.0, hit=False)      # 8次失败 -> 可靠坏格 -> MOVE_TO
        nav = self._nav(g)
        right = Box(60.0)
        left = Box(-60.0)
        s0 = nav.update(Observation(now=0.00, anchor=ANCHOR, world=WORLD, monsters=(right,)))
        self.assertEqual(s0.decision.intent, INTENT_MOVE)
        self.assertEqual(s0.decision.direction, DIR_RIGHT)
        self.assertIsNotNone(s0.command)
        self.assertEqual(s0.command.kind, "MOVE")
        self.assertEqual(s0.command.keys, ("right",))
        tok = s0.command.token
        # 两拍之间：不重复发命令，持续保持右方向
        for t in (0.05, 0.10, 0.15):
            s = nav.update(Observation(now=t, anchor=ANCHOR, world=WORLD, monsters=(right,)))
            self.assertIsNone(s.command)
            self.assertFalse(s.release)
            self.assertEqual(s.decision.decided_at, 0.0)
        # 0.20 决策拍仍同一意图+平台（key相同），只刷新瞬态方向，对同目标不换 token
        s = nav.update(Observation(now=0.20, anchor=ANCHOR, world=WORLD, monsters=(right,)))
        self.assertIsNone(s.command)
        self.assertEqual(s.decision.decided_at, 0.20)
        # 0.25 目标已到左侧，但决策拍未到 -> 执行层仍保持原右方向命令，不被每帧检测抖动带跑
        s = nav.update(Observation(now=0.25, anchor=ANCHOR, world=WORLD, monsters=(left,)))
        self.assertIsNone(s.command)
        self.assertEqual(s.decision.direction, DIR_RIGHT)
        # 0.40 下一决策拍：同 MOVE/p0 key，方向提示更新为 left -> 执行层换向发新命令（新 token）
        s = nav.update(Observation(now=0.40, anchor=ANCHOR, world=WORLD, monsters=(left,)))
        self.assertEqual(s.decision.direction, DIR_LEFT)
        self.assertIsNotNone(s.command)
        self.assertNotEqual(s.command.token, tok)
        self.assertEqual((s.command.kind, s.command.keys), ("MOVE", ("left",)))


class NavigatorMacroExecutionTests(unittest.TestCase):
    def test_utility_selects_transition_and_jump_hold_phase_is_not_overwritten_until_landed(self):
        # p0 -> p1 上方平台，唯一最快选项是 JUMP_UP；执行层在跳助跑/空中保持自己的 phase，不因持有方向键丢掉宏状态。
        from navigator import DROP_DOWN, JUMP_UP, TEMP_PLATFORM_ID  # noqa: F401
        p1 = Platform("p1", 100.0, 200.0, 60.0)
        md = MapData((P0, p1), (), {("p0", "p1"): ({"kind": JUMP_UP, "direction": "right", "takeoff_ranges": ((120.0, 140.0),)},)})
        c = cfg(px_per_mm_x=1.05, px_per_mm_y=1.0, land_min_air_sec=0.20, land_stable_sec=0.08, land_stable_tol_px=3.0,
              cross_platform_attack_enabled=False)  # 本测只验证原换层宏；跨台原地化另见CrossPlatformAttackTests
        nav = Navigator(md, grid=grid(), config=c, rng=random.Random(3))

        class B:
            pass
        m = B()
        fx, fy = ANCHOR[0] + (160.0 - 110.0) * 1.05, ANCHOR[1] - 40.0
        m.x1, m.x2, m.y2, m.y1 = fx - 30.0, fx + 30.0, fy, fy - 60.0
        commands = []
        active = None
        phases_seen = set()
        # 走到落地后的首个决策拍(0.80s)：此单元测试不模拟真实 D 采样，不再往后等未知格探索冷却触发的 MOVE_TO
        for i in range(21):
            t = i * 0.04
            if i < 8:
                wx, ay, wy, world_x = 110.0 + i * 1.25, 400.0, 100.0, 110.0 + i * 1.25
            else:
                wx, ay, wy, world_x = 120.0, 360.0, 60.0, 160.0
            anchor = (ANCHOR[0] + (wx - 110.0) * 1.05, ay)
            step = nav.update(Observation(now=t, anchor=anchor, world=WorldPos(world_x, wy, "t"), monsters=(m,), active_token=active))
            phases_seen.add((nav.transition_kind, nav.phase))
            if step.command is not None:
                commands.append((round(t, 2), step.command.token, step.command.kind, step.command.keys))
                active = step.command.token
        self.assertEqual(len({tok for _t, tok, _k, _keys in commands}), len(commands), "同一 JUMP_RUN 保持不逐帧重发/不重启宏动作")
        self.assertEqual(commands[0][2:], ("JUMP_REPOSITION", ("right",)))
        takeoff = [cmd for cmd in commands if cmd[2] == "JUMP_UP"]
        self.assertEqual(len(takeoff), 1)
        self.assertEqual(takeoff[0][3], ("right", "space"))
        self.assertIn(("JUMP_UP", "JUMP_RUN"), phases_seen)
        self.assertIn(("JUMP_UP", "JUMP_AIR"), phases_seen)
        self.assertEqual(nav.current_platform.id, "p1")
        self.assertIsNone(nav.transition_kind)
        self.assertEqual(nav.phase, "")
        # 落地后平台仍为 p1（平台绑定非决策硬锁），下一决策拍在同一平台上 ATTACK
        self.assertEqual(nav.current_platform.id, "p1")
        self.assertIsNone(nav.locked_platform_id)
        self.assertEqual((nav.decision.intent, nav.decision.target_platform_id), (INTENT_ATTACK, "p1"))


class NavigatorPatrolRegressionTests(unittest.TestCase):
    """回归：真实地图平台中部首拍 PATROL 不抛错；短平台第一帧已看全 → 原地观察，不无限往返。"""

    def _first_patrol(self, world_x: float, world_y: float = 100.0, source: str = "minimap_yellow_dot"):
        nav = Navigator(MapData((P0,), (), None), grid=grid(), config=cfg(), rng=random.Random(5))
        step = nav.update(Observation(now=0.0, anchor=ANCHOR, world=WorldPos(float(world_x), world_y, source), monsters=()))
        return nav, step

    def test_short_platform_fully_visible_on_first_tick_observes_in_place_without_direction_key(self):
        # 测试配置 px_per_mm_x=1、视口1366 世界单位，p0 仅宽400mm：一进 PATROL 就已经“见到了”整个平台。
        nav, step = self._first_patrol(150.0)
        self.assertEqual(nav.current_platform.id, "p0")
        self.assertEqual((step.decision.intent, step.decision.target_platform_id), (INTENT_PATROL, "p0"))
        self.assertIsNone(step.command, "已看全整个平台应原地观察，不发任何方向密钥")
        self.assertFalse(step.release)
        self.assertEqual((nav.phase, nav.patrol_direction, nav.executor._hold), ("", None, None))
        self.assertEqual(nav.executor._patrol_mode, "OBSERVE")
        self.assertTrue(any("PATROL_OBSERVE platform=p0" in e and "已把整个平台纳入视野" in e for e in step.events), step.events)
        self.assertTrue(any("PATROL_COVERAGE_RESET platform=p0" in e for e in step.events), step.events)
        # 原频率后续帧：同位置持续可见，继续原地观察也不反复发命令。
        s2 = nav.update(Observation(now=0.04, anchor=ANCHOR, world=WorldPos(150.0, 100.0, "minimap_yellow_dot"), monsters=()))
        self.assertIsNone(s2.command)
        self.assertFalse(s2.release)
        self.assertEqual(nav.executor._patrol_mode, "OBSERVE")
        self.assertFalse(any("PATROL_COVERAGE_EXPIRED" in e for e in s2.events), s2.events)

    def test_non_fresh_world_never_moves_by_anchor_edges(self):
        # source=t 不是小地图黄点直接定位：不计覆盖，也不用屏幕锚点边缘规则猜方向；原地暂歇。
        nav, step = self._first_patrol(150.0, source="t")
        self.assertEqual((step.decision.intent, step.decision.target_platform_id), (INTENT_PATROL, "p0"))
        self.assertIsNone(step.command)
        self.assertFalse(step.release)
        self.assertEqual((nav.phase, nav.executor._patrol_mode, nav.executor._patrol_dir), ("", "PAUSE", None))
        self.assertEqual(nav.executor._patrol_coverage, [])
        self.assertTrue(any("PATROL_WAIT" in e or "PATROL_OBS" in e for e in step.events), step.events)


class FreshAimTests(unittest.TestCase):
    def test_same_platform_latest_frame_overrides_wrong_hint_and_ignores_other_platform(self):
        c = cfg()
        right_far = Box(120.0)
        right_near = Box(45.0)
        left_same = Box(-70.0)
        # 提示 left 但同平台只有右侧目标 -> 覆盖为 right，选最近 right_near
        d, chosen = resolve_attack_direction((left_same, right_far, right_near), anchor=ANCHOR, world=WORLD,
                                             current_platform=P0, platforms=(P0,), cfg=c,
                                             target_platform_id="p0", hint_direction=DIR_LEFT)
        self.assertEqual(d, DIR_LEFT, "同平台提示侧有候选时优先最新帧该侧最近者")
        self.assertIs(chosen.box, left_same)
        # 提示 left，同平台只有右侧 -> 必须覆盖 right
        d2, chosen2 = resolve_attack_direction((right_far, right_near), anchor=ANCHOR, world=WORLD,
                                               current_platform=P0, platforms=(P0,), cfg=c,
                                               target_platform_id="p0", hint_direction=DIR_LEFT)
        self.assertEqual(d2, DIR_RIGHT)
        self.assertIs(chosen2.box, right_near)
        # 目标平台是别处 / 当前帧没有该平台目标 -> None（执行器不按 D）
        d3, chosen3 = resolve_attack_direction((right_near,), anchor=ANCHOR, world=WORLD,
                                               current_platform=P0, platforms=(P0,), cfg=c,
                                               target_platform_id="p9", hint_direction=DIR_RIGHT)
        self.assertEqual((d3, chosen3), (None, None))
        # 离线/离平台/非有限框不参与
        junk = type("Junk", (), {"x1": float("nan"), "y1": 0, "x2": 1, "y2": 1})()
        self.assertEqual(resolve_attack_direction((junk,), anchor=ANCHOR, world=WORLD, current_platform=P0,
                                                  platforms=(P0,), cfg=c, target_platform_id="p0",
                                                  hint_direction=DIR_RIGHT), (None, None))


    def test_cross_platform_latest_frame_target_resolves_without_requiring_current_platform(self):
        from navigator import Platform
        c = cfg()
        lower = Platform("p1", 0.0, 400.0, 140.0)
        target = Box(50.0, 40.0)      # world foot=(150,140) -> p1，玩家当前仍在p0
        allow = lambda dx, dy: abs(dx) <= 240.0 and dy <= 80.0
        d, chosen = resolve_attack_direction((target,), anchor=ANCHOR, world=WORLD, current_platform=P0,
                                             platforms=(P0, lower), cfg=c, target_platform_id="p1",
                                             hint_direction=DIR_RIGHT, eligibility=allow, strict_direction=True)
        self.assertEqual(d, DIR_RIGHT)
        self.assertIs(chosen.box, target)
        # 目标平台仍要匹配：同一框不能冒充当前p0目标；不在最新帧则不隔层盲打。
        self.assertEqual(resolve_attack_direction((target,), anchor=ANCHOR, world=WORLD, current_platform=P0,
                                                  platforms=(P0, lower), cfg=c, target_platform_id="p0",
                                                  hint_direction=DIR_RIGHT, eligibility=allow, strict_direction=True), (None, None))
        self.assertEqual(resolve_attack_direction((), anchor=ANCHOR, world=WORLD, current_platform=P0,
                                                  platforms=(P0, lower), cfg=c, target_platform_id="p1",
                                                  hint_direction=DIR_RIGHT, eligibility=allow, strict_direction=True), (None, None))

    def test_strict_resolver_requires_eligible_candidate_on_hint_side_and_never_falls_back(self):
        c = cfg()
        far_right = Box(300.0)
        near_right = Box(180.0)
        left = Box(-30.0)
        allow_env = lambda dx, dy: abs(dx) <= 240.0 and abs(dy) <= 80.0
        # 提示 right：只有左30与右300(包络外) -> 无合格同侧候选 -> None
        self.assertEqual(resolve_attack_direction((left, far_right), anchor=ANCHOR, world=WORLD, current_platform=P0,
                                                  platforms=(P0,), cfg=c, target_platform_id="p0", hint_direction=DIR_RIGHT,
                                                  eligibility=allow_env, strict_direction=True), (None, None))
        # 提示 right：左30更近但右180合格 -> 必须右180，不选反向更近者
        d, chosen = resolve_attack_direction((left, far_right, near_right), anchor=ANCHOR, world=WORLD, current_platform=P0,
                                             platforms=(P0,), cfg=c, target_platform_id="p0", hint_direction=DIR_RIGHT,
                                             eligibility=allow_env, strict_direction=True)
        self.assertEqual(d, DIR_RIGHT)
        self.assertIs(chosen.box, near_right)
        # 提示 left 但左侧无合格目标 -> None，禁止“提示侧为空就覆盖成右侧”
        self.assertEqual(resolve_attack_direction((near_right,), anchor=ANCHOR, world=WORLD, current_platform=P0,
                                                  platforms=(P0,), cfg=c, target_platform_id="p0", hint_direction=DIR_LEFT,
                                                  eligibility=allow_env, strict_direction=True), (None, None))


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class _Backend:
    def __init__(self, clock):
        self.clock = clock
        self.sent = []

    def send(self, key, down):
        self.sent.append((key, bool(down), round(self.clock.t, 4)))


class DynamicAttackPlaybackTests(unittest.TestCase):
    def _executor(self):
        clock = _Clock()
        backend = _Backend(clock)
        events = []

        def sleep(dt):
            clock.t += dt

        ex = ke.KeyboardTimelineExecutor(backend=backend, target_title="t", require_foreground=False,
                                         emergency_poll=lambda: False, require_admin=False,
                                         clock_fn=clock, sleep_fn=sleep, enable_timer_resolution=False,
                                         max_sleep_chunk_sec=0.01, spin_margin_sec=0.0, on_event=events.append)
        return ex, backend, clock, events

    def test_d_direction_is_overridden_by_fresh_resolution_at_actual_down_and_retakes_turn_lead(self):
        ex, backend, clock, events = self._executor()
        answers = iter(["right", "left", "left"])

        def resolver():
            return next(answers)

        report = ex.play_attack(attack_key="d", resolve_direction=resolver, turn_lead_sec=0.07, pulse_sec=0.06, follow_sec=0.05)
        self.assertTrue(report.completed)
        keys = [(k, down) for k, down, _t in backend.sent]
        self.assertEqual(keys, [("right", True), ("right", False), ("left", True), ("d", True), ("d", False), ("left", False)])
        # 初始 0.00 右；0.07 发现最新帧在左 -> 松右按左并重新给 0.07s 转向；真正 D down 在 0.14
        self.assertEqual([t for _k, _d, t in backend.sent], [0.0, 0.07, 0.07, 0.14, 0.20, 0.25])
        d_downs = [e for e in events if e.key == "d" and e.down]
        self.assertEqual(len(d_downs), 1)
        self.assertAlmostEqual(d_downs[0].actual_offset_sec, 0.14, places=4)
        self.assertEqual(ex.held_keys, ())
        self.assertIsNotNone(ex)

    def test_execution_revalidation_rejects_out_of_envelope_and_opposite_side_then_accepts_eligible_same_side(self):
        g = grid()
        nav = Navigator(MapData((P0,), (), None), grid=g, config=cfg(), rng=random.Random(11))
        world = WORLD
        m60, m300, m_left, m180 = Box(60.0), Box(300.0), Box(-60.0), Box(180.0)
        s0 = nav.update(Observation(now=0.00, anchor=ANCHOR, world=world, monsters=(m60,)))
        self.assertEqual((s0.decision.intent, s0.decision.direction), (INTENT_ATTACK, DIR_RIGHT))
        self.assertIsNotNone(s0.fight)
        self.assertEqual((s0.fight.direction, s0.fight.dx_px), (DIR_RIGHT, 60.0))
        # 0.04 最新帧只剩右300px未知格：超出未知格240包络 -> 执行层不出 FightIntent（不采样）
        s1 = nav.update(Observation(now=0.04, anchor=ANCHOR, world=world, monsters=(m300,)))
        self.assertEqual(s1.decision.decided_at, 0.0, "决策未到刷新拍")
        self.assertIsNone(s1.fight, "已授权方向右侧只有包络外候选：必须丢弃而不是降级抓远处怪")
        # 0.08 最新帧右侧无合格目标，只有左侧近怪：方向约束禁止反向覆盖
        s2 = nav.update(Observation(now=0.08, anchor=ANCHOR, world=world, monsters=(m_left,)))
        self.assertIsNone(s2.fight, "授权方向 right 不能临时改抓左侧目标")
        # 0.12 右侧180px未知格在收紧后的240包络内 -> 合法，计划偏移用最新帧实际候选180
        s3 = nav.update(Observation(now=0.12, anchor=ANCHOR, world=world, monsters=(m180,)))
        self.assertIsNotNone(s3.fight)
        self.assertEqual((s3.fight.direction, s3.fight.dx_px, s3.fight.dy_px), (DIR_RIGHT, 180.0, 0.0))
        self.assertNotEqual(s3.fight.dx_px, s0.decision.scores[0].dx_px if s0.decision.scores else None)
        # 0.16 右侧dx180格累计8次失败，成为可靠坏格：不得借旧授权出招。
        for _ in range(8):
            g.record(180.0, 0.0, hit=False)
        self.assertTrue(g.estimate(180.0, 0.0).reliable)
        s4 = nav.update(Observation(now=0.16, anchor=ANCHOR, world=world, monsters=(m180,)))
        self.assertIsNone(s4.fight, "可靠坏格候选不具 Attack 资格")


    def test_resolver_losing_target_before_d_never_presses_d_and_releases_aim_direction(self):
        ex, backend, clock, events = self._executor()
        answers = iter(["left", None])
        with self.assertRaises(ke.PlaybackCancelledError):
            ex.play_attack(attack_key="d", resolve_direction=lambda: next(answers), turn_lead_sec=0.07, pulse_sec=0.06, follow_sec=0.05)
        self.assertEqual([(k, d) for k, d, _t in backend.sent], [("left", True), ("left", False)])
        self.assertFalse(any(e.key == "d" and e.down for e in events))
        self.assertEqual(ex.held_keys, ())


class NavigatorPreviewTests(unittest.TestCase):
    def test_preview_update_scores_without_consuming_state_or_running_executor_macro(self):
        g = grid()
        nav = Navigator(MapData((P0,), (), None), grid=g, config=cfg(), rng=random.Random(7))
        m = Box(60.0)          # 未知格：真实 update 首拍会承诺 ATTACK 并消耗探索冷却
        obs = Observation(now=10.0, anchor=ANCHOR, world=WORLD, monsters=(m,))
        s0 = nav.preview_update(obs)
        self.assertEqual((s0.phase, s0.decision.intent, s0.decision.target_platform_id), ("PREVIEW", INTENT_ATTACK, "p0"))
        self.assertEqual(s0.decision.decided_at, 10.0)
        self.assertIsNone(s0.command)
        self.assertIsNone(s0.fight)
        self.assertFalse(s0.release)
        items = nav.preview_items
        self.assertEqual(items, s0.decision.scores)
        mon = next(it for it in items if it.kind == "monster")
        self.assertEqual(mon.target_platform_id, "p0")
        self.assertIn("gate=attack_ok", mon.detail)
        # 只读：未提交承诺、未消耗未知格探索冷却、未进入执行器 HOLD/宏阶段；网格样本未增加。
        self.assertIsNone(nav.decider.committed)
        self.assertIsNone(nav.decider._last_exploratory_attack_at)
        self.assertEqual((nav.phase, nav.transition_kind), ("", None))
        self.assertEqual((nav.executor.phase, nav.executor._hold), ("", None))
        before = (g.estimate(60.0, 0.0).attempts, g.estimate(60.0, 0.0).hits)
        # 同一未知目标连续多拍预览仍可给预览打分，但每拍都不污染有状态决策/执行器，也不会假跑出 JUMP_RUN 等宏。
        for t in (10.04, 10.20, 10.36):
            step = nav.preview_update(Observation(now=t, anchor=ANCHOR, world=WORLD, monsters=(m,)))
            self.assertEqual(step.phase, "PREVIEW")
            self.assertEqual((step.decision.intent, step.decision.target_platform_id), (INTENT_ATTACK, "p0"))
            self.assertIn("gate=attack_ok", next(it for it in step.decision.scores if it.kind == "monster").detail)
            self.assertIsNone(step.command)
            self.assertIsNone(step.fight)
        self.assertIsNone(nav.decider.committed)
        self.assertIsNone(nav.decider._last_exploratory_attack_at)
        self.assertEqual((nav.executor.phase, nav.executor._hold, nav.transition_kind), ("", None, None))
        self.assertEqual((g.estimate(60.0, 0.0).attempts, g.estimate(60.0, 0.0).hits), before)
        self.assertTrue(any("PLATFORM_BOUND platform=p0" in e for e in s0.events), s0.events)


if __name__ == "__main__":
    unittest.main(verbosity=2)
