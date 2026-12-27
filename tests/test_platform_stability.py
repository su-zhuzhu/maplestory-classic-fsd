# -*- coding: utf-8 -*-
"""平台稳定/多跳执行/下跳避绳/落地观测确认回归（对应实机 p11/p12/p13 与 r2 绳顶丢平台日志）。"""
from __future__ import annotations

from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if not sys.path:
        pass
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig  # noqa: E402
from navigator import (  # noqa: E402
    CLIMB_UP, DROP_DOWN, Decision, INTENT_ATTACK, INTENT_MOVE, INTENT_PATROL, INTENT_TRANSITION, JUMP_UP, CLIMB_DOWN, MapData, NavigationExecutor, Navigator,
    NavigatorConfig, Observation, Platform, Rope, TravelPlanner, WorldPos,
)
from navigator.execution import NavigationExecutor as ExecClass  # noqa: E402


def cfg(**kw):
    base = dict(px_per_mm_x=1.0, px_per_mm_y=1.0, feet_offset_y_px=0.0, same_platform_y_tol_mm=3.0,
                decision_period_sec=0.20, land_min_air_sec=0.10, land_stable_sec=0.08, land_stable_tol_px=2.5,
                landing_unknown_timeout_sec=0.30, platform_rebind_confirm_sec=0.20, platform_lost_grace_sec=0.80,
                drop_rope_clearance_mm=2.0)
    base.update(kw)
    return NavigatorConfig(**base)


def grid():
    return HitRateGrid(HitRateConfig(persist_path=None), load=False)


def make_exec(md, c):
    planner = TravelPlanner(md, c, random.Random(3))
    return NavigationExecutor(md, c, planner=planner, hcfg=HumanlikeConfig(), rng=random.Random(3)), planner


class MultiHopExecutionTests(unittest.TestCase):
    def test_multihop_plan_executes_only_next_hop_and_finishes_on_intermediate_platform(self):
        pa = Platform("pA", 0.0, 100.0, 100.0)
        pb = Platform("pB", 100.0, 200.0, 80.0)
        pc = Platform("pC", 200.0, 300.0, 60.0)
        md = MapData((pa, pb, pc), (), {
            ("pA", "pB"): ({"kind": JUMP_UP, "direction": DIR_RIGHT, "takeoff_ranges": ((90.0, 95.0),)},),
            ("pB", "pC"): ({"kind": JUMP_UP, "direction": DIR_RIGHT, "takeoff_ranges": ((190.0, 195.0),)},),
        })
        c = cfg()
        ex, planner = make_exec(md, c)
        anchor = (500.0, 400.0)
        ex._sync_platform(anchor, WorldPos(80.0, 100.0), 1366.0, 0.0)
        self.assertEqual(ex.current_platform.id, "pA")
        plan = planner.plan(ex.current_platform, 80.0, pc, 0.0)
        self.assertIsNotNone(plan)
        self.assertEqual(len(plan.steps), 2)
        self.assertEqual((plan.steps[0].src_id, plan.steps[0].dst_id), ("pA", "pB"))
        self.assertEqual((plan.steps[1].src_id, plan.steps[1].dst_id), ("pB", "pC"))
        ex._start_edge(plan.steps[0], pc, anchor, WorldPos(80.0, 100.0), 0.0)
        # 物理目标必须是第一跳 pB，而不是最终锁定目标 pC
        self.assertEqual(ex._target_platform.id, "pB")
        self.assertEqual(ex.transition_kind, JUMP_UP)
        self.assertTrue(any("pA->pB" in e and "hop_target=pB" in e and "final=pC" in e for e in ex.events), ex.events)
        # 第一跳完成 -> current=pB（中间平台），不是最终 pC
        ex._finish_macro(ex._target_platform, "landed")
        self.assertEqual(ex.current_platform.id, "pB")
        self.assertTrue(any("DONE JUMP_UP on=pB" in e for e in ex.events), ex.events)
        plan2 = planner.plan(ex.current_platform, 150.0, pc, 1.0)
        self.assertEqual((plan2.steps[0].src_id, plan2.steps[0].dst_id), ("pB", "pC"))

    def test_failed_first_hop_blocks_only_actual_hop_route(self):
        pa = Platform("pA", 0.0, 100.0, 100.0)
        pb = Platform("pB", 100.0, 200.0, 80.0)
        pc = Platform("pC", 200.0, 300.0, 60.0)
        md = MapData((pa, pb, pc), (), {
            ("pA", "pB"): ({"kind": JUMP_UP, "direction": DIR_RIGHT, "takeoff_ranges": ((90.0, 95.0),)},),
            ("pB", "pC"): ({"kind": JUMP_UP, "direction": DIR_RIGHT, "takeoff_ranges": ((190.0, 195.0),)},),
        })
        c = cfg(jump_retries=0)
        ex, planner = make_exec(md, c)
        pla = planner.plan(pa, 80.0, pc, 0.0)
        ex._sync_platform((500.0, 400.0), WorldPos(80.0, 100.0), 1366.0, 0.0)
        ex._start_edge(pla.steps[0], pc, (500.0, 400.0), WorldPos(80.0, 100.0), 0.0)
        ex._fail_macro(ex._target_platform, WorldPos(50.0, 100.0), 1.0, "jump_landed_off_target")
        self.assertTrue(planner.is_blocked("pA", "pB", JUMP_UP, 2.0))
        self.assertFalse(planner.is_blocked("pA", "pC", JUMP_UP, 2.0))
        self.assertEqual(ex.current_platform.id, "pA")


class PlatformStickyTests(unittest.TestCase):
    def test_overlapping_platform_keeps_current_on_jitter_then_switches_only_after_confirm(self):
        pa = Platform("p11", 0.0, 300.0, 100.0)
        pb = Platform("p12", 0.0, 300.0, 100.5)       # 两平台高度差在容差内，同时匹配
        c = cfg(platform_rebind_confirm_sec=0.20)
        ex, _planner = make_exec(MapData((pa, pb), (), None), c)
        anchor = (500.0, 400.0)
        ex._sync_platform(anchor, WorldPos(100.0, 100.0), 1366.0, 0.0)
        self.assertEqual(ex.current_platform.id, "p11")
        ex.events = []
        # 世界 y 抖动到 100.3/100.45，p12 更近但 p11 仍在容差内 -> 粘性保持 p11，不翻转
        for t, y in ((0.05, 100.3), (0.10, 100.45), (0.15, 100.25)):
            ex._sync_platform(anchor, WorldPos(100.0, y), 1366.0, t)
            self.assertEqual(ex.current_platform.id, "p11")
        self.assertFalse(any("REBOUND" in e for e in ex.events))
        # 世界 y 明确只匹配 p12：需连续确认 0.20s，不立即切
        ex._sync_platform(anchor, WorldPos(100.0, 102.0), 1366.0, 1.00)
        self.assertEqual(ex.current_platform.id, "p11")
        ex._sync_platform(anchor, WorldPos(100.0, 102.0), 1366.0, 1.10)
        self.assertEqual(ex.current_platform.id, "p11")
        ex._sync_platform(anchor, WorldPos(100.0, 102.0), 1366.0, 1.20)
        self.assertEqual(ex.current_platform.id, "p12")
        self.assertTrue(any("PLATFORM_REBOUND p11->p12" in e for e in ex.events), ex.events)

    def test_navigator_outputs_platform_bind_events_despite_step_event_reset(self):
        pa = Platform("p0", 0.0, 300.0, 100.0)
        nav = Navigator(MapData((pa,), (), None), grid=grid(), config=cfg(), rng=random.Random(2))
        step = nav.update(Observation(now=0.0, anchor=(500.0, 400.0), world=WorldPos(100.0, 100.0), monsters=()))
        self.assertTrue(any("PLATFORM_BOUND platform=p0" in e for e in step.events), step.events)

    def test_world_lost_grace_keeps_real_platform_and_lock_never_becomes_temp(self):
        pa = Platform("p0", 0.0, 300.0, 100.0)
        g = grid()
        for _ in range(8):
            g.record(60.0, 0.0, hit=True)
        nav = Navigator(MapData((pa,), (), None), grid=g, config=cfg(platform_lost_grace_sec=0.80), rng=random.Random(2))

        class Box:
            def __init__(self, dx):
                self.x1, self.x2, self.y2, self.y1 = 500.0 + dx - 30.0, 500.0 + dx + 30.0, 400.0, 340.0
        m = Box(60.0)
        s0 = nav.update(Observation(now=0.00, anchor=(500.0, 400.0), world=WorldPos(100.0, 100.0), monsters=(m,)))
        self.assertEqual(nav.current_platform.id, "p0")
        self.assertIsNone(nav.locked_platform_id)
        self.assertEqual(s0.decision.intent, INTENT_ATTACK)
        # 世界坐标丢失但仍在宽限内：保留 p0，不生成 __temp__；事件可见
        s1 = nav.update(Observation(now=0.04, anchor=(500.0, 400.0), world=None, monsters=(m,)))
        self.assertEqual(nav.current_platform.id, "p0")
        self.assertTrue(any("PLATFORM_LOST_HOLD keep=p0" in e for e in s1.events), s1.events)
        s2 = nav.update(Observation(now=0.20, anchor=(500.0, 400.0), world=None, monsters=(m,)))
        self.assertEqual(nav.current_platform.id, "p0")
        self.assertIsNone(nav.locked_platform_id)
        self.assertEqual((s2.decision.intent, s2.decision.target_platform_id), (INTENT_ATTACK, "p0"))
        self.assertNotIn("__temp__", s2.decision.target_platform_id or "")
        self.assertNotIn("__temp__", s2.decision.lock_platform_id if hasattr(s2.decision, "lock_platform_id") else (nav.locked_platform_id or ""))
        # 超过宽限才允许本地临时平台；持久平台锁绝不允许写成 __temp__
        s3 = nav.update(Observation(now=0.90, anchor=(500.0, 400.0), world=None, monsters=(m,)))
        self.assertEqual(nav.current_platform.id, "__temp__")
        fallback = [e for e in s3.events if "PLATFORM_LOST_FALLBACK last=p0" in e]
        self.assertEqual(len(fallback), 1, s3.events)
        self.assertIn("][WARN][nav] PLATFORM_LOST_FALLBACK last=p0 after=0.86s", fallback[0])
        self.assertIn("退化到 __temp__ 本地临时平台", fallback[0])
        self.assertFalse(any("PLATFORM_LOST_FALLBACK" in e for e in s1.events + s2.events), "宽限内保 p0 不得告警退化")
        self.assertNotEqual(nav.locked_platform_id, "__temp__")
        # 下一次决策拍在临时平台本地决策，也不得把 __temp__ 写入锁；已在临时平台不得每帧重复 WARN。
        s4 = nav.update(Observation(now=1.50, anchor=(500.0, 400.0), world=None, monsters=(m,)))
        self.assertEqual(nav.current_platform.id, "__temp__")
        self.assertFalse(any("PLATFORM_LOST_FALLBACK" in e for e in s4.events), s4.events)
        self.assertNotEqual(nav.locked_platform_id, "__temp__")
        # 世界坐标恢复 -> 立即重新绑定真实平台 p0
        s5 = nav.update(Observation(now=1.56, anchor=(500.0, 400.0), world=WorldPos(100.0, 100.0), monsters=(m,)))
        self.assertEqual(nav.current_platform.id, "p0")
        self.assertTrue(any("PLATFORM_BOUND platform=p0" in e for e in s5.events), s5.events)


    def test_first_runtime_entry_into_temp_warns_once_without_spamming(self):
        # 没有地图/首次绑定不到真实平台：运行内进入 __temp__ 退化态同样打印一条 WARN，后续临时帧不重复。
        nav = Navigator(MapData(), grid=grid(), config=cfg(), rng=random.Random(2))
        s0 = nav.update(Observation(now=0.0, anchor=(500.0, 400.0), world=None, monsters=()))
        self.assertEqual(nav.current_platform.id, "__temp__")
        warns = [e for e in s0.events if "PLATFORM_TEMP_FALLBACK" in e]
        self.assertEqual(len(warns), 1, s0.events)
        self.assertIn("][WARN][nav] PLATFORM_TEMP_FALLBACK reason=no_map world=None", warns[0])
        self.assertIn("退化到 __temp__ 本地临时平台", warns[0])
        s1 = nav.update(Observation(now=0.20, anchor=(500.0, 400.0), world=None, monsters=()))
        self.assertEqual(nav.current_platform.id, "__temp__")
        self.assertFalse(any("PLATFORM_TEMP_FALLBACK" in e for e in s1.events), s1.events)


class LandingUnknownTests(unittest.TestCase):
    def _exec_stable(self, world_fn):
        ps = Platform("pS", 0.0, 300.0, 100.0)
        pt = Platform("pT", 0.0, 300.0, 140.0)
        po = Platform("pO", 0.0, 300.0, 145.0)       # 明确另一真实平台（不是目标 pT）
        c = cfg(landing_unknown_timeout_sec=0.30, land_min_air_sec=0.10, land_stable_sec=0.08)
        ex, planner = make_exec(MapData((ps, pt, po), (), None), c)
        ex.current_platform = ps
        ex._transition_source = ps
        ex._target_platform = pt
        ex.transition_kind = DROP_DOWN
        ex.phase = "DROP_AIR"
        ex._land_started_at = 0.0
        ex._land_samples = []
        ex.events = []
        return ex, planner, pt, po

    def _feed_stable(self, ex, world, times):
        resolved = None
        events = []
        for t in times:
            ex._push_land_sample(t, 400.0)
            out = ex._resolve_landing(ex._target_platform, world, t, DROP_DOWN, "drop_landed_off_target")
            events = list(ex.events)
            if out is not None:
                resolved = out
                break          # 实际宏动作一旦收尾/中止就不再继续喂空中帧
        return resolved, events

    def test_anchor_stable_but_world_on_rope_is_censored_not_failed_and_platform_preserved(self):
        world_rope = WorldPos(90.58, 173.18)          # 绳身上，不属于源/目标任何平台
        ex, planner, pt, _po = self._exec_stable(lambda: world_rope)
        first = [0.12 + 0.02 * i for i in range(6)]          # .12..22：锚点脚底 y 连续稳定
        out, events = self._feed_stable(ex, world_rope, first)
        self.assertIsNone(out, "锚点稳定但世界在绳上：宽限内继续观察，不立即判失败")
        self.assertEqual(ex.phase, "DROP_AIR")
        self.assertTrue(any("LANDING_UNCERTAIN kind=DROP_DOWN target=pT" in e for e in events), events)
        self.assertFalse(planner.is_blocked("pS", "pT", DROP_DOWN, 0.22))
        second = [0.24 + 0.02 * i for i in range(14)]       # .24..50：超时前继续观察，.50 丢弃
        out2, events2 = self._feed_stable(ex, world_rope, second)
        self.assertEqual(out2, (None, True), "超时 -> 丢弃本次并释放")
        self.assertTrue(any("LANDING_UNKNOWN_CENSOR kind=DROP_DOWN target=pT" in e for e in events2), events2)
        self.assertFalse(any("TRANSITION_FAILED" in e for e in events2))
        self.assertFalse(planner.is_blocked("pS", "pT", DROP_DOWN, 1.0), "观测未知不得封锁路线")
        self.assertEqual(ex.current_platform.id, "pS", "保留原真实平台，不降级 __temp__")
        self.assertEqual(ex.phase, "")

    def test_known_other_real_platform_still_marks_failed_and_blocked(self):
        world_other = WorldPos(100.0, 145.2)          # pT 差5.2>tol；pO 差0.2 -> 明确落在另一真实平台
        ex, planner, _pt, po = self._exec_stable(lambda: world_other)
        out, events = self._feed_stable(ex, world_other, [0.12 + 0.02 * i for i in range(10)])
        self.assertEqual(out, (None, True))
        self.assertTrue(any("TRANSITION_FAILED kind=DROP_DOWN expected=pT actual=pO" in e for e in events), events)
        self.assertTrue(planner.is_blocked("pS", "pT", DROP_DOWN, 0.32))
        self.assertEqual(ex.current_platform.id, "pO")
        self.assertFalse(any("__temp__" in e for e in events))


class DropRopeSafetyTests(unittest.TestCase):
    def _map(self):
        ps = Platform("pS", 0.0, 200.0, 100.0)
        pt = Platform("pT", 0.0, 200.0, 140.0)
        rope = Rope("r2", 90.58, 105.0, 135.0, low_platform_id="pT", high_platform_id="pS")
        md = MapData((ps, pt), (rope,), {("pS", "pT"): (
            {"kind": DROP_DOWN, "drop_ranges": ((66.9, 93.43),)},
            {"kind": CLIMB_DOWN, "rope_ids": ("r2",)},
        )})
        return md, ps, pt

    def test_drop_point_moves_away_from_attached_rope_column(self):
        md, ps, pt = self._map()
        planner = TravelPlanner(md, cfg(drop_rope_clearance_mm=2.0))
        plan = planner.plan(ps, 89.9, pt, 0.0)
        self.assertEqual(plan.steps[0].kind, DROP_DOWN)
        self.assertAlmostEqual(plan.steps[0].point_x, 88.58, places=6, msg="89.9 距 r2 仅0.68<2.0 -> 选最近安全点 90.58-2.0")
        self.assertGreaterEqual(abs(plan.steps[0].point_x - 90.58), 2.0 - 1e-9)
        plan_r = planner.plan(ps, 92.0, pt, 0.0)
        self.assertAlmostEqual(plan_r.steps[0].point_x, 92.58, places=6)

    def test_when_drop_range_entirely_blocked_by_rope_falls_back_to_climb_down(self):
        ps = Platform("pS", 0.0, 200.0, 100.0)
        pt = Platform("pT", 0.0, 200.0, 140.0)
        rope = Rope("r2", 90.58, 105.0, 135.0, low_platform_id="pT", high_platform_id="pS")
        md = MapData((ps, pt), (rope,), {("pS", "pT"): (
            {"kind": DROP_DOWN, "drop_ranges": ((89.5, 91.5),)},
            {"kind": CLIMB_DOWN, "rope_ids": ("r2",)},
        )})
        planner = TravelPlanner(md, cfg(drop_rope_clearance_mm=2.0))
        plan = planner.plan(ps, 90.0, pt, 0.0)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].kind, CLIMB_DOWN)
        self.assertEqual(plan.steps[0].rope_id, "r2")
        # 只有 drop edge、没有可替代路径时 -> 不生成危险下跳
        md2 = MapData((ps, pt), (rope,), {("pS", "pT"): ({"kind": DROP_DOWN, "drop_ranges": ((89.5, 91.5),)},)})
        self.assertIsNone(TravelPlanner(md2, cfg(drop_rope_clearance_mm=2.0)).plan(ps, 90.0, pt, 0.0))


class GroundMacroPreemptionWatchdogTests(unittest.TestCase):
    ANCHOR = (500.0, 400.0)

    def _jump_map(self):
        pa = Platform("pA", 0.0, 400.0, 100.0)
        pb = Platform("pB", 100.0, 200.0, 60.0)
        md = MapData((pa, pb), (), {("pA", "pB"): ({"kind": JUMP_UP, "direction": DIR_RIGHT, "takeoff_ranges": ((120.0, 140.0),)},)})
        return md, pa, pb

    def _start_jump(self):
        md, pa, pb = self._jump_map()
        ex, planner = make_exec(md, cfg())
        ex._sync_platform(self.ANCHOR, WorldPos(80.0, 100.0), 1366.0, 0.0)
        plan = planner.plan(pa, 80.0, pb, 0.0)
        self.assertEqual((plan.steps[0].kind, ex.current_platform.id), (JUMP_UP, "pA"))
        cmd, _rel = ex._start_edge(plan.steps[0], pb, self.ANCHOR, WorldPos(80.0, 100.0), 0.0)
        self.assertIsNotNone(cmd)
        self.assertEqual(ex.phase, "JUMP_RUN")
        return ex, planner, pb

    def test_jump_run_ground_phase_is_preempted_by_new_move_and_releases_old_hold(self):
        ex, planner, _pb = self._start_jump()
        old_token = ex._hold[0]
        d = Decision(intent=INTENT_MOVE, target_platform_id="pA", direction=DIR_LEFT, score=900.0, reason="near_monster", decided_at=0.04)
        cmd, release, fight, events = ex.step(Observation(now=0.04, anchor=self.ANCHOR, world=WorldPos(81.0, 100.0)), d, 0.04)
        self.assertTrue(release, "抢占必须报告释放旧助跑保持键")
        self.assertIsNone(fight)
        self.assertIsNotNone(cmd)
        self.assertNotEqual(cmd.token, old_token)
        self.assertEqual((cmd.kind, cmd.keys), ("MOVE", (DIR_LEFT,)))
        self.assertEqual(ex.phase, "HOLD")
        self.assertIsNone(ex.transition_kind)
        self.assertIsNone(ex._target_platform)
        self.assertFalse(planner.is_blocked("pA", "pB", JUMP_UP, 0.04), "主动抢占不是路线失败，不封锁")
        self.assertTrue(any("TRANSITION_PREEMPTED kind=JUMP_UP target=pB phase=JUMP_RUN" in e for e in events), events)

    def test_zero_score_patrol_fallback_never_preempts_jump_run_ground_macro(self):
        ex, planner, pb = self._start_jump()
        patrol = Decision(intent=INTENT_PATROL, target_platform_id="pA", direction=None, score=0.0,
                          reason="top:patrol fallback", decided_at=0.04, winner_kind="patrol")
        cmd, release, fight, events = ex.step(Observation(now=0.04, anchor=self.ANCHOR, world=WorldPos(81.0, 100.0)), patrol, 0.04)
        self.assertIsNone(cmd)
        self.assertFalse(release)
        self.assertIsNone(fight)
        self.assertEqual((ex.phase, ex.transition_kind, ex._target_platform.id), ("JUMP_RUN", JUMP_UP, "pB"))
        self.assertFalse(any("TRANSITION_PREEMPTED" in e or "PATROL" in e for e in events), events)
        self.assertFalse(planner.is_blocked("pA", "pB", JUMP_UP, 0.04))

    def test_drop_position_ground_phase_is_preempted_by_new_move_and_releases_old_hold(self):
        ps = Platform("ps", 0.0, 200.0, 100.0)
        pt = Platform("pt", 0.0, 200.0, 140.0)
        md = MapData((ps, pt), (), {("ps", "pt"): ({"kind": DROP_DOWN, "drop_ranges": ((90.0, 110.0),)},)})
        ex, planner = make_exec(md, cfg())
        ex._sync_platform(self.ANCHOR, WorldPos(70.0, 100.0), 1366.0, 0.0)
        plan = planner.plan(ps, 70.0, pt, 0.0)
        self.assertEqual(plan.steps[0].kind, DROP_DOWN)
        cmd, _rel = ex._start_edge(plan.steps[0], pt, self.ANCHOR, WorldPos(70.0, 100.0), 0.0)
        self.assertEqual((ex.phase, cmd.kind), ("DROP_POSITION", "DROP_POSITION"))
        old_token = ex._hold[0]
        d = Decision(intent=INTENT_MOVE, target_platform_id="ps", direction=DIR_LEFT, score=900.0, reason="near_monster", decided_at=0.04)
        new_cmd, release, _fight, events = ex.step(Observation(now=0.04, anchor=self.ANCHOR, world=WorldPos(71.0, 100.0)), d, 0.04)
        self.assertTrue(release)
        self.assertIsNotNone(new_cmd)
        self.assertNotEqual(new_cmd.token, old_token)
        self.assertEqual((new_cmd.kind, new_cmd.keys), ("MOVE", (DIR_LEFT,)))
        self.assertEqual(ex.phase, "HOLD")
        self.assertIsNone(ex.transition_kind)
        self.assertFalse(planner.is_blocked("ps", "pt", DROP_DOWN, 0.04))
        self.assertTrue(any("TRANSITION_PREEMPTED kind=DROP_DOWN target=pt phase=DROP_POSITION" in e for e in events), events)

    def test_airborne_phase_is_never_preempted_even_when_new_decision_wants_attack_or_move(self):
        ex, planner, _pb = self._start_jump()
        # 到起跳点 -> 真正发出 JUMP_UP 进入 JUMP_AIR。
        _cmd, _rel, _fight, _events = ex.step(Observation(now=0.04, anchor=self.ANCHOR, world=WorldPos(120.0, 100.0)), None, 0.04)
        self.assertEqual(ex.phase, "JUMP_AIR")
        d = Decision(intent=INTENT_MOVE, target_platform_id="pA", direction=DIR_LEFT, score=9999.0, reason="near_monster", decided_at=0.08)
        cmd, release, fight, events = ex.step(Observation(now=0.08, anchor=self.ANCHOR, world=WorldPos(121.0, 100.0)), d, 0.08)
        self.assertIsNone(cmd)
        self.assertFalse(release)
        self.assertIsNone(fight)
        self.assertEqual(ex.phase, "JUMP_AIR")
        self.assertEqual(ex.transition_kind, JUMP_UP)
        self.assertEqual(ex._target_platform.id, "pB")
        self.assertFalse(any("TRANSITION_PREEMPTED" in e for e in events), events)

    def test_jump_run_without_world_progress_triggers_watchdog_releases_blocks_and_returns_to_ground(self):
        md, pa, pb = self._jump_map()
        c = cfg(ground_macro_stall_timeout_sec=1.50, ground_macro_stall_min_progress_mm=0.30)
        ex, planner = make_exec(md, c)
        ex._sync_platform(self.ANCHOR, WorldPos(80.0, 100.0), 1366.0, 0.0)
        plan = planner.plan(pa, 80.0, pb, 0.0)
        ex._start_edge(plan.steps[0], pb, self.ANCHOR, WorldPos(80.0, 100.0), 0.0)
        self.assertEqual(ex.phase, "JUMP_RUN")
        # 缓慢仍有净推进（每次 >=0.30mm）刷新进度，不误杀。
        for t, wx in ((0.50, 80.40), (1.00, 80.80), (1.50, 81.20)):
            cmd, rel, _f, events = ex.step(Observation(now=t, anchor=self.ANCHOR, world=WorldPos(wx, 100.0)), None, t)
            self.assertEqual(ex.phase, "JUMP_RUN")
            self.assertFalse(rel)
            self.assertFalse(any("TRANSITION_FAILED" in e for e in events), events)
        # t=2.00 距上次刷新0.5s仍不足；t=3.00 已静默1.8s -> 超时 watchdog 收尾。
        _cmd, rel, _f, _events = ex.step(Observation(now=2.00, anchor=self.ANCHOR, world=WorldPos(81.20, 100.0)), None, 2.00)
        self.assertFalse(rel)
        self.assertEqual(ex.phase, "JUMP_RUN")
        cmd, release, fight, events = ex.step(Observation(now=3.00, anchor=self.ANCHOR, world=WorldPos(81.20, 100.0)), None, 3.00)
        self.assertIsNone(cmd)
        self.assertTrue(release, "看门狗必须释放地面保持键")
        self.assertIsNone(fight)
        self.assertEqual((ex.phase, ex.transition_kind, ex._hold), ("", None, None))
        self.assertEqual(ex.current_platform.id, "pA")
        self.assertTrue(planner.is_blocked("pA", "pB", JUMP_UP, 3.00), "卡死路线进冷却/封锁，避免立即反复撞墙")
        self.assertTrue(any("TRANSITION_FAILED kind=JUMP_UP expected=pB actual=pA reason=ground_no_progress phase=JUMP_RUN" in e for e in events), events)

    def test_drop_position_without_progress_also_times_out_and_blocks_only_that_route(self):
        ps = Platform("ps", 0.0, 200.0, 100.0)
        pt = Platform("pt", 0.0, 200.0, 140.0)
        md = MapData((ps, pt), (), {("ps", "pt"): ({"kind": DROP_DOWN, "drop_ranges": ((90.0, 110.0),)},)})
        c = cfg(ground_macro_stall_timeout_sec=1.50, ground_macro_stall_min_progress_mm=0.30)
        ex, planner = make_exec(md, c)
        ex._sync_platform(self.ANCHOR, WorldPos(70.0, 100.0), 1366.0, 0.0)
        plan = planner.plan(ps, 70.0, pt, 0.0)
        ex._start_edge(plan.steps[0], pt, self.ANCHOR, WorldPos(70.0, 100.0), 0.0)
        self.assertEqual(ex.phase, "DROP_POSITION")
        _cmd, rel, _f, events = ex.step(Observation(now=1.60, anchor=self.ANCHOR, world=WorldPos(70.0, 100.0)), None, 1.60)
        self.assertTrue(rel)
        self.assertEqual((ex.phase, ex.transition_kind, ex._hold, ex.current_platform.id), ("", None, None, "ps"))
        self.assertTrue(planner.is_blocked("ps", "pt", DROP_DOWN, 1.60))
        self.assertTrue(any("TRANSITION_FAILED kind=DROP_DOWN expected=pt actual=ps reason=ground_no_progress phase=DROP_POSITION" in e for e in events), events)


class MapOnlyClimbAlignTests(unittest.TestCase):
    """绳对准只吃地图 rope.x 与本帧小地图 world.x；Observation 已没有视觉绳入口。"""

    def _exec(self, **kw):
        ps = Platform("pS", 0.0, 300.0, 100.0)
        ph = Platform("pH", 0.0, 300.0, 60.0)
        rope = Rope("r1", 150.0, 60.0, 100.0, attach_top_y=60.0, attach_bottom_y=100.0,
                    low_platform_id="pS", high_platform_id="pH")
        c = cfg(px_per_mm_x=10.0, rope_align_tol_mm=0.50, rope_align_hard_tol_mm=0.62,
                rope_coast_lead_sec=0.0, rope_velocity_window_sec=0.20, **kw)
        ex, _planner = make_exec(MapData((ps, ph), (rope,), None), c)
        ex._rope = rope
        ex.transition_kind = CLIMB_UP
        ex.phase = "ROPE_ALIGN"
        ex.events = []
        return ex

    @staticmethod
    def _world(x, source="minimap_yellow_dot"):
        return WorldPos(x, 100.0, source)

    def test_observation_has_no_rope_channel(self):
        import dataclasses
        self.assertNotIn("ropes", {f.name for f in dataclasses.fields(Observation)})

    def test_right_and_left_choose_direction_from_map_world_gap_only(self):
        ex = self._exec()
        anchor = (500.0, 400.0)
        world = self._world(130.0)                 # rope.x-world.x=+20mm -> 向右
        cmd, rel = ex._update_rope_align(Observation(now=0.0, anchor=anchor, world=world), anchor, world, 0.0)
        self.assertEqual((cmd.kind, ex._align_hold[1], ex.facing, rel), ("CLIMB_ALIGN", DIR_RIGHT, DIR_RIGHT, False))
        ex2 = self._exec()
        world2 = self._world(160.0)                # -10mm -> 向左
        cmd2, _ = ex2._update_rope_align(Observation(now=0.0, anchor=anchor, world=world2), anchor, world2, 0.0)
        self.assertEqual((cmd2.kind, ex2._align_hold[1], ex2.facing), ("CLIMB_ALIGN", DIR_LEFT, DIR_LEFT))

    def test_deadband_pause_then_grab_without_any_visual_rope(self):
        ex = self._exec(rope_release_pause_sec=0.08)
        anchor = (500.0, 400.0)
        w0 = self._world(130.0)
        cmd, _ = ex._update_rope_align(Observation(now=0.0, anchor=anchor, world=w0), anchor, w0, 0.0)
        self.assertEqual(cmd.kind, "CLIMB_ALIGN")
        token = cmd.token
        # 按住右移：世界 x 更新到 149.7，距地图 rope.x=150 只剩 0.3mm<=0.50mm -> 松键进入停稳。
        w1 = self._world(149.7)
        out = ex._update_rope_align(Observation(now=0.10, anchor=(505.0, 400.0), world=w1, active_token=token), (505.0, 400.0), w1, 0.10)
        self.assertEqual(out, (None, True))
        self.assertTrue(ex._align_settling)
        # 松键后回到同一黄点读数已在死区内：不因小地图量化抖动反向点按。
        out2 = ex._update_rope_align(Observation(now=0.17, anchor=(505.0, 400.0), world=w1), (505.0, 400.0), w1, 0.17)
        self.assertEqual(out2, (None, False))
        self.assertEqual(ex.phase, "ALIGN_PAUSE")
        self.assertTrue(any("ROPE_ALIGNED rope=r1 gap=+0.30mm<=±0.50mm" in e for e in ex.events), ex.events)
        # 短停结束立即发地图选中的 r1 的 Up+Jump 抓取；全程没有 ropes 观测字段。
        cmd2, rel2 = ex._update_climb_up(Observation(now=0.26, anchor=(505.0, 400.0), world=w1), (505.0, 400.0), w1, 0.26)
        self.assertEqual((cmd2.kind, ex.phase, rel2), ("CLIMB_UP", "GRAB", False))
        self.assertIn("up", cmd2.keys)
        self.assertIn(ex.hcfg.key_jump, cmd2.keys)

    def test_align_blocked_reports_map_mm_and_cools_rope(self):
        ex = self._exec()
        anchor = (500.0, 400.0)
        world = self._world(130.0)
        cmd, _ = ex._update_rope_align(Observation(now=0.0, anchor=anchor, world=world), anchor, world, 0.0)
        self.assertEqual(ex._update_rope_align(Observation(now=0.05, anchor=anchor, world=world, active_token=cmd.token), anchor, world, 0.05), (None, False))
        cmd, rel = ex._update_rope_align(Observation(now=0.36, anchor=anchor, world=world, active_token=cmd.token), anchor, world, 0.36)
        self.assertEqual((cmd, rel), (None, True))
        self.assertIn("CLIMB_ALIGN_FAILED rope=r1 reason=align_blocked gap=+20.00mm tol=±0.50mm x=500.0 ref_x=130.00", ex.events[-1])
        self.assertTrue(ex.planner.rope_blocked("r1", 0.36))
        self.assertIsNone(ex._align_ref_x)

    def test_align_progress_and_stall_follow_world_x_even_when_screen_anchor_is_frozen_or_jittering(self):
        # 真机走到镜头跟随区后，名字牌屏幕锚点 x 可长时间不变；只要小地图世界 x 在推进就不能判 align_blocked。
        ex = self._exec()
        anchor = (792.0, 400.0)
        w = self._world(130.0)
        cmd, _ = ex._update_rope_align(Observation(now=0.0, anchor=anchor, world=w), anchor, w, 0.0)
        for now, wx in ((0.05, 131.0), (0.35, 138.0), (0.65, 145.0)):
            world = self._world(wx)
            out = ex._update_rope_align(Observation(now=now, anchor=anchor, world=world, active_token=cmd.token), anchor, world, now)
            self.assertEqual(out, (None, False))
            self.assertFalse(any("CLIMB_ALIGN_FAILED" in e for e in ex.events))
        world = self._world(149.7)
        out = ex._update_rope_align(Observation(now=0.85, anchor=anchor, world=world, active_token=cmd.token), anchor, world, 0.85)
        self.assertEqual(out, (None, True), "世界 x 已到地图死区：松键进入停稳，而不是按冻结的屏幕锚点判卡死")
        self.assertFalse(any("CLIMB_ALIGN_FAILED" in e for e in ex.events))
        # 反向：屏幕锚点抖动不代表角色移动；小地图世界 x 连续 0.3s 不变仍应判 align_blocked。
        ex2 = self._exec()
        w0 = self._world(130.0)
        cmd2, _ = ex2._update_rope_align(Observation(now=0.0, anchor=(500.0, 400.0), world=w0), (500.0, 400.0), w0, 0.0)
        for now, ax in ((0.05, 510.0), (0.36, 520.0)):
            out = ex2._update_rope_align(Observation(now=now, anchor=(ax, 400.0), world=w0, active_token=cmd2.token), (ax, 400.0), w0, now)
        self.assertEqual(out, (None, True))
        self.assertIn("reason=align_blocked gap=+20.00mm", ex2.events[-1])

    def test_no_fresh_world_releases_key_wait_then_fails_without_blind_grab(self):
        ex = self._exec(rope_align_position_timeout_sec=0.40)
        anchor = (500.0, 400.0)
        world = self._world(130.0)
        cmd, _ = ex._update_rope_align(Observation(now=0.0, anchor=anchor, world=world), anchor, world, 0.0)
        stale = WorldPos(150.1, 100.0, "minimap_yellow_dot_hold")
        out = ex._update_rope_align(Observation(now=0.05, anchor=anchor, world=stale, active_token=cmd.token), anchor, stale, 0.05)
        self.assertEqual(out, (None, True), "位置变成旧值保持时必须立即松方向键")
        self.assertIsNone(ex._align_hold)
        self.assertEqual(ex.phase, "ROPE_ALIGN")
        self.assertNotEqual(ex.phase, "ALIGN_PAUSE")
        for t in (0.20, 0.33):
            out = ex._update_rope_align(Observation(now=t, anchor=anchor, world=stale), anchor, stale, t)
            self.assertEqual(out, (None, False), "等待期间不允许发抓取或方向键")
            self.assertEqual(ex.phase, "ROPE_ALIGN")
        out = ex._update_rope_align(Observation(now=0.46, anchor=anchor, world=stale), anchor, stale, 0.46)
        self.assertEqual(out, (None, True))
        self.assertIn("reason=world_position_unavailable", ex.events[-1])
        self.assertTrue(any("不盲走不盲抓" in e for e in ex.events), ex.events)
        self.assertTrue(ex.planner.rope_blocked("r1", 0.46))

    def test_missing_world_and_screen_local_never_count_as_map_fix(self):
        ex = self._exec(rope_align_position_timeout_sec=0.30)
        anchor = (500.0, 400.0)
        for t, world in ((0.0, None), (0.05, WorldPos(150.0, 100.0, "screen_local"))):
            out = ex._update_rope_align(Observation(now=t, anchor=anchor, world=world), anchor, world, t)
            self.assertEqual(out, (None, False))
            self.assertEqual(ex.phase, "ROPE_ALIGN")
            self.assertIsNone(ex._align_hold)
        out = ex._update_rope_align(Observation(now=0.35, anchor=anchor, world=None), anchor, None, 0.35)
        self.assertEqual(out, (None, True))
        self.assertIn("reason=world_position_unavailable", ex.events[-1])

    def test_fresh_position_recovers_during_wait_and_stopped_far_fails(self):
        ex = self._exec(rope_align_position_timeout_sec=0.40)
        anchor = (500.0, 400.0)
        stale = WorldPos(150.1, 100.0, "minimap_yellow_dot_hold")
        self.assertEqual(ex._update_rope_align(Observation(now=0.0, anchor=anchor, world=stale), anchor, stale, 0.0), (None, False))
        self.assertEqual(ex._update_rope_align(Observation(now=0.10, anchor=anchor, world=stale), anchor, stale, 0.10), (None, False))
        fresh = self._world(130.0)
        cmd, _ = ex._update_rope_align(Observation(now=0.20, anchor=anchor, world=fresh), anchor, fresh, 0.20)
        self.assertEqual(cmd.kind, "CLIMB_ALIGN", "位置恢复后应继续尚未超时的对准")
        # 松键后停稳仍远超硬容差：判失败而非反复点按或盲抓。
        ex = self._exec()
        cmd, _ = ex._update_rope_align(Observation(now=0.0, anchor=anchor, world=fresh), anchor, fresh, 0.0)
        ex._align_hold = None
        ex._align_settling = True
        ex._align_release_at = 0.0
        ex._wx_hist = [(0.05, 130.0), (0.10, 130.0)]   # 世界 x 停稳（单位 mm），不是屏幕锚点
        out = ex._update_rope_align(Observation(now=0.10, anchor=anchor, world=fresh), anchor, fresh, 0.10)
        self.assertEqual(out, (None, True))
        self.assertIn("reason=misaligned_stop gap=+20.00mm tol=±0.50mm", ex.events[-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
