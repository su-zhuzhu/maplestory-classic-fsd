# -*- coding: utf-8 -*-
"""意外挂绳识别：落地/超时或临时平台上新鲜world贴在绳列 → 停发MOVE、松旧键、按住Up爬到最近平台并重同步。"""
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

from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig  # noqa: E402
from navigator import (  # noqa: E402
    DROP_DOWN, INTENT_MOVE, TEMP_PLATFORM_ID, Decision, MapData, NavigationExecutor, NavigatorConfig, Observation,
    Platform, Rope, TravelPlanner, WorldPos,
)

ANCHOR = (500.0, 400.0)


def fresh(x, y):
    return WorldPos(float(x), float(y), "minimap_yellow_dot")


def cfg(**kw):
    base = dict(px_per_mm_x=15.73, px_per_mm_y=14.08, feet_offset_y_px=0.0)
    base.update(kw)
    return NavigatorConfig(**base)


def recovery_map():
    p6 = Platform("p6", 0.0, 300.0, 165.60)
    p7 = Platform("p7", 0.0, 300.0, 180.58)
    rope = Rope("r2", 65.0, 164.0, 172.0, attach_top_y=165.60, attach_bottom_y=180.58,
                low_platform_id="p7", high_platform_id="p6")
    md = MapData((p6, p7), (rope,), {("p6", "p7"): ({"kind": DROP_DOWN, "drop_ranges": ((60.0, 70.0),)},)})
    return md, p6, p7, rope


def make_exec(c):
    md, p6, p7, rope = recovery_map()
    planner = TravelPlanner(md, c, random.Random(7))
    ex = NavigationExecutor(md, c, planner=planner, hcfg=HumanlikeConfig(), rng=random.Random(7))
    return ex, planner, p6, p7, rope


def move_decision(platform_id, direction=DIR_RIGHT):
    return Decision(intent=INTENT_MOVE, target_platform_id=platform_id, direction=direction, score=500.0,
                    reason="test move", decided_at=0.0, winner_kind="monster")


class UnexpectedRopeHangRecoveryTests(unittest.TestCase):
    def test_drop_air_fresh_world_stable_on_rope_midspan_immediately_starts_up_recovery_not_move(self):
        ex, planner, p6, p7, rope = make_exec(cfg())
        w0 = fresh(63.0, 165.60)        # 距绳心65.0约2.0mm，复现实机 r2 边界下跳
        ex._sync_platform(ANCHOR, w0, 1366.0, 0.0)
        self.assertEqual(ex.current_platform.id, "p6")
        plan = planner.plan(p6, 63.0, p7, 0.0)
        self.assertEqual(plan.steps[0].kind, DROP_DOWN)
        self.assertEqual(plan.steps[0].point_x, 63.0, "合成边界：避绳余量2.0mm正好落在x=63")
        cmd_drop, rel = ex._start_edge(plan.steps[0], p7, ANCHOR, w0, 0.0)
        self.assertEqual((cmd_drop, rel, ex.phase), (None, False, "DROP_PAUSE"))
        cmd0, rel0, _f, _ev = ex.step(Observation(now=0.07, anchor=ANCHOR, world=fresh(63.0, 165.60)), None, 0.07)
        self.assertEqual((cmd0.kind, cmd0.keys, rel0, ex.phase), (DROP_DOWN, ("down", "space"), False, "DROP_AIR"))
        hang = fresh(65.0, 167.46)      # 实机挂绳坐标形状：x=绳心，y在绳164..172中段，不匹配p6/p7
        self.assertIs(ex._detect_rope_hang(hang), rope)
        # 第一份新鲜挂绳样本只开始确认窗；尚未到0.20s仍不切换，也不发MOVE。
        out_a = ex.step(Observation(now=0.20, anchor=ANCHOR, world=hang), move_decision("p7"), 0.20)
        self.assertIsNone(out_a[0])
        self.assertEqual((ex.phase, ex.current_platform.id), ("DROP_AIR", "p6"))
        self.assertFalse(any("UNEXPECTED_ROPE_HANG" in e or "MOVE_TO" in e for e in out_a[3]), out_a[3])
        out_b = ex.step(Observation(now=0.34, anchor=ANCHOR, world=hang), move_decision("p7"), 0.34)
        self.assertIsNone(out_b[0])
        self.assertEqual((ex.phase, ex._rope_hang_rope_id, ex._rope_hang_since), ("DROP_AIR", "r2", 0.20))
        # 连续稳定0.20s：立即丢弃DROP_AIR，返回唯一Up键命令（替代MOVE/原宏），不再等到3s AIR_LANDING_TIMEOUT。
        out_c = ex.step(Observation(now=0.42, anchor=ANCHOR, world=hang), move_decision("p7"), 0.42)
        cmd, release, fight, events = out_c
        self.assertIsNotNone(cmd)
        self.assertEqual((cmd.kind, cmd.keys, release, fight), ("ROPE_RECOVER", ("up",), True, None))
        self.assertEqual((ex.phase, ex.transition_kind, ex.macro_active), ("ROPE_RECOVER", "ROPE_RECOVER", True))
        self.assertEqual((ex._target_platform.id, ex._rope_recover_token), ("p6", cmd.token))
        self.assertEqual(cmd.timeline.spans("up")[0].start, 0.0)
        self.assertGreaterEqual(cmd.timeline.spans("up")[0].duration, 10.0, "持续按住Up直到world匹配上层平台")
        self.assertTrue(any("UNEXPECTED_ROPE_HANG rope=r2 world=(65.00,167.46) context=DROP_DOWN:DROP_AIR" in e for e in events), events)
        self.assertTrue(any("ROPE_RECOVER_START rope=r2 target=p6" in e for e in events), events)
        self.assertFalse(any("AIR_LANDING_TIMEOUT" in e for e in events), events)
        self.assertFalse(any("kind=MOVE" in e for e in events), events)
        # 即使新决策要MOVE/ATTACK，ROPE_RECOVER期间也绝不输出方向命令。
        out_d = ex.step(Observation(now=0.55, anchor=ANCHOR, world=fresh(65.0, 166.4)), move_decision("p7", DIR_LEFT), 0.55)
        self.assertEqual(out_d[:2], (None, False))
        self.assertEqual((ex.phase, ex._rope_recover_land_hits), ("ROPE_RECOVER", 0))
        # Up爬到目标p6：连续2份新鲜world匹配才收尾；松Up、当前平台回p6、递增invalidation供决策层重同步。
        inv0 = ex.transition_invalidations
        out_e = ex.step(Observation(now=0.70, anchor=ANCHOR, world=fresh(65.0, 165.65)), move_decision("p7"), 0.70)
        self.assertEqual(out_e[:2], (None, False))
        self.assertEqual((ex.phase, ex._rope_recover_land_hits), ("ROPE_RECOVER", 1))
        out_f = ex.step(Observation(now=0.85, anchor=ANCHOR, world=fresh(65.0, 165.60)), move_decision("p7"), 0.85)
        self.assertEqual(out_f[:2], (None, True), out_f[3])
        self.assertEqual((ex.phase, ex.transition_kind, ex.macro_active, ex.current_platform.id, ex._hold), ("", None, False, "p6", None))
        self.assertEqual(ex.transition_invalidations, inv0 + 1)
        self.assertTrue(any("ROPE_RECOVER_LANDED rope=r2 target=p6 world=(65.00,165.60)" in e and "hits=2/2" in e for e in out_f[3]), out_f[3])
        self.assertTrue(any("DONE ROPE_RECOVER on=p6 reason=rope_recovered" in e for e in out_f[3]), out_f[3])
        self.assertFalse(planner.is_blocked("p6", "p7", DROP_DOWN, 0.85), "意外挂绳自救不算换层失败/不封锁路线")
        # 恢复后同一帧之后的正常决策可以重新输出MOVE；临时平台状态已退出。
        out_g = ex.step(Observation(now=1.00, anchor=ANCHOR, world=fresh(65.0, 165.60)), move_decision("p6"), 1.00)
        self.assertEqual((out_g[0].kind, out_g[0].keys, ex.phase), ("MOVE", ("right",), "HOLD"))

    def test_temp_platform_stops_existing_move_hold_and_only_outputs_up_recovery(self):
        ex, _planner, _p6, _p7, _rope = make_exec(cfg())
        ex.current_platform = Platform(TEMP_PLATFORM_ID, 0.0, 300.0, 165.60)
        old_hold = ex._ensure_hold("MOVE", DIR_RIGHT, "move_to_target")
        self.assertEqual((old_hold.kind, ex.phase, ex._hold[1]), ("MOVE", "HOLD", DIR_RIGHT))
        hang = fresh(65.0, 167.46)
        out0 = ex.step(Observation(now=1.00, anchor=ANCHOR, world=hang), move_decision(TEMP_PLATFORM_ID), 1.00)
        cmd0, release0, fight0, ev0 = out0
        self.assertIsNone(cmd0, "临时平台+新鲜位置在绳上：不得继续输出/重启MOVE")
        self.assertTrue(release0, "要立即释放已有MOVE保持键")
        self.assertIsNone(fight0)
        self.assertIsNone(ex._hold)
        self.assertEqual(ex.phase, "")
        self.assertFalse(any("kind=MOVE" in e for e in ev0), ev0)
        out1 = ex.step(Observation(now=1.10, anchor=ANCHOR, world=hang), move_decision(TEMP_PLATFORM_ID, DIR_LEFT), 1.10)
        self.assertEqual(out1[:2], (None, False))
        self.assertEqual(ex.phase, "")
        out2 = ex.step(Observation(now=1.21, anchor=ANCHOR, world=hang), move_decision(TEMP_PLATFORM_ID, DIR_LEFT), 1.21)
        cmd, release, fight, events = out2
        self.assertIsNotNone(cmd)
        self.assertEqual((cmd.kind, cmd.keys, release, fight), ("ROPE_RECOVER", ("up",), True, None))
        self.assertEqual((ex.phase, ex.current_platform.id, ex._target_platform.id), ("ROPE_RECOVER", TEMP_PLATFORM_ID, "p6"))
        self.assertTrue(any("UNEXPECTED_ROPE_HANG rope=r2" in e and "context=idle_or_temp current=__temp__" in e for e in events), events)
        self.assertFalse(any("kind=MOVE" in e for e in events), events)
        # Up爬到p6后脱离__temp__并重同步。
        ex.step(Observation(now=1.40, anchor=ANCHOR, world=fresh(65.0, 165.7)), move_decision(TEMP_PLATFORM_ID), 1.40)
        out_done = ex.step(Observation(now=1.55, anchor=ANCHOR, world=fresh(65.0, 165.60)), move_decision(TEMP_PLATFORM_ID), 1.55)
        self.assertEqual(out_done[:2], (None, True), out_done[3])
        self.assertEqual((ex.phase, ex.current_platform.id, ex._rope_recover_token), ("", "p6", None))
        self.assertFalse(ex.platform_sync_pending)

    def test_falling_past_rope_with_changing_y_is_not_confirmed_as_hang(self):
        ex, planner, p6, p7, _rope = make_exec(cfg())
        w0 = fresh(63.0, 165.60)
        ex._sync_platform(ANCHOR, w0, 1366.0, 0.0)
        plan = planner.plan(p6, 63.0, p7, 0.0)
        ex._start_edge(plan.steps[0], p7, ANCHOR, w0, 0.0)
        cmd0, _r, _f, _e = ex.step(Observation(now=0.07, anchor=ANCHOR, world=w0), None, 0.07)
        self.assertEqual(cmd0.kind, DROP_DOWN)
        # 只是从绳旁下落：每帧world_y变化>稳定容差0.20mm，不能累计成“挂住”。
        for now, wy in ((0.20, 166.2), (0.30, 166.7), (0.40, 167.25), (0.50, 167.9), (0.60, 168.55)):
            ex.step(Observation(now=now, anchor=ANCHOR, world=fresh(65.0, wy)), move_decision("p7"), now)
            self.assertNotEqual(ex.phase, "ROPE_RECOVER", (now, wy, ex.events))
        self.assertFalse(any("UNEXPECTED_ROPE_HANG" in e for e in ex.events), ex.events)
        self.assertFalse(any("kind=MOVE" in e and "START" in e for e in ex.events), ex.events)
        self.assertEqual((ex._rope_hang_rope_id, ex._rope_hang_since, ex._rope_hang_ref_y), ("r2", 0.60, 168.55), "每帧y在变→确认窗不断重置，从不累计为挂住")

    def test_world_matching_a_real_platform_at_rope_top_is_not_misclassified(self):
        ex, _planner, _p6, _p7, rope = make_exec(cfg())
        # (65,165.60)同时落在合成p6与绳坐标范围重叠区，但它是真实平台脚底 → 不是意外挂绳。
        self.assertIsNone(ex._detect_rope_hang(fresh(65.0, 165.60)))
        self.assertIs(ex._detect_rope_hang(fresh(65.0, 167.46)), rope)
        ex._sync_platform(ANCHOR, fresh(65.0, 165.60), 1366.0, 0.0)
        out = ex.step(Observation(now=0.10, anchor=ANCHOR, world=fresh(65.0, 165.60)), move_decision("p6"), 0.10)
        self.assertEqual((out[0].kind, out[0].keys, ex.phase), ("MOVE", ("right",), "HOLD"))

    def test_recovery_no_progress_releases_up_then_retries_after_pause_without_any_move(self):
        c = cfg(rope_recover_no_progress_sec=0.30, rope_recover_timeout_sec=5.0, rope_recover_retry_pause_sec=0.50)
        ex, _planner, _p6, _p7, _rope = make_exec(c)
        ex.current_platform = Platform(TEMP_PLATFORM_ID, 0.0, 300.0, 165.60)
        hang = fresh(65.0, 167.46)
        cmd1 = ex._begin_rope_recovery(_rope, hang, 1.00, context="test")
        self.assertEqual((cmd1.kind, cmd1.keys, ex.phase), ("ROPE_RECOVER", ("up",), "ROPE_RECOVER"))
        # Up按住但world_y一直不上升：0.30s无进展 → 松Up，进入0.50s暂停；不封锁/不MOVE。
        out_a = ex.step(Observation(now=1.15, anchor=ANCHOR, world=hang), move_decision(TEMP_PLATFORM_ID), 1.15)
        self.assertEqual(out_a[:2], (None, False))
        out_b = ex.step(Observation(now=1.31, anchor=ANCHOR, world=hang), move_decision(TEMP_PLATFORM_ID), 1.31)
        self.assertEqual(out_b[:2], (None, True), out_b[3])
        self.assertEqual((ex.phase, ex.macro_active, ex._rope_hang_retry_at), ("", False, 1.81))
        self.assertTrue(any("ROPE_RECOVER_TIMEOUT rope=r2 target=p6 elapsed=0.31s" in e and "reason=no_up_progress" in e for e in out_b[3]), out_b[3])
        # 暂停/重新确认窗内即使决策想MOVE也一律不发，只观察新鲜world。
        for now in (1.40, 1.55, 1.65):
            out = ex.step(Observation(now=now, anchor=ANCHOR, world=hang), move_decision(TEMP_PLATFORM_ID, DIR_LEFT), now)
            self.assertIsNone(out[0], (now, out[3]))
            self.assertFalse(any("kind=MOVE" in e for e in out[3]), out[3])
            self.assertEqual(ex.phase, "")
        # 暂停结束且再次确认挂绳 → 重新发新token的Up自救，不回到左右MOVE。
        out_c = ex.step(Observation(now=1.82, anchor=ANCHOR, world=hang), move_decision(TEMP_PLATFORM_ID), 1.82)
        self.assertIsNotNone(out_c[0])
        self.assertEqual((out_c[0].kind, out_c[0].keys, out_c[1], ex.phase), ("ROPE_RECOVER", ("up",), True, "ROPE_RECOVER"))
        self.assertNotEqual(out_c[0].token, cmd1.token)
        self.assertTrue(any("ROPE_RECOVER_START rope=r2 target=p6" in e for e in out_c[3]), out_c[3])

    def test_recovery_aborted_on_anchor_loss_releases_up_and_can_resume_after_relock(self):
        ex, _planner, _p6, _p7, _rope = make_exec(cfg())
        ex.current_platform = Platform(TEMP_PLATFORM_ID, 0.0, 300.0, 165.60)
        hang = fresh(65.0, 167.46)
        ex._begin_rope_recovery(_rope, hang, 1.0, context="test")
        out_lost = ex.step(Observation(now=1.1, anchor=None, world=hang), move_decision(TEMP_PLATFORM_ID), 1.1)
        self.assertEqual(out_lost[:2], (None, True))
        self.assertEqual((ex.phase, ex.macro_active, ex._rope_recover_token), ("", False, None))
        self.assertTrue(any("ABORT ROPE_RECOVER reason=tracking_or_world_lost" in e for e in out_lost[3]), out_lost[3])
        self.assertEqual(ex._platform_resync_reason, "loss")
        # 锚点恢复第一帧仍挂绳：先确认窗，随后重新开始Up自救（不是释放后永远卡在MOVE）。
        ex.step(Observation(now=1.20, anchor=ANCHOR, world=hang), move_decision(TEMP_PLATFORM_ID), 1.20)
        out = ex.step(Observation(now=1.41, anchor=ANCHOR, world=hang), move_decision(TEMP_PLATFORM_ID), 1.41)
        self.assertEqual((out[0].kind, out[0].keys, out[1], ex.phase), ("ROPE_RECOVER", ("up",), True, "ROPE_RECOVER"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
