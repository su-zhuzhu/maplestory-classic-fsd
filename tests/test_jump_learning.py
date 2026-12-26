# -*- coding: utf-8 -*-
"""运行时跳跃起跳位置学习离线回归：候选臂、平滑策略、执行器按次归因、独立JSON持久化与生产接线。

全部只用临时目录和合成小地图/真实地图只读副本；不抓屏、不发键、不写真实 data/。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import config as root_cfg  # noqa: E402
from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig  # noqa: E402
from navigator import (  # noqa: E402
    JUMP_LEARNING_KIND, JUMP_LEARNING_VERSION, JumpArm, JumpArmLearner, JumpLearningData, JumpLearningStore,
    MapData, NavigationExecutor, Navigator, NavigatorConfig, Observation, Platform, TravelPlanner, WorldPos,
    jump_arm_candidates, jump_profile_path, load_map, map_jump_fingerprint,
)
from navigator.constants import CLIMB_UP, DROP_DOWN, INTENT_MOVE, JUMP_UP  # noqa: E402
from navigator.jump_learning import load_document, normalize_jump_state, save_document  # noqa: E402
from navigator.observation import Decision  # noqa: E402


TZ8 = timezone(timedelta(hours=8))
ANCHOR = (500.0, 600.0)
MAP_NAME = "跳跃学习测试图"


def fresh(x: float, y: float) -> WorldPos:
    return WorldPos(float(x), float(y), "minimap_yellow_dot")


def fixed_now() -> datetime:
    return datetime(2026, 12, 26, 12, 0, 0, tzinfo=TZ8)


def demo_map() -> MapData:
    # p10 是下方平台；p8/p9 是上方目标。实测区间中点：p10->p8 120.5/128.5(mm, 左跳)，p10->p9 四段右跳。
    p10 = Platform("p10", 0.0, 300.0, 100.0)
    p8 = Platform("p8", 90.0, 160.0, 60.0)
    p9 = Platform("p9", 170.0, 240.0, 58.0)
    edges = {
        ("p10", "p8"): (
            {"kind": JUMP_UP, "direction": DIR_LEFT, "takeoff_ranges": ((120.0, 121.0), (128.0, 129.0)),
             "evidence": "observed_jump"},
            # 同对同 kind 的 inferred 必须被 TravelPlanner 过滤掉，不能进入候选臂。
            {"kind": JUMP_UP, "direction": DIR_RIGHT, "takeoff_ranges": ((100.0, 110.0),), "evidence": "inferred"},
        ),
        ("p10", "p9"): (
            {"kind": JUMP_UP, "direction": DIR_RIGHT,
             "takeoff_ranges": ((140.0, 141.0), (148.0, 149.0), (156.0, 157.0), (164.0, 165.0)),
             "evidence": "observed_jump"},
        ),
    }
    return MapData((p10, p8, p9), (), edges)


def make_cfg(**kw) -> NavigatorConfig:
    base = dict(px_per_mm_x=15.73, px_per_mm_y=14.08, feet_offset_y_px=0.0, jump_arm_explore_epsilon=0.0)
    base.update(kw)
    return NavigatorConfig(**base)


def make_exec(md: MapData | None = None, cfg: NavigatorConfig | None = None, *, path=None, seed: int = 7):
    md = md or demo_map()
    cfg = cfg or make_cfg()
    planner = TravelPlanner(md, cfg, random.Random(seed))
    ex = NavigationExecutor(md, cfg, planner=planner, hcfg=HumanlikeConfig(humanize_strength=0.0),
                            rng=random.Random(seed), jump_profile_path=path)
    return ex, planner


def demo_arms() -> tuple[JumpArm, ...]:
    planner = TravelPlanner(demo_map(), make_cfg(), random.Random(7))
    return jump_arm_candidates(planner.edges)


def start_observed_jump(ex: NavigationExecutor, planner: TravelPlanner, target_id: str = "p8", *,
                        start_x: float = 135.0, start_y: float = 100.0, now: float = 0.0):
    w0 = fresh(start_x, start_y)
    ex._sync_platform(ANCHOR, w0, 1366.0, now)
    assert ex.current_platform is not None and str(ex.current_platform.id) == "p10"
    target = planner.by_id[target_id]
    plan = planner.plan(ex.current_platform, start_x, target, now)
    assert plan is not None and plan.steps and plan.steps[0].kind == JUMP_UP, plan
    cmd, rel = ex._start_edge(plan.steps[0], target, ANCHOR, w0, now)
    return plan.steps[0], cmd, rel


def observe(ex: NavigationExecutor, now: float, wx: float, wy: float, *, anchor=ANCHOR, decision=None):
    return ex.step(Observation(now=now, anchor=anchor, world=fresh(wx, wy)), decision, now)


def takeoff_after_retry(ex: NavigationExecutor, arm: JumpArm, *, reached_at: float, jump_at: float):
    # 重试从真实落点走回选中的臂 x；若接近方向与跳跃方向相反，先松键停顿再起跳。
    out_reach = observe(ex, reached_at, arm.x_mm, 100.0)
    if ex.phase == "JUMP_RUN" and out_reach[0] is None:
        out_jump = observe(ex, jump_at, arm.x_mm, 100.0)
        return out_reach, out_jump
    return out_reach, None


def land_on(ex: NavigationExecutor, arm: JumpArm, *, takeoff_at: float, target: str = "p8"):
    """从 arm.x 向右上/左上跳到目标：飞过最高点后回落到目标平台顶。返回每帧输出。"""
    if target == "p8":
        path = ((takeoff_at + 0.14, 120.0, 70.0), (takeoff_at + 0.24, 116.0, 50.0), (takeoff_at + 0.40, 112.0, 60.0))
    else:
        path = ((takeoff_at + 0.14, 150.0, 70.0), (takeoff_at + 0.24, 160.0, 50.0), (takeoff_at + 0.40, 180.0, 58.0))
    outs = []
    for now, wx, wy in path:
        outs.append(observe(ex, now, wx, wy))
    return outs


class CandidateTests(unittest.TestCase):
    def test_planner_filtered_edge_yields_one_midpoint_arm_per_observed_range(self):
        planner = TravelPlanner(demo_map(), make_cfg(), random.Random(7))
        arms = jump_arm_candidates(planner.edges)
        p8 = [a for a in arms if a.dst_id == "p8"]
        p9 = [a for a in arms if a.dst_id == "p9"]
        self.assertEqual([(a.x_mm, a.direction, a.kind) for a in p8],
                         [(120.5, DIR_LEFT, JUMP_UP), (128.5, DIR_LEFT, JUMP_UP)])
        self.assertEqual([(a.x_mm, a.direction) for a in p9],
                         [(140.5, DIR_RIGHT), (148.5, DIR_RIGHT), (156.5, DIR_RIGHT), (164.5, DIR_RIGHT)])
        self.assertNotIn((100.0, DIR_RIGHT), [(a.x_mm, a.direction) for a in p8], "同对 inferred 右跳不得产生候选")
        self.assertTrue(all(a.src_id == "p10" for a in arms))

    def test_inferred_drop_and_climb_never_become_arms(self):
        raw = {
            ("p1", "p2"): (
                {"kind": JUMP_UP, "direction": DIR_RIGHT, "takeoff_ranges": ((1.0, 2.0),), "evidence": "inferred"},
                {"kind": DROP_DOWN, "drop_ranges": ((1.0, 2.0),), "evidence": "observed_jump"},
            ),
            ("p1", "p3"): ({"kind": CLIMB_UP, "rope_ids": ("r1",), "evidence": "observed_traversal"},),
        }
        self.assertEqual(jump_arm_candidates(raw), ())
        self.assertEqual(jump_arm_candidates(None), ())
        self.assertEqual(jump_arm_candidates({}), ())

    def test_current_map_p10_to_p8_and_p10_to_p9(self):
        md = load_map(ROOT / "data" / "maps" / "魔法密林北郊.json")
        planner = TravelPlanner(md, NavigatorConfig(), random.Random(7))
        arms = jump_arm_candidates(planner.edges)
        p8 = [a for a in arms if a.src_id == "p10" and a.dst_id == "p8"]
        p9 = [a for a in arms if a.src_id == "p10" and a.dst_id == "p9"]
        self.assertEqual([(a.direction, a.x_mm) for a in p8], [(DIR_LEFT, 61.5833), (DIR_LEFT, 64.3846)])
        self.assertEqual([(a.direction, a.x_mm) for a in p9],
                         [(DIR_RIGHT, 69.5436), (DIR_RIGHT, 73.6384), (DIR_RIGHT, 74.5), (DIR_RIGHT, 75.5333)])
        self.assertTrue(all(a.kind == JUMP_UP for a in arms))
        self.assertEqual(len(arms), len(set(arms)), "候选臂必须去重")

    def test_fingerprint_changes_with_measured_range_or_platform_geometry(self):
        md = demo_map()
        planner = TravelPlanner(md, make_cfg(), random.Random(7))
        base = map_jump_fingerprint(md.platforms, planner.edges)
        self.assertEqual(base, map_jump_fingerprint(md.platforms, planner.edges))
        changed_platforms = (md.platforms[0], Platform("p8", 90.0, 160.0, 60.5), md.platforms[2])
        self.assertNotEqual(base, map_jump_fingerprint(changed_platforms, planner.edges))
        # 只有 p10->p8 合格时，无关平台 p9 的几何变化不影响 p10->p8 的学习档案。
        only_p8 = {("p10", "p8"): planner.edges[("p10", "p8")]}
        base_p8 = map_jump_fingerprint(md.platforms, only_p8)
        moved_unrelated = (md.platforms[0], md.platforms[1], Platform("p9", 170.0, 240.0, 75.0))
        self.assertEqual(base_p8, map_jump_fingerprint(moved_unrelated, only_p8))
        changed_edges = dict(planner.edges)
        changed_edges[("p10", "p8")] = ({"kind": JUMP_UP, "direction": DIR_LEFT,
                                         "takeoff_ranges": ((120.2, 121.0), (128.0, 129.0)), "evidence": "observed_jump"},)
        self.assertNotEqual(base, map_jump_fingerprint(md.platforms, changed_edges))

    def test_explore_epsilon_config_validates_range(self):
        self.assertEqual(NavigatorConfig().jump_arm_explore_epsilon, 0.15)
        self.assertEqual(NavigatorConfig(jump_arm_explore_epsilon=0.0).jump_arm_explore_epsilon, 0.0)
        self.assertEqual(NavigatorConfig(jump_arm_explore_epsilon=1.0).jump_arm_explore_epsilon, 1.0)
        for bad in (-0.01, 1.01, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                NavigatorConfig(jump_arm_explore_epsilon=bad)


class LearnerPolicyTests(unittest.TestCase):
    def setUp(self):
        arms = demo_arms()
        self.a, self.b = [a for a in arms if a.dst_id == "p8"]
        self.c, self.d = [a for a in arms if a.dst_id == "p9"][:2]

    def test_untried_prior_success_is_exploited_and_last_failed_avoids_retry(self):
        learner = JumpArmLearner(random.Random(3))
        self.assertEqual(learner.stats(self.a), (0, 0))
        self.assertEqual(learner.score(self.a), 0.5)
        for seed_rng in range(10):
            learner.rng = random.Random(seed_rng)
            arm, source = learner.choose((self.a, self.b), epsilon=0.0)
            self.assertIn(arm, (self.a, self.b))
            self.assertEqual(source, "prior")
        learner.record_success(self.a)
        self.assertEqual(learner.score(self.a), 2.0 / 3.0)
        for seed_rng in range(20):
            learner.rng = random.Random(seed_rng)
            self.assertEqual(learner.choose((self.a, self.b), epsilon=0.0), (self.a, "exploit"))
        learner.record_fail(self.b)
        self.assertEqual(learner.last_failed, self.b)
        for seed_rng in range(20):
            learner.rng = random.Random(seed_rng)
            self.assertEqual(learner.choose((self.a, self.b), epsilon=0.0)[0], self.a, "刚失败的臂不再首选")
        # 单候选边仍允许重用刚失败的那个候选，不永久拉黑也不停跳。
        learner2 = JumpArmLearner(random.Random(1))
        learner2.record_fail(self.c)
        for _ in range(5):
            self.assertEqual(learner2.choose((self.c,), epsilon=0.0), (self.c, "explore"))
        self.assertEqual(learner2.stats(self.c), (0, 1))

    def test_only_failed_arms_can_recover_by_exploration_and_success_clears_transient(self):
        learner = JumpArmLearner(random.Random(4))
        learner.record_fail(self.a)
        self.assertEqual(learner.choose((self.a, self.b), epsilon=0.0)[0], self.b)
        # epsilon=1 只从“非刚失败”的池里随机；不会立刻重复刚失败臂。
        seen = set()
        for seed_rng in range(40):
            learner.rng = random.Random(seed_rng)
            arm, source = learner.choose((self.a, self.b), epsilon=1.0)
            self.assertEqual(source, "explore")
            self.assertEqual(arm, self.b)
            seen.add(arm)
        self.assertEqual(seen, {self.b})
        learner.record_success(self.b)
        self.assertIsNone(learner.last_failed)
        self.assertEqual(learner.stats(self.b), (1, 0))

    def test_export_restore_roundtrip_drives_next_run_first_choice(self):
        learner = JumpArmLearner(random.Random(5))
        learner.record_success(self.b)
        learner.record_fail(self.a)
        self.assertEqual(learner.last_failed, self.a)
        state = learner.export_state()
        self.assertEqual(len(state["arms"]), 2)
        self.assertTrue(all("last_failed" not in item for item in state["arms"]))
        restored = JumpArmLearner(random.Random(9))
        self.assertEqual(restored.restore_state(state, allowed_arms=(self.a, self.b)), [])
        self.assertIsNone(restored.last_failed, "瞬态不跨进程恢复")
        self.assertEqual(restored.stats(self.a), (0, 1))
        self.assertEqual(restored.stats(self.b), (1, 0))
        self.assertEqual(restored.choose((self.a, self.b), epsilon=0.0), (self.b, "exploit"))
        # 平滑计数让失败过的臂仍可在再成功后回到首选，不是永久封锁。
        for _ in range(4):
            restored.record_success(self.a)
        self.assertEqual(restored.stats(self.a), (4, 1))
        self.assertGreater(restored.score(self.a), restored.score(self.b))
        self.assertEqual(restored.choose((self.a, self.b), epsilon=0.0), (self.a, "exploit"))


class ExecutorAttributionTests(unittest.TestCase):
    def test_current_map_executor_uses_learned_arms_for_both_p10_jumps(self):
        md, cfg = load_map(ROOT / "data" / "maps" / "魔法密林北郊.json"), NavigatorConfig()
        for target_id, expected in (("p8", {61.5833, 64.3846}), ("p9", {69.5436, 73.6384, 74.5, 75.5333})):
            with self.subTest(target_id=target_id):
                planner = TravelPlanner(md, cfg, random.Random(7))
                ex = NavigationExecutor(md, cfg, planner=planner, rng=random.Random(7))
                wx = 80.0
                w = fresh(wx, float(planner.by_id["p10"].y_at(wx)))
                ex._sync_platform(ANCHOR, w, 1366.0, 0.0)
                self.assertEqual(ex.current_platform.id, "p10")
                plan = planner.plan(ex.current_platform, wx, planner.by_id[target_id], 0.0)
                self.assertEqual((plan.steps[0].kind, plan.steps[0].evidence), (JUMP_UP, "observed_jump"))
                ex._start_edge(plan.steps[0], planner.by_id[target_id], ANCHOR, w, 0.0)
                self.assertIn(ex._jump_arm.x_mm, expected)
                self.assertEqual(ex._jump_arm.direction, plan.steps[0].jump_direction)
                self.assertAlmostEqual(ex._jump_takeoff_x, ex._jump_arm.x_mm, places=6)
                self.assertEqual(ex.phase, "JUMP_RUN")

    def test_fail_back_to_source_then_retry_switches_arm_and_success_counts_once(self):
        ex, planner = make_exec(seed=7)
        arms = tuple(a for a in demo_arms() if a.dst_id == "p8")
        _edge, cmd0, rel0 = start_observed_jump(ex, planner, "p8", start_x=135.0)
        first = ex._jump_arm
        other = next(a for a in arms if a != first)
        self.assertEqual((cmd0.kind, cmd0.keys, rel0, ex.phase), ("JUMP_REPOSITION", ("left",), False, "JUMP_RUN"))
        self.assertTrue(any(f"JUMP_ARM_PLAN target=p8 takeoff_x={first.x_mm:.4f}" in e for e in ex.events), ex.events)
        self.assertAlmostEqual(ex._jump_takeoff_x, first.x_mm, places=6)

        out_jump = observe(ex, 0.10, first.x_mm, 100.0)
        self.assertEqual((out_jump[0].kind, out_jump[0].keys, ex.phase), (JUMP_UP, ("left", "space"), "JUMP_AIR"))
        self.assertEqual(ex._pending_jump_arm, first)

        # 离台、越过最高点后新鲜 world 脚底回落到源 p10：确认失败一次，安排内部重试。
        self.assertEqual(observe(ex, 0.25, 125.0, 75.0)[:2], (None, False))
        out_fail = observe(ex, 0.45, 120.0, 100.0)
        self.assertEqual(out_fail[:2], (None, True))
        self.assertEqual((ex.phase, ex.transition_kind, ex._jump_retry_index, ex.current_platform.id),
                         ("RETRY_WAIT", JUMP_UP, 1, "p10"))
        self.assertIsNone(ex._pending_jump_arm)
        self.assertEqual(ex._jump_arm_learner.stats(first), (0, 1))
        self.assertEqual(ex._jump_arm_learner.stats(other), (0, 0))
        self.assertTrue(any(f"JUMP_LEARN outcome=fail {first.label}" in e and "stats=success:0 fail:1" in e for e in out_fail[3]), out_fail[3])

        # 等待期间不重复记账。
        self.assertEqual(observe(ex, 0.50, 120.0, 100.0)[:2], (None, False))
        self.assertEqual(ex._jump_arm_learner.stats(first), (0, 1))

        # 停顿结束从真实落点重新规划：自动避开刚失败的 first，改用 other，并按 other.x 重新走位/反向。
        out_restart = observe(ex, 0.80, 120.0, 100.0)
        self.assertEqual((out_restart[0].kind, out_restart[0].keys, ex.phase), ("JUMP_REPOSITION", ("right",), "JUMP_RUN"))
        self.assertEqual(ex._jump_arm, other)
        self.assertAlmostEqual(ex._jump_takeoff_x, other.x_mm, places=6)
        self.assertEqual(ex._jump_approach_dir, DIR_RIGHT, "从落点 120.0 向右走到 other 臂；跳跃方向仍是实测 LEFT")
        self.assertEqual(ex._jump_dir, DIR_LEFT)
        self.assertTrue(any(f"JUMP_ARM_SELECT {other.label}" in e for e in out_restart[3]), out_restart[3])

        out_reach, out_takeoff = takeoff_after_retry(ex, other, reached_at=0.85, jump_at=0.96)
        self.assertEqual(out_reach[:2], (None, True), "到点后先松键反向停顿")
        self.assertTrue(any("JUMP_REVERSE_PAUSE target=p8" in e for e in out_reach[3]), out_reach[3])
        self.assertEqual((out_takeoff[0].kind, out_takeoff[0].keys, ex._pending_jump_arm), (JUMP_UP, ("left", "space"), other))

        outs = land_on(ex, other, takeoff_at=0.96, target="p8")
        self.assertEqual([o[:2] for o in outs], [(None, False), (None, False), (None, True)], outs[-1][3])
        self.assertEqual((ex.phase, ex.transition_kind, ex.current_platform.id), ("", None, "p8"))
        self.assertIsNone(ex._pending_jump_arm)
        self.assertEqual(ex._jump_arm_learner.stats(first), (0, 1))
        self.assertEqual(ex._jump_arm_learner.stats(other), (1, 0))
        learn_events = [e for e in outs[-1][3] if "JUMP_LEARN outcome=" in e]
        self.assertEqual(len(learn_events), 1, learn_events)
        self.assertTrue("outcome=success" in learn_events[0] and "stats=success:1 fail:0" in learn_events[0])
        # 落地后同位置继续空转帧不会重复记账。
        self.assertEqual(observe(ex, 1.41, 112.0, 60.0)[:2], (None, False))
        self.assertEqual(ex._jump_arm_learner.stats(other), (1, 0))
        self.assertFalse(planner.is_blocked("p10", "p8", JUMP_UP, 1.41))

    def test_wrong_real_landing_platform_counts_fail_but_is_not_retried(self):
        ex, planner = make_exec(seed=11)
        start_observed_jump(ex, planner, "p8", start_x=135.0)
        arm = ex._jump_arm
        self.assertEqual(observe(ex, 0.10, arm.x_mm, 100.0)[0].kind, JUMP_UP)
        self.assertEqual(observe(ex, 0.24, 150.0, 70.0)[:2], (None, False))
        self.assertEqual(observe(ex, 0.34, 160.0, 50.0)[:2], (None, False))
        # 落到另一个真实平台 p9（不是目标 p8，也不是源 p10）：记一次失败，不进入源平台重试，按旧规则封锁路线。
        w_wrong = fresh(180.0, 58.0)
        anchor = (ANCHOR[0], ANCHOR[1] - 80.0)   # 锚点稳定窗也成立，锚点回退路径同样确认 actual=p9
        out = ex.step(Observation(now=0.50, anchor=anchor, world=w_wrong), None, 0.50)
        self.assertEqual(out[:2], (None, True), out[3])
        self.assertEqual((ex.phase, ex.transition_kind, ex.current_platform.id), ("", None, "p9"))
        self.assertIsNone(ex._pending_jump_arm)
        self.assertEqual(ex._jump_arm_learner.stats(arm), (0, 1))
        self.assertTrue(any("JUMP_LEARN outcome=fail" in e and f"{arm.label}" in e for e in out[3]), out[3])
        self.assertTrue(any("TRANSITION_FAILED kind=JUMP_UP expected=p8 actual=p9" in e for e in out[3]), out[3])
        self.assertTrue(planner.is_blocked("p10", "p8", JUMP_UP, 0.50))

    def test_timeout_and_tracking_loss_after_takeoff_are_censored_not_counted(self):
        ex, planner = make_exec(seed=7)
        start_observed_jump(ex, planner, "p8", start_x=135.0)
        arm = ex._jump_arm
        self.assertEqual(observe(ex, 0.10, arm.x_mm, 100.0)[0].kind, JUMP_UP)
        # 腾空超过 air_unconfirmed_timeout_sec 仍无法确认任何真实落点：丢弃本次，不计成败。
        out_timeout = observe(ex, 3.20, 120.0, 200.0)
        self.assertEqual(out_timeout[:2], (None, True))
        self.assertEqual((ex.phase, ex.transition_kind, ex._pending_jump_arm), ("", None, None))
        self.assertEqual(ex._jump_arm_learner.stats(arm), (0, 0))
        self.assertTrue(any("AIR_LANDING_TIMEOUT" in e for e in out_timeout[3]), out_timeout[3])
        self.assertTrue(any("JUMP_ATTEMPT_DISCARDED" in e and "不计成败" in e for e in out_timeout[3]), out_timeout[3])
        self.assertFalse(any("JUMP_LEARN outcome=" in e for e in out_timeout[3]), out_timeout[3])
        self.assertFalse(planner.is_blocked("p10", "p8", JUMP_UP, 3.20), "观测超时按旧规则不封锁路线")

        ex2, planner2 = make_exec(seed=7)
        start_observed_jump(ex2, planner2, "p8", start_x=135.0)
        arm2 = ex2._jump_arm
        self.assertEqual(observe(ex2, 0.10, arm2.x_mm, 100.0)[0].kind, JUMP_UP)
        out_lost = ex2.step(Observation(now=0.25, anchor=None, world=fresh(125.0, 75.0)), None, 0.25)
        self.assertEqual(out_lost[:2], (None, True))
        self.assertEqual((ex2.phase, ex2.transition_kind, ex2._pending_jump_arm), ("", None, None))
        self.assertEqual(ex2._jump_arm_learner.stats(arm2), (0, 0))
        self.assertTrue(any("ABORT" in e for e in out_lost[3]) and any("JUMP_ATTEMPT_DISCARDED" in e for e in out_lost[3]), out_lost[3])
        self.assertFalse(any("JUMP_LEARN outcome=" in e for e in out_lost[3]), out_lost[3])

    def test_landing_unknown_censor_is_not_counted(self):
        ex, planner = make_exec(seed=7)
        start_observed_jump(ex, planner, "p8", start_x=135.0)
        arm = ex._jump_arm
        self.assertEqual(observe(ex, 0.10, arm.x_mm, 100.0)[0].kind, JUMP_UP)
        # 屏幕锚点 y 稳定，但新鲜 world 在绳/空中不能匹配任何真实平台 -> 观察 landing_unknown_timeout_sec 后丢弃。
        saw_uncertain = False
        censored_at = None
        for now in (0.42, 0.47, 0.52, 0.57, 0.62, 0.67, 0.72, 0.77, 0.82, 0.87, 0.92, 0.97, 1.02, 1.07):
            out = observe(ex, now, 120.0, 75.0)
            if any("LANDING_UNCERTAIN" in e for e in out[3]):
                saw_uncertain = True
            if any("LANDING_UNKNOWN_CENSOR" in e for e in out[3]):
                censored_at = (now, out)
                break
        self.assertTrue(saw_uncertain)
        self.assertIsNotNone(censored_at, "应触发落点无法确认的截断")
        _now, out = censored_at
        self.assertEqual(out[:2], (None, True))
        self.assertEqual((ex.phase, ex.transition_kind, ex._pending_jump_arm), ("", None, None))
        self.assertEqual(ex._jump_arm_learner.stats(arm), (0, 0))
        self.assertTrue(any("JUMP_ATTEMPT_DISCARDED" in e for e in out[3]), out[3])
        self.assertFalse(any("JUMP_LEARN outcome=" in e for e in out[3]), out[3])

    def test_preemption_before_takeoff_and_ground_stall_do_not_count(self):
        ex, planner = make_exec(seed=7)
        start_observed_jump(ex, planner, "p8", start_x=135.0)
        arm = ex._jump_arm
        self.assertEqual(ex.phase, "JUMP_RUN")
        # 尚未起跳就被真实战斗/移动决策抢占：只是取消走位，没有样本。
        decision = Decision(INTENT_MOVE, "p8", DIR_RIGHT, 10.0, "test_preempt")
        out = observe(ex, 0.05, 135.0, 100.0, decision=decision)
        self.assertTrue(any("TRANSITION_PREEMPTED" in e for e in out[3]), out[3])
        self.assertIsNone(ex._pending_jump_arm)
        self.assertEqual((ex._jump_arm_learner.stats(arm), ex._jump_arm_learner.export_state()["arms"]), ((0, 0), []))

        ex2, planner2 = make_exec(seed=7)
        start_observed_jump(ex2, planner2, "p8", start_x=135.0)
        arm2 = ex2._jump_arm
        # 一直没走到起跳点、world x 无进展直到地面卡死超时：仍在地面，未起跳不计成败；旧封锁规则保留。
        last = None
        for now in (0.50, 1.00, 1.51):
            last = observe(ex2, now, 135.0, 100.0)
        self.assertTrue(any("reason=ground_no_progress" in e for e in last[3]), last[3])
        self.assertEqual((ex2.phase, ex2.transition_kind, ex2._pending_jump_arm), ("", None, None))
        self.assertEqual(ex2._jump_arm_learner.stats(arm2), (0, 0))
        self.assertFalse(any("JUMP_LEARN outcome=" in e for e in last[3]), last[3])
        self.assertTrue(planner2.is_blocked("p10", "p8", JUMP_UP, 1.51))


class PersistenceTests(unittest.TestCase):
    def _store(self, path: Path, md: MapData, edges):
        return JumpLearningStore(path, MAP_NAME, md.platforms, edges, now_fn=fixed_now)

    def test_json_roundtrip_restores_counts_and_transient_is_not_persisted(self):
        md = demo_map()
        planner = TravelPlanner(md, make_cfg(), random.Random(7))
        arms = jump_arm_candidates(planner.edges)
        a, b = [x for x in arms if x.dst_id == "p8"]
        c = [x for x in arms if x.dst_id == "p9"][0]
        with tempfile.TemporaryDirectory() as td:
            path = jump_profile_path(MAP_NAME, td)
            self.assertEqual(path, Path(td) / f"{MAP_NAME}.json")
            self.assertFalse(path.exists(), "仅构造/读取不得创建档案")
            store = self._store(path, md, planner.edges)
            self.assertEqual(store.warnings, [])
            self.assertIsNone(store.last_save_error)
            learner = JumpArmLearner(random.Random(1))
            store.restore_into(learner)
            self.assertEqual(learner.export_state(), {"arms": []})
            self.assertFalse(path.exists())
            learner.record_success(a)
            learner.record_success(a)
            learner.record_fail(b)
            learner.record_fail(c)
            self.assertEqual(learner.last_failed, c)
            self.assertTrue(store.save(learner))
            self.assertEqual((store.save_successes, store.save_attempts, store.last_save_error), (1, 1, None))
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["version"], JUMP_LEARNING_VERSION)
            self.assertEqual(raw["kind"], JUMP_LEARNING_KIND)
            self.assertEqual(raw["map_name"], MAP_NAME)
            self.assertEqual(raw["updated_at"], "2026-12-26T12:00:00+08:00")
            self.assertEqual(raw["map_fingerprint"], map_jump_fingerprint(md.platforms, planner.edges))
            self.assertNotIn("last_failed", json.dumps(raw))
            by_key = {(x["from"], x["to"], x["direction"], x["x_mm"]): x for x in raw["arms"]}
            self.assertEqual(len(by_key), 3)
            self.assertEqual((by_key[("p10", "p8", DIR_LEFT, a.x_mm)]["success"], by_key[("p10", "p8", DIR_LEFT, a.x_mm)]["fail"]), (2, 0))
            self.assertEqual((by_key[("p10", "p8", DIR_LEFT, b.x_mm)]["success"], by_key[("p10", "p8", DIR_LEFT, b.x_mm)]["fail"]), (0, 1))
            self.assertEqual((by_key[("p10", "p9", DIR_RIGHT, c.x_mm)]["success"], by_key[("p10", "p9", DIR_RIGHT, c.x_mm)]["fail"]), (0, 1))
            self.assertEqual(store.data.summary(), "arms_tried=3 arms_proven=1 successes=2 fails=2")
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), sorted([path.name, path.with_suffix(".html").name]), "原子写生成JSON+HTML且不残留临时文件")

            # run2：新 Store/learner 从磁盘恢复；上次的 last_failed 不恢复，但历史计数直接决定首选 a。
            store2 = self._store(path, md, planner.edges)
            learner2 = JumpArmLearner(random.Random(2))
            store2.restore_into(learner2)
            self.assertEqual(store2.warnings, [])
            self.assertIsNone(learner2.last_failed)
            self.assertEqual(learner2.stats(a), (2, 0))
            self.assertEqual(learner2.stats(b), (0, 1))
            self.assertEqual(learner2.stats(c), (0, 1))
            self.assertEqual(learner2.choose((a, b), epsilon=0.0), (a, "exploit"))
            self.assertEqual(store2.data.summary(), "arms_tried=3 arms_proven=1 successes=2 fails=2")

    def test_bad_json_version_kind_owner_or_fingerprint_falls_back_empty_with_warning(self):
        md = demo_map()
        planner = TravelPlanner(md, make_cfg(), random.Random(7))
        arms = jump_arm_candidates(planner.edges)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "m.json"
            store = self._store(base, md, planner.edges)
            learner = JumpArmLearner(random.Random(1))
            store.restore_into(learner)
            learner.record_success(arms[0])
            self.assertTrue(store.save(learner))
            good_text = base.read_text(encoding="utf-8")
            good = json.loads(good_text)

            def check(raw_text: str, expect: str, *, platforms=None, edges=None):
                path = Path(td) / "bad.json"
                path.write_text(raw_text, encoding="utf-8")
                data, warnings = load_document(path, MAP_NAME, platforms if platforms is not None else md.platforms,
                                               edges if edges is not None else planner.edges)
                self.assertIsInstance(data, JumpLearningData)
                self.assertTrue(data.is_empty, warnings)
                self.assertTrue(any(expect in w for w in warnings), warnings)

            check("{not json", "读取跳跃学习档案失败")
            check("[]", "顶层不是对象")
            for key, value, expect in (("version", 2, "version=2"), ("version", True, "version=True"),
                                       ("kind", "rope_learning", "kind='rope_learning'"), ("map_name", "别的图", "归属不符"),
                                       ("map_fingerprint", "0" * 64, "指纹不符")):
                raw = dict(good)
                raw[key] = value
                check(json.dumps(raw, ensure_ascii=False), expect)
            changed_platforms = (md.platforms[0], Platform("p8", 90.0, 160.0, 60.5), md.platforms[2])
            check(good_text, "指纹不符", platforms=changed_platforms)
            changed_edges = dict(planner.edges)
            changed_edges[("p10", "p8")] = ({"kind": JUMP_UP, "direction": DIR_LEFT,
                                             "takeoff_ranges": ((120.2, 121.0), (128.0, 129.0)), "evidence": "observed_jump"},)
            check(good_text, "指纹不符", edges=changed_edges)

    def test_invalid_arm_entries_are_ignored_individually(self):
        md = demo_map()
        planner = TravelPlanner(md, make_cfg(), random.Random(7))
        arms = jump_arm_candidates(planner.edges)
        a = arms[0]
        good = {"from": a.src_id, "to": a.dst_id, "kind": a.kind, "direction": a.direction, "x_mm": a.x_mm, "success": 3, "fail": 2}
        items = [
            good,
            "not-an-object",
            {"from": "ghost", "to": "p8", "kind": JUMP_UP, "direction": DIR_LEFT, "x_mm": 1.0, "success": 1, "fail": 0},
            {**good, "success": True},
            {**good, "fail": -1},
            {**good, "success": 1.0},
            {**good, "fail": "2"},
            {**good, "kind": DROP_DOWN},
            {**good, "direction": "up"},
            {**good, "x_mm": "nan"},
            {**good, "x_mm": True},
            {**good, "success": 9, "fail": 9},
        ]
        counts, warnings = normalize_jump_state({"arms": items}, allowed_arms=arms)
        self.assertEqual(counts, {a: (3, 2)}, "合法首条保留；重复、未知或非法计数的条目逐条忽略")
        self.assertGreaterEqual(len(warnings), 10, warnings)
        text = "\n".join(warnings)
        for needle in ("不是对象", "不属于当前地图实测上跳候选", "非负整数", "重复出现", "必须是非负整数", "非有限数"):
            self.assertIn(needle, text)
        self.assertEqual(normalize_jump_state("bad")[0], {})
        self.assertEqual(normalize_jump_state({"arms": "bad"})[0], {})
        self.assertEqual(normalize_jump_state({"arms": []})[0], {})

    def test_atomic_save_failure_keeps_old_file_and_memory_then_recovers(self):
        md = demo_map()
        planner = TravelPlanner(md, make_cfg(), random.Random(7))
        arms = jump_arm_candidates(planner.edges)
        a, b = arms[0], arms[1]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.json"
            store = self._store(path, md, planner.edges)
            learner = JumpArmLearner(random.Random(1))
            learner.record_success(a)
            self.assertTrue(store.save(learner))
            old_text = path.read_text(encoding="utf-8")
            learner.record_fail(b)
            with mock.patch.object(Path, "replace", side_effect=OSError("disk full")):
                saved = store.save(learner)
            self.assertFalse(saved)
            self.assertEqual((store.save_successes, store.save_attempts), (1, 2))
            self.assertIn("disk full", store.last_save_error or "")
            self.assertEqual(path.read_text(encoding="utf-8"), old_text, "写盘失败必须保留旧档案完整")
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), sorted([path.name, path.with_suffix(".html").name]), "失败后保留旧JSON/旧HTML且不残留临时文件")
            self.assertEqual(learner.stats(a), (1, 0), "内存学习不受写盘失败影响")
            self.assertEqual(learner.stats(b), (0, 1))
            # 下一次成功保存把内存最新计数写入，旧档案从未被半写。
            self.assertTrue(store.save(learner))
            self.assertEqual((store.save_successes, store.save_attempts, store.last_save_error), (2, 3, None))
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(len(raw["arms"]), 2)
            self.assertEqual(sorted((x["success"], x["fail"]) for x in raw["arms"]), [(0, 1), (1, 0)])
        # 目标路径本身是目录：返回错误字符串而不是抛异常。
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNotNone(save_document(Path(td), JumpLearningData(), map_name=MAP_NAME,
                                               platforms=md.platforms, edges=planner.edges))

    def test_profile_path_matches_rope_name_rules_and_defaults_to_data_dir(self):
        self.assertEqual(root_cfg.JUMP_LEARNING_DIR, root_cfg.DATA_DIR / "jump_learning")
        self.assertEqual(jump_profile_path("魔法密林北郊"), root_cfg.JUMP_LEARNING_DIR / "魔法密林北郊.json")
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(jump_profile_path("a b", td), Path(td) / "a b.json")
            for bad in ("", " x", "x ", ".", "..", "a/b", "a\\b", "a:b", "a*b", "a?b", 'a"b', "a<b", "a>b", "a|b",
                        "CON", "con.txt", "NUL", "COM1", "LPT9", "trail.", "bad\x01name"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    jump_profile_path(bad, td)


class ProductionWiringTests(unittest.TestCase):
    def _run_success(self, ex: NavigationExecutor, planner: TravelPlanner, target_id: str = "p8") -> JumpArm:
        _edge, _cmd, _rel = start_observed_jump(ex, planner, target_id, start_x=135.0)
        arm = ex._jump_arm
        self.assertIsNotNone(arm)
        self.assertEqual(observe(ex, 0.10, arm.x_mm, 100.0)[0].kind, JUMP_UP)
        outs = land_on(ex, arm, takeoff_at=0.10, target=target_id)
        self.assertEqual(outs[-1][:2], (None, True), outs[-1][3])
        return arm

    def test_executor_without_path_learns_in_memory_only_and_navigator_restores_from_disk(self):
        md, cfg = demo_map(), make_cfg()
        mem, mem_planner = make_exec(md, cfg, seed=7)
        self.assertIsNone(mem.jump_profile_path)
        self.assertIsNone(mem.jump_learning_summary)
        arm = self._run_success(mem, mem_planner)
        self.assertEqual(mem._jump_arm_learner.stats(arm), (1, 0))
        self.assertEqual(mem._jump_store, None)

        with tempfile.TemporaryDirectory() as td:
            path = jump_profile_path(MAP_NAME, td)
            nav = Navigator(md, config=cfg, hcfg=HumanlikeConfig(humanize_strength=0.0), rng=random.Random(7),
                            jump_profile_path=path)
            self.assertEqual(nav.executor.jump_profile_path, path)
            self.assertEqual(nav.executor.jump_learning_warnings, ())
            self.assertEqual(nav.executor.jump_learning_summary, "arms_tried=0 arms_proven=0 successes=0 fails=0")
            arm = self._run_success(nav.executor, nav.planner, "p8")
            self.assertTrue(path.exists(), "一次确认成功应立即原子落盘")
            self.assertEqual((nav.executor._jump_store.save_successes, nav.executor._jump_store.save_attempts), (1, 1))
            self.assertIn("arms_tried=1 arms_proven=1 successes=1 fails=0", nav.executor.jump_learning_summary)
            self.assertIsNone(nav.executor.jump_learning_save_error)

            # 第二次启动：恢复计数，同一候选臂继续被偏好（即使换随机源）。
            nav2 = Navigator(md, config=cfg, hcfg=HumanlikeConfig(humanize_strength=0.0), rng=random.Random(99),
                             jump_profile_path=path)
            self.assertIn("arms_tried=1 arms_proven=1 successes=1 fails=0", nav2.executor.jump_learning_summary)
            start_observed_jump(nav2.executor, nav2.planner, "p8", start_x=135.0)
            self.assertEqual(nav2.executor._jump_arm, arm)

    def test_main_wires_jump_profile_at_startup_map_switch_and_exit(self):
        # 当前环境缺少 supervision，main 不可导入；与 rope 的生产接线测试一致，做只读源码断言。
        src = (ROOT / "scripts" / "main.py").read_text(encoding="utf-8")
        self.assertIn("def _log_jump_learning_profile(nav: Navigator) -> None:", src)
        self.assertIn("jump_profile_path=explicit_jump_profile_path", src)
        self.assertIn("jump_profile_path=detected_jump_profile_path", src)
        self.assertIn("cfg.JUMP_LEARNING_DIR", src)
        self.assertEqual(src.count("_log_jump_learning_profile(navigator)"), 2)
        self.assertIn("跳跃学习摘要：", src)
        self.assertIn("jump_learning_warnings", src)
        cfg_src = (ROOT / "config.py").read_text(encoding="utf-8")
        self.assertIn('JUMP_LEARNING_DIR = DATA_DIR / "jump_learning"', cfg_src)


if __name__ == "__main__":
    unittest.main()
