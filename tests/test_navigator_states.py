# -*- coding: utf-8 -*-
"""Navigator 数据抽象 / FIGHT_ON_PLATFORM / PATROL / JUMP_UP / DROP_DOWN / CLIMB_DOWN / 世界位置提供器 离线测试。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import tempfile
import unittest

from sim_harness import (
    DIR_LEFT,
    DIR_RIGHT,
    FakeLearner,
    MapData,
    Navigator,
    NavigatorConfig,
    Observation,
    Platform,
    Rope,
    Sim,
    SimRuntime,
    WorldPos,
    make_track,
    nv,
    rope_box,
    synthetic_config,
)

ROOT = Path(__file__).resolve().parent.parent
ANCHOR = (683.0, 434.0)
FEET_OFFSET = 22.0


# =============================================================================
# 1. 数据抽象
# =============================================================================
class DataModelTests(unittest.TestCase):
    def test_platform_geometry_basics(self):
        p = Platform("p1", 10, 110, 500)
        self.assertEqual((p.id, p.x1, p.x2, p.y), ("p1", 10.0, 110.0, 500.0))
        self.assertEqual(p.width, 100.0)
        self.assertEqual(p.center_x, 60.0)
        self.assertEqual(p.nearest_x(-50), 10.0)
        self.assertEqual(p.nearest_x(55), 55.0)
        self.assertEqual(p.nearest_x(500), 110.0)
        self.assertTrue(p.contains_x(10))
        self.assertFalse(p.contains_x(110.1))
        self.assertAlmostEqual(p.distance_to(160, 500), 50.0)
        self.assertAlmostEqual(p.distance_to(60, 530), 30.0)
        for bad in [(10, 10, 5), (float("nan"), 10, 5), (0, 10, float("inf")), (0, 10, 5, 6)]:
            with self.assertRaises((ValueError, TypeError)):
                Platform("bad", *bad)

    def test_rope_requires_top_above_bottom_in_world_down_positive(self):
        r = Rope("r", 300, 200, 500)
        self.assertEqual((r.x, r.top_y, r.bottom_y), (300.0, 200.0, 500.0))
        with self.assertRaises(ValueError):
            Rope("bad", 300, 500, 200)
        with self.assertRaises(ValueError):
            Rope("bad", float("nan"), 200, 500)

    def test_load_map_json_and_missing_file_degrades_to_empty(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "map.json"
            path.write_text(json.dumps({
                "platforms": [{"id": "a", "x1": 0, "x2": 400, "y": 500}, {"id": "b", "x1": 350, "x2": 700, "y": 440}],
                "ropes": [{"id": "r1", "x": 100, "top_y": 440, "bottom_y": 500}],
            }, ensure_ascii=False), encoding="utf-8")
            md = nv.load_map(path)
            self.assertEqual([p.id for p in md.platforms], ["a", "b"])
            self.assertEqual(md.platforms[1].y, 440.0)
            self.assertEqual(md.ropes, (Rope("r1", 100, 440, 500),))
            # 顶层直接是平台列表也兼容；ropes 可省略
            path.write_text(json.dumps([{"id": "only", "x1": 1, "x2": 2, "y": 3}]), encoding="utf-8")
            md = nv.load_map(path)
            self.assertEqual(len(md.platforms), 1)
            self.assertEqual(md.ropes, ())
            self.assertEqual(nv.load_map(Path(td) / "absent.json"), MapData())
        self.assertEqual(nv.load_map(None), MapData())

    def test_load_map_rejects_duplicate_or_bad(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "map.json"
            path.write_text(json.dumps({"platforms": [{"id": "a", "x1": 0, "x2": 1, "y": 0}, {"id": "a", "x1": 2, "x2": 3, "y": 0}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                nv.load_map(path)
            path.write_text(json.dumps({"platforms": [{"id": "a", "x1": 5, "x2": 1, "y": 0}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                nv.load_map(path)
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                nv.load_map(path)

    def test_no_map_creates_temporary_platform_at_current_feet_height(self):
        nav = Navigator(map_data=None, learner=FakeLearner(reach_x=200), rng=random.Random(1))
        world = WorldPos(1000.0, 512.5, "test")   # 无地图时即使有全局坐标也不用未标定单位混算平台边界
        obs = Observation(10.0, ANCHOR, world, (), (), None, 1366.0)
        nav.update(obs)
        self.assertIsNotNone(nav.current_platform)
        self.assertEqual(nav.current_platform.id, nv.TEMP_PLATFORM_ID)
        self.assertEqual(nav.current_platform.y, ANCHOR[1] + FEET_OFFSET)   # 当前脚底(屏幕局部)高度
        self.assertEqual(nav.current_platform.x1, 0.0)                      # 当前可见屏幕范围 [0, viewport]
        self.assertEqual(nav.current_platform.x2, 1366.0)

    def test_map_selects_initial_platform_from_world_feet(self):
        md = MapData((Platform("low", 0, 600, 500), Platform("high", 250, 650, 300)))
        nav = Navigator(md, learner=FakeLearner(200), rng=random.Random(1))
        nav.update(Observation(0.5, ANCHOR, WorldPos(300, 303, "test"), (), (), None))
        self.assertEqual(nav.current_platform.id, "high")
        nav2 = Navigator(md, learner=FakeLearner(200), rng=random.Random(1))
        nav2.update(Observation(0.5, ANCHOR, WorldPos(100, 499, "test"), (), (), None))
        self.assertEqual(nav2.current_platform.id, "low")


# =============================================================================
# 2. 世界位置提供器（小地图黄点藏在 provider 里）
# =============================================================================
class WorldProviderTests(unittest.TestCase):
    def test_minimap_yellow_dot_detection_on_synthetic_frame_and_calibration_mapping(self):
        try:
            import cv2
            import numpy as np
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"cv2/numpy unavailable: {exc}")
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        # ROI 默认 (6,72,144,87)；在 ROI 内画一个亮黄点，另画一个不在黄色范围的橙色干扰点
        cv2.circle(frame, (60, 120), 3, (0, 230, 250), -1)
        cv2.circle(frame, (120, 100), 4, (0, 120, 250), -1)     # 偏橙：H≈14 不在 22..36
        cal = nv.MinimapCalibration(world_origin=(1000.0, 200.0), origin_px=(60.0, 120.0), scale_x=2.0, scale_y=0.5)
        provider = nv.MinimapYellowDotProvider(cal, hold_last_sec=0.3)
        dot = provider.detect_dot(frame)
        self.assertIsNotNone(dot)
        self.assertAlmostEqual(dot[0], 60.0, delta=0.6)
        self.assertAlmostEqual(dot[1], 120.0, delta=0.6)
        pos = provider.get_world_pos(frame, 1.0)
        self.assertEqual(pos.source, "minimap_yellow_dot")
        self.assertAlmostEqual(pos.x, 1000.0, delta=1.2)
        self.assertAlmostEqual(pos.y, 200.0, delta=0.3)
        # 短暂丢失黄点：hold 窗口内沿用上次全局位置；超时返回 None
        blank = np.zeros_like(frame)
        self.assertIsNotNone(provider.get_world_pos(blank, 1.2))
        self.assertIsNone(provider.get_world_pos(blank, 1.4))

    def test_minimap_provider_reads_existing_asset_yellow_dot(self):
        try:
            import cv2
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"cv2 unavailable: {exc}")
        im = cv2.imread(str(ROOT / "assets" / "full.png"))
        if im is None:
            self.skipTest("asset unavailable")
        provider = nv.MinimapYellowDotProvider()
        pos = provider.get_world_pos(im, 0.0)
        self.assertIsNotNone(pos)
        self.assertEqual(pos.source, "minimap_yellow_dot")
        self.assertAlmostEqual(pos.x, 25.5, delta=1.0)
        self.assertAlmostEqual(pos.y, 127.5, delta=1.0)


# =============================================================================
# 3. FIGHT_ON_PLATFORM
# =============================================================================
def _monster(tid, dx, y2, anchor=ANCHOR, w=60.0, h=60.0, **kw):
    """按相对玩家锚点的水平偏移 dx 和怪物底边屏幕 y2 造已确认 observed 轨迹。"""
    cx = anchor[0] + dx
    cy = y2 - h / 2.0
    return make_track(tid, cx, cy, w, h, **kw)


class FightOnPlatformTests(unittest.TestCase):
    def _obs(self, now, monsters, world=None, active=None):
        return Observation(now, ANCHOR, world or WorldPos(1000.0, 500.0, "test"), monsters, (), active, 1366.0)

    def test_nearest_on_platform_confirmed_monster_in_bubble_attacks_with_skill_d(self):
        learner = FakeLearner(reach_x=200.0)
        nav = Navigator(None, learner=learner, rng=random.Random(2))
        feet = ANCHOR[1] + FEET_OFFSET
        monsters = (
            _monster(1, +180.0, feet),                         # 同层但更远
            _monster(2, -90.0, feet),                          # 同层最近合法
            _monster(3, +20.0, feet + 90.0),                   # 其他平台（更近也不算）
            _monster(4, +30.0, feet, hits=3, age=5.0),          # 未满4帧确认
            _monster(5, +25.0, feet, observed=False),           # predicted 旧框
            _monster(6, +450.0, feet),                         # 同层但在 Attention Bubble 外
        )
        step = nav.update(self._obs(0.0, monsters))
        self.assertEqual(nav.state, nv.FIGHT_ON_PLATFORM)
        self.assertIsNotNone(step.fight)
        self.assertEqual(step.fight.action, "attack")
        self.assertEqual(step.fight.target_id, 2)
        self.assertEqual(step.fight.direction, DIR_LEFT)
        self.assertAlmostEqual(step.fight.dx, -90.0)
        self.assertAlmostEqual(step.fight.abs_dx, 90.0)
        self.assertIsNone(step.command)
        self.assertTrue(any("STATE PATROL -> FIGHT_ON_PLATFORM" in e for e in step.events), step.events)
        # 学习器收到唯一自动技能档案 skill_d 与旧口径 dy=怪中心y-锚点y
        self.assertEqual(learner.calls[-1][0], "skill_d")
        self.assertAlmostEqual(learner.calls[-1][1], 90.0)
        self.assertAlmostEqual(learner.calls[-1][2], 426.0 - ANCHOR[1])
        # 同一目标持续在射程内：不重复刷状态，不乱发移动键
        step2 = nav.update(self._obs(0.02, monsters))
        self.assertEqual(step2.events, ())
        self.assertEqual(step2.fight.action, "attack")
        self.assertIsNone(step2.command)

    def test_approach_holds_direction_continuously_then_releases_when_in_range(self):
        learner = FakeLearner(reach_x=50.0)
        nav = Navigator(None, learner=learner, rng=random.Random(3))
        feet = ANCHOR[1] + FEET_OFFSET
        m = (_monster(10, +80.0, feet),)
        step = nav.update(self._obs(0.0, m))
        self.assertEqual(step.fight.action, "approach")
        self.assertIsNotNone(step.command)
        self.assertEqual(step.command.kind, "MOVE")
        self.assertEqual(step.command.keys, ("right",))
        self.assertTrue(step.command.continuous)
        token1 = step.command.token
        # 同一帧状态/方向都没变：不重发指令，一条长时间线持续按住直到到达/转向
        step2 = nav.update(self._obs(0.016, m))
        self.assertIsNone(step2.command)
        self.assertFalse(step2.release)
        # 目标越到另一侧：换向 -> 新指令（runtime 会取消旧保持）
        m_left = (_monster(10, -80.0, feet),)
        step3 = nav.update(self._obs(0.032, m_left))
        self.assertIsNotNone(step3.command)
        self.assertEqual(step3.command.keys, ("left",))
        self.assertGreater(step3.command.token, token1)
        # 进入射程：同一锁定 ID 出招 + 请求松开方向键（换 ID 的短暂空窗由漏检宽限保留旧锁，不立即改锁）
        m_near = (_monster(10, -40.0, feet),)
        step4 = nav.update(self._obs(0.048, m_near))
        self.assertEqual(step4.fight.action, "attack")
        self.assertIsNone(step4.command)
        self.assertTrue(step4.release)
        self.assertNotIn("left", step4.command.keys if step4.command else ())

    def test_platform_cleared_immediately_switches_to_patrol(self):
        nav = Navigator(None, learner=FakeLearner(reach_x=200.0), rng=random.Random(4))
        feet = ANCHOR[1] + FEET_OFFSET
        s1 = nav.update(self._obs(0.0, (_monster(1, +60.0, feet),)))
        self.assertEqual(s1.state, nv.FIGHT_ON_PLATFORM)
        # 单帧空观测先进入短暂锁宽限：仍 FIGHT、不出招、不重选；满 target_lock_grace_sec 才释放。
        s_hold = nav.update(self._obs(0.016, ()))
        self.assertEqual((s_hold.state, s_hold.fight, nav.target_id), (nv.FIGHT_ON_PLATFORM, None, 1))
        s2 = nav.update(self._obs(nav.cfg.target_lock_grace_sec + 0.02, ()))
        self.assertEqual(s2.state, nv.PATROL)
        self.assertIsNone(s2.fight)
        self.assertIsNone(nav.target_id)
        self.assertTrue(any("FIGHT_ON_PLATFORM -> PATROL reason=platform_cleared" in e for e in s2.events), s2.events)

    def test_monster_in_other_layer_does_not_trigger_fight(self):
        # 没地图时没有其他平台几何 -> PATROL 不会进入 FIGHT，也不会把异层怪喂给出招决策
        learner = FakeLearner(reach_x=500.0)
        nav = Navigator(None, learner=learner, rng=random.Random(5))
        feet = ANCHOR[1] + FEET_OFFSET
        step = nav.update(self._obs(0.0, (_monster(1, +30.0, feet + 41.0),)))
        self.assertEqual(step.state, nv.PATROL)
        self.assertIsNone(step.fight)
        self.assertEqual(learner.calls, [])

    def test_fixed_large_bubble_boundary_and_layer_tolerance(self):
        learner = FakeLearner(reach_x=1000.0)
        feet = ANCHOR[1] + FEET_OFFSET
        nav = Navigator(None, learner=learner, rng=random.Random(6))
        self.assertEqual((nav.bubble_level, nav.bubble_radii(), nav.cfg.bubble_scales),
                         (0, (1600.0, 900.0), (1.0,)))
        # 固定大框覆盖整个客户区：dx=600 仍在同层战斗；边界 |dx|=1600 闭区间也可选。
        for i, dx in enumerate((600.0, 1600.0), start=1):
            nav = Navigator(None, learner=learner, rng=random.Random(6))
            step = nav.update(self._obs(0.0, (_monster(i, dx, feet),)))
            self.assertEqual((step.state, step.fight.target_id), (nv.FIGHT_ON_PLATFORM, i))
        # 超出配置的半幅则不参与候选；同层底边容差仍为 40px（40.1px 无地图时属不可达异层）。
        nav = Navigator(None, learner=learner, rng=random.Random(6))
        self.assertEqual(nav.update(self._obs(0.0, (_monster(3, +1600.1, feet),))).state, nv.PATROL)
        nav = Navigator(None, learner=learner, rng=random.Random(6))
        self.assertEqual(nav.update(self._obs(0.0, (_monster(4, +50.0, feet + 40.1),))).state, nv.PATROL)

    def test_slope_same_platform_uphill_target_approaches_until_main_screen_layer_preflight_passes(self):
        md = nv.load_map(ROOT / "data" / "maps" / "魔法密林北郊.json")
        by = {p.id: p for p in md.platforms}
        p4 = by["p4"]
        cfg = nv.NavigatorConfig()
        feet = ANCHOR[1] + cfg.feet_offset_y_px
        target_x = 45.0
        target_y2 = feet + (p4.y_at(target_x) - p4.y_at(60.0)) * cfg.px_per_mm_y
        # 玩家在 P4 右坡 x=60，目标也在 P4 但位于上坡 x=45：世界坐标按 y_at 归属同一平台；
        # 屏幕底边却比玩家脚底高约 100px，超过 main 的 40px 同层门控。
        self.assertLess(target_y2 - feet, -float(cfg.same_layer_y_tol_px) - 40.0)
        learner = FakeLearner(reach_x=300.0)
        nav = Navigator(md, learner=learner, config=cfg, rng=random.Random(71))
        dx = (target_x - 60.0) * cfg.px_per_mm_x
        world = WorldPos(60.0, p4.y_at(60.0), "test")
        track = _monster(90, dx, target_y2)
        step = nav.update(Observation(0.0, ANCHOR, world, (track,), (), None, 1366.0))
        self.assertEqual(nav.current_platform.id, "p4")
        self.assertEqual(nav._target_candidate(track, ANCHOR, world, 0.0).route_type, "same_platform")
        self.assertTrue(learner.calls and learner.calls[-1][1] > 230.0, learner.calls)  # 学习器按水平距离本会攻击
        # 不能发 attack 让 main 反复取消；应连续按住左键靠近，由 Navigator 自己通过屏显同层门控。
        self.assertEqual((step.state, step.fight.action, step.fight.attack_reason), (nv.FIGHT_ON_PLATFORM, "approach", "approach_layer_tolerance"))
        self.assertEqual((step.command.kind, step.command.keys, step.command.continuous), ("MOVE", ("left",), True))
        # 走近到 x=48 后目标底边与玩家脚底差进入 40px 容差：同口径放行 attack，main 预复核不会再取消。
        near_world = WorldPos(48.0, p4.y_at(48.0), "test")
        near_dx = (target_x - 48.0) * cfg.px_per_mm_x
        near_y2 = feet + (p4.y_at(target_x) - p4.y_at(48.0)) * cfg.px_per_mm_y
        near_track = _monster(90, near_dx, near_y2)
        near_bottom_dy = near_track.y2 - feet
        self.assertLessEqual(abs(near_bottom_dy), cfg.same_layer_y_tol_px)
        near_step = nav.update(Observation(0.1, ANCHOR, near_world, (near_track,), (), step.command.token, 1366.0))
        self.assertEqual((near_step.fight.action, near_step.fight.attack_reason), ("attack", "normal"))
        self.assertIsNone(near_step.command)
        self.assertTrue(near_step.release)

    def test_locked_target_keeps_brief_grace_across_missed_frames_then_resumes_or_expires(self):
        learner = FakeLearner(reach_x=200.0)
        nav = Navigator(None, learner=learner, rng=random.Random(72))
        feet = ANCHOR[1] + FEET_OFFSET
        seen = _monster(7, +90.0, feet)
        s1 = nav.update(self._obs(0.0, (seen,)))
        self.assertEqual((s1.state, s1.fight.action, nav.target_id), (nv.FIGHT_ON_PLATFORM, "attack", 7))
        calls = len(learner.calls)
        # 同 ID 只给预测旧框（未 observed）：不漏锁，但本帧绝不出招/移动或调用学习器。
        predicted = make_track(7, seen.cx, seen.cy, 60.0, 60.0, now=0.10, observed=False)
        s2 = nav.update(self._obs(0.10, (predicted,)))
        self.assertEqual((s2.state, s2.fight, s2.command, nav.target_id), (nv.FIGHT_ON_PLATFORM, None, None, 7))
        self.assertEqual(len(learner.calls), calls)
        self.assertTrue(any("TARGET_LOCK_HOLD #7 missed=0.10s<=grace 0.30s" in e for e in s2.events), s2.events)
        self.assertFalse(any("TARGET_LOST" in e or "TARGET #" in e for e in s2.events), s2.events)
        # tracker 整条暂时消失也只保留锁，同一宽限只提示一次。
        s2b = nav.update(self._obs(0.15, ()))
        self.assertEqual((s2b.state, s2b.fight, nav.target_id), (nv.FIGHT_ON_PLATFORM, None, 7))
        self.assertFalse(any("TARGET_LOCK_HOLD" in e or "TARGET_LOST" in e for e in s2b.events), s2b.events)
        # 宽限内同 ID 重新 observed：继续原锁直接出招，不重新 TARGET、不丢目标。
        s3 = nav.update(self._obs(0.20, (seen,)))
        self.assertEqual((s3.state, s3.fight.action, s3.fight.target_id, nav.target_id), (nv.FIGHT_ON_PLATFORM, "attack", 7, 7))
        self.assertGreater(len(learner.calls), calls)
        self.assertFalse(any("TARGET" in e for e in s3.events), s3.events)
        # 再次漏检并超过宽限：才释放锁回 PATROL。
        self.assertEqual(nav.update(self._obs(0.25, ())).state, nv.FIGHT_ON_PLATFORM)
        expired = nav.update(self._obs(0.20 + nav.cfg.target_lock_grace_sec + 0.02, ()))
        self.assertEqual(expired.state, nv.PATROL)
        self.assertIsNone(nav.target_id)
        self.assertTrue(any("TARGET_LOST #7 -> 重选" in e for e in expired.events), expired.events)

    def test_unready_learner_collect_uses_provisional_range_like_before(self):
        learner = FakeLearner(reach_x=0.0, ready=False)
        nav = Navigator(None, learner=learner, rng=random.Random(7))
        feet = ANCHOR[1] + FEET_OFFSET
        # 未 ready 的 collect：临时交战距离120px内可出招采集样本，之外只靠近
        step = nav.update(self._obs(0.0, (_monster(1, +50.0, feet),)))
        self.assertEqual(step.fight.action, "attack")
        self.assertEqual(step.fight.attack_reason, "collect")
        nav2 = Navigator(None, learner=learner, rng=random.Random(7))
        step2 = nav2.update(self._obs(0.0, (_monster(2, +150.0, feet),)))
        self.assertEqual(step2.fight.action, "approach")
        self.assertEqual(step2.fight.attack_reason, "approach_for_collect")


# =============================================================================
# 3.5 局部注意力框（当前固定单档大框）：优先级 / 不自动扩大 / 可配置
# =============================================================================
class FixedBubbleTests(unittest.TestCase):
    def test_bubble_prioritizes_same_layer_then_reachable_other_layer(self):
        md = MapData((Platform("low", -100, 700, 500), Platform("high", -100, 400, 450)))
        feet = ANCHOR[1] + FEET_OFFSET
        world = WorldPos(0.0, 500.0, "test")
        same_far = _monster(1, +300.0, feet)             # 同层，|dx|=300，在固定大框内
        high_near = _monster(2, +20.0, feet - 50.0)      # 上层，|dx|=20，可跳上，也在框内
        nav = Navigator(md, learner=FakeLearner(reach_x=1000.0), rng=random.Random(11))
        step = nav.update(Observation(0.0, ANCHOR, world, (same_far, high_near), (), None, 1366.0))
        self.assertEqual((step.state, step.fight.target_id), (nv.FIGHT_ON_PLATFORM, 1))
        self.assertTrue(any("TARGET #1 route=same_platform bubble_level=0" in e for e in step.events), step.events)
        # 同层为空时，才选框内可达的异层最近怪，进入一步换层。
        nav2 = Navigator(md, learner=FakeLearner(reach_x=1000.0), rng=random.Random(11))
        step2 = nav2.update(Observation(0.0, ANCHOR, world, (high_near,), (), None, 1366.0))
        self.assertEqual((step2.state, step2.transition_kind, step2.target_platform_id),
                         (nv.TRANSITION, nv.JUMP_UP, "high"))
        self.assertEqual(nav2.target_id, 2)
        self.assertTrue(any("TARGET #2 route=jump bubble_level=0" in e for e in step2.events), step2.events)

    def test_fixed_bubble_never_expands_after_patrol_rounds(self):
        md = MapData((Platform("p", 0, 3000, 500),))
        feet = ANCHOR[1] + FEET_OFFSET
        nav = Navigator(md, learner=FakeLearner(reach_x=1000.0), rng=random.Random(12))
        nav.update(Observation(0.0, ANCHOR, WorldPos(2.0, 500.0, "test"), (), (), None, 1366.0))
        done = nav.update(Observation(0.016, ANCHOR, WorldPos(3000.0, 500.0, "test"), (), (), None, 1366.0))
        self.assertEqual(done.phase, "IDLE")
        self.assertFalse(any("BUBBLE_EXPAND" in e for e in done.events), done.events)
        for t in (1.0, 2.0, 3.0):
            nav._enter_idle(t, "round")
        self.assertEqual((nav.bubble_level, nav.bubble_radii()), (0, (1600.0, 900.0)))
        # 固定大框直接能找到 dx=500 的同层怪；不经过扩大/复位档位。
        world = WorldPos(200.0, 500.0, "test")
        found = nav.update(Observation(4.0, ANCHOR, world, (_monster(1, +500.0, feet),), (), None, 1366.0))
        self.assertEqual((found.state, found.fight.target_id), (nv.FIGHT_ON_PLATFORM, 1))
        self.assertEqual((nav.bubble_level, nav.target_id), (0, 1))
        self.assertFalse(any("BUBBLE_RESET" in e for e in found.events), found.events)

    def test_bubble_size_still_configurable_via_navigator_config(self):
        small = NavigatorConfig(base_rx=400.0, base_ry=240.0, bubble_scales=(1.0,))
        feet = ANCHOR[1] + FEET_OFFSET
        nav = Navigator(None, learner=FakeLearner(reach_x=1000.0), config=small, rng=random.Random(14))
        self.assertEqual(nav.bubble_radii(), (400.0, 240.0))
        out = nav.update(Observation(0.0, ANCHOR, WorldPos(0.0, 500.0, "test"), (_monster(1, +400.1, feet),), (), None, 1366.0))
        self.assertEqual(out.state, nv.PATROL)


# =============================================================================
# 3.6 实测单位换算与真实地图绳子附着（默认标定配置，不用合成 1:1 配置）
# =============================================================================
class CalibrationAndAttachmentTests(unittest.TestCase):
    """当前随仓库发布的地图 data/maps/魔法密林北郊.json：10 个折线平台（全部为坡面折线）+ 3 根粗绳。"""

    def _real_map(self):
        md = nv.load_map(ROOT / "data" / "maps" / "魔法密林北郊.json")
        self.assertEqual(len(md.platforms), 10)
        self.assertEqual(len(md.ropes), 3)
        return md

    def _track_mm(self, cfg, tid, anchor, feet_screen, dx_mm, dy_mm):
        """相对玩家锚点 (dx_mm,dy_mm) 处的已确认怪，屏幕框位置按实测 px_per_mm 生成。"""
        cx = anchor[0] + dx_mm * cfg.px_per_mm_x
        y2 = feet_screen + dy_mm * cfg.px_per_mm_y
        return make_track(tid, cx, y2 - 30.0, 60.0, 60.0, age=5.0)

    def test_real_map_ropes_attach_only_nearest_low_and_high_platform(self):
        md = self._real_map()
        cfg = nv.NavigatorConfig()
        attached = nv.resolve_rope_attachments(md, cfg)
        got = {rid: None if ends is None else (ends[0].id, ends[1].id) for rid, ends in attached.items()}
        self.assertEqual(got, {"r0": ("p4", "p2"), "r1": ("p9", "p8"), "r2": ("p9", "p8")})
        nav = Navigator(md, config=cfg, rng=random.Random(21))
        self.assertEqual((nav.rope_attachments["r0"][0].id, nav.rope_attachments["r0"][1].id), ("p4", "p2"))
        self.assertEqual((nav.rope_attachments["r1"][0].id, nav.rope_attachments["r1"][1].id), ("p9", "p8"))
        self.assertEqual((nav.rope_attachments["r2"][0].id, nav.rope_attachments["r2"][1].id), ("p9", "p8"))
        by = {p.id: p for p in md.platforms}
        # 低台 P4 在 x=21.5 抬头看 P2：坡面实际高差 11.97mm*14.08≈168.6px 超过跳跃上限75px，只能抓上方绳 r0。
        nav.current_platform = by["p4"]
        w4 = WorldPos(21.5, by["p4"].y_at(21.5), "test")
        avail = nav._available_transition(by["p2"], 21.5, 1.0, require_rope_bubble=True, world=w4)
        self.assertIsNotNone(avail)
        self.assertEqual(avail[0], nv.CLIMB_UP)
        self.assertEqual(avail[1].id, "r0")
        # 低台 P9 抬头看 P8：靠左走 r1、靠右走 r2；两根绳都只连 p9(低)->p8(高)。
        nav.current_platform = by["p9"]
        for wx, expected_rope in ((43.58, "r1"), (60.0, "r1"), (90.56, "r2"), (80.0, "r2")):
            avail = nav._available_transition(by["p8"], wx, 1.0, require_rope_bubble=True,
                                              world=WorldPos(wx, by["p9"].y_at(wx), "test"))
            self.assertIsNotNone(avail, wx)
            self.assertEqual((avail[0], avail[1].id), (nv.CLIMB_UP, expected_rope), wx)

    def test_real_map_rope_route_vs_near_platform_jump(self):
        md = self._real_map()
        cfg = nv.NavigatorConfig()
        anchor = (683.0, 434.0)
        feet = anchor[1] + cfg.feet_offset_y_px
        by = {p.id: p for p in md.platforms}
        # 坡面按玩家脚底 x 取实际折线高度：P4@21.5 到 P2@21.5 实际高差11.97mm*14.08≈168.6px >75px -> 走 r0 上爬而非起跳。
        w4 = WorldPos(21.5, by["p4"].y_at(21.5), "test")
        track_p2 = self._track_mm(cfg, 1, anchor, feet, 0.0, by["p2"].y_at(21.5) - w4.y)
        nav = Navigator(md, learner=FakeLearner(1000), config=cfg, rng=random.Random(22))
        step = nav.update(Observation(0.0, anchor, w4, (track_p2,), (), None, 1366.0))
        self.assertEqual(nav.current_platform.id, "p4")
        self.assertEqual((step.state, step.transition_kind, step.target_platform_id), (nv.TRANSITION, nv.CLIMB_UP, "p2"))
        self.assertTrue(any("TARGET #1 route=r0" in e for e in step.events), step.events)
        self.assertTrue(any("rope=r0" in e for e in step.events), step.events)
        # P9 抬头看 P8（按同一 x 的实际坡面高度，高差约12.7~21.1mm）：站中段就近抓 r1，站到右侧绳下就换 r2。
        for tid, (wx, expected_rope) in enumerate(((60.0, "r1"), (90.56, "r2")), start=2):
            w9 = WorldPos(wx, by["p9"].y_at(wx), "test")
            track_p8 = self._track_mm(cfg, tid, anchor, feet, 0.0, by["p8"].y_at(wx) - w9.y)
            nav9 = Navigator(md, learner=FakeLearner(1000), config=cfg, rng=random.Random(23))
            step9 = nav9.update(Observation(0.0, anchor, w9, (track_p8,), (), None, 1366.0))
            self.assertEqual(nav9.current_platform.id, "p9")
            self.assertEqual((step9.state, step9.transition_kind, step9.target_platform_id), (nv.TRANSITION, nv.CLIMB_UP, "p8"), wx)
            self.assertTrue(any(f"TARGET #{tid} route={expected_rope}" in e for e in step9.events), step9.events)
            self.assertTrue(any(f"rope={expected_rope}" in e for e in step9.events), step9.events)
        # 真正的近距跳上：P0@78.5 到 P1@78.5 的实际坡面高差4.04mm*14.08≈56.9px <=75px -> 直接 JUMP_UP，不需要绳子。
        w0 = WorldPos(78.5, by["p0"].y_at(78.5), "test")
        track_p1 = self._track_mm(cfg, 4, anchor, feet, 0.0, by["p1"].y_at(78.5) - w0.y)
        nav_j = Navigator(md, learner=FakeLearner(1000), config=cfg, rng=random.Random(24))
        step_j = nav_j.update(Observation(0.0, anchor, w0, (track_p1,), (), None, 1366.0))
        self.assertEqual(nav_j.current_platform.id, "p0")
        self.assertEqual((step_j.state, step_j.transition_kind, step_j.target_platform_id), (nv.TRANSITION, nv.JUMP_UP, "p1"))
        self.assertTrue(any("TARGET #4 route=jump" in e for e in step_j.events), step_j.events)


class SlopeAwareGeometryTests(unittest.TestCase):
    """2026-12-22：当前实装地图全是坡面折线；Navigator 所有平台高度比较必须用 y_at(x)，不能用中点代表高度 p.y。"""

    def _real_map(self):
        md = nv.load_map(ROOT / "data" / "maps" / "魔法密林北郊.json")
        return md, {p.id: p for p in md.platforms}

    def test_slope_binding_and_distance_use_curve_height_not_midpoint(self):
        md, by = self._real_map()
        cfg = nv.NavigatorConfig()
        p4 = by["p4"]
        # p4 存储的 p.y=135.38 只是中点高度；x=21.5 处实际高度约123.4，离中点约12mm，绝不能被旧口径拒成 __temp__。
        self.assertGreater(abs(p4.y - p4.y_at(21.5)), 5.0)
        nav = nv.Navigator(md, learner=FakeLearner(1000), config=cfg, rng=random.Random(31))
        nav.update(Observation(0.0, ANCHOR, WorldPos(21.5, p4.y_at(21.5), "test"), (), (), None, 1366.0))
        self.assertEqual(nav.current_platform.id, "p4")
        self.assertAlmostEqual(p4.distance_to(21.5, p4.y_at(21.5)), 0.0, places=6)
        self.assertLess(p4.distance_to(21.5, p4.y_at(21.5)), p4.distance_to(21.5, p4.y) - 5.0)

    def test_initial_temp_rebinds_to_real_slope_platform_once_grounded(self):
        md, by = self._real_map()
        cfg = nv.NavigatorConfig()
        nav = nv.Navigator(md, learner=FakeLearner(100), config=cfg, rng=random.Random(32))
        # 第一帧还在空中：小地图脚底高度明显高于任何平台曲线 -> 允许暂时 __temp__。
        air = WorldPos(50.0, by["p9"].y_at(50.0) - 10.0, "test")
        s1 = nav.update(Observation(0.0, ANCHOR, air, (), (), None, 1366.0))
        self.assertEqual(nav.current_platform.id, nv.TEMP_PLATFORM_ID)
        self.assertEqual((s1.state, s1.phase), (nv.PATROL, "SCAN"))
        self.assertIsNotNone(s1.command)
        # 落到 p9 非中点的坡面位置：下一帧必须转正并释放临时平台上的旧 MOVE，不能永久卡在 __temp__。
        ground = WorldPos(50.0, by["p9"].y_at(50.0) + 0.6, "test")   # +0.6mm 模拟小地图量化误差
        s2 = nav.update(Observation(0.016, ANCHOR, ground, (), (), s1.command.token, 1366.0))
        self.assertEqual(nav.current_platform.id, "p9")
        self.assertFalse(nav._local_fallback)
        self.assertTrue(s2.release)
        self.assertIsNone(s2.command)
        self.assertEqual((s2.state, s2.phase), (nv.PATROL, "ENTER"))
        self.assertTrue(any("PLATFORM_BOUND platform=p9" in e for e in s2.events), s2.events)
        # 之后正常按真实平台推进巡逻扫描，不再回到 __temp__。
        s3 = nav.update(Observation(0.032, ANCHOR, ground, (), (), None, 1366.0))
        self.assertEqual(nav.current_platform.id, "p9")
        self.assertEqual(s3.state, nv.PATROL)
        self.assertIsNotNone(s3.command)
        self.assertTrue(all("__temp__" not in e for e in s3.events), s3.events)

    def test_initial_temp_in_fight_also_rebinds_once_grounded(self):
        md, by = self._real_map()
        cfg = nv.NavigatorConfig()
        feet_screen = ANCHOR[1] + cfg.feet_offset_y_px
        # 空中初始帧在临时平台上按屏幕局部口径已确认同层怪 -> FIGHT_ON_PLATFORM（暂时 __temp__）。
        rough = make_track(9, ANCHOR[0] + 70.0, feet_screen - 60.0, 60.0, 60.0, age=5.0, now=0.0)
        air = WorldPos(50.0, by["p9"].y_at(50.0) - 10.0, "test")
        nav = nv.Navigator(md, learner=FakeLearner(100), config=cfg, rng=random.Random(36))
        s1 = nav.update(Observation(0.0, ANCHOR, air, (rough,), (), None, 1366.0))
        self.assertEqual(nav.current_platform.id, nv.TEMP_PLATFORM_ID)
        self.assertEqual(s1.state, nv.FIGHT_ON_PLATFORM)
        # 落地站稳到 p9 非中点坡面：即使正处于 FIGHT 也转正，松旧持续键回 PATROL ENTER；下一帧按真实平台重新决策。
        ground = WorldPos(50.0, by["p9"].y_at(50.0), "test")
        s2 = nav.update(Observation(0.016, ANCHOR, ground, (rough,), (), s1.command.token if s1.command else None, 1366.0))
        self.assertEqual(nav.current_platform.id, "p9")
        self.assertTrue(s2.release)
        self.assertEqual((s2.state, s2.phase, s2.fight), (nv.PATROL, "ENTER", None))
        self.assertTrue(any("PLATFORM_BOUND platform=p9" in e and "prev_state=FIGHT_ON_PLATFORM" in e for e in s2.events), s2.events)
        s3 = nav.update(Observation(0.032, ANCHOR, ground, (rough,), (), None, 1366.0))
        self.assertEqual(nav.current_platform.id, "p9")
        self.assertEqual(s3.state, nv.FIGHT_ON_PLATFORM)

    def test_monster_attribution_and_landing_use_curve_height_at_their_x(self):
        md, by = self._real_map()
        cfg = nv.NavigatorConfig()
        # 怪物脚底落在 p4 的 x=30 坡面上：按该 x 实际高度126.89mm归属 p4，而不是用中点135.38mm误判到别的层/无平台。
        p4 = by["p4"]
        got = nv._monster_platform(md.platforms, 30.0, p4.y_at(30.0), cfg)
        self.assertIsNotNone(got)
        self.assertEqual(got.id, "p4")
        self.assertGreater(abs(p4.y - p4.y_at(30.0)), 5.0)
        # 落地确认：p9 在 x=90.56 实际高度约177.58mm，与存储中点179.58mm差2mm已超过1.70mm容差；旧口径会把正确落地判成 off_target。
        nav = nv.Navigator(md, config=cfg, rng=random.Random(33))
        p9 = by["p9"]
        self.assertTrue(nav._landed_on(p9, WorldPos(90.56, p9.y_at(90.56), "test")))
        self.assertFalse(nav._landed_on(p9, WorldPos(90.56, p9.y_at(90.56) + 3.0, "test")))
        # 同一坡面内靠 x 取实际高度：x21.5 的 p4 与 x30 的 p4 都是本平台同层目标（通过路由候选判定）。
        w = WorldPos(21.5, p4.y_at(21.5), "test")
        ax, ay = ANCHOR
        cfg_real = nv.NavigatorConfig()
        dx_mm = 30.0 - 21.5
        dy_mm = p4.y_at(30.0) - w.y
        feet_screen = ay + cfg_real.feet_offset_y_px
        cx = ax + dx_mm * cfg_real.px_per_mm_x
        y2 = feet_screen + dy_mm * cfg_real.px_per_mm_y
        track = make_track(7, cx, y2 - 30.0, 60.0, 60.0, age=5.0)
        nav2 = nv.Navigator(md, learner=FakeLearner(100), config=cfg_real, rng=random.Random(34))
        step = nav2.update(Observation(0.0, ANCHOR, w, (track,), (), None, 1366.0))
        self.assertEqual(nav2.current_platform.id, "p4")
        self.assertEqual(step.state, nv.FIGHT_ON_PLATFORM)
        self.assertEqual((step.fight.target_id, step.fight.action), (7, "approach"))
        self.assertTrue(any("TARGET #7 route=same_platform" in e for e in step.events), step.events)

    def test_transition_heights_follow_slope_at_overlap_x(self):
        md, by = self._real_map()
        cfg = nv.NavigatorConfig()
        nav = nv.Navigator(md, config=cfg, rng=random.Random(35))
        p4, p3, p5 = by["p4"], by["p3"], by["p5"]
        # 旧口径只看中点：p4.y135.38 - p5.y133.64 = +1.74mm <=5.33mm 会误判能直接跳上 p5。
        # 在共同区间 x=82 的实际曲线：p4≈144.54mm、p5≈132.52mm，目标高约12.02mm≈169px >75px，且没有可用绳 -> 不可一步换层。
        self.assertLess(p4.y - p5.y, cfg.jump_max_height_px / cfg.px_per_mm_y)
        self.assertGreater(nav._transition_dy_up(p4, p5, 82.0), cfg.jump_max_height_px / cfg.px_per_mm_y)
        nav.current_platform = p4
        self.assertIsNone(nav._available_transition(p5, 82.0, 1.0, world=WorldPos(82.0, p4.y_at(82.0), "test")))
        # 但坡面关系随 x 变化：p4 走到 x=60 时实际高137.42mm，p3 在 x=60 高133.56mm，目标只高3.86mm≈54px <=75px -> 可 JUMP_UP。
        avail_up = nav._available_transition(p3, 60.0, 1.0, world=WorldPos(60.0, p4.y_at(60.0), "test"))
        self.assertIsNotNone(avail_up)
        self.assertEqual(avail_up[0], nv.JUMP_UP)
        # p4 在 x=21.5 时，重叠下跳参考点 x=27.58：p4≈125.27mm，p3≈143.46mm，p3 实际在下方18.19mm -> DROP_DOWN。
        # 旧口径 cur.y135.38 - target.y128.63 = +6.75mm 会误判成“目标在上方且太高、无路可走”。
        avail_drop = nav._available_transition(p3, 21.5, 1.0, world=WorldPos(21.5, p4.y_at(21.5), "test"))
        self.assertIsNotNone(avail_drop)
        self.assertEqual(avail_drop[0], nv.DROP_DOWN)


# =============================================================================
# 4. PATROL：扫完一遍 -> 原地待机（不来回晃）、刷怪唤醒、发呆超时找邻台
# =============================================================================
class GroundBody:
    """会按左右键水平走的地面物理体；可动态改 tracks。世界 y 固定。"""

    def __init__(self, wx: float, wy: float, speed: float = 200.0, tracks=()):
        self.wx = float(wx)
        self.wy = float(wy)
        self.speed = float(speed)
        self.tracks = list(tracks)

    def update(self, dt: float, rt, t: float) -> None:
        if "right" in rt.held and "up" not in rt.held:
            self.wx += self.speed * dt
        elif "left" in rt.held and "up" not in rt.held:
            self.wx -= self.speed * dt

    def observe(self, t: float, active_token) -> Observation:
        anchor = (self.wx + 483.0, self.wy - 66.0)
        return Observation(t, anchor, WorldPos(self.wx, self.wy, "test_world"), tuple(self.tracks), (), active_token, 1366.0)


class PatrolTests(unittest.TestCase):
    def test_scan_completes_immediately_when_both_platform_ends_visible_then_idle_without_oscillation(self):
        md = MapData((Platform("p1", 0.0, 400.0, 500.0),))
        nav = Navigator(md, learner=FakeLearner(100), rng=random.Random(101))
        body = GroundBody(200.0, 500.0)
        sim = Sim(nav, body)
        step = None
        for _ in range(600):
            step = sim.tick()
            if step.phase == "IDLE":
                break
        self.assertEqual(step.phase, "IDLE")
        moves = [(t, c) for t, c in sim.rt.commands if c.kind == "MOVE"]
        self.assertEqual(moves, [], "平台左右临界点都已在屏幕内 -> 不必走遍平台，0 次 MOVE 直接完成扫描")
        self.assertTrue(any("PATROL_ENDPOINT_VISIBLE platform=p1 side=LEFT" in e for e in step.events), step.events)
        self.assertTrue(any("PATROL_ENDPOINT_VISIBLE platform=p1 side=RIGHT" in e for e in step.events), step.events)
        self.assertTrue(any("PATROL_SCAN_DONE platform=p1 reason=platform_ends_visible" in e for e in step.events), step.events)
        self.assertEqual(sim.rt.held, set(), "扫完松方向键，立即尝试选邻台")
        n_cmds = len(sim.rt.commands)
        self.assertEqual(nav._idle_delay, 0.0, "原地等待已取消")
        # 单平台没有任何邻台可去：只能保持原位，一个键都不发；每帧仍重试可达性但不刷屏、不按倒计时睡等
        self.assertTrue(any("IDLE_KEEP platform=p1 reason=no_adjacent_available" in line for line in sim.log), sim.log[-10:])
        sim.run(int(10.0 / sim.dt))
        self.assertEqual(len(sim.rt.commands), n_cmds)
        self.assertEqual(sim.rt.held, set())
        self.assertEqual(nav.phase, "IDLE")
        self.assertEqual(nav._idle_delay, 0.0)
        self.assertEqual(sum("IDLE_KEEP" in line for line in sim.log), 1)
        self.assertFalse(any("timed out" in line or "下一窗口" in line for line in sim.log))

    def test_scan_stalled_at_both_directions_falls_to_idle_without_endless_push(self):
        # 无地图/临时局部平台没有可信地图端点几何，保留旧防顶墙：按住方向却不动 -> 每端0.8s判受阻，两端都走不了 -> 原地待机。
        nav = Navigator(None, learner=FakeLearner(100), rng=random.Random(103))
        body = GroundBody(200.0, 500.0, speed=0.0)      # 被挡住完全走不动
        sim = Sim(nav, body)
        step = None
        for _ in range(200):
            step = sim.tick()
            if step.phase == "IDLE":
                break
        self.assertEqual(step.phase, "IDLE")
        stalls = [line for line in sim.log if "PATROL_SCAN_STALL" in line]
        self.assertEqual(len(stalls), 2, "\n".join(sim.log))
        self.assertEqual([c.keys for _t, c in sim.rt.commands], [("right",), ("left",)])
        self.assertLess(sim.rt.t, 2.0)
        self.assertEqual(sim.rt.held, set())
        sim.run(120)      # 之后 2s 原地待机，不再来回晃/顶墙
        self.assertEqual(sim.rt.held, set())
        self.assertEqual(len(sim.rt.commands), 2)

    def test_temp_fallback_stops_direction_when_viewport_reaches_that_side_edge(self):
        # 无地图临时局部平台没有可信 x1/x2：保留旧后备规则，向右到屏幕边缘带(ax>=946)结束向右并改扫左。
        nav = Navigator(None, learner=FakeLearner(100), rng=random.Random(105))
        body = GroundBody(400.0, 500.0, speed=200.0)      # anchor ax = wx + 483
        sim = Sim(nav, body)
        step = None
        for _ in range(30):
            step = sim.tick()
            if any("PATROL_VIEWPORT_EDGE dir=RIGHT" in e for e in step.events):
                break
        self.assertTrue(any("PATROL_VIEWPORT_EDGE dir=RIGHT" in e for e in step.events), "\n".join(sim.log))
        self.assertEqual(nav.current_platform.id, nv.TEMP_PLATFORM_ID)
        self.assertGreaterEqual(body.wx + 483.0, 1366.0 - 420.0 - 1e-6)
        self.assertEqual([c.keys for _t, c in sim.rt.commands], [("right",), ("left",)], "临时平台后备：右方向到卷轴边缘后掉头扫左")
        self.assertNotIn("PATROL_SCAN_STALL", "\n".join(sim.log))

    def test_narrow_platform_both_ends_visible_completes_immediately(self):
        # 窄台只有7mm：只要左右临界点都在屏幕内出现过就直接完成，不再用“走到端头”的方式；也不会误卡成单点待机。
        md = MapData((Platform("pn", 30.0, 37.0, 500.0),))
        nav = Navigator(md, learner=FakeLearner(100), rng=random.Random(104))
        body = GroundBody(33.5, 500.0, speed=200.0)
        sim = Sim(nav, body)
        step = None
        for _ in range(200):
            step = sim.tick()
            if step.phase == "IDLE":
                break
        self.assertEqual(step.phase, "IDLE")
        self.assertAlmostEqual(nav._platform_end_tolerance(nav.current_platform), 7.0 * 0.25)
        directions = [c.keys for _t, c in sim.rt.commands]
        self.assertEqual(directions, [], "\n".join(sim.log))
        self.assertTrue(any("PATROL_SCAN_DONE platform=pn reason=platform_ends_visible" in e for e in step.events), step.events)
        self.assertFalse(any("platform_single_point" in line for line in sim.log), "\n".join(sim.log))
        self.assertEqual(sim.rt.held, set())

    def test_idle_wakes_immediately_when_monster_appears_on_platform(self):
        md = MapData((Platform("p1", 0.0, 400.0, 500.0),))
        learner = FakeLearner(reach_x=200.0)
        nav = Navigator(md, learner=learner, rng=random.Random(102))
        body = GroundBody(200.0, 500.0)
        sim = Sim(nav, body)
        for _ in range(600):
            step = sim.tick()
            if step.phase == "IDLE":
                break
        self.assertEqual(nav.phase, "IDLE")
        self.assertEqual(sim.rt.held, set())
        ax = body.wx + 483.0
        ay = body.wy - 66.0
        # 正在原地待机时，同平台圈内刷出一只已确认怪
        body.tracks.append(make_track(9, ax + 90.0, ay - 8.0, 60.0, 60.0, now=sim.rt.t, age=1.0))
        step = sim.tick()
        self.assertEqual(step.state, nv.FIGHT_ON_PLATFORM)
        self.assertEqual(step.fight.target_id, 9)
        self.assertEqual(step.fight.action, "attack")
        self.assertTrue(any("PATROL -> FIGHT_ON_PLATFORM" in e for e in step.events), step.events)
        self.assertEqual(sim.rt.held, set())

    def test_idle_immediately_picks_adjacent_platform_without_random_wait(self):
        # p1 下层[0,400] y500 -> p2 更低一层[200,700] y560：旧合成无图后备可直接下跳。
        md = MapData((Platform("p1", 0.0, 400.0, 500.0), Platform("p2", 200.0, 700.0, 560.0)))
        # 即使旧配置仍写正等待值，也必须忽略并立即离开，不能重新引入原地等待。
        cfg = NavigatorConfig(idle_wake_min_sec=0.6, idle_wake_max_sec=2.0)
        nav = Navigator(md, learner=FakeLearner(100), config=cfg, rng=random.Random(202))
        body = GroundBody(200.0, 500.0)
        sim = Sim(nav, body)
        scan_done_at = None
        step = None
        for _ in range(4000):
            step = sim.tick()
            if scan_done_at is None and any("PATROL_SCAN_DONE" in e for e in step.events):
                scan_done_at = sim.rt.t
            if step.state == nv.TRANSITION:
                break
        self.assertIsNotNone(scan_done_at)
        self.assertEqual(step.state, nv.TRANSITION)
        self.assertEqual(step.target_platform_id, "p2")
        self.assertEqual(step.transition_kind, nv.DROP_DOWN)
        self.assertTrue(any("IDLE_WAKE" in e and "立即选择相邻平台 p2" in e for e in step.events), step.events)
        self.assertLessEqual(sim.rt.t - scan_done_at, sim.dt + 1e-6, msg="扫描完成松键后下一帧立刻选邻台，不经过随机待机窗口")
        self.assertEqual(nav._idle_delay, 0.0)
        self.assertFalse(any("IDLE_KEEP" in line for line in sim.log), "\n".join(sim.log[-10:]))
        self.assertTrue(any("COOLDOWN platform=p1" in line for line in sim.log), "\n".join(sim.log[-10:]))
        self.assertTrue(any("REVISIT_HOLD platform=p1" in line for line in sim.log), "\n".join(sim.log[-10:]))
        sim.rt.shutdown()
        self.assertEqual(sim.rt.held, set())

    def test_cooling_current_platform_skips_rescan_and_leaves_immediately(self):
        # 回到仍在冷却的当前台（例如兜底回访/落点纠正）：无战斗候选时不再重扫这一台，立刻选可达邻台离开。
        for cooling_kind in ("normal", "revisit"):
            with self.subTest(cooling_kind=cooling_kind):
                cur = Platform("cur", 0.0, 100.0, 100.0)
                nxt = Platform("next", 0.0, 100.0, 160.0)
                nav = Navigator(MapData((cur, nxt)), learner=FakeLearner(100), config=NavigatorConfig(), rng=random.Random(203))
                nav.current_platform = cur       # 已在当前台（非首次绑定清旧冷却）；设置残留冷却后无战斗候选应立即离开
                nav._note_platform_visited(cur)
                now = 10.0
                if cooling_kind == "normal":
                    nav._platform_cd["cur"] = now + 8.0
                else:
                    nav._revisit_cd["cur"] = now + 25.0
                world = WorldPos(50.0, 100.0, "test")
                step = nav.update(Observation(now, ANCHOR, world, (), (), None, 1366.0))
                self.assertEqual(nav.current_platform.id, "cur")
                self.assertEqual(step.state, nv.TRANSITION)
                self.assertEqual(step.target_platform_id, "next")
                self.assertEqual(step.transition_kind, nv.DROP_DOWN)
                self.assertTrue(step.release)
                self.assertEqual(nav._idle_delay, 0.0)
                self.assertTrue(any("PATROL_SKIP platform=cur reason=current_platform_cooling" in e for e in step.events), step.events)
                self.assertFalse(any("PATROL_SCAN platform=cur" in e for e in step.events), step.events)
                self.assertFalse(any("PATROL_ENDPOINT_VISIBLE" in e for e in step.events), step.events)
                wake = [e for e in step.events if "IDLE_WAKE" in e]
                self.assertEqual(len(wake), 1, step.events)
                self.assertIn("waited=0.00s", wake[0])
                self.assertIn("unvisited", wake[0])
                self.assertIn("选择相邻平台 next", wake[0])


class IdleRevisitMemoryTests(unittest.TestCase):
    """PATROL IDLE 选邻台记忆：刚来自的平台更长冷却 + 重访距离惩罚 + 未探索相邻平台优先。"""

    def _pick_nav(self, platforms, current, *, visited, came_from=None, revisit_cd=None, **cfg_overrides):
        cfg_values = dict(idle_revisit_cooldown_sec=25.0, idle_revisit_penalty_mm=30.0, idle_prefer_unvisited=True)
        cfg_values.update(cfg_overrides)
        cfg = nv.NavigatorConfig(**cfg_values)
        nav = nv.Navigator(MapData(tuple(platforms)), config=cfg, rng=random.Random(41))
        nav.current_platform = current
        nav.state = nv.PATROL
        nav.phase = "IDLE"
        nav._visited_platform_ids = set(visited)
        nav._came_from_platform_id = came_from
        nav._revisit_cd = dict(revisit_cd or {})
        # 这里只隔离测试“候选排序/记忆门控”，可达性统一返回合法下跳，不依赖平台几何。
        nav._available_transition = lambda target, wx, now, **kw: (nv.DROP_DOWN, None)
        return nav

    def test_unvisited_adjacent_is_preferred_even_if_visited_is_closer(self):
        cur = Platform("cur", 0.0, 100.0, 100.0)       # 当前位置
        came = Platform("came", 0.0, 100.0, 103.0)     # 刚来自：距玩家 3mm（很近）
        old = Platform("old", 0.0, 100.0, 118.0)       # 已探索：距玩家 18mm
        new = Platform("new", 0.0, 100.0, 140.0)       # 未探索：距玩家 40mm（更远）
        nav = self._pick_nav((cur, came, old, new), cur, visited={"cur", "came", "old"}, came_from="came")
        dest = nav._pick_idle_destination(WorldPos(50.0, 100.0, "test"), 10.0)
        self.assertIsNotNone(dest)
        self.assertEqual(dest[0].id, "new")
        info = nav._last_idle_pick_info
        self.assertEqual((info["chosen"], info["unvisited"], info["revisit"]), ("new", True, False))
        by_id = {c["id"]: c for c in info["candidates"]}
        self.assertTrue(by_id["came"]["revisit"] and by_id["came"]["score"] == 3.0 + 30.0)
        self.assertTrue(by_id["old"]["unvisited"] is False)
        # 关闭未探索优先后退回按罚后分数选：old 18 < came 33 -> 选 old，而不是更近但刚来自的 came。
        nav_pref_off = self._pick_nav((cur, came, old, new), cur, visited={"cur", "came", "old"}, came_from="came",
                                      idle_prefer_unvisited=False)
        self.assertEqual(nav_pref_off._pick_idle_destination(WorldPos(50.0, 100.0, "test"), 10.0)[0].id, "old")

    def test_came_from_gets_distance_penalty_once_no_hard_cooldown_left(self):
        cur = Platform("cur", 0.0, 100.0, 100.0)
        came = Platform("came", 0.0, 100.0, 102.0)     # 距离 2mm，比 other 近得多
        other = Platform("other", 0.0, 100.0, 120.0)   # 已探索，距离 20mm
        # 默认 penalty=30mm：came 罚后 32mm > other 20mm -> 选 other。
        nav = self._pick_nav((cur, came, other), cur, visited={"cur", "came", "other"}, came_from="came")
        dest = nav._pick_idle_destination(WorldPos(50.0, 100.0, "test"), 10.0)
        self.assertEqual(dest[0].id, "other")
        info = nav._last_idle_pick_info
        by_id = {c["id"]: c for c in info["candidates"]}
        self.assertEqual((by_id["came"]["distance"], by_id["came"]["score"]), (2.0, 32.0))
        self.assertEqual((by_id["other"]["distance"], by_id["other"]["score"]), (20.0, 20.0))
        # penalty=0 关闭重访惩罚：只看距离 -> 选最近的 came（说明 30mm 确实改变了排序）。
        nav0 = self._pick_nav((cur, came, other), cur, visited={"cur", "came", "other"}, came_from="came",
                              idle_revisit_penalty_mm=0.0)
        self.assertEqual(nav0._pick_idle_destination(WorldPos(50.0, 100.0, "test"), 10.0)[0].id, "came")

    def test_revisit_and_normal_cooldown_are_priority_not_wait_when_only_option(self):
        cur = Platform("cur", 0.0, 100.0, 100.0)
        came = Platform("came", 0.0, 100.0, 102.0)
        other = Platform("other", 0.0, 100.0, 120.0)
        # 有未冷却的已访问邻台 other 时，仍在重访冷却的 came 让位（即使关闭距离惩罚）。
        nav = self._pick_nav((cur, came, other), cur, visited={"cur", "came", "other"}, came_from="came",
                             revisit_cd={"came": 35.0}, idle_revisit_penalty_mm=0.0)
        dest = nav._pick_idle_destination(WorldPos(50.0, 100.0, "test"), 10.0)
        self.assertEqual(dest[0].id, "other")
        self.assertEqual(nav._last_idle_pick_info["revisit_blocked"], ["came"])
        # 只剩仍处重访冷却的 came：冷却不再是硬禁选，也不返回 None 等解禁，而是立刻选它离开当前台。
        only = self._pick_nav((cur, came), cur, visited={"cur", "came"}, came_from="came",
                              revisit_cd={"came": 35.0}, idle_revisit_penalty_mm=0.0)
        fallback = only._pick_idle_destination(WorldPos(50.0, 100.0, "test"), 34.9)
        self.assertIsNotNone(fallback)
        self.assertEqual(fallback[0].id, "came")
        info = only._last_idle_pick_info
        self.assertEqual(info["revisit_blocked"], ["came"])
        self.assertTrue(info["cooled"] and info["revisit_cooled"] and info["tier"] == 2)
        self.assertEqual(info["next_ready_at"], 35.0)       # 仅诊断，不用于睡眠等待
        # 普通平台冷却同样只降级：仅剩普通冷却候选时立刻离开。
        only_cd = self._pick_nav((cur, came), cur, visited={"cur", "came"}, came_from=None)
        only_cd._platform_cd["came"] = 35.0
        fallback_cd = only_cd._pick_idle_destination(WorldPos(50.0, 100.0, "test"), 10.0)
        self.assertEqual(fallback_cd[0].id, "came")
        self.assertTrue(only_cd._last_idle_pick_info["normal_cooled"])
        self.assertEqual(only_cd._last_idle_pick_info["normal_blocked"], ["came"])
        # 冷却到期后同样可选，优先级恢复。
        after = only._pick_idle_destination(WorldPos(50.0, 100.0, "test"), 35.1)
        self.assertIsNotNone(after)
        self.assertEqual(after[0].id, "came")

    def test_unvisited_platform_beats_closer_visited_even_when_unvisited_is_cooling(self):
        cur = Platform("cur", 0.0, 100.0, 100.0)
        old = Platform("old", 0.0, 100.0, 103.0)       # 已访问、未冷却、很近
        new = Platform("new", 0.0, 100.0, 150.0)       # 未访问但仍在普通冷却且带重访冷却、远得多
        nav = self._pick_nav((cur, old, new), cur, visited={"cur", "old"}, came_from="old", revisit_cd={"new": 30.0})
        nav._platform_cd["new"] = 18.0
        dest = nav._pick_idle_destination(WorldPos(50.0, 100.0, "test"), 10.0)
        self.assertEqual(dest[0].id, "new", "没有战斗候选时应尽可能去没去过的平台，冷却不能把它降为已访问台之后")
        info = nav._last_idle_pick_info
        by_id = {c["id"]: c for c in info["candidates"]}
        self.assertTrue(by_id["new"]["unvisited"] and by_id["new"]["cooled"] and by_id["new"]["tier"] == 0)
        self.assertFalse(by_id["old"]["cooled"])
        self.assertGreater(by_id["new"]["score"], by_id["old"]["score"], "优先级由未探索决定，而不是它更近")

    def test_p3_combat_target_on_p1_ignores_patrol_platform_cooldowns(self):
        md = nv.load_map(ROOT / "data" / "maps" / "魔法密林北郊.json")
        by = {p.id: p for p in md.platforms}
        cfg = nv.NavigatorConfig()
        p3, p1 = by["p3"], by["p1"]
        nav = nv.Navigator(md, learner=FakeLearner(reach_x=1000.0), config=cfg, rng=random.Random(73))
        now, wx, mx = 100.0, 90.0, 90.0
        world = WorldPos(wx, p3.y_at(wx), "test")
        y2 = ANCHOR[1] + cfg.feet_offset_y_px + (p1.y_at(mx) - world.y) * cfg.px_per_mm_y
        track = _monster(5, 0.0, y2)
        # P1 同时还在普通冷却与重访冷却中：这些只是巡逻空闲选台偏好，不能把可达上层怪判成不可战斗。
        nav._platform_cd["p1"] = now + 8.0
        nav._revisit_cd["p1"] = now + 25.0
        step = nav.update(Observation(now, ANCHOR, world, (track,), (), None, 1366.0))
        self.assertEqual(nav.current_platform.id, "p3")
        self.assertEqual((step.state, step.transition_kind, step.target_platform_id, nav.target_id),
                         (nv.TRANSITION, nv.JUMP_UP, "p1", 5))
        self.assertTrue(any("TARGET #5 route=jump" in e for e in step.events), step.events)
        self.assertTrue(any("STATE PATROL -> TRANSITION[JUMP_UP] target=p1 reason=target #5 route=jump" in e for e in step.events), step.events)

    def test_p9_all_ropes_cooling_stops_issuing_keys_until_cooldown_then_resumes_graph_edge(self):
        md = nv.load_map(ROOT / "data" / "maps" / "魔法密林北郊.json")
        by = {p.id: p for p in md.platforms}
        nav = nv.Navigator(md, config=nv.NavigatorConfig(), rng=random.Random(48))
        p9, p8 = by["p9"], by["p8"]
        nav.current_platform = p9
        nav.state = nv.PATROL
        nav.phase = "ENTER"
        nav._visited_platform_ids = {"p9"}
        now, wx = 100.0, 90.56
        world = WorldPos(wx, p9.y_at(wx), "test")
        # 一条绳冷却、另一条可用：静态边仍可走，选未冷却的 r2。
        nav._rope_cd["r1"] = now + 8.0
        self.assertEqual(nav._available_transition(p8, wx, now)[1].id, "r2")
        dest = nav._pick_idle_destination(world, now)
        self.assertEqual((dest[0].id, dest[1], dest[2].id), ("p8", nv.CLIMB_UP, "r2"))
        # r1/r2 都刚对齐失败进入安全冷却：必须硬停发键，绝不能把冷却绳当兜底每0.3s反复重试。
        nav._rope_cd["r1"] = now + 8.0
        nav._rope_cd["r2"] = now + 12.0
        nav._platform_cd["p9"] = now + 5.0       # 当前台也仍在离台冷却
        self.assertIsNone(nav._available_transition(p8, wx, now))
        self.assertIsNone(nav._pick_idle_destination(world, now))
        self.assertEqual(nav._last_idle_pick_info["candidates"], [])
        obs = Observation(now, ANCHOR, world, (), (), None, 1366.0)
        cmd, release, fight = nav._update_patrol(obs, ANCHOR, world, now)
        self.assertEqual((cmd, release, fight), (None, False, None))
        self.assertEqual((nav.state, nav.phase), (nv.PATROL, "IDLE"))
        self.assertIsNone(nav._patrol_hold)
        self.assertTrue(any("PATROL_SKIP platform=p9 reason=current_platform_cooling" in e for e in nav._events), nav._events)
        self.assertEqual(sum("IDLE_KEEP platform=p9 reason=no_adjacent_available" in e for e in nav._events), 1)
        # 冷却未到：继续静默只重试，不产生任何新命令，也不重复刷 IDLE_KEEP。
        for dt in (0.05, 0.3, 0.6, 2.0, 6.0):
            t = now + dt
            cmd2, rel2, fight2 = nav._update_patrol(obs, ANCHOR, world, t)
            self.assertEqual((cmd2, rel2, fight2), (None, False, None), t)
            self.assertEqual((nav.state, nav.phase), (nv.PATROL, "IDLE"))
            self.assertEqual(sum("IDLE_KEEP platform=p9 reason=no_adjacent_available" in e for e in nav._events), 1)
        # 安全冷却结束：每帧重试自动接回静态图 p9->p8，先选最早解禁且离玩家最近的 r2 开始爬绳。
        t_ready = now + 12.05
        world2 = WorldPos(wx, p9.y_at(wx), "test")
        cmd3, rel3, fight3 = nav._update_patrol(obs, ANCHOR, world2, t_ready)
        self.assertIsNone(fight3)
        self.assertTrue(rel3)
        self.assertEqual(nav.state, nv.TRANSITION)
        self.assertEqual((nav.transition_kind, nav.target_platform.id, nav._rope.id), (nv.CLIMB_UP, "p8", "r2"))
        self.assertTrue(cmd3 is None or cmd3.kind == "CLIMB_ALIGN", "视绳粗坐标是否已在眼前，首拍可直接发对齐或等待细框；关键是已重新进入静态边的 CLIMB_UP")

    def test_arrival_memory_updates_only_on_success_and_survives_reset(self):
        src = Platform("src", 0.0, 100.0, 100.0)
        dst = Platform("dst", 0.0, 100.0, 160.0)
        third = Platform("third", 0.0, 100.0, 220.0)
        cfg = nv.NavigatorConfig(idle_revisit_cooldown_sec=25.0, idle_revisit_penalty_mm=30.0)
        nav = nv.Navigator(MapData((src, dst, third)), config=cfg, rng=random.Random(42))
        anchor = (683.0, 434.0)
        nav.current_platform = src
        nav._note_platform_visited(src)
        self.assertEqual(nav._visited_platform_ids, {"src"})
        # 从 src 出发：普通冷却之外，额外登记仅用于待机选邻台的重访冷却。
        nav._begin_transition(Observation(10.0, anchor, WorldPos(50.0, 100.0, "test"), (), (), None),
                              anchor, WorldPos(50.0, 100.0, "test"), 10.0, dst, nv.DROP_DOWN, None, reason="idle_timeout")
        self.assertAlmostEqual(nav._revisit_cd["src"], 35.0)
        # dst 上台前残留过普通/重访冷却：成功落地即消费掉旧冷却，不能刚站稳又把自己当成“冷却中的当前台”赶走。
        nav._platform_cd["dst"] = 22.0
        nav._revisit_cd["dst"] = 60.0
        # 成功落地：记住刚来自 src，到达 dst 记为已探索。
        nav._finish_transition(dst, "landed")
        self.assertEqual(nav.current_platform.id, "dst")
        self.assertEqual(nav._came_from_platform_id, "src")
        self.assertEqual(nav._visited_platform_ids, {"src", "dst"})
        self.assertNotIn("dst", nav._platform_cd)
        self.assertNotIn("dst", nav._revisit_cd)
        self.assertIn("src", nav._revisit_cd, "刚离开的 src 保留重访冷却，只清实际到达的 dst")
        self.assertAlmostEqual(nav._revisit_cd["src"], 35.0)
        # 从 dst 出发去 third 但失败返回：当前仍是 dst，来源仍是 src，third 不能被记成已探索。
        nav.target_platform = third
        nav.transition_kind = nv.DROP_DOWN
        nav.state = nv.TRANSITION
        nav._return_to_patrol("drop_landed_off_target")
        self.assertEqual(nav.current_platform.id, "dst")
        self.assertEqual(nav._came_from_platform_id, "src")
        self.assertEqual(nav._visited_platform_ids, {"src", "dst"})
        # 前台暂停 reset 清瞬态，但探索记忆保留。
        nav.reset()
        self.assertEqual(nav._came_from_platform_id, "src")
        self.assertEqual(nav._visited_platform_ids, {"src", "dst"})
        self.assertAlmostEqual(nav._revisit_cd["src"], 35.0)

    def test_real_map_p9_to_p8_does_not_bounce_straight_back_to_p9(self):
        md = nv.load_map(ROOT / "data" / "maps" / "魔法密林北郊.json")
        by = {p.id: p for p in md.platforms}
        cfg = nv.NavigatorConfig()
        nav = nv.Navigator(md, learner=FakeLearner(100), config=cfg, rng=random.Random(43))
        p9, p8 = by["p9"], by["p8"]
        t0 = 100.0
        wx, wy = 93.0, p9.y_at(93.0)
        nav.current_platform = p9
        nav.state = nv.PATROL
        nav.phase = "IDLE"
        nav._note_platform_visited(p9)
        # 在 P9 右端待机：唯一可达相邻是未探索的 P8（爬绳），仍会选它。
        self.assertEqual(nav._pick_idle_destination(WorldPos(wx, wy, "test"), t0)[0].id, "p8")
        # 模拟离开 P9：普通冷却 7.28s + 额外重访禁选 25s；爬绳到 P8 落地时已过 8.6s。
        nav._cool_platform(p9, t0, "left")
        nav._revisit_cd["p9"] = t0 + cfg.idle_revisit_cooldown_sec
        nav.target_platform = p8
        nav.transition_kind = nv.CLIMB_UP
        t_arr = t0 + 8.6
        nav._finish_transition(p8, "climbed_to_top")
        self.assertEqual(nav._came_from_platform_id, "p9")
        self.assertEqual(nav._visited_platform_ids, {"p9", "p8"})
        self.assertFalse(nav._platform_cooled(p9, t_arr), "普通冷却已过期（旧逻辑正是在这里选回 P9）")
        # 静态连通图里 P8 有两个未探索的跳上邻台 P7/P6（另有下跳到 P9、抓绳下到 P9）；P9 重访冷却生效，先选更近的 P7。
        dest = nav._pick_idle_destination(WorldPos(wx, p8.y_at(wx), "test"), t_arr)
        self.assertIsNotNone(dest)
        self.assertEqual(dest[0].id, "p7")
        self.assertEqual(dest[1], nv.JUMP_UP)
        self.assertIn("p6", {c["id"] for c in nav._last_idle_pick_info["candidates"]})
        self.assertEqual(nav._last_idle_pick_info["revisit_blocked"], ["p9"])
        self.assertTrue(nav._last_idle_pick_info["unvisited"])
        # 重访冷却到期后 P9 可选，但未探索的 P7 仍优先；P9 仍带刚来自惩罚。
        dest_after = nav._pick_idle_destination(WorldPos(wx, p8.y_at(wx), "test"), t0 + cfg.idle_revisit_cooldown_sec + 0.2)
        self.assertEqual(dest_after[0].id, "p7")
        info = nav._last_idle_pick_info
        self.assertEqual(info["revisit_blocked"], [])
        by_id = {c["id"]: c for c in info["candidates"]}
        self.assertTrue(by_id["p9"]["revisit"])
        self.assertAlmostEqual(by_id["p9"]["score"], by_id["p9"]["distance"] + cfg.idle_revisit_penalty_mm)
        self.assertTrue(by_id["p7"]["unvisited"])


    def test_idle_immediately_leaves_to_only_cooling_candidate_instead_of_sleeping_until_unlock(self):
        cur = Platform("p8", 0.0, 100.0, 100.0)
        came = Platform("p6", 0.0, 100.0, 102.0)
        now0 = 100.0
        nav = self._pick_nav((cur, came), cur, visited={"p8", "p6"}, came_from="p6", revisit_cd={"p6": now0 + 25.0})
        nav.state = nv.PATROL
        nav.phase = "IDLE"
        nav._enter_idle(now0, "test")
        world = WorldPos(50.0, 100.0, "test")
        anchor = (683.0, 434.0)
        def obs_at(t):
            return Observation(t, anchor, world, (), (), None, 1366.0)
        # 只剩仍在重访冷却的 p6：以前会 IDLE_KEEP 睡到25s解禁；现在同拍立即选它离开，不原地等。
        cmd, release, fight = nav._update_idle(obs_at(now0), anchor, world, now0)
        self.assertTrue(release)
        self.assertIsNone(fight)
        self.assertEqual(nav.state, nv.TRANSITION)
        self.assertEqual((nav.transition_kind, nav.target_platform.id), (nv.DROP_DOWN, "p6"))
        self.assertTrue(cmd is None or isinstance(cmd, nv.NavCommand), "下跳起步阶段可先等待释放/进入对应阶段")
        self.assertEqual(nav._idle_delay, 0.0)
        self.assertFalse(any("IDLE_KEEP" in e for e in nav._events), nav._events)
        wake = [e for e in nav._events if "IDLE_WAKE" in e]
        self.assertEqual(len(wake), 1, nav._events)
        self.assertIn("waited=0.00s", wake[0])
        self.assertIn("立即选择相邻平台 p6", wake[0])
        self.assertIn("cooled_ignored_to_leave=revisit", wake[0])
        self.assertIn("visited", wake[0])
        self.assertIn("came_from_penalty=30mm", wake[0])


class StaticConnectivityGraphTests(unittest.TestCase):
    """平台连通图是 build_map 的离线有向产物；Navigator 只读图和选边/规划执行，不按玩家 x 推可达性，也不现场建图。"""

    @staticmethod
    def _real():
        path = ROOT / "data" / "maps" / "魔法密林北郊.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        md = nv.load_map(path)
        by = {p.id: p for p in md.platforms}
        return raw, md, by

    def test_connectivity_is_build_map_artifact_and_runtime_only_consumes_it(self):
        raw, md, by = self._real()
        self.assertEqual(raw["connectivity"]["version"], nv.CONNECTIVITY_VERSION)
        self.assertIsNotNone(md.connectivity)
        nav = nv.Navigator(md, config=nv.NavigatorConfig())
        self.assertTrue(nav._has_platform_graph)
        self.assertEqual(nav._platform_edges, md.connectivity)
        # 真实图的代表性有向边：坡上可跳、下层可下跳、绳双向；P6->P4 不是一步相邻。
        p6_p3 = nav._platform_edges_between(by["p6"], by["p3"])
        self.assertTrue(p6_p3 and all(e["kind"] == nv.JUMP_UP for e in p6_p3))
        self.assertTrue(all(22.0 < lo <= hi < 35.2 for e in p6_p3 for lo, hi in e["takeoff_ranges"]), p6_p3)
        self.assertEqual(nav._platform_edges_between(by["p6"], by["p4"]), ())
        p8_p9 = {(e["kind"], e.get("direction")): e for e in nav._platform_edges_between(by["p8"], by["p9"])}
        self.assertIn((nv.DROP_DOWN, None), p8_p9)
        self.assertEqual(p8_p9[(nv.CLIMB_DOWN, None)]["rope_ids"], ("r1", "r2"))
        nav.current_platform = by["p9"]
        self.assertEqual(nav._available_transition(by["p8"], 50.0, 100.0)[1].id, "r1")
        self.assertEqual(nav._available_transition(by["p8"], 90.56, 100.0)[1].id, "r2")
        # 离线纯函数：中间整段挡住的更低层不能作为直接下跳边；绳是绕过中间层的显式拓扑。
        top, mid, bot = Platform("top", 0.0, 100.0, 100.0), Platform("mid", 0.0, 100.0, 110.0), Platform("bot", 0.0, 100.0, 120.0)
        rope = Rope("r0", 50.0, 101.0, 119.0, attach_top_y=100.0, attach_bottom_y=120.0,
                    low_platform_id="bot", high_platform_id="top")
        pure = nv.MapData((top, mid, bot), (rope,))
        doc = nv.compute_platform_connectivity(pure, nv.NavigatorConfig())
        by_pair = {(e["from"], e["to"], e["kind"]): e for e in doc["edges"]}
        self.assertIn(("top", "mid", nv.DROP_DOWN), by_pair)
        self.assertIn(("mid", "bot", nv.DROP_DOWN), by_pair)
        self.assertNotIn(("top", "bot", nv.DROP_DOWN), by_pair)
        self.assertEqual(by_pair[("bot", "top", nv.CLIMB_UP)]["rope_ids"], ["r0"])
        self.assertEqual(by_pair[("top", "bot", nv.CLIMB_DOWN)]["rope_ids"], ["r0"])
        # 显式写空图是权威结果：即使几何上 P6->P3 可跳，也不得在 Navigator 内偷偷重建。
        empty_raw = dict(raw, connectivity={"version": nv.CONNECTIVITY_VERSION, "edges": []})
        empty_md = nv.map_data_from_document(empty_raw)
        empty_nav = nv.Navigator(empty_md, config=nv.NavigatorConfig())
        empty_nav.current_platform = by["p6"]
        self.assertTrue(empty_nav._has_platform_graph)
        self.assertIsNone(empty_nav._available_transition(by["p3"], 30.0, 100.0))
        # 无 connectivity 的旧内存地图不现场造图；仅保留旧后备以兼容无图的合成/局部平台。
        old_md = nv.map_data_from_document({k: v for k, v in raw.items() if k != "connectivity"})
        old_nav = nv.Navigator(old_md, config=nv.NavigatorConfig())
        self.assertFalse(old_nav._has_platform_graph)
        self.assertEqual(old_nav._platform_edges, {})

    def test_p6_to_p3_reachable_for_every_player_x_and_idle_chooses_unvisited_p3_not_old_p8(self):
        _raw, md, by = self._real()
        nav = nv.Navigator(md, config=nv.NavigatorConfig(), rng=random.Random(44))
        p6, p3, p4, p8 = by["p6"], by["p3"], by["p4"], by["p8"]
        nav.current_platform = p6
        # 关键反例：玩家在 P6 右坡 x=50.9 时，P6->P3 仍是图里的 JUMP_UP 边（旧动态高度差会拒绝）。
        for wx in (15.6, 25.0, 30.0, 35.0, 40.0, 50.9, 63.7):
            avail = nav._available_transition(p3, wx, 100.0, world=WorldPos(wx, p6.y_at(wx), "test"))
            self.assertIsNotNone(avail, wx)
            self.assertEqual(avail[0], nv.JUMP_UP, wx)
            self.assertIsNone(nav._available_transition(p4, wx, 100.0), wx)
        # 从 P6 待机：P7/P8/P9 都已访问过，只有 P3 未访问；即使站在曾让旧逻辑退回 P8 的 x=50.9，也选 P3。
        nav._visited_platform_ids = {"p6", "p7", "p8", "p9"}
        nav._came_from_platform_id = "p8"
        wx = 50.9
        dest = nav._pick_idle_destination(WorldPos(wx, p6.y_at(wx), "test"), 100.0)
        self.assertIsNotNone(dest)
        self.assertEqual((dest[0].id, dest[1]), ("p3", nv.JUMP_UP))
        info = nav._last_idle_pick_info
        self.assertTrue(info["chosen"] == "p3" and info["unvisited"])
        by_id = {c["id"]: c for c in info["candidates"]}
        self.assertEqual(by_id["p8"]["kind"], nv.DROP_DOWN)
        self.assertFalse(by_id["p8"]["unvisited"])
        # 执行规划依赖当前位置：右坡先向左走到可行起跳区右边界，再朝左起跳；不是从 x=50.9 直接跳。
        plan = nav._best_jump_plan(p6, p3, wx)
        self.assertEqual((plan["direction"], plan["approach"]), (DIR_LEFT, DIR_LEFT))
        self.assertAlmostEqual(plan["takeoff_x"], 35.0939, places=3)
        self.assertGreater(plan["travel"], 15.0)
        self.assertFalse(plan["reverse_pause"])

    @staticmethod
    def _at(nav, p: Platform, wx: float, t: float = 10.0, active_token=None) -> tuple[Observation, tuple[float, float], WorldPos]:
        world = WorldPos(wx, p.y_at(wx), "test")
        anchor = (683.0, 434.0)
        return Observation(t, anchor, world, (), (), active_token, 1366.0), anchor, world

    def test_jump_repositions_to_takeoff_zone_before_space(self):
        _raw, md, by = self._real()
        p6, p3 = by["p6"], by["p3"]
        nav = nv.Navigator(md, config=nv.NavigatorConfig(), rng=random.Random(45))
        nav.current_platform = p6
        obs, anchor, world = self._at(nav, p6, 50.9, 10.0)
        cmd = nav._begin_transition(obs, anchor, world, 10.0, p3, nv.JUMP_UP, None, reason="test_graph")
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.kind, "MOVE")
        self.assertEqual(cmd.keys, ("left",))
        self.assertEqual((nav.phase, nav._jump_dir, nav._jump_approach_dir), ("JUMP_RUN", DIR_LEFT, DIR_LEFT))
        # 还没走到起跳区：继续沿 P6 向左走，绝不提前发跳。
        obs, anchor, world = self._at(nav, p6, 40.0, 10.1, cmd.token)
        step_cmd, release = nav._update_jump_up(obs, anchor, world, 10.1)
        self.assertEqual((step_cmd, release), (None, False))
        self.assertEqual(nav.phase, "JUMP_RUN")
        self.assertTrue(any("JUMP_PLAN target=p3 jump_dir=LEFT takeoff_x=35.09" in line for line in nav._events), nav._events)
        # 到达规划起跳点才方向 LEFT+jump；同向无需反向停顿，直接进入空中。
        obs, anchor, world = self._at(nav, p6, 35.0, 10.2, cmd.token)
        jump_cmd, release = nav._update_jump_up(obs, anchor, world, 10.2)
        self.assertIsNotNone(jump_cmd)
        self.assertEqual(jump_cmd.kind, nv.JUMP_UP)
        self.assertIn("left", jump_cmd.keys)
        self.assertIn("space", jump_cmd.keys)
        self.assertFalse(release)
        self.assertEqual(nav.phase, "JUMP_AIR")

    def test_jump_reverse_requires_release_pause_then_opposite_direction(self):
        _raw, md, by = self._real()
        p3, p1 = by["p3"], by["p1"]
        nav = nv.Navigator(md, config=nv.NavigatorConfig(), rng=random.Random(46))
        nav.current_platform = p3
        obs, anchor, world = self._at(nav, p3, 100.0, 20.0)
        cmd = nav._begin_transition(obs, anchor, world, 20.0, p1, nv.JUMP_UP, None, reason="test_reverse")
        self.assertEqual((cmd.kind, cmd.keys), ("MOVE", ("right",)))
        plan = nav._best_jump_plan(p3, p1, 100.0)
        self.assertTrue(plan["reverse_pause"])
        self.assertEqual((plan["direction"], plan["approach"]), (DIR_LEFT, DIR_RIGHT))
        self.assertAlmostEqual(plan["takeoff_x"], 107.8271, places=3)
        # 先向右走到左跳边可行区；到达后先松方向，停 0.10s，再发 LEFT+jump。
        obs, anchor, world = self._at(nav, p3, 107.9, 20.2, cmd.token)
        step_cmd, release = nav._update_jump_up(obs, anchor, world, 20.2)
        self.assertEqual((step_cmd, release), (None, True))
        obs, anchor, world = self._at(nav, p3, 107.95, 20.25, None)
        self.assertEqual(nav._update_jump_up(obs, anchor, world, 20.25), (None, False))
        obs, anchor, world = self._at(nav, p3, 108.0, 20.31, None)
        jump_cmd, release = nav._update_jump_up(obs, anchor, world, 20.31)
        self.assertIsNotNone(jump_cmd)
        self.assertEqual(jump_cmd.kind, nv.JUMP_UP)
        self.assertIn("left", jump_cmd.keys)
        self.assertIn("space", jump_cmd.keys)
        self.assertFalse(release)
        self.assertEqual(nav.phase, "JUMP_AIR")

    def test_drop_uses_nearest_graph_feasible_point_not_any_overlap_under_feet(self):
        _raw, md, by = self._real()
        p3, p7 = by["p3"], by["p7"]
        nav = nv.Navigator(md, config=nv.NavigatorConfig(), rng=random.Random(47))
        nav.current_platform = p3
        # P3->P7 的最近下跳层区间在右端 x>=90.7268；x=85 时中间层挡住，须先沿 P3 向右走到可下跳点。
        self.assertIsNone(nav._best_jump_plan(p3, p7, 85.0))
        self.assertAlmostEqual(nav._best_drop_x(p3, p7, 85.0), 90.7268, places=3)
        obs, anchor, world = self._at(nav, p3, 85.0, 30.0)
        cmd = nav._begin_transition(obs, anchor, world, 30.0, p7, nv.DROP_DOWN, None, reason="test_drop_plan")
        self.assertEqual((nav.phase, cmd.kind, cmd.keys), ("DROP_POSITION", "MOVE", ("right",)))
        self.assertAlmostEqual(nav._drop_x, 90.7268, places=3)

    def test_pending_jump_retry_yields_to_confirmed_monster_on_current_landing_platform(self):
        _raw, md, by = self._real()
        cfg = nv.NavigatorConfig()
        p8 = by["p8"]
        nav = nv.Navigator(md, learner=FakeLearner(reach_x=300.0), config=cfg, rng=random.Random(74))
        nav.current_platform = p8
        nav.state = nv.PATROL
        nav.phase = "ENTER"
        # 模拟 p8->p6 跳失败后仍有重试额度；实际落点仍是 p8。
        nav._jump_retry = {"target_id": "p6", "failures": 1, "attempted_sources": ["p8"], "active": True, "landed": False,
                           "awaiting_retry": True, "prev_came_from": None, "target_was_visited": True, "last_source": "p8"}
        wx, mx, now = 65.0, 67.0, 100.0
        world = WorldPos(wx, p8.y_at(wx), "test")
        dx = (mx - wx) * cfg.px_per_mm_x
        y2 = ANCHOR[1] + cfg.feet_offset_y_px + (p8.y_at(mx) - world.y) * cfg.px_per_mm_y
        monster = _monster(24, dx, y2)
        obs = Observation(now, ANCHOR, world, (monster,), (), None, 1366.0)
        cmd, release, fight = nav._update_patrol(obs, ANCHOR, world, now)
        self.assertEqual((nav.state, nav.target_id), (nv.FIGHT_ON_PLATFORM, 24))
        self.assertIsNotNone(fight)
        self.assertEqual((fight.target_id, fight.action), (24, "attack"))
        self.assertIsNone(cmd)
        self.assertFalse(release)
        self.assertIsNone(nav._jump_retry, "已确认当前台怪可打时进入战斗，不再抢占去跳原目标平台")
        self.assertTrue(any("STATE PATROL -> FIGHT_ON_PLATFORM reason=monster_on_landing_platform" in e for e in nav._events), nav._events)
        self.assertFalse(any("JUMP_RETRY" in e or "TRANSITION" in e for e in nav._events), nav._events)


class PatrolEdgeSafetyTests(unittest.TestCase):
    """真实地图 PATROL 扫描按屏幕可见临界点判定；内缩容差参数对窄台/临时平台后备仍保持约束。"""

    def test_p8_arrival_from_r2_finishes_once_left_endpoint_appears_on_screen(self):
        md = nv.load_map(ROOT / "data" / "maps" / "魔法密林北郊.json")
        by = {p.id: p for p in md.platforms}
        p8 = by["p8"]
        nav = nv.Navigator(md, config=nv.NavigatorConfig(), rng=random.Random(60))
        nav.current_platform = p8
        nav.state = nv.PATROL
        nav.phase = "ENTER"
        nav.facing = DIR_LEFT
        nav._note_platform_visited(p8)
        anchor = (776.0, 434.0)
        wx0 = 90.0
        w0 = WorldPos(wx0, p8.y_at(wx0), "test")
        lx, rx = nav._platform_end_screen_x(p8, anchor, w0)
        self.assertLess(lx, 0.0, "到顶初态：P8 左临界点还在屏幕左侧之外")
        self.assertTrue(0.0 <= rx <= 1366.0, "P8 右临界点已在屏幕内")
        nav._init_scan(anchor, w0, 10.0, 1366.0)
        self.assertEqual((nav.phase, nav._scan_done), ("SCAN", {"left": False, "right": True}))
        self.assertTrue(any("PATROL_ENDPOINT_VISIBLE platform=p8 side=RIGHT" in e for e in nav._events), nav._events)
        cmd, release, _fight = nav._update_scan(anchor, w0, 10.1, 1366.0)
        self.assertEqual((cmd.kind, cmd.keys, release), ("MOVE", ("left",), False))
        # 只需向左走一点（90.0 -> 88.9mm，约1.1mm），左临界点进入屏幕 [0,1366]：两侧都已出现过 -> 立即完成，无需走到左端39.58。
        wx1 = 88.9
        w1 = WorldPos(wx1, p8.y_at(wx1), "test")
        lx1, rx1 = nav._platform_end_screen_x(p8, anchor, w1)
        self.assertTrue(0.0 <= lx1 <= 1366.0 and 0.0 <= rx1 <= 1366.0, (lx1, rx1))
        self.assertGreater(wx1 - p8.x1, 49.0, "离左端还差约49mm，远没有走遍整个平台")
        cmd2, release2, fight2 = nav._update_scan(anchor, w1, 10.2, 1366.0)
        self.assertIsNone(cmd2)
        self.assertTrue(release2, "扫完立即松旧方向键")
        self.assertIsNone(fight2)
        self.assertEqual((nav.phase, nav._scan_done), ("IDLE", {"left": True, "right": True}))
        joined = "\n".join(nav._events)
        self.assertIn("PATROL_ENDPOINT_VISIBLE platform=p8 side=LEFT", joined)
        self.assertIn("PATROL_SCAN_DONE platform=p8 reason=platform_ends_visible", joined)

    def test_wide_p9_records_left_and_right_seen_over_time_without_walking_to_far_left_end(self):
        md = nv.load_map(ROOT / "data" / "maps" / "魔法密林北郊.json")
        by = {p.id: p for p in md.platforms}
        p9 = by["p9"]
        nav = nv.Navigator(md, config=nv.NavigatorConfig(), rng=random.Random(64))
        nav.current_platform = p9
        nav.state = nv.PATROL
        nav.phase = "ENTER"
        nav.facing = DIR_RIGHT
        nav._note_platform_visited(p9)
        anchor = (776.0, 434.0)
        # 宽台 P9 屏幕宽约1814px>1366px：任何时刻两端不可能同时在屏内，但见过的一侧永久有效。
        wx_right = 93.0
        w_right = WorldPos(wx_right, p9.y_at(wx_right), "test")
        lx0, rx0 = nav._platform_end_screen_x(p9, anchor, w_right)
        self.assertLess(lx0, 0.0)
        self.assertTrue(0.0 <= rx0 <= 1366.0)
        nav._init_scan(anchor, w_right, 20.0, 1366.0)
        self.assertEqual((nav.phase, nav._scan_done), ("SCAN", {"left": False, "right": True}))
        cmd, _rel, _f = nav._update_scan(anchor, w_right, 20.1, 1366.0)
        self.assertEqual((cmd.kind, cmd.keys), ("MOVE", ("left",)))
        # 向左移动到 x=45：此时右端已在屏外(right_x>1366)，但右端之前已见过；左端刚进入屏内 -> 累计齐全立即完成。
        wx_mid = 45.0
        w_mid = WorldPos(wx_mid, p9.y_at(wx_mid), "test")
        lx1, rx1 = nav._platform_end_screen_x(p9, anchor, w_mid)
        self.assertTrue(0.0 <= lx1 <= 1366.0)
        self.assertGreater(rx1, 1366.0, "此时右端已不在屏幕内，靠之前已经见过")
        self.assertGreater(wx_mid - p9.x1, 34.0, "离 P9 最左端10.58还有34mm，不需要傻走到最左")
        cmd2, release2, _f2 = nav._update_scan(anchor, w_mid, 20.2, 1366.0)
        self.assertIsNone(cmd2)
        self.assertTrue(release2)
        self.assertEqual((nav.phase, nav._scan_done), ("IDLE", {"left": True, "right": True}))
        joined = "\n".join(nav._events)
        self.assertIn("PATROL_ENDPOINT_VISIBLE platform=p9 side=RIGHT", joined)
        self.assertIn("PATROL_ENDPOINT_VISIBLE platform=p9 side=LEFT", joined)
        self.assertIn("PATROL_SCAN_DONE platform=p9 reason=platform_ends_visible", joined)

    def test_p8_right_edge_safety_marks_nearby_end_done_and_turns_inward(self):
        md = nv.load_map(ROOT / "data" / "maps" / "魔法密林北郊.json")
        by = {p.id: p for p in md.platforms}
        cfg = nv.NavigatorConfig()
        self.assertEqual(cfg.patrol_scan_edge_safety_mm, 5.0)
        p8 = by["p8"]
        nav = nv.Navigator(md, config=cfg, rng=random.Random(61))
        tol = nav._platform_end_tolerance(p8)
        # p8 宽53.85mm，按安全内缩5mm≈78.6px判到端；旧容差仅0.38mm≈6px，会一路按右到坡边。
        self.assertAlmostEqual(tol, 5.0)
        right_stop_x = p8.x2 - tol
        self.assertAlmostEqual(right_stop_x, 88.43, places=6)
        # r2 绳心 x=90.56 已落在“右端已扫完”的内缩区内：从 r2 到顶后无需再向右探边。
        rope_r2_x = md.ropes[2].x
        self.assertEqual(md.ropes[2].id, "r2")
        self.assertGreater(rope_r2_x, right_stop_x)
        anchor = (776.0, 434.0)
        wx = 90.0                                  # 到顶后向左脱离落在 p8 右段、仍在旧阈值之内
        world = WorldPos(wx, p8.y_at(wx), "test")
        nav.current_platform = p8
        nav.state = nv.PATROL
        nav.phase = "ENTER"
        nav.facing = DIR_LEFT
        nav._note_platform_visited(p8)
        nav._init_scan(anchor, world, 10.0)
        self.assertEqual(nav.phase, "SCAN")
        self.assertEqual(nav._scan_done, {"left": False, "right": True})
        cmd, release, fight = nav._update_scan(anchor, world, 10.1, 1366.0)
        self.assertIsNotNone(cmd)
        self.assertEqual((cmd.kind, cmd.keys), ("MOVE", ("left",)), "右侧已视为扫完，只向左走，远离右坡边")
        self.assertFalse(release)
        self.assertIsNone(fight)

    def test_scan_safety_is_capped_for_narrow_platforms(self):
        md = MapData((Platform("narrow", 30.0, 37.0, 500.0),))
        nav = nv.Navigator(md, config=nv.NavigatorConfig(platform_end_tol_mm=0.38, platform_end_tol_ratio=0.25,
                                                         patrol_scan_edge_safety_mm=4.0), rng=random.Random(62))
        # 7mm 窄台：后备内缩被25%宽度封顶在1.75mm；真实地图扫描直接看屏幕可见端点，两端都在屏幕内 -> 立刻完成而非卡死。
        self.assertAlmostEqual(nav._platform_end_tolerance(md.platforms[0]), 1.75)
        nav.current_platform = md.platforms[0]
        nav._init_scan((683.0, 434.0), WorldPos(33.5, 500.0, "test"), 1.0, 1366.0)
        self.assertEqual(nav.phase, "IDLE")
        self.assertEqual(nav._scan_done, {"left": True, "right": True})
        self.assertTrue(any("PATROL_SCAN_DONE platform=narrow reason=platform_ends_visible" in e for e in nav._events), nav._events)


class OffTargetRecoveryTests(unittest.TestCase):
    """换层落错平台后的状态纠正 + 失败路线学习：不能继续拿陈旧 p8 当当前平台，也不能反复跳明知落不到的目标。"""

    def _real(self):
        md = nv.load_map(ROOT / "data" / "maps" / "魔法密林北郊.json")
        return md, {p.id: p for p in md.platforms}

    def test_jump_to_p7_fails_landing_on_p9_rebinds_and_gives_up_if_landing_cannot_retry(self):
        md, by = self._real()
        cfg = nv.NavigatorConfig()
        nav = nv.Navigator(md, learner=FakeLearner(100), config=cfg, rng=random.Random(51))
        p6, p7, p8, p9 = by["p6"], by["p7"], by["p8"], by["p9"]
        self.assertEqual(cfg.jump_retry_count, 2)
        nav.current_platform = p8
        nav._note_platform_visited(p8)
        nav._came_from_platform_id = "p9"       # 初始从 p9 正常爬到 p8
        t_fail = 50.0
        wx_takeoff = 58.58                       # 实测日志 p8->p7 的起跳附近
        before = nav._available_transition(p7, wx_takeoff, t_fail)
        self.assertIsNotNone(before)
        self.assertEqual(before[0], nv.JUMP_UP)
        nav._cool_platform(p8, t_fail - 0.5, "left")
        nav._revisit_cd["p8"] = t_fail - 0.5 + cfg.idle_revisit_cooldown_sec
        world_actual = WorldPos(92.0, p9.y_at(92.0), "test")
        nav.state = nv.TRANSITION
        nav.transition_kind = nv.JUMP_UP
        nav.target_platform = p7
        ret = nav._recover_landed_off_target(p7, world_actual, t_fail, "jump_landed_off_target")
        self.assertEqual(ret, (None, True))
        # 1) 当前平台纠正为实际 p9；第一跳失败先挂起重试（共允许再2次=总3次），不立即冷却/封锁。
        self.assertEqual(nav.current_platform.id, "p9")
        self.assertEqual(nav._came_from_platform_id, "p8")
        self.assertEqual(nav._visited_platform_ids, {"p8", "p9"})
        self.assertEqual((nav.state, nav.phase), (nv.PATROL, "ENTER"))
        self.assertIsNone(nav.cooldown_until(platform_id="p7"))
        key = ("p8", "p7", nv.JUMP_UP)
        self.assertNotIn(key, nav._failed_transitions)
        ctx = nav._jump_retry
        self.assertIsNotNone(ctx)
        self.assertEqual((ctx["target_id"], ctx["failures"], ctx["awaiting_retry"], ctx["active"]), ("p7", 1, True, True))
        joined = "\n".join(nav._events)
        self.assertIn("PLATFORM_CORRECTED platform=p9 was=p8", joined)
        self.assertIn("LANDED_OFF_TARGET expected=p7 actual=p9 reason=jump_landed_off_target", joined)
        self.assertIn("JUMP_RETRY_PENDING target=p7 failed_attempts=1/3 retries_left=2", joined)
        self.assertNotIn("TRANSITION_COOLDOWN p8->p7", joined)
        # 2) 下一帧应基于实际落点 p9 尝试重跳 p7；但 p9 在地图底部，几何上无法跳上/直达 p7 -> 不能瞎试，直接收尾封锁。
        t_next = t_fail + 0.1
        w9 = WorldPos(92.0, p9.y_at(92.0), "test")
        obs = Observation(t_next, (683.0, 434.0), w9, (), (), None, 1366.0)
        anchor = (683.0, 434.0)
        self.assertIsNone(nav._continue_pending_jump_retry(obs, anchor, w9, t_next))
        self.assertIsNone(nav._jump_retry)
        cd = nav.cooldown_until(platform_id="p7")
        self.assertIsNotNone(cd)
        self.assertTrue(5.0 <= cd - t_next <= 10.0 + 1e-6)
        self.assertAlmostEqual(nav._failed_transitions[key], t_next + cfg.failed_transition_cooldown_sec)
        joined = "\n".join(nav._events)
        self.assertIn("JUMP_RETRY_EXHAUSTED target=p7 attempts=1/3 sources=p8 reason=retry_jump_unavailable_from_landing", joined)
        self.assertIn("COOLDOWN platform=p7", joined)
        self.assertIn("TRANSITION_COOLDOWN p8->p7 [JUMP_UP] 180.00s reason=landed_off_target", joined)
        # 3) 封锁后同路线不再可达；不误伤 p8->p6；失败学习跨 reset 保留，到期后才可重新评估。
        nav.current_platform = p8
        self.assertIsNone(nav._available_transition(p7, wx_takeoff, t_next + 0.1))
        self.assertIsNotNone(nav._available_transition(p6, wx_takeoff, t_next + 0.1))
        nav.reset()
        self.assertIn(key, nav._failed_transitions)
        nav.current_platform = p8
        self.assertIsNone(nav._available_transition(p7, wx_takeoff, t_next + cfg.failed_transition_cooldown_sec - 0.1))
        after = nav._available_transition(p7, wx_takeoff, t_next + cfg.failed_transition_cooldown_sec + 0.1)
        self.assertIsNotNone(after)
        self.assertEqual(after[0], nv.JUMP_UP)

    def test_p8_to_p6_jump_failure_retries_twice_from_actual_landing_then_gives_up(self):
        md, by = self._real()
        cfg = nv.NavigatorConfig()
        p6, p8 = by["p6"], by["p8"]
        anchor = (683.0, 434.0)
        nav = nv.Navigator(md, learner=FakeLearner(100), config=cfg, rng=random.Random(55))
        nav.current_platform = p8
        nav._note_platform_visited(p8)
        nav._came_from_platform_id = "p9"
        nav.state = nv.PATROL
        nav.phase = "IDLE"
        wx = 70.0                                   # 实测日志 p8->p6 在 P8 左向起跳附近
        world = WorldPos(wx, p8.y_at(wx), "test")
        obs = lambda t: Observation(t, anchor, world, (), (), None, 1366.0)
        expected_sources = []
        # 第1次尝试由正常流程发起（模拟 IDLE 选中 p6）：_begin_transition 建立重试上下文。
        first_cmd = nav._begin_transition(obs(100.0), anchor, world, 100.0, p6, nv.JUMP_UP, None, reason="idle_timeout")
        self.assertIsNotNone(first_cmd)
        self.assertEqual((nav.state, nav.transition_kind, nav.target_platform.id), (nv.TRANSITION, nv.JUMP_UP, "p6"))
        ctx = nav._jump_retry
        self.assertEqual((ctx["target_id"], ctx["failures"], ctx["attempted_sources"]), ("p6", 0, ["p8"]))
        expected_sources.append(nav.current_platform.id)
        # 实际落回 P8（同源平台）：每次失败后都应 pending，而不是立即冷却/封锁。
        for failed in (1, 2):
            t = 100.0 + failed
            ret = nav._recover_landed_off_target(p6, world, t, "jump_landed_off_target")
            self.assertEqual(ret, (None, True))
            self.assertEqual(nav.current_platform.id, "p8")
            self.assertEqual((nav.state, nav.phase), (nv.PATROL, "ENTER"))
            self.assertIsNone(nav.cooldown_until(platform_id="p6"), f"失败{failed}次后仍应保留重试，不冷却目标")
            ctx = nav._jump_retry
            self.assertEqual((ctx["failures"], ctx["awaiting_retry"], ctx["active"]), (failed, True, True))
            joined = "\n".join(nav._events)
            self.assertIn(f"JUMP_RETRY_PENDING target=p6 failed_attempts={failed}/3 retries_left={3-failed}", joined)
            # 下一帧：基于当前实际落点平台 p8 自动再次发起同一目标 JUMP_UP。
            before_events = len(nav._events)
            cmd, release, fight = nav._update_patrol(obs(t + 0.05), anchor, world, t + 0.05)
            self.assertIsNotNone(cmd, f"失败{failed}次后应从落点自动重试")
            self.assertIsInstance(cmd, nv.NavCommand)
            self.assertTrue(release)
            self.assertIsNone(fight)
            self.assertEqual((nav.state, nav.transition_kind, nav.target_platform.id), (nv.TRANSITION, nv.JUMP_UP, "p6"))
            self.assertEqual(nav._jump_retry["attempted_sources"], ["p8"])
            retry_events = [e for e in nav._events[before_events:] if e.startswith("[nav] JUMP_RETRY target=p6 ")]
            self.assertEqual(len(retry_events), 1, nav._events)
            self.assertIn(f"attempt={failed+1}/3 from=p8 based_on_landing=p8", retry_events[0])
            expected_sources.append(nav.current_platform.id)
        # 第3次尝试仍失败 -> 次数耗尽：冷却目标 + 封锁实际尝试过的路线，之后才允许放弃。
        t3 = 103.0
        nav._recover_landed_off_target(p6, world, t3, "jump_landed_off_target")
        self.assertIsNone(nav._jump_retry)
        self.assertIsNotNone(nav.cooldown_until(platform_id="p6"))
        key = ("p8", "p6", nv.JUMP_UP)
        self.assertIn(key, nav._failed_transitions)
        joined = "\n".join(nav._events)
        self.assertEqual(joined.count("JUMP_RETRY_PENDING target=p6"), 2)
        self.assertEqual(joined.count("JUMP_RETRY_EXHAUSTED target=p6"), 1)
        self.assertEqual(joined.count("COOLDOWN platform=p6"), 1, "前两次失败不应提前冷却目标")
        self.assertIn("JUMP_RETRY_EXHAUSTED target=p6 attempts=3/3 sources=p8 reason=jump_landed_off_target", joined)
        self.assertIn("TRANSITION_COOLDOWN p8->p6 [JUMP_UP] 180.00s reason=landed_off_target", joined)
        # 第4次不会再自动发起；该路线在冷却内不可达。
        obs_next = obs(t3 + 0.05)
        nav.state = nv.PATROL
        nav.phase = "ENTER"
        self.assertIsNone(nav._available_transition(p6, wx, t3 + 0.1))
        # 普通 route 恢复可用前一直封锁；reset 不清失败学习。
        nav.reset()
        self.assertIn(key, nav._failed_transitions)
        self.assertEqual(nav._jump_retry, None)

    def test_false_landing_on_p7_detected_by_world_resync_rolls_back_and_retries_from_actual_p8(self):
        md, by = self._real()
        cfg = nv.NavigatorConfig()
        p7, p8 = by["p7"], by["p8"]
        nav = nv.Navigator(md, learner=FakeLearner(100), config=cfg, rng=random.Random(56))
        anchor = (683.0, 434.0)
        nav.current_platform = p8
        nav._note_platform_visited(p8)
        nav._came_from_platform_id = "p9"
        nav.state = nv.PATROL
        nav.phase = "IDLE"
        wx = 70.0
        world_p8 = WorldPos(wx, p8.y_at(wx), "test")       # 实际落回 p8（与最新日志 world≈69.44,158.28 同型）
        obs = Observation(120.0, anchor, world_p8, (), (), None, 1366.0)
        cmd = nav._begin_transition(obs, anchor, world_p8, 120.0, p7, nv.JUMP_UP, None, reason="idle_timeout")
        self.assertIsNotNone(cmd)
        ctx = nav._jump_retry
        self.assertEqual((ctx["target_id"], ctx["target_was_visited"], ctx["prev_came_from"]), ("p7", False, "p9"))
        # 模拟落地瞬间被 _landed_on(p7) 误判为成功：_finish_transition 暂记已到达 p7。
        nav._finish_transition(p7, "landed")
        self.assertEqual(nav.current_platform.id, "p7")
        self.assertEqual(nav._came_from_platform_id, "p8")
        self.assertIn("p7", nav._visited_platform_ids)
        self.assertTrue(nav._jump_retry["landed"])
        # 随后小地图世界坐标显示实际站在 p8：resync 必须撤销误记 p7、恢复原来源 p9，并记为一次跳跃失败待重试。
        t_check = 121.4
        corrected = nav._resync_actual_platform(world_p8, t_check)
        self.assertIsNotNone(corrected)
        self.assertEqual(corrected.id, "p8")
        self.assertEqual(nav.current_platform.id, "p8")
        self.assertEqual(nav._came_from_platform_id, "p9")
        self.assertNotIn("p7", nav._visited_platform_ids, "误判落地不得把 p7 留在已探索集合")
        self.assertNotIn("p7", nav._revisit_cd, "误判落地不得把 p7 当刚离开平台")
        self.assertNotIn("p7", nav._platform_cd)
        ctx = nav._jump_retry
        self.assertEqual((ctx["target_id"], ctx["failures"], ctx["awaiting_retry"], ctx["active"]), ("p7", 1, True, True))
        joined = "\n".join(nav._events)
        self.assertIn("PLATFORM_CORRECTED platform=p8 was=p7", joined)
        self.assertIn("reason=jump_landing_mismatch", joined)
        self.assertIn("JUMP_RETRY_PENDING target=p7 failed_attempts=1/3 retries_left=2", joined)
        # 下一帧在 PATROL 里自动从实际落点 p8 重跳同一目标 p7。
        res = nav._update_patrol(Observation(t_check + 0.05, anchor, world_p8, (), (), None, 1366.0), anchor, world_p8, t_check + 0.05)
        self.assertIsNotNone(res)
        retry_cmd, release, fight = res
        self.assertIsInstance(retry_cmd, nv.NavCommand)
        self.assertTrue(release)
        self.assertIsNone(fight)
        self.assertEqual((nav.state, nav.transition_kind, nav.target_platform.id), (nv.TRANSITION, nv.JUMP_UP, "p7"))
        self.assertTrue(any("JUMP_RETRY target=p7 attempt=2/3 from=p8 based_on_landing=p8" in e for e in nav._events), nav._events)
        self.assertEqual(nav._jump_retry["failures"], 1, "重试本身不额外增加失败次数，只有再次落地失败才增加")

    def test_stale_p8_while_actually_on_p9_is_auto_corrected_before_target_selection(self):
        md, by = self._real()
        cfg = nv.NavigatorConfig()
        nav = nv.Navigator(md, learner=FakeLearner(100), config=cfg, rng=random.Random(52))
        p8, p9 = by["p8"], by["p9"]
        nav.current_platform = p8
        nav._note_platform_visited(p8)
        nav._came_from_platform_id = "p9"
        nav.state = nv.PATROL
        nav.phase = "IDLE"
        # 内部仍认定 p8，但小地图世界脚底在 p9 中段：更新开头必须自动纠偏并松旧保持回 PATROL ENTER。
        wx = 60.0
        world = WorldPos(wx, p9.y_at(wx) + 0.5, "test")   # +0.5mm 模拟量化误差
        step = nav.update(Observation(60.0, (683.0, 434.0), world, (), (), None, 1366.0))
        self.assertEqual(nav.current_platform.id, "p9")
        self.assertEqual(nav._came_from_platform_id, "p8")
        self.assertEqual(nav._visited_platform_ids, {"p8", "p9"})
        self.assertTrue(step.release)
        self.assertIsNone(step.command)
        self.assertEqual((step.state, step.phase), (nv.PATROL, "ENTER"))
        self.assertTrue(any("PLATFORM_CORRECTED platform=p9 was=p8" in e for e in step.events), step.events)
        # 此时 p8 上方的怪世界归属仍是 p8，但当前已是 p9 -> 不会再把高处的怪误判为同平台 target。
        got = nv._monster_platform(md.platforms, wx, p8.y_at(wx), cfg)
        self.assertEqual(got.id, "p8")
        self.assertNotEqual(nav.current_platform.id, got.id)

    def test_crossing_curves_do_not_trigger_false_correction(self):
        md, by = self._real()
        cfg = nv.NavigatorConfig()
        nav = nv.Navigator(md, config=cfg, rng=random.Random(53))
        p7, p8 = by["p7"], by["p8"]
        nav.current_platform = p8
        nav._note_platform_visited(p8)
        nav._came_from_platform_id = "p9"
        # p8 与 p7 在 x≈63.5 高度几乎相同：站在 p8 交叉点附近时当前平台仍吻合，不得因另一条曲线更近而抖动切台。
        wx = 63.53
        world = WorldPos(wx, p8.y_at(wx), "test")
        self.assertTrue(nav._platform_matches_world(p8, world))
        self.assertIsNone(nav._resync_actual_platform(world, 70.0))
        self.assertEqual(nav.current_platform.id, "p8")
        self.assertEqual(nav._came_from_platform_id, "p9")


# =============================================================================
# 5. JUMP_UP：跑进起跳带不停顿顺势方向+跳，空中保持方向，y稳定落地结束
# =============================================================================
class JumpBody:
    """p1[0,400] y500 -> p2[430,900] y440（高60px，间隙30px <= 起跳带85px）。

    起跳后按抛物线上升/回落；t=0.6s 落到目标平台 y=440，之后脚底 y 稳定不动，水平仍可惯性前进。
    """

    def __init__(self, wx: float = 200.0, wy: float = 500.0, speed: float = 200.0):
        self.wx, self.wy, self.speed = float(wx), float(wy), float(speed)
        self.jumping = False
        self.landed = False
        self.jump_start_t = None
        self.takeoff_wx = None
        self.start_wy = float(wy)
        # 目标上层平台 p2 上的一只已确认怪：世界中心x=550、脚底y=440 -> 屏幕 cx=1033, cy=366（固定相机）
        self.monster = make_track(41, 1033.0, 366.0, 60.0, 60.0, now=0.0, age=5.0)

    def update(self, dt: float, rt, t: float) -> None:
        kind = rt.active.cmd.kind if rt.active is not None else None
        if kind == "JUMP_UP":
            if not self.jumping:
                self.jumping = True
                self.jump_start_t = rt.active.start
                self.takeoff_wx = self.wx
            e = t - self.jump_start_t
            if not self.landed and e >= 0.6:
                self.landed = True
            if self.landed:
                self.wy = 440.0
            else:
                self.wy = self.start_wy - 700.0 * e + 1000.0 * e * e
            if "right" in rt.held:                 # 空中保持方向
                self.wx += self.speed * dt
        elif self.landed:
            self.wy = 440.0
            if "right" in rt.held:
                self.wx += self.speed * dt
        else:
            self.wy = self.start_wy
            if "right" in rt.held and "up" not in rt.held:
                self.wx += self.speed * dt

    def observe(self, t: float, active_token) -> Observation:
        anchor = (self.wx + 483.0, self.wy - 66.0)
        return Observation(t, anchor, WorldPos(self.wx, self.wy, "test_world"), (self.monster,), (), active_token, 1366.0)


class JumpUpTests(unittest.TestCase):
    def test_running_jump_up_without_stopping_lands_and_finishes_by_stable_y(self):
        md = MapData((Platform("p1", 0.0, 400.0, 500.0), Platform("p2", 430.0, 900.0, 440.0)))
        nav = Navigator(md, learner=FakeLearner(100), rng=random.Random(303))
        body = JumpBody()
        sim = Sim(nav, body)
        step = None
        for _ in range(400):
            step = sim.tick()
            if step.state == nv.PATROL and step.phase == "ENTER" and nav.current_platform.id == "p2":
                break
        self.assertEqual(nav.current_platform.id, "p2", "\n".join(sim.log[-20:]))
        kinds = [c.kind for _t, c in sim.rt.commands]
        self.assertEqual(kinds, ["MOVE", "JUMP_UP"])
        jump_t, jump_cmd = [(t, c) for t, c in sim.rt.commands if c.kind == "JUMP_UP"][0]
        self.assertIn("right", jump_cmd.keys)
        self.assertIn("space", jump_cmd.keys)
        # 起跳时仍在跑：位于当前平台朝目标近边的起跳带 [35,85] 内，且脚未停
        self.assertGreaterEqual(body.takeoff_wx, 430.0 - 85.0 - 0.01)
        self.assertLess(body.takeoff_wx, 400.0)                  # 还没到悬崖边
        self.assertGreaterEqual(body.takeoff_wx, 430.0 - 85.0)
        # 取旧 MOVE 的 right up 与新 JUMP_UP 的 right/space down：同一仿真时刻无缝衔接，无停顿空档
        at = [e for e in sim.rt.events if abs(e.t - jump_t) < 1e-9]
        right_up = [e for e in at if e.key == "right" and not e.down]
        right_down = [e for e in at if e.key == "right" and e.down]
        space_down = [e for e in at if e.key == "space" and e.down]
        self.assertTrue(right_up and right_down and space_down, [(e.key, e.down, e.why) for e in at])
        self.assertEqual(right_up[0].why, "superseded")
        self.assertEqual(right_down[0].t, space_down[0].t)
        # 空中/落地后到松键前，方向键一直保持
        after = [e for e in sim.rt.events if e.t > jump_t + 1e-9 and e.token == jump_cmd.token and e.key == "right"]
        self.assertTrue(all(e.down for e in after[:-1]) if after else False)
        self.assertTrue(after and after[-1].down is False and after[-1].why == "nav_release")
        self.assertTrue(body.landed)
        self.assertAlmostEqual(body.wy, 440.0)
        self.assertEqual(sim.rt.held, set())
        self.assertTrue(any("JUMP_UP takeoff" in line for line in sim.log), "\n".join(sim.log))
        self.assertTrue(any("STATE TRANSITION[JUMP_UP] -> PATROL reason=landed on=p2" in line for line in sim.log), "\n".join(sim.log))


# =============================================================================
# 6. DROP_DOWN：在重叠区间最近点先松开左右键，再 Down+Jump，落地 y 稳定结束
# =============================================================================
class DropBody:
    """p_cur[0,600] y500 -> p_low[200,800] y560；重叠区间[200,600]，玩家从x=100向右跑到最近点x=200下跳。"""

    def __init__(self, wx: float = 100.0, wy: float = 500.0, speed: float = 150.0):
        self.wx, self.wy, self.speed = float(wx), float(wy), float(speed)
        self.drop_t0 = None
        self.start_wy = float(wy)

    def update(self, dt: float, rt, t: float) -> None:
        kind = rt.active.cmd.kind if rt.active is not None else None
        if self.drop_t0 is None and kind == "DROP_DOWN":
            self.drop_t0 = rt.active.start
        if self.drop_t0 is not None:
            e = t - self.drop_t0
            if e < 0.45:
                self.wy = self.start_wy + 60.0 * (e / 0.45)
            else:
                self.wy = 560.0
            return
        if "right" in rt.held and "up" not in rt.held:
            self.wx += self.speed * dt

    def observe(self, t: float, active_token) -> Observation:
        ax = self.wx + 483.0
        ay = self.wy - 66.0
        # 世界中心x=500、脚底y=560 的已确认怪：屏幕位置随相机/世界换算恒为 cx=ax+(500-wx)（初始 dx=400 圈内边界）
        m = make_track(21, ax + (500.0 - self.wx), (self.wy - 44.0) + (560.0 - self.wy) - 30.0, 60.0, 60.0,
                       now=t, age=5.0)
        return Observation(t, (ax, ay), WorldPos(self.wx, self.wy, "test_world"), (m,), (), active_token, 1366.0)


class DropDownTests(unittest.TestCase):
    def test_drop_at_nearest_overlap_point_releases_direction_then_down_jump(self):
        md = MapData((Platform("p_cur", 0.0, 600.0, 500.0), Platform("p_low", 200.0, 800.0, 560.0)))
        nav = Navigator(md, learner=FakeLearner(100), rng=random.Random(404))
        body = DropBody()
        sim = Sim(nav, body)
        step = None
        for _ in range(400):
            step = sim.tick()
            if step.state == nv.PATROL and step.phase == "ENTER" and nav.current_platform.id == "p_low":
                break
        self.assertEqual(nav.current_platform.id, "p_low", "\n".join(sim.log[-20:]))
        kinds = [c.kind for _t, c in sim.rt.commands]
        self.assertEqual(kinds, ["MOVE", "DROP_DOWN"])
        self.assertAlmostEqual(body.wx, 200.0, delta=6.5)       # 跑到重叠区间离自己最近的 x=200 才下跳
        self.assertAlmostEqual(body.wy, 560.0)
        # 先松开左右键（合成 nav_release up），之后经过中性停顿才发 Down+Jump
        right_up = [e for e in sim.rt.events if e.key == "right" and not e.down][-1]
        self.assertEqual(right_up.why, "nav_release")
        down_downs = [e for e in sim.rt.events if e.key == "down" and e.down]
        self.assertEqual(len(down_downs), 1)
        self.assertEqual(len([e for e in sim.rt.events if e.key == "down" and not e.down]), 1)
        self.assertGreaterEqual(down_downs[0].t - right_up.t, 0.06 - 1e-6)
        # Down 按住区间里叠加 Jump 点按
        t_down = down_downs[0].t
        t_up = [e for e in sim.rt.events if e.key == "down" and not e.down][0].t
        space = [(e.t, e.down) for e in sim.rt.events if e.key == "space"]
        self.assertEqual(len(space), 2)
        self.assertGreater(space[0][0], t_down)
        self.assertLess(space[1][0], t_up)
        # 没有任何方向键和 Down+Jump 同时按着（方向键已先松开）
        right_ups = [e for e in sim.rt.events if e.key == "right" and not e.down]
        right_downs = [e for e in sim.rt.events if e.key == "right" and e.down]
        self.assertTrue(right_ups and len(right_ups) == len(right_downs))
        self.assertEqual(sim.rt.held, set())
        self.assertTrue(any("DROP_DOWN release_dir_then_down+jump" in line for line in sim.log), "\n".join(sim.log))
        self.assertTrue(any("STATE TRANSITION[DROP_DOWN] -> PATROL reason=landed on=p_low" in line for line in sim.log), "\n".join(sim.log))


# =============================================================================
# 7. CLIMB_DOWN：按住 Down 滑下，离起点 0.15~0.55s（或接近目标高度）时 目标方向+Jump 中途脱离
# =============================================================================
class ClimbDownBody:
    """p_high[100,420] y300（当前）-> p_low[430,800] y500；绳 r1 x=425 top300 bottom500；不相交 -> 只能下绳。"""

    def __init__(self, wx: float = 200.0, wy: float = 300.0):
        self.wx, self.wy = float(wx), float(wy)
        self.rope_world_x = 425.0
        self.descent_t0 = None
        self.air_t0 = None
        self.detach_wy = None
        self.direction = None

    def update(self, dt: float, rt, t: float) -> None:
        kind = rt.active.cmd.kind if rt.active is not None else None
        if kind == "CLIMB_ALIGN":
            if "right" in rt.held:
                self.wx += 130.0 * dt
            elif "left" in rt.held:
                self.wx -= 130.0 * dt
        elif kind == "CLIMB_DOWN":
            if self.descent_t0 is None:
                self.descent_t0 = rt.active.start
            e = t - self.descent_t0
            self.wy = min(500.0, 300.0 + 350.0 * e)       # 沿绳下滑，世界 y 变大（向下）
            self.wx = self.wx
        elif kind == "CLIMB_DISMOUNT":
            if self.air_t0 is None:
                self.air_t0 = rt.active.start
                self.detach_wy = self.wy
                self.direction = DIR_RIGHT if "right" in rt.held else (DIR_LEFT if "left" in rt.held else None)
            e = t - self.air_t0
            self.wy = min(500.0, float(self.detach_wy) + 160.0 * e)   # 甩绳后继续下落，最后停在目标平台高度
            if self.direction == DIR_RIGHT:
                self.wx += 180.0 * dt if "right" in rt.held else 0.0

    def observe(self, t: float, active_token) -> Observation:
        ax = self.wx + 483.0
        ay = self.wy - 66.0
        feet = self.wy - 44.0
        # 目标下层平台上的怪：世界中心(600,500)
        m = make_track(31, ax + (600.0 - self.wx), feet + (500.0 - self.wy) - 30.0, 60.0, 60.0, now=t, age=5.0)
        rope_cx = ax + (self.rope_world_x - self.wx)
        return Observation(t, (ax, ay), WorldPos(self.wx, self.wy, "test_world"), (m,), (rope_box(rope_cx, 30.0),), active_token, 1366.0)


class ClimbDownTests(unittest.TestCase):
    def test_climb_down_slides_then_jumps_off_mid_rope_toward_target(self):
        cfg = synthetic_config(rope_coast_lead_sec=0.0)
        md = MapData((Platform("p_high", 100.0, 420.0, 300.0), Platform("p_low", 430.0, 800.0, 500.0)),
                     (Rope("r1", 425.0, 300.0, 500.0),))
        nav = Navigator(md, config=cfg, learner=FakeLearner(100), rng=random.Random(505))
        body = ClimbDownBody()
        sim = Sim(nav, body)
        step = None
        for _ in range(600):
            step = sim.tick()
            if step.state == nv.PATROL and step.phase == "ENTER" and nav.current_platform.id == "p_low":
                break
        self.assertEqual(nav.current_platform.id, "p_low", "\n".join(sim.log[-25:]))
        kinds = [c.kind for _t, c in sim.rt.commands]
        self.assertEqual(kinds, ["CLIMB_ALIGN", "CLIMB_DOWN", "CLIMB_DISMOUNT"])
        down_cmd = [(t, c) for t, c in sim.rt.commands if c.kind == "CLIMB_DOWN"][0]
        detach_cmd = [(t, c) for t, c in sim.rt.commands if c.kind == "CLIMB_DISMOUNT"][0]
        self.assertEqual(down_cmd[1].keys, ("down",))
        self.assertIn("right", detach_cmd[1].keys)
        self.assertIn("space", detach_cmd[1].keys)
        slid_for = detach_cmd[0] - down_cmd[0]
        self.assertGreaterEqual(slid_for, 0.15 - 1e-6)
        self.assertLessEqual(slid_for, 0.55 + 0.03)
        self.assertLess(body.detach_wy, 500.0, "在绳身中段/接近目标高度时就脱离，不是机械滑到最底层")
        # 脱离瞬间：先松 Down，再同时按 目标方向+跳
        at = [e for e in sim.rt.events if abs(e.t - detach_cmd[0]) < 1e-9]
        down_up = [e for e in at if e.key == "down" and not e.down]
        right_down = [e for e in at if e.key == "right" and e.down]
        space_down = [e for e in at if e.key == "space" and e.down]
        self.assertTrue(down_up and down_up[0].why == "nav_release", [(e.key, e.down, e.why) for e in at])
        self.assertTrue(right_down and space_down and right_down[0].t == space_down[0].t)
        self.assertAlmostEqual(body.wy, 500.0)
        self.assertGreaterEqual(body.wx, 430.0)
        self.assertEqual(sim.rt.held, set())
        self.assertTrue(any("CLIMB_DOWN_DETACH" in line for line in sim.log), "\n".join(sim.log))
        self.assertTrue(any("STATE TRANSITION[CLIMB_DOWN] -> PATROL reason=jump_off_landed on=p_low" in line for line in sim.log), "\n".join(sim.log))
        self.assertIsNone(nav.cooldown_until(rope_id="r1"))


# =============================================================================
# 8. 安全边界：不做 forced 盲跳；锚点丢失立即请求松键；换层中失锁放弃并冷却
# =============================================================================
class SafetyTests(unittest.TestCase):
    def test_no_forced_fallback_surface_and_no_eight_second_climb_timer(self):
        nav = Navigator(None, learner=FakeLearner(100), rng=random.Random(1))
        self.assertFalse(any(name.lower().startswith("forced") for name in dir(nav)))
        cfg = NavigatorConfig()
        # 到顶判定是 0.8s 持续上升 + 0.35s y 不再变小，不是旧的 8s 长按死定时；hold_max 仅是时间线安全上限。
        self.assertEqual(cfg.rope_top_min_elapsed_sec, 0.80)
        self.assertEqual(cfg.rope_top_no_improve_sec, 0.35)
        self.assertEqual(cfg.rope_stuck_sec, 0.30)
        self.assertEqual(cfg.rope_stuck_min_move_px, 2.0)
        self.assertEqual(cfg.rope_grab_still_fail_sec, 0.40)
        self.assertEqual(cfg.rope_grab_retries, 1)
        self.assertFalse(hasattr(cfg, "bubble_rx") or hasattr(cfg, "bubble_ry"))
        self.assertEqual((cfg.base_rx, cfg.base_ry, cfg.bubble_scales), (1600.0, 900.0, (1.0,)))                 # 当前固定单档大框
        # 实测单位换算与 *_px=屏幕 / *_mm=迷你地图 的分离命名；旧的歧义 mm 字段已移除。
        self.assertEqual((cfg.px_per_mm_x, cfg.px_per_mm_y), (15.73, 14.08))
        self.assertEqual((cfg.same_layer_y_tol_px, cfg.same_platform_y_tol_mm), (40.0, 2.84))
        self.assertEqual((cfg.rope_attach_tol_mm, cfg.rope_attach_x_margin_mm), (6.0, 1.53))
        self.assertEqual((cfg.platform_end_tol_mm, cfg.scan_stall_min_progress_mm, cfg.monster_platform_x_margin_mm),
                         (0.38, 0.13, 1.53))
        self.assertEqual((cfg.platform_land_y_tol_mm, cfg.platform_land_x_margin_mm), (1.70, 1.53))
        self.assertEqual((cfg.drop_point_tol_mm, cfg.climb_down_target_tol_mm), (0.38, 0.85))
        for old_name in ("same_platform_y_tol", "rope_attach_tol_px", "rope_attach_x_margin_px", "platform_land_y_tol_px",
                         "platform_land_x_margin_px", "drop_point_tol_px", "climb_down_target_tol_px"):
            self.assertFalse(hasattr(cfg, old_name), old_name)
        self.assertFalse(hasattr(cfg, "target_switch_cost_delta_px"))
        self.assertEqual((cfg.jump_max_height_px, cfg.jump_band_min_px, cfg.jump_band_max_px), (75.0, 35.0, 85.0))
        self.assertEqual((cfg.platform_cooldown_min_sec, cfg.platform_cooldown_max_sec), (5.0, 10.0))
        self.assertEqual((cfg.idle_wake_min_sec, cfg.idle_wake_max_sec), (0.0, 0.0))     # 原地等待已取消（字段仅兼容保留）
        self.assertEqual((cfg.idle_revisit_cooldown_sec, cfg.idle_revisit_penalty_mm, cfg.idle_prefer_unvisited), (25.0, 30.0, True))
        self.assertEqual(cfg.failed_transition_cooldown_sec, 180.0)
        self.assertEqual(cfg.jump_retry_count, 2)
        self.assertEqual(cfg.target_lock_grace_sec, 0.30)
        self.assertEqual(cfg.jump_reverse_pause_sec, 0.10)
        self.assertEqual(cfg.patrol_scan_edge_safety_mm, 5.0)
        self.assertEqual((cfg.rope_cooldown_min_sec, cfg.rope_cooldown_max_sec), (10.0, 15.0))
        self.assertEqual((cfg.rope_coarse_run_px, cfg.rope_tol_min_px, cfg.rope_tol_width_ratio, cfg.rope_tol_hard_factor),
                         (80.0, 8.0, 0.35, 1.2))
        self.assertEqual((cfg.rope_release_pause_sec, cfg.climb_down_slide_min_sec, cfg.climb_down_slide_max_sec), (0.08, 0.15, 0.55))

    def test_rope_tolerance_is_max_8px_or_width_times_035(self):
        cfg = NavigatorConfig()
        nav = Navigator(None, config=cfg)
        self.assertEqual(nav._rope_tolerance(10.0), 8.0)          # 10*0.35=3.5 -> 8
        self.assertEqual(nav._rope_tolerance(20.0), 8.0)          # 7 -> 8
        self.assertAlmostEqual(nav._rope_tolerance(40.0), 14.0)   # 14 > 8

    def test_anchor_lost_releases_hold_and_refreezes_until_relock(self):
        nav = Navigator(None, learner=FakeLearner(reach_x=50.0), rng=random.Random(8))
        feet = ANCHOR[1] + FEET_OFFSET
        world = WorldPos(1000.0, 500.0, "test")
        s1 = nav.update(Observation(0.0, ANCHOR, world, (_monster(1, +90.0, feet),), (), None))
        self.assertEqual(s1.fight.action, "approach")
        tok = s1.command.token
        # 下一帧名字牌丢失：立刻 release，不再输出任何战斗/移动意图
        s2 = nav.update(Observation(0.016, None, world, (_monster(1, +90.0, feet),), (), tok))
        self.assertTrue(s2.release)
        self.assertIsNone(s2.command)
        self.assertIsNone(s2.fight)
        # 仍失锁：不重复刷指令
        s3 = nav.update(Observation(0.032, None, world, (), (), None))
        self.assertFalse(s3.release)
        self.assertIsNone(s3.command)
        # 重新锁定：恢复决策并重新发一条新的持续保持
        s4 = nav.update(Observation(0.048, ANCHOR, world, (_monster(1, +90.0, feet),), (), None))
        self.assertEqual(s4.fight.action, "approach")
        self.assertIsNotNone(s4.command)
        self.assertGreater(s4.command.token, tok)

    def test_tracking_lost_mid_climb_aborts_releases_and_cools_rope(self):
        md = MapData((Platform("p_low", 0.0, 600.0, 500.0), Platform("p_high", 250.0, 650.0, 300.0)),
                     (Rope("r1", 300.0, 300.0, 500.0),))
        nav = Navigator(md, learner=FakeLearner(100), rng=random.Random(9))
        anchor = (683.0, 434.0)
        world = WorldPos(150.0, 500.0, "test")
        m = make_track(7, 783.0, 226.0, 60.0, 60.0, now=0.0, age=5.0)
        ropes = (rope_box(833.0, 30.0),)
        s1 = nav.update(Observation(0.0, anchor, world, (m,), ropes, None))
        self.assertEqual(s1.state, nv.TRANSITION)
        self.assertEqual(s1.transition_kind, nv.CLIMB_UP)
        self.assertIsNotNone(s1.command)
        self.assertEqual(s1.command.kind, "CLIMB_ALIGN")
        s2 = nav.update(Observation(0.016, None, None, (), (), s1.command.token))
        self.assertTrue(s2.release)
        self.assertIsNone(s2.command)
        self.assertEqual(s2.state, nv.PATROL)
        self.assertTrue(any("tracking_lost" in e for e in s2.events), s2.events)
        cd = nav.cooldown_until(rope_id="r1")
        self.assertTrue(10.0 <= cd - 0.016 <= 15.0 + 1e-6)

    def test_minimap_dot_missing_falls_back_to_local_patrol_then_restores_map(self):
        md = MapData((Platform("p1", 0.0, 400.0, 500.0),))
        nav = Navigator(md, learner=FakeLearner(50), rng=random.Random(10))
        feet = ANCHOR[1] + FEET_OFFSET
        world = WorldPos(200.0, 500.0, "minimap_yellow_dot")
        s1 = nav.update(Observation(0.0, ANCHOR, world, (), (), None))
        self.assertEqual(s1.state, nv.PATROL)
        self.assertEqual(nav.current_platform.id, "p1")
        # 新规则：p1 的左右临界点都在屏幕内 -> 已可直接完成扫描待机，不需要先发 MOVE。
        self.assertEqual(s1.phase, "IDLE")
        self.assertIsNone(s1.command)
        self.assertTrue(any("PATROL_SCAN_DONE platform=p1 reason=platform_ends_visible" in e for e in s1.events), s1.events)
        # 下一帧黄点丢失但名字牌锚点有效：不能静默冻结；松旧保持，切屏幕局部临时平台
        s2 = nav.update(Observation(0.016, ANCHOR, None, (), (), None))
        self.assertTrue(s2.release)
        self.assertIsNone(s2.command)
        self.assertTrue(any("WORLD_POS_LOST" in e for e in s2.events), s2.events)
        self.assertEqual(nav.current_platform.id, nv.TEMP_PLATFORM_ID)
        self.assertEqual(nav.current_platform.y, feet)
        # 黄点持续缺失：本地临时平台上照常扫描并持续按住方向，而不是原地待机
        s3 = nav.update(Observation(0.032, ANCHOR, None, (), (), None))
        self.assertEqual(s3.state, nv.PATROL)
        self.assertIsNotNone(s3.command)
        self.assertIn("right", s3.command.keys)
        s4 = nav.update(Observation(0.048, ANCHOR, None, (), s3.command.token))
        self.assertIsNone(s4.command)
        self.assertFalse(s4.release)
        self.assertFalse(any("WORLD_POS_LOST" in e for e in s4.events), "同一次丢失只打印一次")
        # 黄点恢复：松本地保持，重新绑定地图平台，下一帧继续地图巡逻
        s5 = nav.update(Observation(0.064, ANCHOR, world, (), (), s3.command.token))
        self.assertTrue(s5.release)
        self.assertIsNone(s5.command)
        self.assertEqual(s5.state, nv.PATROL)
        self.assertEqual(nav.current_platform.id, "p1")
        self.assertTrue(any("WORLD_POS_RESTORED" in e for e in s5.events), s5.events)
        s6 = nav.update(Observation(0.080, ANCHOR, world, (), (), None))
        self.assertEqual(nav.current_platform.id, "p1")
        # 恢复真实地图后左右端点都可见：直接 IDLE，无需再走遍平台。
        self.assertEqual(s6.phase, "IDLE")
        self.assertIsNone(s6.command)
        self.assertTrue(any("PATROL_SCAN_DONE platform=p1 reason=platform_ends_visible" in e for e in s6.events), s6.events)

    def test_minimap_dot_missing_during_approach_reissues_local_hold_and_keeps_fight(self):
        md = MapData((Platform("p1", 0.0, 400.0, 500.0),))
        nav = Navigator(md, learner=FakeLearner(50), rng=random.Random(11))
        feet = ANCHOR[1] + FEET_OFFSET
        world = WorldPos(200.0, 500.0, "minimap_yellow_dot")
        m = (_monster(1, +90.0, feet),)
        s1 = nav.update(Observation(0.0, ANCHOR, world, m, (), None))
        self.assertEqual(s1.fight.action, "approach")
        tok = s1.command.token
        s2 = nav.update(Observation(0.016, ANCHOR, None, m, (), tok))
        self.assertTrue(s2.release)
        self.assertIsNone(s2.command)
        self.assertEqual(s2.state, nv.FIGHT_ON_PLATFORM, "黄点丢失不应中断层内战斗")
        s3 = nav.update(Observation(0.032, ANCHOR, None, m, (), None))
        self.assertEqual(s3.state, nv.FIGHT_ON_PLATFORM)
        self.assertEqual(s3.fight.action, "approach")
        self.assertIsNotNone(s3.command)
        self.assertIn("right", s3.command.keys)
        self.assertGreater(s3.command.token, tok)

    def test_navigator_timeline_cancelled_through_real_executor_leaves_zero_keys(self):
        """不触碰真实键盘：真实 KeyboardTimelineExecutor + 假后端/假时钟，验证闭环松键走的是原安全执行器。"""
        import threading
        from keyboard_executor import KeyboardTimelineExecutor, PlaybackCancelledError

        class FakeBackend:
            def __init__(self):
                self.held: set[str] = set()
                self.history: list[tuple[str, bool]] = []

            def send(self, key: str, down: bool) -> None:
                self.history.append((key, down))
                if down:
                    self.held.add(key)
                else:
                    self.held.discard(key)

        class FakeClock:
            def __init__(self, ev):
                self.t = 0.0
                self.ev = ev

            def __call__(self):
                return self.t

            def sleep(self, dt):
                self.t += float(dt)
                if self.t >= 0.25:
                    self.ev.set()

        ev = threading.Event()
        backend = FakeBackend()
        clock = FakeClock(ev)
        ex = KeyboardTimelineExecutor(backend=backend, require_foreground=False, emergency_poll=lambda: False,
                                      clock_fn=clock, sleep_fn=clock.sleep, enable_timer_resolution=False)
        nav = Navigator(None, learner=FakeLearner(reach_x=50.0), rng=random.Random(8))
        feet = ANCHOR[1] + FEET_OFFSET
        step = nav.update(Observation(0.0, ANCHOR, WorldPos(1000.0, 500.0, "test"), (_monster(1, +90.0, feet),), (), None))
        cmd = step.command
        self.assertEqual(cmd.kind, "MOVE")
        with self.assertRaises(PlaybackCancelledError):
            ex.play(cmd.timeline, cancel_event=ev)
        self.assertEqual(ex.held_keys, ())
        self.assertEqual(ex.last_release_errors, ())
        self.assertEqual(backend.held, set())
        self.assertEqual(backend.history[0], ("right", True))
        self.assertEqual(backend.history[-1], ("right", False))
        self.assertLess(clock.t, 1.0)
        ex.close()
        self.assertEqual(backend.held, set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
