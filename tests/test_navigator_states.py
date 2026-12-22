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
        # 进入射程：出招 + 请求松开方向键
        m_near = (_monster(11, -40.0, feet),)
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
        s2 = nav.update(self._obs(0.016, ()))
        self.assertEqual(s2.state, nv.PATROL)
        self.assertIsNone(s2.fight)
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
        # 低台 P4 抬头看 P2 的怪：高差 20.55mm 超过跳跃上限，只能抓上方绳 r0，不能误挂到别层。
        nav.current_platform = by["p4"]
        avail = nav._available_transition(by["p2"], 21.5, 1.0, require_rope_bubble=True, world=WorldPos(21.5, 135.38, "test"))
        self.assertIsNotNone(avail)
        self.assertEqual(avail[0], nv.CLIMB_UP)
        self.assertEqual(avail[1].id, "r0")
        # 低台 P9 抬头看 P8：靠左走 r1、靠右走 r2；两根绳都只连 p9(低)->p8(高)。
        nav.current_platform = by["p9"]
        for wx, expected_rope in ((43.58, "r1"), (60.0, "r1"), (90.56, "r2"), (80.0, "r2")):
            avail = nav._available_transition(by["p8"], wx, 1.0, require_rope_bubble=True, world=WorldPos(wx, 179.58, "test"))
            self.assertIsNotNone(avail, wx)
            self.assertEqual((avail[0], avail[1].id), (nv.CLIMB_UP, expected_rope), wx)

    def test_real_map_rope_route_vs_near_platform_jump(self):
        md = self._real_map()
        cfg = nv.NavigatorConfig()
        anchor = (683.0, 434.0)
        feet = anchor[1] + cfg.feet_offset_y_px
        by = {p.id: p for p in md.platforms}
        # P4 的怪在 P2（高差 20.55mm*14.08=289.3px > 75px 跳跃上限）-> 走 r0 上爬，而不是起跳。
        w4 = WorldPos(21.5, 135.38, "test")
        track_p2 = self._track_mm(cfg, 1, anchor, feet, 0.0, by["p2"].y - w4.y)
        nav = Navigator(md, learner=FakeLearner(1000), config=cfg, rng=random.Random(22))
        step = nav.update(Observation(0.0, anchor, w4, (track_p2,), (), None, 1366.0))
        self.assertEqual(nav.current_platform.id, "p4")
        self.assertEqual((step.state, step.transition_kind, step.target_platform_id), (nv.TRANSITION, nv.CLIMB_UP, "p2"))
        self.assertTrue(any("TARGET #1 route=r0" in e for e in step.events), step.events)
        self.assertTrue(any("rope=r0" in e for e in step.events), step.events)
        # P9 抬头看 P8（高差 21mm*14.08=295.7px）：站中段就近抓 r1，站到右侧绳下就换 r2。
        for tid, (wx, expected_rope) in enumerate(((60.0, "r1"), (90.56, "r2")), start=2):
            w9 = WorldPos(wx, 179.58, "test")
            track_p8 = self._track_mm(cfg, tid, anchor, feet, 0.0, by["p8"].y - w9.y)
            nav9 = Navigator(md, learner=FakeLearner(1000), config=cfg, rng=random.Random(23))
            step9 = nav9.update(Observation(0.0, anchor, w9, (track_p8,), (), None, 1366.0))
            self.assertEqual(nav9.current_platform.id, "p9")
            self.assertEqual((step9.state, step9.transition_kind, step9.target_platform_id), (nv.TRANSITION, nv.CLIMB_UP, "p8"), wx)
            self.assertTrue(any(f"TARGET #{tid} route={expected_rope}" in e for e in step9.events), step9.events)
            self.assertTrue(any(f"rope={expected_rope}" in e for e in step9.events), step9.events)
        # 同一个 P4，怪在近处小平台 P5（高差仅 1.74mm*14.08=24.5px <= 75px）-> 直接 JUMP_UP，不需要绳子。
        w4j = WorldPos(82.0, 135.38, "test")
        track_p5 = self._track_mm(cfg, 4, anchor, feet, 0.0, by["p5"].y - w4j.y)
        nav_j = Navigator(md, learner=FakeLearner(1000), config=cfg, rng=random.Random(24))
        step_j = nav_j.update(Observation(0.0, anchor, w4j, (track_p5,), (), None, 1366.0))
        self.assertEqual(nav_j.current_platform.id, "p4")
        self.assertEqual((step_j.state, step_j.transition_kind, step_j.target_platform_id), (nv.TRANSITION, nv.JUMP_UP, "p5"))
        self.assertTrue(any("TARGET #4 route=jump" in e for e in step_j.events), step_j.events)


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
    def test_scan_both_ends_once_then_idle_without_oscillation(self):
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
        self.assertEqual([c.keys for _t, c in moves], [("right",), ("left",)], "先朝未走完的一端，再折返扫另一端各一次")
        self.assertTrue(any("PATROL_SCAN_DONE" in e for e in step.events))
        self.assertEqual(sim.rt.held, set(), "扫完一遍松方向键原地待机")
        idle_t = sim.rt.t
        n_cmds = len(sim.rt.commands)
        delay = nav._idle_delay
        self.assertGreaterEqual(delay, 15.0)
        self.assertLessEqual(delay, 30.0)
        # 待机期间 10s：一个键都不发、不机械来回
        sim.run(int(10.0 / sim.dt))
        self.assertEqual(len(sim.rt.commands), n_cmds)
        self.assertEqual(sim.rt.held, set())
        self.assertEqual(nav.phase, "IDLE")
        # 超过随机超时：没有相邻平台 -> 继续原地待机（重新抽样），不来回晃
        sim.run(int((delay + 2.0) / sim.dt))
        self.assertEqual(nav.phase, "IDLE")
        self.assertEqual(len(sim.rt.commands), n_cmds)
        self.assertEqual(sim.rt.held, set())
        self.assertTrue(any("IDLE_KEEP" in line for line in sim.log), "\n".join(sim.log[-10:]))
        self.assertGreaterEqual(nav._idle_delay, 15.0)
        self.assertLessEqual(nav._idle_delay, 30.0)

    def test_scan_stalled_at_both_directions_falls_to_idle_without_endless_push(self):
        # 无地图临时平台/未知墙：按住方向却不动 -> 每端 0.8s 判到头/受阻，两端都走不了 -> 原地待机，不无限顶墙
        md = MapData((Platform("p1", 0.0, 400.0, 500.0),))
        nav = Navigator(md, learner=FakeLearner(100), rng=random.Random(103))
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

    def test_patrol_stops_direction_when_viewport_reaches_that_side_edge(self):
        # 巡逻寻敌：平台还很宽(x2=800)，但向右走到屏幕右侧边缘带(ax>=1366-420=946，卷轴已到最右)就结束向右，立即改扫左。
        md = MapData((Platform("wide", 0.0, 800.0, 500.0),))
        nav = Navigator(md, learner=FakeLearner(100), rng=random.Random(105))
        body = GroundBody(400.0, 500.0, speed=200.0)      # anchor ax = wx + 483
        sim = Sim(nav, body)
        step = None
        for _ in range(30):
            step = sim.tick()
            if any("PATROL_VIEWPORT_EDGE dir=RIGHT" in e for e in step.events):
                break
        self.assertTrue(any("PATROL_VIEWPORT_EDGE dir=RIGHT" in e for e in step.events), "\n".join(sim.log))
        self.assertGreaterEqual(body.wx + 483.0, 1366.0 - 420.0 - 1e-6)
        self.assertLess(body.wx, 470.0)
        self.assertLess(body.wx, 800.0 - 6.0, "远未走到平台右端，是卷轴边缘规则让其停止向右")
        self.assertEqual([c.keys for _t, c in sim.rt.commands], [("right",), ("left",)], "右方向扫完立刻掉头扫左，不继续向右硬走")
        self.assertNotIn("PATROL_SCAN_STALL", "\n".join(sim.log))

    def test_narrow_platform_still_scans_instead_of_single_point_idle(self):
        # 实测小地图平台可能只有7px宽；到端容差6px若不给宽度封顶，两端会被同时判为已走完 -> 永远IDLE不动。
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
        self.assertEqual(directions, [("right",), ("left",)], "\n".join(sim.log))
        self.assertFalse(any("platform_single_point" in line for line in sim.log), "\n".join(sim.log))
        self.assertTrue(any("reason=both_ends_visited" in line for line in sim.log), "\n".join(sim.log))
        self.assertLess(sim.rt.t, 1.0)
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

    def test_idle_timeout_after_random_15_to_30s_picks_adjacent_platform(self):
        md = MapData((Platform("p1", 0.0, 400.0, 500.0), Platform("p2", 430.0, 900.0, 440.0)))
        nav = Navigator(md, learner=FakeLearner(100), rng=random.Random(202))
        body = GroundBody(200.0, 500.0)
        sim = Sim(nav, body)
        idle_at = None
        step = None
        for _ in range(4000):
            step = sim.tick()
            if idle_at is None and step.phase == "IDLE":
                idle_at = sim.rt.t
            if step.state == nv.TRANSITION:
                break
        self.assertIsNotNone(idle_at)
        self.assertEqual(step.state, nv.TRANSITION)
        self.assertEqual(step.target_platform_id, "p2")
        self.assertEqual(step.transition_kind, nv.JUMP_UP)
        self.assertTrue(any("IDLE_WAKE" in e for e in step.events), step.events)
        waited = sim.rt.t - idle_at
        self.assertGreaterEqual(waited, 15.0 - 0.05)
        self.assertLessEqual(waited, 30.0 + 0.10)
        self.assertTrue(any("COOLDOWN platform=p1" in line for line in sim.log), "\n".join(sim.log[-10:]))
        sim.rt.shutdown()
        self.assertEqual(sim.rt.held, set())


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
        self.assertEqual((cfg.idle_wake_min_sec, cfg.idle_wake_max_sec), (15.0, 30.0))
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
        self.assertEqual(s1.command.kind, "MOVE")
        self.assertEqual(nav.current_platform.id, "p1")
        # 下一帧黄点丢失但名字牌锚点有效：不能静默冻结；松旧保持，切屏幕局部临时平台
        s2 = nav.update(Observation(0.016, ANCHOR, None, (), (), s1.command.token))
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
        self.assertIsNotNone(s6.command)
        self.assertIn(s6.command.keys[0], ("left", "right"))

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
