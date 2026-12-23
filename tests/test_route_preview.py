# -*- coding: utf-8 -*-
"""debug 路线示意核心：原始最高分怪 -> 世界坐标路线（步行沿坡面/上跳弧/下跳/绳/落地后步行）-> 屏幕投影与绘制。"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from navigator import (  # noqa: E402
    CLIMB_DOWN, CLIMB_UP, DROP_DOWN, Decision, INTENT_ATTACK, INTENT_MOVE, INTENT_PATROL, INTENT_TRANSITION,
    JUMP_UP, MapData, Navigator, NavigatorConfig, Observation, Platform, Rope, RoutePreview, RouteSegment,
    ScoreItem, TravelPlanner, WorldPos, build_route_preview, chosen_monster_item, highest_monster_item,
)
from navigator.route_preview import WALK  # noqa: E402


def cfg(**kw):
    base = dict(px_per_mm_x=1.0, px_per_mm_y=1.0, feet_offset_y_px=0.0)
    base.update(kw)
    return NavigatorConfig(**base)


def item(pid: str, wx: float, wy: float, *, score: float = 800.0, kind: str = "monster", dx: float = 0.0, dy: float = 0.0) -> ScoreItem:
    return ScoreItem(kind=kind, score=score, target_platform_id=pid, direction="right", dx_px=dx, dy_px=dy,
                     target_world_x=None if kind == "patrol" else wx, target_world_y=None if kind == "patrol" else wy)


class RoutePreviewTests(unittest.TestCase):
    def test_same_platform_walk_follows_actual_slope_polyline_from_player_to_monster_feet(self):
        p0 = Platform("p0", 0.0, 300.0, 100.0, points=((0.0, 100.0), (100.0, 80.0), (200.0, 110.0), (300.0, 100.0)))
        c = cfg(px_per_mm_x=2.0, px_per_mm_y=1.0, walk_cost_px_per_px=1.0)
        planner = TravelPlanner(MapData((p0,), (), None), c)
        world = WorldPos(120.0, float(p0.y_at(120.0)))
        twx = 250.0
        route = build_route_preview(planner, p0, world, item("p0", twx, float(p0.y_at(twx))), 0.0, c)
        self.assertIsNotNone(route)
        self.assertTrue(route.same_platform)
        self.assertEqual(route.hops, 0)
        self.assertEqual(len(route.segments), 1)
        seg = route.segments[0]
        self.assertEqual(seg.kind, WALK)
        self.assertEqual(seg.points[0], (120.0, float(p0.y_at(120.0))))
        self.assertEqual(seg.points[-1], (250.0, float(p0.y_at(250.0))))
        self.assertIn((200.0, 110.0), seg.points, "沿平台折线拐点，不是直线弦")
        self.assertGreater(seg.points[1][1], seg.points[0][1], "下坡段实际 y 增大（世界 y 向下为正）")
        self.assertAlmostEqual(route.total_cost_px, abs(twx - 120.0) * 2.0)

    def test_cross_platform_jump_route_walk_then_arc_then_destination_walk_cost_matches_utility(self):
        p0 = Platform("p0", 0.0, 300.0, 100.0)
        p1 = Platform("p1", 100.0, 200.0, 60.0)
        md = MapData((p0, p1), (), {("p0", "p1"): ({"kind": JUMP_UP, "direction": "right", "takeoff_ranges": ((120.0, 140.0),)},)})
        c = cfg(px_per_mm_x=1.05, px_per_mm_y=1.0)
        planner = TravelPlanner(md, c)
        route = build_route_preview(planner, p0, WorldPos(110.0, 100.0), item("p1", 160.0, 60.0, score=866.0), 0.0, c)
        self.assertIsNotNone(route)
        self.assertFalse(route.same_platform)
        self.assertEqual(route.hops, 1)
        self.assertEqual([s.kind for s in route.segments], [WALK, JUMP_UP, WALK])
        walk0, arc, walk1 = route.segments
        self.assertEqual(walk0.points, ((110.0, 100.0), (120.0, 100.0)))
        self.assertEqual(arc.src_id, "p0")
        self.assertEqual(arc.dst_id, "p1")
        self.assertEqual(arc.points[0], (120.0, 100.0))
        self.assertEqual(arc.points[-1], (120.0, 60.0), "planner 近似落点")
        self.assertLess(min(p[1] for p in arc.points), 60.0, "上跳示意弧向上拱起")
        self.assertEqual(walk1.points, ((120.0, 60.0), (160.0, 60.0)))
        # plan: 走10*1.05 + jump90 =100.5；落点x120→怪x160 步行 40*1.05 =42；总 142.5
        self.assertAlmostEqual(route.total_cost_px, 10.0 * 1.05 + 90.0 + 40.0 * 1.05)

    def test_drop_route_has_down_segment_and_post_landing_walk_and_total_includes_destination_walk(self):
        p0 = Platform("p0", 0.0, 300.0, 100.0)
        p1 = Platform("p1", 0.0, 300.0, 140.0)
        md = MapData((p0, p1), (), {("p0", "p1"): ({"kind": DROP_DOWN, "drop_ranges": ((100.0, 110.0),)},)})
        c = cfg()
        planner = TravelPlanner(md, c)
        route = build_route_preview(planner, p0, WorldPos(100.0, 100.0), item("p1", 150.0, 140.0), 0.0, c)
        self.assertEqual([s.kind for s in route.segments], [WALK, DROP_DOWN, WALK])
        down = route.segments[1]
        self.assertEqual(down.points, ((100.0, 100.0), (100.0, 140.0)))
        self.assertEqual(route.segments[2].points, ((100.0, 140.0), (150.0, 140.0)))
        self.assertAlmostEqual(route.total_cost_px, 80.0 + 50.0)

    def test_climb_route_walks_to_rope_draws_vertical_segment_on_rope_x_then_walks_to_monster(self):
        p0 = Platform("p0", 0.0, 300.0, 100.0)
        p1 = Platform("p1", 0.0, 300.0, 60.0)
        rope = Rope("r1", 150.0, 60.0, 100.0, attach_top_y=60.0, attach_bottom_y=100.0, low_platform_id="p0", high_platform_id="p1")
        md = MapData((p0, p1), (rope,), {("p0", "p1"): ({"kind": CLIMB_UP, "rope_ids": ("r1",)},)})
        c = cfg()
        planner = TravelPlanner(md, c)
        route = build_route_preview(planner, p0, WorldPos(120.0, 100.0), item("p1", 180.0, 60.0), 0.0, c)
        self.assertEqual([s.kind for s in route.segments], [WALK, CLIMB_UP, WALK])
        self.assertEqual(route.segments[0].points, ((120.0, 100.0), (150.0, 100.0)))
        self.assertEqual(route.segments[1].points, ((150.0, 100.0), (150.0, 60.0)))
        self.assertEqual(route.segments[2].points, ((150.0, 60.0), (180.0, 60.0)))
        self.assertAlmostEqual(route.total_cost_px, 30.0 + 120.0 + 30.0)
        # 反向 CLIMB_DOWN：从高台沿同一根绳竖线向下
        md2 = MapData((p0, p1), (rope,), {("p1", "p0"): ({"kind": CLIMB_DOWN, "rope_ids": ("r1",)},)})
        planner2 = TravelPlanner(md2, c)
        route2 = build_route_preview(planner2, p1, WorldPos(170.0, 60.0), item("p0", 130.0, 100.0), 0.0, c)
        self.assertEqual([s.kind for s in route2.segments], [WALK, CLIMB_DOWN, WALK])
        self.assertEqual(route2.segments[1].points, ((150.0, 60.0), (150.0, 100.0)))

    def test_highest_monster_item_uses_raw_scores_and_ignores_non_monster_or_no_world(self):
        items = (
            item("p0", 10.0, 10.0, score=100.0),
            item("p1", 20.0, 20.0, score=950.0),
            item("p0", 30.0, 30.0, score=9999.0, kind="patrol_platform"),
            ScoreItem(kind="monster_unreachable", score=float("-inf"), target_platform_id="p9"),
            ScoreItem(kind="monster", score=5000.0, target_platform_id="p2"),   # 无目标世界坐标（如无地图）不路由
        )
        best = highest_monster_item(items)
        self.assertIs(best, items[1])
        self.assertIsNone(highest_monster_item((items[3], items[4], items[2])))
        self.assertIsNone(build_route_preview(TravelPlanner(MapData(), cfg()), None, WorldPos(0, 0), best, 0.0, cfg()))


class DebugRouteProjectionTests(unittest.TestCase):
    def test_world_route_projects_to_client_screen_using_anchor_world_and_px_per_mm(self):
        import debug
        c = NavigatorConfig(px_per_mm_x=2.0, px_per_mm_y=3.0, feet_offset_y_px=22.0)
        route = RoutePreview("p1", 150.0, 60.0, 800.0, 100.0, 1, False, (
            RouteSegment(WALK, "p0", "p0", ((100.0, 100.0), (120.0, 100.0))),
            RouteSegment(JUMP_UP, "p0", "p1", ((120.0, 100.0), (150.0, 60.0))),
        ))
        projected = debug.project_route(route, (500.0, 400.0), WorldPos(100.0, 100.0), c)
        self.assertEqual(projected[0], ("WALK", ((500, 422), (540, 422))))
        self.assertEqual(projected[1], (JUMP_UP, ((540, 422), (600, 302))))

    def test_render_draws_walk_cyan_and_jump_orange_under_boxes_without_any_ids(self):
        import debug
        layer = debug.render_overlay_layer(220, 120, [], player_center=None, bars=(),
                                           route_screen=(("WALK", ((10, 20), (100, 20))),
                                                         ("JUMP_UP", ((100, 20), (180, 80)))),
                                           route_label=None)
        self.assertEqual(layer.shape, (120, 220, 4))
        # 青色 WALK：B≈255,G≈255,R≈0；橙色 JUMP：R≈255,G≈165,B≈0（BGRA）
        cyan = (layer[:, :, 0] > 200) & (layer[:, :, 1] > 200) & (layer[:, :, 2] < 40) & (layer[:, :, 3] > 180)
        orange = (layer[:, :, 2] > 200) & (layer[:, :, 1] > 110) & (layer[:, :, 1] < 210) & (layer[:, :, 0] < 40) & (layer[:, :, 3] > 180)
        self.assertGreater(int(cyan.sum()), 100)
        self.assertGreater(int(orange.sum()), 50)
        # 红色/洋红等其他颜色没有出现；路线层之外全透明
        self.assertEqual(int(layer[0, 0, 3]), 0)


class DebugActionHintTests(unittest.TestCase):
    def test_chosen_monster_follows_actual_preview_winner_not_raw_highest_score(self):
        right = ScoreItem(kind="monster", score=700.0, target_platform_id="p0", direction="right",
                          dx_px=60.0, dy_px=0.0, target_world_x=160.0, target_world_y=100.0)
        left_higher_raw = ScoreItem(kind="monster", score=999.0, target_platform_id="p0", direction="left",
                                    dx_px=-60.0, dy_px=0.0, target_world_x=40.0, target_world_y=100.0)
        other_platform = ScoreItem(kind="monster", score=1200.0, target_platform_id="p1", direction="left",
                                   dx_px=-40.0, dy_px=-40.0, target_world_x=60.0, target_world_y=60.0)
        explore = ScoreItem(kind="patrol_platform", score=900.0, target_platform_id="p1", direction="left",
                            target_world_x=60.0, target_world_y=60.0)
        scores = (right, left_higher_raw, other_platform, explore)
        # ATTACK / MOVE / TRANSITION 且胜者确为 monster：返回动作实际选中的那只（按平台、方向、最高分），不是原始最高分。
        for intent in (INTENT_ATTACK, INTENT_MOVE, INTENT_TRANSITION):
            dec = Decision(intent=intent, target_platform_id="p0", direction="right", score=700.0,
                           winner_kind="monster", scores=scores)
            self.assertIs(chosen_monster_item(dec), right, intent)
        held_left = Decision(intent=INTENT_MOVE, target_platform_id="p0", direction="left", score=800.0,
                             winner_kind="monster", scores=scores)
        self.assertIs(chosen_monster_item(held_left), left_higher_raw)
        # PATROL、探索空平台、不可达项或无决策：没有寻怪/攻击目标，不得误画高分怪路线。
        for intent, winner in ((INTENT_PATROL, "patrol"), (INTENT_TRANSITION, "patrol_platform"),
                               (INTENT_ATTACK, "patrol_platform"), (INTENT_MOVE, "monster_unreachable")):
            dec = Decision(intent=intent, target_platform_id="p1", direction="left", score=900.0,
                           winner_kind=winner, scores=scores)
            self.assertIsNone(chosen_monster_item(dec), (intent, winner))
        self.assertIsNone(chosen_monster_item(None))

    def test_real_preview_decision_attack_and_seek_both_resolve_to_the_visible_target(self):
        from hit_rate_grid import HitRateConfig, HitRateGrid
        from vision_core import Detection
        import random
        g = HitRateGrid(HitRateConfig(persist_path=None), load=False)
        g.record(60.0, 0.0, hit=True)
        p0 = Platform("p0", 0.0, 400.0, 100.0)
        c = NavigatorConfig(px_per_mm_x=1.0, px_per_mm_y=1.0, feet_offset_y_px=0.0,
                            decision_period_sec=0.20, attack_reward_px=1500.0, turn_penalty_px=0.0)
        nav = Navigator(MapData((p0,), (), None), grid=g, config=c, rng=random.Random(1))
        det = Detection("monster", 0.9, 530.0, 340.0, 590.0, 400.0)     # 脚底(560,400), dx=+60
        obs = Observation(now=0.0, anchor=(500.0, 400.0), world=WorldPos(100.0, 100.0), monsters=(det,))
        s_attack = nav.preview_update(obs)
        self.assertEqual(s_attack.decision.intent, INTENT_ATTACK)
        chosen_attack = chosen_monster_item(s_attack.decision)
        self.assertIsNotNone(chosen_attack)
        self.assertEqual((chosen_attack.target_platform_id, chosen_attack.direction, chosen_attack.score), ("p0", "right", s_attack.decision.score))
        # 同格后验降到0.5以下 -> 预览改为 MOVE_TO 靠近同一只高分怪：仍选中它，但语义是寻怪而不是当下攻击。
        g.record(60.0, 0.0, hit=False)
        g.record(60.0, 0.0, hit=False)
        s_move = nav.preview_update(Observation(now=0.20, anchor=(500.0, 400.0), world=WorldPos(100.0, 100.0), monsters=(det,)))
        self.assertEqual(s_move.decision.intent, INTENT_MOVE)
        chosen_move = chosen_monster_item(s_move.decision)
        self.assertIsNotNone(chosen_move)
        self.assertEqual((chosen_move.target_platform_id, chosen_move.direction), ("p0", "right"))
        self.assertLess(chosen_move.score, chosen_attack.score)

    def test_render_only_marks_actual_target_with_thick_green_and_keeps_all_score_labels(self):
        import debug
        from vision_core import Detection
        # 之前攻击距离框相关入口/常量已彻底移除。
        for name in ("_attack_range_rects", "_draw_attack_range", "ATTACK_RANGE_COLOR", "UNKNOWN_RANGE_COLOR"):
            self.assertFalse(hasattr(debug, name), name)
        dets = [Detection("monster", 0.9, 40.0, 60.0, 140.0, 160.0),
                Detection("monster", 0.9, 240.0, 60.0, 340.0, 160.0)]
        layer = debug.render_overlay_layer(520, 240, dets, monster_scores={0: 906.5, 1: 700.0},
                                           attack_hint=(0, 906.5))
        col = debug.ATTACK_HINT_COLOR
        green = (layer[:, :, 0] == col[0]) & (layer[:, :, 1] == col[1]) & (layer[:, :, 2] == col[2]) & (layer[:, :, 3] == col[3])
        target_region = green[40:190, 20:180]
        other_region = green[40:190, 220:380]
        self.assertGreater(int(target_region.sum()), 300, "目标怪应有粗亮绿高亮 + ATTACK NOW 文字")
        self.assertEqual(int(other_region.sum()), 0, "其它高分怪即使有score也不得出现攻击提示")
        self.assertEqual(debug.ATTACK_HINT_THICKNESS, 4)
        score_col = debug.MONSTER_SCORE_COLOR
        score_px = ((layer[:, :, 0] == score_col[0]) & (layer[:, :, 1] == score_col[1]) &
                    (layer[:, :, 2] == score_col[2]) & (layer[:, :, 3] == score_col[3]))
        self.assertGreater(int(score_px[40:190, 20:180].sum()), 10, "攻击目标仍保留原 score 标签")
        self.assertGreater(int(score_px[40:190, 220:380].sum()), 10, "所有可见怪仍有普通 score 标签")
        # 无攻击提示时不会出现任何亮绿高亮；只有攻击提示参数时生效。
        plain = debug.render_overlay_layer(520, 240, dets, monster_scores={0: 906.5, 1: 700.0})
        g2 = (plain[:, :, 0] == col[0]) & (plain[:, :, 1] == col[1]) & (plain[:, :, 2] == col[2]) & (plain[:, :, 3] == col[3])
        self.assertEqual(int(g2.sum()), 0)


class DebugMonsterScoreLabelTests(unittest.TestCase):
    def test_scores_match_each_current_thin_red_box_by_projected_foot_without_track_id(self):
        import debug
        from vision_core import Detection
        c = NavigatorConfig(px_per_mm_x=1.0, px_per_mm_y=1.0, feet_offset_y_px=0.0)
        anchor = (500.0, 400.0)
        world = WorldPos(100.0, 100.0)      # 屏幕脚底(sx,sy) -> 世界 = world + ((sx,sy)-anchor)
        dets = [
            Detection("monster", 0.9, 515.0, 340.0, 575.0, 400.0),   # 脚底(545,400) -> 世界(145,100)
            Detection("rope", 0.8, 10.0, 0.0, 20.0, 100.0),           # 绳永远不贴 score
            Detection("monster", 0.9, 610.0, 310.0, 670.0, 370.0),   # 脚底(640,370) -> 世界(240,70)
        ]
        items = (
            ScoreItem(kind="monster", score=906.5, target_platform_id="p0", target_world_x=145.0, target_world_y=100.0),
            ScoreItem(kind="monster", score=700.25, target_platform_id="p0", target_world_x=240.0, target_world_y=70.0),
            ScoreItem(kind="patrol_platform", score=9999.0, target_platform_id="p1", target_world_x=10.0, target_world_y=10.0),
        )
        mapping = debug._monster_score_map(dets, items, anchor, world, c)
        self.assertEqual(mapping, {0: 906.5, 2: 700.25})
        # 决策拍之间玩家/怪略动：当前锚点平移，目标世界脚底按当前 world/anchor 投影仍可匹配
        moved_anchor = (512.0, 400.0)
        mapping2 = debug._monster_score_map(dets, items, moved_anchor, world, c)
        self.assertEqual(mapping2, {0: 906.5, 2: 700.25}, "偏差约12px < 匹配容差")
        # 新出现、没有对应原始得分项的怪框不贴旧分数；离得远/无地图也不乱贴
        new_det = Detection("monster", 0.9, 810.0, 300.0, 870.0, 360.0)
        self.assertEqual(debug._monster_score_map([new_det], items, anchor, world, c), {})
        self.assertEqual(debug._monster_score_map(dets, items, anchor, None, c), {})
        # 一项只能匹配一个框：两只框重合时只有最近/靠前者得到该 score，不复制
        dup = [dets[0], Detection("monster", 0.9, 516.0, 340.0, 576.0, 400.0)]
        self.assertEqual(len(debug._monster_score_map(dup, (items[0],), anchor, world, c)), 1)

    def test_render_prints_score_label_on_each_thin_red_monster_box_only(self):
        import debug
        from vision_core import Detection
        dets = [Detection("monster", 0.9, 40.0, 60.0, 140.0, 160.0),    # idx0 有 score
                Detection("monster", 0.9, 240.0, 60.0, 340.0, 160.0),   # idx1 无 score（例如新出现）
                Detection("rope", 0.8, 400.0, 40.0, 420.0, 180.0)]
        layer = debug.render_overlay_layer(520, 240, dets, monster_scores={0: 906.5, 2: 700.0})
        # 只有 idx0 怪物周围出现浅黄白 score 文本；idx1 上方区域不应有该颜色文字；绳即使 map 有值也不标
        col = debug.MONSTER_SCORE_COLOR
        mask = (layer[:, :, 0] == col[0]) & (layer[:, :, 1] == col[1]) & (layer[:, :, 2] == col[2]) & (layer[:, :, 3] == col[3])
        self.assertGreater(int(mask[:, 0:170].sum()), 10, "idx0 细红框上应有 score 文本")
        self.assertEqual(int(mask[:, 200:470].sum()), 0, "无 score 的怪/绳不显示任何分数")
        # 仍然是细红框 MONSTER_THIN_THICKNESS，不再画粗框目标高亮
        red = (layer[:, :, 0] == debug.MONSTER_COLOR[0]) & (layer[:, :, 1] == debug.MONSTER_COLOR[1]) & (layer[:, :, 2] == debug.MONSTER_COLOR[2])
        self.assertGreater(int(red.sum()), 100)
        self.assertEqual(debug.MONSTER_THIN_THICKNESS, 1)


class DebugPlatformLabelTests(unittest.TestCase):
    def test_visible_platform_centers_follow_world_projection_and_skip_offscreen(self):
        import debug
        from navigator import TEMP_PLATFORM_ID
        c = NavigatorConfig(px_per_mm_x=2.0, px_per_mm_y=2.0, feet_offset_y_px=22.0)
        p0 = Platform("p0", 0.0, 300.0, 100.0)          # 屏幕 x: 300..900，可见部分中点600
        p1 = Platform("p1", 100.0, 150.0, 70.0)          # 屏幕 y=422-60=362，x:500..600 中点550
        off = Platform("p9", 0.0, 50.0, 10.0)            # 屏幕 y=422-180=242? x=300..400 可见; 换成很远 y 验证屏外
        far = Platform("far", 0.0, 300.0, -300.0)        # 屏幕 y=422-800=-378 屏外
        temp = Platform(TEMP_PLATFORM_ID, 0.0, 1000.0, 100.0)
        centers = debug._visible_platform_centers((p0, p1, far, temp), c, (500.0, 400.0), WorldPos(100.0, 100.0), 1000, 768)
        got = {pid: (round(sx, 1), round(sy, 1)) for pid, sx, sy in centers}
        self.assertEqual(got["p0"], (600.0, 422.0))
        self.assertEqual(got["p1"], (550.0, 362.0))
        self.assertIn(TEMP_PLATFORM_ID, got)
        self.assertNotIn("far", got)
        self.assertEqual(debug._format_platform_label("p3"), "PLATFORM ID #3")
        self.assertEqual(debug._format_platform_label("rope_x"), "PLATFORM ID #rope_x")

    def test_draw_platform_labels_pastes_opaque_black_panel_with_white_text_near_platform_center(self):
        import debug
        from navigator import Navigator, MapData
        from hit_rate_grid import HitRateConfig, HitRateGrid
        c = NavigatorConfig(px_per_mm_x=2.0, px_per_mm_y=2.0, feet_offset_y_px=0.0)
        p0 = Platform("p0", 100.0, 300.0, 100.0)         # anchor(500,400), world(100,100): sx=500..900, sy=400
        nav = Navigator(MapData((p0,), (), None), grid=HitRateGrid(HitRateConfig(persist_path=None), load=False), config=c)
        layer = debug.render_overlay_layer(1000, 600, [])
        debug._draw_platform_labels(layer, nav, (500.0, 400.0), WorldPos(100.0, 100.0))
        ys, xs = np.nonzero(layer[:, :, 3] > 0)
        self.assertGreater(len(xs), 50, "黑底实心标签必须被绘制出来（不再消失）")
        # 标签位于可见平台 x[500..900] 的可见中点 ~700、y=400 附近，不是顶部 HUD
        self.assertAlmostEqual(float(xs.mean()), 700.0, delta=8.0)
        self.assertAlmostEqual(float(ys.mean()), 400.0, delta=4.0)
        opaque_black = (layer[:, :, 3] == 255) & (layer[:, :, 0] == 0) & (layer[:, :, 1] == 0) & (layer[:, :, 2] == 0)
        white_text = (layer[:, :, 3] == 255) & (layer[:, :, 0] > 180) & (layer[:, :, 1] > 180) & (layer[:, :, 2] > 180)
        self.assertGreater(int(opaque_black.sum()), 50)
        self.assertGreater(int(white_text.sum()), 10, "白字存在")
        # 顶部外围仍透明（没有顶部信息框）
        self.assertEqual(int(layer[:200, :, 3].sum()), 0)
        # 空地图/无锚点时什么都不画
        empty = Navigator(MapData(), grid=HitRateGrid(HitRateConfig(persist_path=None), load=False), config=c)
        layer2 = debug.render_overlay_layer(1000, 600, [])
        debug._draw_platform_labels(layer2, empty, (500.0, 400.0), WorldPos(100.0, 100.0))
        self.assertEqual(int(layer2[:, :, 3].sum()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
