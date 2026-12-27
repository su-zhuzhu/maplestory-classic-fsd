# -*- coding: utf-8 -*-
"""debug 路线示意核心：原始最高分怪 -> 世界坐标路线（步行沿坡面/上跳弧/下跳/绳/落地后步行）-> 屏幕投影与绘制。"""
from __future__ import annotations

import math
import random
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
        from vision import Detection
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
        # 同格继续失败并达到可靠样本数(8次)后仍是低后验坏格 -> 预览改为 MOVE_TO 靠近同一只高分怪：仍选中它，但语义是寻怪而不是当下攻击。
        for _ in range(7):
            g.record(60.0, 0.0, hit=False)       # 累计 1中/8按：reliable=True, mean=2/10=0.2 < 0.5
        self.assertTrue(g.estimate(60.0, 0.0).reliable)
        s_move = nav.preview_update(Observation(now=0.20, anchor=(500.0, 400.0), world=WorldPos(100.0, 100.0), monsters=(det,)))
        self.assertEqual(s_move.decision.intent, INTENT_MOVE)
        chosen_move = chosen_monster_item(s_move.decision)
        self.assertIsNotNone(chosen_move)
        self.assertEqual((chosen_move.target_platform_id, chosen_move.direction), ("p0", "right"))
        self.assertLess(chosen_move.score, chosen_attack.score)

    def test_render_uses_supervision_for_border_only_attack_hint_and_score_confidence_labels(self):
        import debug
        import supervision as sv
        from unittest import mock
        from vision import Detection
        # 之前攻击距离框相关入口/常量已彻底移除。
        for name in ("_attack_range_rects", "_draw_attack_range", "ATTACK_RANGE_COLOR", "UNKNOWN_RANGE_COLOR"):
            self.assertFalse(hasattr(debug, name), name)
        self.assertIsInstance(debug.MONSTER_BOX_ANNOTATOR, sv.RoundBoxAnnotator)
        self.assertIsInstance(debug.ATTACK_BOX_ANNOTATOR, sv.RoundBoxAnnotator)
        self.assertIsInstance(debug.MONSTER_LABEL_ANNOTATOR, sv.LabelAnnotator)
        self.assertEqual(debug.ATTACK_HINT_THICKNESS, 4)
        dets = [Detection("monster", 0.93, 40.0, 80.0, 140.0, 180.0),
                Detection("monster", 0.87, 240.0, 80.0, 340.0, 180.0)]
        score_labels_seen, scenes_seen = [], []
        orig_score = debug.MONSTER_LABEL_ANNOTATOR.annotate

        def spy_score(*args, **kwargs):
            score_labels_seen.append(list(kwargs.get("labels") or []))
            scenes_seen.append(kwargs.get("scene"))
            return orig_score(*args, **kwargs)

        with mock.patch.object(debug.MONSTER_LABEL_ANNOTATOR, "annotate", side_effect=spy_score):
            layer = debug.render_overlay_layer(520, 240, dets, monster_scores={0: 906.5, 1: 700.0},
                                               attack_hint=(0, 906.5))
        # 直接绘制在返回的透明 BGRA 图层上，不再创建临时 BGR 画布或整帧复制/diff 写回。
        self.assertIs(scenes_seen[0], layer)
        # 所有有分数的怪（包括 ATTACK 目标）统一显示“置信度 · 分数”；不显示 "score="，也没有额外 ATTACK 标签。
        self.assertEqual(score_labels_seen, [["0.93 · 906.5", "0.87 · 700.0"]])
        for name in ("ATTACK_LABEL_ANNOTATOR_ABOVE", "ATTACK_LABEL_ANNOTATOR_BELOW", "ATTACK_LABEL_TEXT_COLOR"):
            self.assertFalse(hasattr(debug, name), name)
        # 亮绿色只用于目标怪的粗边框；标签所在区域（框上方）不能出现任何绿色文字/标签底色。
        col = debug.ATTACK_HINT_BGR
        green = (layer[:, :, 0] == col[0]) & (layer[:, :, 1] == col[1]) & (layer[:, :, 2] == col[2]) & (layer[:, :, 3] == 255)
        self.assertGreater(int(green[78:190, 20:180].sum()), 300, "目标怪应有 supervision 绿色粗圆角框")
        self.assertEqual(int(green[:78, :].sum()), 0, "ATTACK 只变边框，不应有任何额外绿色文字/标签")
        self.assertEqual(int(green[:, 220:380].sum()), 0, "其它高分怪没有攻击提示")
        # 目标怪标签仍是普通珊瑚红底（内容为置信度 · 分数），没有变成绿色行动标签。
        coral = debug.MONSTER_BGR
        coral_px = (layer[:, :, 0] == coral[0]) & (layer[:, :, 1] == coral[1]) & (layer[:, :, 2] == coral[2]) & (layer[:, :, 3] == 255)
        self.assertGreater(int(coral_px[58:78, 35:150].sum()), 100, "目标怪仍保留普通数字+置信度标签")
        self.assertGreater(int(coral_px[58:78, 235:350].sum()), 100, "普通怪显示数字+置信度标签")
        # 无攻击提示时不会出现任何亮绿色；普通怪仍是 supervision 圆角框。
        plain = debug.render_overlay_layer(520, 240, dets, monster_scores={0: 906.5, 1: 700.0})
        g2 = (plain[:, :, 0] == col[0]) & (plain[:, :, 1] == col[1]) & (plain[:, :, 2] == col[2]) & (plain[:, :, 3] == 255)
        self.assertEqual(int(g2.sum()), 0)
        self.assertGreater(int(coral_px.sum()), 500)
        self.assertEqual(set(int(v) for v in np.unique(plain[:, :, 3])), {0, 255}, "supervision 直接绘制后所有落笔像素必须完全不透明")


class DebugPatrolRouteTests(unittest.TestCase):
    def test_local_patrol_builder_follows_platform_surface_to_edge_margin_and_arrow_adds_ink(self):
        import debug
        from navigator import build_patrol_route_preview
        c = cfg(patrol_edge_margin_mm=20.0)
        p0 = Platform("p0", 0.0, 400.0, 100.0)
        planner = TravelPlanner(MapData((p0,), (), None), c)
        # P0 x=0..400；右巡到 x=380，左巡到 x=20，路径点沿平台真实 y。
        r_right = build_patrol_route_preview(planner, p0, WorldPos(100.0, 100.0), "right", c)
        r_left = build_patrol_route_preview(planner, p0, WorldPos(100.0, 100.0), "left", c)
        self.assertEqual((r_right.target_platform_id, r_right.target_world_x, r_right.hops), ("p0", 380.0, 0))
        self.assertEqual((r_left.target_platform_id, r_left.target_world_x, r_left.hops), ("p0", 20.0, 0))
        self.assertEqual(r_right.segments[0].kind, WALK)
        self.assertEqual(r_right.segments[0].points[0], (100.0, 100.0))
        self.assertEqual(r_right.segments[0].points[-1], (380.0, 100.0))
        # 到右边时即使旧 direction=right，也按执行器同帧反向规则改画向左折返点。
        bounced = build_patrol_route_preview(planner, p0, WorldPos(395.0, 100.0), "right", c)
        self.assertEqual(bounced.target_world_x, 20.0)
        plain = debug.render_overlay_layer(320, 120, [], route_screen=(("WALK", ((40, 60), (280, 60))),), route_arrow=False)
        arrow = debug.render_overlay_layer(320, 120, [], route_screen=(("WALK", ((40, 60), (280, 60))),), route_arrow=True)
        self.assertGreater(int((arrow[:, :, 3] > 0).sum()), int((plain[:, :, 3] > 0).sum()) + 20, "PATROL 箭头必须在终点明显可见")

    def test_standalone_debug_patrol_into_preview_routes_use_patrol_labels_not_seek(self):
        # 独立 debug 的 preview_update 仍为无状态原始预览；最终路线选择复用 chosen_patrol_item/build_patrol_route_preview。
        from navigator import chosen_patrol_item
        from navigator.route_preview import RoutePreview, RouteSegment
        p8 = Platform("p8", 98.8, 101.58, 139.57)
        p11 = Platform("p11", 63.53, 108.67, 150.19)
        c = cfg(px_per_mm_x=1.0, px_per_mm_y=1.0)
        planner = TravelPlanner(MapData((p8, p11), (), {("p8", "p11"): ({"kind": DROP_DOWN, "drop_ranges": ((98.8, 101.58),)},)}), c)
        it = ScoreItem(kind="patrol_platform", score=300.0, target_platform_id="p11", direction="right", walk_cost=80.0)
        dec = Decision(intent=INTENT_TRANSITION, target_platform_id="p11", direction="right", score=300.0,
                       winner_kind="patrol_platform", scores=(it,))
        chosen = chosen_patrol_item(dec)
        self.assertIs(chosen, it)
        route = build_route_preview(planner, p8, WorldPos(100.0, 139.57), chosen, 0.0, c)
        self.assertIsNotNone(route)
        self.assertEqual((route.target_platform_id, route.hops), ("p11", 1))
        self.assertTrue(any(seg.kind == DROP_DOWN for seg in route.segments))
        self.assertEqual(route.target_score, 300.0)


class DebugMonsterScoreLabelTests(unittest.TestCase):
    def test_monster_label_is_exactly_confidence_utility_and_attack_range_three_numbers(self):
        import debug
        from unittest import mock
        from vision import Detection
        dets = [Detection("monster", 0.93, 40.0, 80.0, 140.0, 180.0),
                Detection("monster", None, 240.0, 80.0, 340.0, 180.0)]
        seen = []
        orig = debug.MONSTER_LABEL_ANNOTATOR.annotate

        def spy(*args, **kwargs):
            seen.append(list(kwargs.get("labels") or []))
            return orig(*args, **kwargs)

        with mock.patch.object(debug.MONSTER_LABEL_ANNOTATOR, "annotate", side_effect=spy):
            debug.render_overlay_layer(900, 240, dets, monster_scores={0: 896.5, 1: 896.5},
                                       attack_distance_scores={0: 250.0, 1: 250.0})
        # 仅三个数：置信度(2位小数) · UtilityAI总分(1位小数) · 攻击距离分(=计分实际扣的距离成本250.0px)。
        self.assertEqual(seen, [["0.93 · 896.5 · 250.0", "896.5 · 250.0"]])
        self.assertEqual(seen[0][0].count("·"), 2)
        for verbose in ("atkRangeScore", "gate=", "dx=", "cell=", "|"):
            self.assertNotIn(verbose, seen[0][0])
        # 无攻击距离分时保持旧两段；无置信度时省略第一项。
        with mock.patch.object(debug.MONSTER_LABEL_ANNOTATOR, "annotate", side_effect=spy):
            debug.render_overlay_layer(900, 240, dets, monster_scores={0: 896.5, 1: 512.34},
                                       attack_distance_scores={0: float("nan")})
        self.assertEqual(seen[-1], ["0.93 · 896.5", "512.3"])

    def test_scores_match_each_current_thin_red_box_by_projected_foot_without_track_id(self):
        import debug
        from vision import Detection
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

    def test_render_uses_supervision_round_boxes_and_numeric_labels_only_for_scored_monsters(self):
        import debug
        import supervision as sv
        from unittest import mock
        from vision import Detection
        dets = [Detection("monster", 0.91, 40.0, 60.0, 140.0, 160.0),    # idx0 有 score
                Detection("monster", 0.68, 240.0, 60.0, 340.0, 160.0),  # idx1 无 score（例如新出现）
                Detection("rope", 0.8, 400.0, 40.0, 420.0, 180.0)]
        seen = []
        orig = debug.MONSTER_LABEL_ANNOTATOR.annotate

        def spy(*args, **kwargs):
            seen.append(list(kwargs.get("labels") or []))
            return orig(*args, **kwargs)

        self.assertIsInstance(debug.MONSTER_BOX_ANNOTATOR, sv.RoundBoxAnnotator)
        with mock.patch.object(debug.MONSTER_LABEL_ANNOTATOR, "annotate", side_effect=spy):
            layer = debug.render_overlay_layer(520, 240, dets, monster_scores={0: 906.5, 2: 700.0})
        # 只有 idx0 怪物调用标签；idx1 无分不标（即使有置信度也不单独显示），绳即使 map 有值也不标。
        # 格式严格为“置信度 · 分数”：置信度2位小数在前、Utility 分数1位小数在后，中间是 U+00B7。
        self.assertEqual(seen, [["0.91 · 906.5"]])
        self.assertEqual(seen[0][0].count("·"), 1)
        self.assertNotIn("score=", seen[0][0])
        col = debug.MONSTER_BGR
        coral = (layer[:, :, 0] == col[0]) & (layer[:, :, 1] == col[1]) & (layer[:, :, 2] == col[2]) & (layer[:, :, 3] == 255)
        # 两只怪都有珊瑚红圆角框（粗于旧1px手绘细红框）；标签底色仅在 idx0 框上方。
        self.assertEqual(debug.MONSTER_BOX_THICKNESS, 2)
        self.assertGreater(int(coral[70:175, 30:155].sum()), 400, "idx0 圆角框")
        self.assertGreater(int(coral[70:175, 225:355].sum()), 400, "idx1 圆角框")
        self.assertGreater(int(coral[30:58, 30:160].sum()), 100, "idx0 数字标签底")
        self.assertEqual(int(coral[30:58, 220:380].sum()), 0, "无 score 的 idx1 不显示标签")
        # 模型 rope 已退役：即使调用方塞入残留 rope 框也不画；黄色旧绳框像素必须为 0。
        self.assertEqual(int(((layer[:, :, 0] == 0) & (layer[:, :, 1] == 255) & (layer[:, :, 2] == 255) & (layer[:, :, 3] == 255)).sum()), 0)
        self.assertEqual(set(int(v) for v in np.unique(layer[:, :, 3])), {0, 255})

    def test_label_falls_back_to_score_only_when_confidence_missing_or_nonfinite(self):
        import debug
        from vision import Detection
        from unittest import mock
        dets = [Detection("monster", None, 40.0, 60.0, 140.0, 160.0),            # 没有置信度
                Detection("monster", float("nan"), 240.0, 60.0, 340.0, 160.0)]   # 置信度非有限同样视为没有
        seen = []
        orig = debug.MONSTER_LABEL_ANNOTATOR.annotate

        def spy(*args, **kwargs):
            seen.append(list(kwargs.get("labels") or []))
            return orig(*args, **kwargs)

        with mock.patch.object(debug.MONSTER_LABEL_ANNOTATOR, "annotate", side_effect=spy):
            debug.render_overlay_layer(520, 240, dets, monster_scores={0: 512.34, 1: 700.0})
        self.assertEqual(seen, [["512.3", "700.0"]], "无有效置信度时只显示 Utility 分数（1位小数），不显示占位符或分隔点")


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
        self.assertEqual(debug._format_platform_label("p3"), "PLAT #P3")
        self.assertEqual(debug._format_platform_label("rope_x"), "PLAT #rope_x")
        # 追加访问分：整数四舍五入；负数/0/非数字 id/非有限分都有确定输出。
        self.assertEqual(debug._format_platform_label("p1", 323.0), "PLAT #P1 · 323")
        self.assertEqual(debug._format_platform_label("p4", 322.6), "PLAT #P4 · 323")
        self.assertEqual(debug._format_platform_label("p4", 322.5), "PLAT #P4 · 323")
        self.assertEqual(debug._format_platform_label("p4", 322.4), "PLAT #P4 · 322")
        self.assertEqual(debug._format_platform_label("p2", -566.0), "PLAT #P2 · -566")
        self.assertEqual(debug._format_platform_label("p2", -2.5), "PLAT #P2 · -3")
        self.assertEqual(debug._format_platform_label("p2", -0.2), "PLAT #P2 · 0")
        self.assertEqual(debug._format_platform_label("rope_x", 123.4), "PLAT #rope_x · 123")
        self.assertEqual(debug._format_platform_label("p5", float("nan")), "PLAT #P5")

    def test_platform_explore_scores_use_only_finite_patrol_platform_items(self):
        import debug_overlay as dov
        items = (
            ScoreItem(kind="monster", score=999.0, target_platform_id="p0"),
            ScoreItem(kind="patrol_platform", score=-566.0, target_platform_id="p1"),
            ScoreItem(kind="patrol_platform", score=322.6, target_platform_id="p2"),
            ScoreItem(kind="patrol_platform", score=float("inf"), target_platform_id="p3"),
            ScoreItem(kind="patrol", score=0.0, target_platform_id="p4"),
            ScoreItem(kind="patrol_platform", score=100.0, target_platform_id="p1"),
        )
        self.assertEqual(dov._platform_explore_scores(items), {"p1": 100.0, "p2": 322.6})
        self.assertEqual(dov._platform_explore_scores(None), {})

    def test_draw_platform_labels_appends_rounded_access_score_or_dash(self):
        from unittest import mock
        import debug_overlay as dov
        from navigator import Navigator, MapData
        from hit_rate_grid import HitRateConfig, HitRateGrid
        c = NavigatorConfig(px_per_mm_x=2.0, px_per_mm_y=2.0, feet_offset_y_px=0.0)
        p0 = Platform("p0", 100.0, 300.0, 100.0)
        p1 = Platform("p1", 100.0, 300.0, 70.0)
        p9 = Platform("p9", 100.0, 300.0, 40.0)
        nav = Navigator(MapData((p0, p1, p9), (), None), grid=HitRateGrid(HitRateConfig(persist_path=None), load=False), config=c)
        layer = dov.render_overlay_layer(1000, 600, [])
        seen = []
        orig = dov._make_text_panel
        def spy(text, *args, **kwargs):
            seen.append(text)
            return orig(text, *args, **kwargs)
        items = (
            ScoreItem(kind="patrol_platform", score=-566.0, target_platform_id="p1"),
            ScoreItem(kind="patrol_platform", score=322.6, target_platform_id="p9"),
            ScoreItem(kind="monster", score=999.0, target_platform_id="p0"),
        )
        with mock.patch.object(dov, "_make_text_panel", side_effect=spy):
            dov._draw_platform_labels(layer, nav, (500.0, 400.0), WorldPos(100.0, 100.0), score_items=items)
        self.assertEqual(seen, ["PLAT #P0 · -", "PLAT #P1 · -566", "PLAT #P9 · 323"], seen)
        # 不传 scores（旧调用/无预览拍）：仍只画 ID 加 · -，不抛异常、不伪造分值。
        seen.clear()
        layer2 = dov.render_overlay_layer(1000, 600, [])
        with mock.patch.object(dov, "_make_text_panel", side_effect=spy):
            dov._draw_platform_labels(layer2, nav, (500.0, 400.0), WorldPos(100.0, 100.0))
        self.assertEqual(seen, ["PLAT #P0 · -", "PLAT #P1 · -", "PLAT #P9 · -"], seen)

    def test_platform_background_roles_current_dark_yellow_best_dark_green_others_default_black(self):
        import debug_overlay as dov
        scores = {"p1": 323.0, "p2": 322.6, "p3": -500.0}
        # 当前平台深黄背景，即使它同时出现在分数表里也优先深黄。
        self.assertIs(dov._platform_panel_bg_bgr("p0", "p0", scores), dov.PLATFORM_CURRENT_BG_BGR)
        self.assertIs(dov._platform_panel_bg_bgr("p1", "p1", scores), dov.PLATFORM_CURRENT_BG_BGR)
        # 非当前里访问分最高者深绿背景；并列最高都算最高；其它保持默认黑底。
        self.assertIs(dov._platform_panel_bg_bgr("p1", "p0", scores), dov.PLATFORM_BEST_BG_BGR)
        self.assertIs(dov._platform_panel_bg_bgr("p2", "p0", scores), dov.PLATFORM_DEFAULT_BG_BGR)
        self.assertIs(dov._platform_panel_bg_bgr("p3", "p0", scores), dov.PLATFORM_DEFAULT_BG_BGR)
        self.assertIs(dov._platform_panel_bg_bgr("p4", "p0", scores), dov.PLATFORM_DEFAULT_BG_BGR)
        tied = {"p1": 323.0, "p2": 323.0}
        self.assertIs(dov._platform_panel_bg_bgr("p1", "p0", tied), dov.PLATFORM_BEST_BG_BGR)
        self.assertIs(dov._platform_panel_bg_bgr("p2", "p0", tied), dov.PLATFORM_BEST_BG_BGR)
        self.assertIs(dov._platform_panel_bg_bgr("p1", "p0", {}), dov.PLATFORM_DEFAULT_BG_BGR)
        self.assertIs(dov._platform_panel_bg_bgr("p1", None, {}), dov.PLATFORM_DEFAULT_BG_BGR)
        # 只有最高负分时仍是“访问分最高”深绿（标签数值直接显示为负，不冒充正收益）。
        self.assertIs(dov._platform_panel_bg_bgr("p3", "p0", scores | {"p1": -600.0, "p2": -700.0}), dov.PLATFORM_BEST_BG_BGR)
        self.assertEqual(dov.PLATFORM_CURRENT_BG_BGR, (0, 128, 128))
        self.assertEqual(dov.PLATFORM_BEST_BG_BGR, (0, 100, 0))
        self.assertEqual(dov.PLATFORM_DEFAULT_BG_BGR, (0, 0, 0))
        self.assertFalse(hasattr(dov, "PLATFORM_CURRENT_BORDER_BGR"), "边框着色已由背景着色替代")
        self.assertFalse(hasattr(dov, "PLATFORM_BEST_BORDER_BGR"))

    def test_draw_platform_labels_fills_dark_yellow_current_dark_green_best_and_keeps_third_black(self):
        import debug_overlay as dov
        from navigator import Navigator, MapData
        from hit_rate_grid import HitRateConfig, HitRateGrid
        c = NavigatorConfig(px_per_mm_x=2.0, px_per_mm_y=2.0, feet_offset_y_px=0.0)
        p0 = Platform("p0", 100.0, 300.0, 100.0)
        p1 = Platform("p1", 100.0, 300.0, 70.0)
        p2 = Platform("p2", 100.0, 300.0, 40.0)
        nav = Navigator(MapData((p0, p1, p2), (), None), grid=HitRateGrid(HitRateConfig(persist_path=None), load=False), config=c)
        nav.current_platform = p0
        items = (
            ScoreItem(kind="patrol_platform", score=323.0, target_platform_id="p1"),
            ScoreItem(kind="patrol_platform", score=100.0, target_platform_id="p2"),
        )
        layer = dov.render_overlay_layer(1000, 600, [])
        dov._draw_platform_labels(layer, nav, (500.0, 400.0), WorldPos(100.0, 100.0), score_items=items)
        alpha = layer[:, :, 3] == 255
        dark_yellow = alpha & (layer[:, :, 0] == 0) & (layer[:, :, 1] == 128) & (layer[:, :, 2] == 128)
        dark_green = alpha & (layer[:, :, 0] == 0) & (layer[:, :, 1] == 100) & (layer[:, :, 2] == 0)
        black = alpha & (layer[:, :, 0] == 0) & (layer[:, :, 1] == 0) & (layer[:, :, 2] == 0)
        white = alpha & (layer[:, :, 0] > 180) & (layer[:, :, 1] > 180) & (layer[:, :, 2] > 180)
        self.assertGreater(int(dark_yellow.sum()), 100, "当前平台 p0 面板应为深黄背景")
        self.assertGreater(int(dark_green.sum()), 100, "访问分最高平台 p1 面板应为深绿背景")
        # 屏幕投影：p0 y=400，p1 y=340，p2 y=280；角色背景只出现在各自区域。
        self.assertGreater(int(dark_yellow[380:421].sum()), 80)
        self.assertEqual(int(dark_yellow[250:370].sum()), 0)
        self.assertGreater(int(dark_green[320:361].sum()), 80)
        self.assertEqual(int(dark_green[250:300].sum()), 0)
        self.assertEqual(int(dark_green[400:421].sum()), 0)
        # 三个面板都保留白字；其它平台 p2 仍是原黑底白字，无黄/绿背景。
        for y0, y1 in ((385, 416), (325, 356), (265, 296)):
            self.assertGreater(int(white[y0:y1].sum()), 10, (y0, y1))
        region = layer[260:300]
        self.assertGreater(int(black[260:300].sum()), 80)
        self.assertEqual(int(dark_yellow[260:300].sum()) + int(dark_green[260:300].sum()), 0)
        # 默认黑底面板也保持完全不透明矩形填充。
        self.assertGreater(int((region[:, :, 3] == 255).sum()), 100)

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


class CooldownOverlayTests(unittest.TestCase):
    """debug_overlay：mark_blocked 目标平台红框+BLOCK剩余秒；冷却绳红框+COOL剩余秒；只读planner不改状态。"""

    @staticmethod
    def _nav(platforms, ropes=(), **cfgkw):
        from navigator import MapData, Navigator
        from hit_rate_grid import HitRateConfig, HitRateGrid
        opts = dict(px_per_mm_x=2.0, px_per_mm_y=2.0, feet_offset_y_px=0.0,
                    failed_transition_cooldown_sec=180.0, rope_cooldown_min_sec=12.0, rope_cooldown_max_sec=12.0)
        opts.update(cfgkw)
        c = NavigatorConfig(**opts)
        md = MapData(tuple(platforms), tuple(ropes), None)
        return Navigator(md, grid=HitRateGrid(HitRateConfig(persist_path=None), load=False), config=c, rng=random.Random(1))

    def test_planner_active_blocks_and_rope_cooldowns_return_only_positive_remaining(self):
        from navigator import Platform, Rope
        p0, p1, p2 = (Platform("p0", 0, 100, 100), Platform("p1", 0, 100, 70), Platform("p2", 0, 100, 40))
        r1 = Rope("r1", 50.0, 70.0, 100.0)
        nav = self._nav((p0, p1, p2), (r1,))
        pl = nav.planner
        pl.mark_blocked("p0", "p1", JUMP_UP, 100.0)       # ->280
        pl.mark_blocked("p2", "p1", DROP_DOWN, 150.0)     # ->330 (同目标较晚解封)
        pl.mark_blocked("p0", "p2", JUMP_UP, 100.0)       # ->280
        self.assertEqual(pl.active_blocks(110.0), {("p0", "p1", JUMP_UP): 170.0, ("p2", "p1", DROP_DOWN): 220.0, ("p0", "p2", JUMP_UP): 170.0})
        self.assertEqual(pl.active_blocks(280.0), {("p2", "p1", DROP_DOWN): 50.0}, "恰好到期的封锁不再生效")
        self.assertEqual(pl.active_blocks(330.0), {})
        # 只读查询不得清掉原字典；冷却到期同样按 now 判定。
        self.assertIn(("p0", "p1", JUMP_UP), pl._blocked)
        self.assertEqual(pl.cool_rope("r1", 100.0), 112.0)
        self.assertEqual(pl.active_rope_cooldowns(105.5), {"r1": 6.5})
        self.assertEqual(pl.active_rope_cooldowns(112.0), {})
        self.assertIn("r1", pl._rope_blocked)

    def test_platform_label_and_remaining_seconds_formatting(self):
        import debug_overlay as dov
        self.assertEqual(dov._format_platform_label("p4", 322.6, block_seconds=178.2), "PLAT #P4 · 323 · BLOCK 179s")
        self.assertEqual(dov._format_platform_label("p4", 322.6, block_seconds=180.0), "PLAT #P4 · 323 · BLOCK 180s")
        self.assertEqual(dov._format_platform_label("p4", 322.6, block_seconds=0.01), "PLAT #P4 · 323 · BLOCK 1s")
        self.assertEqual(dov._format_platform_label("p4", 322.6, block_seconds=0.0), "PLAT #P4 · 323")
        self.assertEqual(dov._format_platform_label("p4", block_seconds=2.0), "PLAT #P4 · BLOCK 2s")
        self.assertEqual(dov._rope_cooldown_label("r1", 6.5), "ROPE r1 COOL 7s")
        self.assertEqual(dov._rope_cooldown_label("r2", 0.05), "ROPE r2 COOL 1s")
        self.assertEqual(dov._format_remaining_seconds(float("nan")), 0)

    def test_blocked_target_platform_panel_gets_red_border_and_remaining_seconds_keeping_background_role(self):
        from unittest import mock
        import debug_overlay as dov
        from navigator import Platform
        p0, p1, p2 = (Platform("p0", 100.0, 300.0, 100.0), Platform("p1", 100.0, 300.0, 70.0), Platform("p2", 100.0, 300.0, 40.0))
        nav = self._nav((p0, p1, p2))
        nav.current_platform = p0
        nav.planner.mark_blocked("p0", "p1", JUMP_UP, 100.0)
        nav.planner.mark_blocked("p2", "p1", DROP_DOWN, 100.0)
        items = (
            ScoreItem(kind="patrol_platform", score=323.0, target_platform_id="p1"),
            ScoreItem(kind="patrol_platform", score=100.0, target_platform_id="p2"),
        )
        layer = dov.render_overlay_layer(1000, 600, [])
        seen = []
        orig = dov._make_text_panel
        def spy(text, *args, **kwargs):
            seen.append((text, kwargs.get("border_bgr")))
            return orig(text, *args, **kwargs)
        with mock.patch.object(dov, "_make_text_panel", side_effect=spy):
            dov._draw_platform_labels(layer, nav, (500.0, 400.0), WorldPos(100.0, 100.0), score_items=items, now=110.0)
        # p1 是两条封锁的共同目标：标红并取最长剩余时间(均到280→110时显示170s)；p2自身未被封锁。
        self.assertEqual(seen, [("PLAT #P0 · -", None), ("PLAT #P1 · 323 · BLOCK 170s", dov.COOLDOWN_BORDER_BGR), ("PLAT #P2 · 100", None)], seen)
        self.assertEqual(dov.COOLDOWN_BORDER_BGR, (0, 0, 255))
        self.assertEqual(dov.COOLDOWN_BORDER_THICKNESS, 2)
        red = (layer[:, :, 3] == 255) & (layer[:, :, 0] == 0) & (layer[:, :, 1] == 0) & (layer[:, :, 2] == 255)
        dark_yellow = (layer[:, :, 3] == 255) & (layer[:, :, 0] == 0) & (layer[:, :, 1] == 128) & (layer[:, :, 2] == 128)
        dark_green = (layer[:, :, 3] == 255) & (layer[:, :, 0] == 0) & (layer[:, :, 1] == 100) & (layer[:, :, 2] == 0)
        white = (layer[:, :, 3] == 255) & (layer[:, :, 0] > 180) & (layer[:, :, 1] > 180) & (layer[:, :, 2] > 180)
        # 投影 y：p0=400(y380..420), p1=340(y320..360), p2=280(y260..300)
        self.assertGreater(int(red[320:361].sum()), 150, "P1 标签面板应有完整红框")
        self.assertEqual(int(red[260:301].sum()), 0, "未封锁的 P2 不标红")
        self.assertEqual(int(red[380:421].sum()), 0, "仅作为封锁起点的当前平台不标红")
        self.assertGreater(int(dark_green[320:361].sum()), 100, "最高分平台仍保持深绿背景")
        self.assertGreater(int(dark_yellow[380:421].sum()), 80, "当前平台仍保持深黄背景")
        self.assertGreater(int(white[320:361].sum()), 10, "红框内仍显示白字与剩余时间")
        # 只读绘制不改 planner 的封锁状态。
        self.assertIn(("p0", "p1", JUMP_UP), nav.planner._blocked)
        # 到期后不再标红/不显示 BLOCK。
        layer2 = dov.render_overlay_layer(1000, 600, [])
        seen.clear()
        with mock.patch.object(dov, "_make_text_panel", side_effect=spy):
            dov._draw_platform_labels(layer2, nav, (500.0, 400.0), WorldPos(100.0, 100.0), score_items=items, now=330.0)
        self.assertEqual(seen, [("PLAT #P0 · -", None), ("PLAT #P1 · 323", None), ("PLAT #P2 · 100", None)], seen)
        red2 = (layer2[:, :, 3] == 255) & (layer2[:, :, 0] == 0) & (layer2[:, :, 1] == 0) & (layer2[:, :, 2] == 255)
        self.assertEqual(int(red2.sum()), 0)

    def test_cooled_rope_gets_red_box_and_remaining_seconds_only_while_active(self):
        from unittest import mock
        import debug_overlay as dov
        from navigator import Platform, Rope
        p0 = Platform("p0", 0.0, 300.0, 100.0)
        r1 = Rope("r1", 150.0, 70.0, 100.0)
        r2 = Rope("r2", 200.0, 70.0, 100.0)
        nav = self._nav((p0,), (r1, r2))
        anchor, world = (500.0, 400.0), WorldPos(100.0, 100.0)
        nav.planner.cool_rope("r1", 100.0)       # until112.0；r2 未冷却
        layer = dov.render_overlay_layer(1000, 600, [])
        labels = []
        orig = dov._put_label
        def spy(layer_arg, text, x, y, color=None):
            labels.append((text, color))
            return orig(layer_arg, text, x, y, color)
        with mock.patch.object(dov, "_put_label", side_effect=spy):
            dov._draw_rope_cooldowns(layer, nav, anchor, world, now=105.5)
        self.assertEqual(labels, [("ROPE r1 COOL 7s", dov.COOLDOWN_BORDER_BGRA)])
        self.assertEqual(dov.COOLDOWN_BORDER_BGRA, (0, 0, 255, 255))
        red = (layer[:, :, 3] == 255) & (layer[:, :, 0] == 0) & (layer[:, :, 1] == 0) & (layer[:, :, 2] == 255)
        # 投影：r1 x=600,y=340..400 → 框 x591..609,y336..404；r2 x=700 同高未冷却不画。
        self.assertGreater(int(red[330:410, 585:615].sum()), 150, "r1 红框+红字应可见")
        self.assertEqual(int(layer[:, :, 3][350:410, 640:760].sum()), 0, "未冷却 r2 的绳框区域完全透明")
        # 102.5→remaining9.5；105.5→6.5。到期后整层为空且不写标签。
        layer_exp = dov.render_overlay_layer(1000, 600, [])
        labels.clear()
        with mock.patch.object(dov, "_put_label", side_effect=spy):
            dov._draw_rope_cooldowns(layer_exp, nav, anchor, world, now=112.0)
        self.assertEqual(labels, [])
        self.assertEqual(int(layer_exp[:, :, 3].sum()), 0)
        self.assertIn("r1", nav.planner._rope_blocked, "只读绘制不清理planner冷却记录")


if __name__ == "__main__":
    unittest.main(verbosity=2)
