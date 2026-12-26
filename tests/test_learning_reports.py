# -*- coding: utf-8 -*-
"""爬绳/跳跃学习 HTML 报告离线回归：精确计数、未知维度扩展、颜色阈值、筛选按钮、无时间序列声明与落盘接线。"""
from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _path in (ROOT, SCRIPTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from navigator.rope_learning import RopeLearningData, RopeLearningStore, save_document as save_rope
from navigator.rope_report import (
    RECENT_UNAVAILABLE as ROPE_RECENT, build_report_model, render_rope_report, report_path_for, write_rope_report,
)
from navigator.jump_learning import JumpArm, JumpArmLearner, JumpLearningStore, save_document as save_jump
from navigator.jump_report import (
    RECENT_UNAVAILABLE as JUMP_RECENT, build_jump_report_model, render_jump_report, jump_report_path_for, write_jump_report,
)
from navigator.rope_launch import RopePulsePlanner
from navigator import Rope, map_rope_fingerprint, map_jump_fingerprint, Platform


def rope_document():
    return {
        "version": 1, "kind": "rope_learning", "map_name": "测试密林", "updated_at": "2026-12-26T17:19:13+08:00",
        "launch": {"arms": [
            {"rope_id": "r1", "side": -1, "gap_mm": 1.0, "hold_bucket": 0, "success": 3, "fail": 2},   # 60% green
            {"rope_id": "r1", "side": -1, "gap_mm": 1.0, "hold_bucket": 1, "success": 2, "fail": 3},   # 40% blue boundary
            {"rope_id": "r1", "side": -1, "gap_mm": 4.5, "hold_bucket": 3, "success": 1, "fail": 2},   # unknown gap/bucket 33.3% red
            {"rope_id": "r2", "side": 1, "gap_mm": 2.0, "hold_bucket": 2, "success": 0, "fail": 4},    # 0%
            {"rope_id": "r3", "side": 1, "gap_mm": 1.0, "hold_bucket": 2, "success": 2, "fail": 0},    # unknown rope 100%
        ], "mirror_proven": []},
        "pulse": {"gains_mm_s": {"-1": 9.243323486644854, "1": 8.208648898367336}, "updates": {"-1": 5, "1": 6}},
        "calibration": {"bias_mm": {"r1": 0.1617582417582426, "r2": -0.11435897435897857}},
    }


def jump_document():
    return {
        "version": 1, "kind": "jump_learning", "map_name": "测试平台图", "updated_at": "2026-12-26T17:20:55+08:00",
        "arms": [
            {"from": "p10", "to": "p8", "kind": "JUMP_UP", "direction": "left", "x_mm": 70.0, "success": 8, "fail": 0},
            {"from": "p10", "to": "p8", "kind": "JUMP_UP", "direction": "left", "x_mm": 60.5, "success": 2, "fail": 2},
            {"from": "p5", "to": "p4", "kind": "JUMP_UP", "direction": "right", "x_mm": 41.5789, "success": 0, "fail": 4},
            {"from": "p6", "to": "p7", "kind": "JUMP_UP", "direction": "right", "x_mm": 45.5, "success": 4, "fail": 4},
            {"from": "p7", "to": "p6", "kind": "JUMP_UP", "direction": "left", "x_mm": 59.4667, "success": 3, "fail": 0},
            {"from": "p9", "to": "p5", "kind": "JUMP_UP", "direction": "left", "x_mm": 106.6471, "success": 2, "fail": 1},
            {"from": "p9", "to": "p5", "kind": "JUMP_UP", "direction": "left", "x_mm": 107.75, "success": 0, "fail": 1},
            {"from": "p11", "to": "p10", "kind": "JUMP_DOWN", "direction": "right", "x_mm": 33.0, "success": 1, "fail": 1},
        ],
    }


class RopeReportTests(unittest.TestCase):
    def test_exact_totals_per_rope_unknown_dimensions_and_recent_unavailable(self):
        doc = rope_document()
        model = build_report_model(doc)
        self.assertEqual(model.rope_ids, ("r1", "r2", "r3"))
        self.assertEqual(model.gaps, (1.0, 2.0, 4.5))
        self.assertEqual(model.holds, (0, 1, 2, 3))
        self.assertEqual((model.overall.success, model.overall.fail, model.overall.attempts), (8, 11, 19))
        self.assertEqual((model.totals["r1"].success, model.totals["r1"].fail), (6, 7))
        self.assertEqual((model.totals["r2"].success, model.totals["r2"].fail), (0, 4))
        self.assertEqual((model.totals["r3"].success, model.totals["r3"].fail), (2, 0))
        html = render_rope_report(doc, ["r1", "r2", "r3", "r4-zero"])  # 传入未尝试绳也生成0次面板
        for text in (
            "总尝试次数", "19 次", "成功 8 次 · 失败 11 次", "总成功率", "42.1%", "成功 8 次 ÷ 总共 19 次",
            f"近期成功率", ROPE_RECENT, "没有逐次先后", "起跳点" if False else "每根绳子的尝试与成功率",
            "1号绳 (r1)", "13 次 · 成功率 46.2%", "2号绳 (r2)", "4 次 · 成功率 0.0%", "3号绳 (r3)", "2 次 · 成功率 100.0%",
            "绳索 r4-zero", "还没有试过 · 成功率 暂无",
        ):
            self.assertIn(text, html)
        self.assertEqual(ROPE_RECENT, "暂无法计算（无时间序列）")

    def test_cells_exact_rates_colors_unknown_labels_and_side_summaries(self):
        html = render_rope_report(rope_document())
        self.assertIn('<td class="cell easy"><span class="rate">60.0%</span><span class="detail">中 3/5</span></td>', html)
        self.assertIn('<td class="cell general"><span class="rate">40.0%</span><span class="detail">中 2/5</span></td>', html)
        self.assertIn('<td class="cell hard"><span class="rate">33.3%</span><span class="detail">中 1/3</span></td>', html)
        self.assertIn('<td class="cell hard"><span class="rate">0.0%</span><span class="detail">中 0/4</span></td>', html)
        self.assertIn('<td class="cell easy"><span class="rate">100.0%</span><span class="detail">中 2/2</span></td>', html)
        self.assertIn('<td class="cell untried"><span class="rate muted">未试过</span><span class="detail">还没试过</span></td>', html)
        for text in ("离 1mm", "离 2mm", "离 4.5mm", "短按", "中按", "长按", "第4档按住",
                     "从左边往右跳", "从右边往左跳", "总 13 次 · 成功 6 次 · 成功率 46.2%", "总 0 次 · 成功 0 次 · 成功率 暂无"):
            self.assertIn(text, html)

    def test_pulse_bias_buttons_filters_mobile_and_plain_summary(self):
        html = render_rope_report(rope_document())
        for text in ("实测左右微调速度：", "左移 9.24 mm/秒", "右移 8.21 mm/秒", "校准偏置：", "1号绳 (r1) +0.162 mm", "2号绳 (r2) -0.114 mm"):
            self.assertIn(text, html)
        self.assertEqual(html.count('role="tab"'), 3)
        self.assertEqual(html.count('role="tabpanel"'), 3)
        self.assertIn("@media(max-width:720px)", html)
        self.assertIn(".side-grid{grid-template-columns:1fr}", html)
        self.assertIn("这根绳子目前最稳的是「从左边往右跳、离 1mm、短按」，成功率 60.0%（成功 3 次 / 共 5 次）", html)
        self.assertIn("还不到单格 8 次的参考线，样本量不够", html)
        self.assertIn("下一步先重复「从左边往右跳、离 1mm、短按」把它补到至少 8 次", html)
        self.assertNotIn("<link", html, "单文件内联CSS，不依赖外链")
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)

    def test_duplicate_arm_counts_are_summed_and_zero_attempts_not_fabricated(self):
        doc = {"map_name": "空图", "launch": {"arms": []}, "pulse": {}, "calibration": {}}
        model = build_report_model(doc)
        self.assertEqual(model.overall.attempts, 0)
        html = render_rope_report(doc)
        self.assertIn("暂无", html)
        self.assertIn("还没有任何爬绳尝试记录", html)
        self.assertIn(ROPE_RECENT, html)
        dup = {"map_name": "重复", "launch": {"arms": [
            {"rope_id": "r1", "side": -1, "gap_mm": 1.0, "hold_bucket": 0, "success": 1, "fail": 2},
            {"rope_id": "r1", "side": -1, "gap_mm": 1.0, "hold_bucket": 0, "success": 2, "fail": 1},
        ]}}
        m = build_report_model(dup)
        c = m.cells[("r1", -1, 1.0, 0)]
        self.assertEqual((c.success, c.fail, c.attempts, c.rate_kind), (3, 3, 6, "general"))


class JumpReportTests(unittest.TestCase):
    def test_exact_route_aggregation_points_sorting_kinds_and_cards(self):
        doc = jump_document()
        m = build_jump_report_model(doc)
        self.assertEqual((m.overall_success, m.overall_fail, m.overall_attempts, m.takeoff_count), (20, 13, 33, 8))
        self.assertEqual([r.name for r in m.routes], ["p5 → p4", "p6 → p7", "p7 → p6", "p9 → p5", "p10 → p8", "p11 → p10"])
        self.assertEqual({k: m.category_count(k) for k in ("all", "stable", "general", "failed")}, {"all": 6, "stable": 2, "general": 3, "failed": 1})
        route = next(r for r in m.routes if r.name == "p10 → p8")
        self.assertEqual((route.success, route.fail, route.attempts, route.direction), (10, 2, 12, "left"))
        self.assertEqual([p.x_mm for p in route.points], [60.5, 70.0])
        self.assertEqual([p.rate_kind for p in route.points] if hasattr(route.points[0], "rate_kind") else [p.kind for p in route.points], ["general", "stable"])
        down = next(r for r in m.routes if r.name == "p11 → p10")
        self.assertEqual(down.kinds, ("JUMP_DOWN",))
        html = render_jump_report(doc)
        for text in (
            "总尝试次数", "33 次", "成功 20 次 · 失败 13 次", "总成功率", "60.6%", "成功 20 次 ÷ 总共 33 次",
            "全中路线数量", "1 条", "成功率 100% 的路线：p7 → p6", "高风险 / 全失败路线", "1 条", "p5 → p4（4 次）",
            JUMP_RECENT, "近期成功率：暂无法计算（无时间序列）", "起跳点总数：</strong>8 个", "2026年12月26日 17:20:55",
            "全部路线 (6)", "比较稳 ≥60% (2)", "不太稳 1%–59% (3)", "全失败 0% (1)",
            "p10 → p8", "往左跳", "向上跳", "起跳点 2 个", "x = 60.5 mm", "x = 70.0 mm",
            "中 2/4 <span>(50.0%)</span>", "中 8/8 <span>(100.0%)</span>", "83.3%", "共 12 次尝试",
            "p11 → p10", "向下跳", "中 1/2 <span>(50.0%)</span>",
        ):
            self.assertIn(text, html)

    def test_point_colors_route_colors_filters_summary_and_single_file(self):
        html = render_jump_report(jump_document())
        self.assertIn('<div class="point stable"', html)       # ≥60 / 包括8/8
        self.assertIn('<div class="point general"', html)      # 2/4=50,1/2=50
        self.assertIn('<div class="point failed"', html)       # 0/4,0/1
        self.assertIn('class="route stable"', html)
        self.assertIn('class="route general"', html)
        self.assertIn('class="route failed"', html)
        self.assertEqual(html.count('data-category="stable"'), 2)
        self.assertEqual(html.count('data-category="general"'), 3)
        self.assertEqual(html.count('data-category="failed"'), 1)
        # p9→p5 路线合计2/4=50%为一般；其中第一个点2/3=66.7%绿色，第二个点0/1红色。
        start = html.index("p9 → p5</div>")
        block = html[start:html.index("</article>", start)]
        self.assertIn('<div class="route-rate">50.0%</div>', block)
        self.assertIn('<div class="route-attempts">共 4 次尝试</div>', block)
        self.assertIn('class="point stable"', block)
        self.assertIn('class="point failed"', block)
        self.assertIn("中 2/3 <span>(66.7%)</span>", block)
        for text in (
            "目前比较稳的路线是", "p10 → p8（往左跳）（83.3%）", "p7 → p6（往左跳）（100.0%）",
            "全失败、需要优先排查的是 p5 → p4（往右跳）（共 4 次，全失败）",
            f"尝试较多但只有一个起跳点的是 p6 → p7（往右跳）（共 {8} 次）", "建议优先扩展候选起跳点",
            "data-filter=\"stable\"", "data-filter=\"general\"", "data-filter=\"failed\"",
        ):
            self.assertIn(text, html)
        self.assertNotIn("<link", html, "单文件内联CSS，不依赖外链")
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertIn("@media(max-width:720px)", html)

    def test_empty_and_percentage_boundaries_are_exact(self):
        empty = render_jump_report({"map_name": "空图", "arms": []})
        self.assertIn("还没有任何跳跃学习记录", empty)
        self.assertIn("全部路线 (0)", empty)
        self.assertIn("0 条", empty)
        self.assertIn(JUMP_RECENT, empty)
        doc = {"map_name": "边界", "arms": [
            {"from": "p1", "to": "p2", "kind": "JUMP_UP", "direction": "right", "x_mm": 1.0, "success": 3, "fail": 2},   # exactly 60 stable
            {"from": "p1", "to": "p2", "kind": "JUMP_UP", "direction": "right", "x_mm": 2.0, "success": 0, "fail": 1},   # point red but route 3/6=50 general
        ]}
        m = build_jump_report_model(doc)
        route = m.routes[0]
        self.assertEqual((route.success, route.fail, route.category), (3, 3, "general"))
        self.assertEqual([p.kind for p in route.points], ["stable", "failed"])
        self.assertEqual(m.category_count("stable"), 0)


class ReportPersistenceWiringTests(unittest.TestCase):
    def test_rope_save_writes_report_from_same_document_atomically(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "测试图.json"
            ropes = (Rope("r1", 10.0, 20.0, 40.0),)
            data = RopeLearningData(launch={"arms": [{"rope_id": "r1", "side": -1, "gap_mm": 1.0, "hold_bucket": 0, "success": 2, "fail": 1}], "mirror_proven": []},
                                    pulse={"gains_mm_s": {"-1": 7.0, "1": 8.0}, "updates": {"-1": 1, "1": 1}}, bias_mm={"r1": 0.25})
            self.assertIsNone(save_rope(path, data, map_name="测试图", ropes=ropes))
            report = report_path_for(path)
            self.assertEqual(report, path.with_suffix(".html"))
            self.assertTrue(report.is_file())
            html = report.read_text(encoding="utf-8")
            self.assertIn("3 次", html)
            self.assertIn("66.7%", html)
            self.assertIn("1号绳 (r1)", html)
            self.assertIn(rope_document.__name__ if False else "近期成功率", html)
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["测试图.html", "测试图.json"], "原子写不残留临时文件")
            # 再次保存覆盖同一份报告，不累积文件。
            self.assertIsNone(save_rope(path, data, map_name="测试图", ropes=ropes))
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["测试图.html", "测试图.json"])

    def test_jump_save_writes_report_and_matches_saved_counts(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "测试图.json"
            platforms = (Platform("p1", 0.0, 100.0, 30.0), Platform("p2", 0.0, 100.0, 20.0))
            edges = {("p1", "p2"): ({"kind": "JUMP_UP", "evidence": "observed_jump", "direction": "left", "takeoff_ranges": ((10.0, 20.0), (30.0, 40.0))},)}
            store = JumpLearningStore(path, "测试图", platforms, edges)
            learner = JumpArmLearner(random.Random(1))
            a, b = store.arms
            for _ in range(3): learner.record_success(a)
            learner.record_fail(a)
            learner.record_fail(b)
            self.assertTrue(store.save(learner), store.last_save_error)
            report = jump_report_path_for(path)
            self.assertTrue(report.is_file())
            html = report.read_text(encoding="utf-8")
            self.assertIn("5 次", html)       # 总尝试：4 + 1
            self.assertIn("60.0%", html)      # 总成功率：3/5
            self.assertIn("75.0%", html)      # 第一个起跳点 3/4
            self.assertIn("起跳点 2 个", html)
            self.assertIn("全失败 0% (0)", html)
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["测试图.html", "测试图.json"])

    def test_static_report_renderers_reject_no_files_and_writers_are_atomic(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.json"
            written_r = write_rope_report(p, rope_document())
            written_j = write_jump_report(p, jump_document())
            self.assertEqual(written_r, p.with_suffix(".html"))
            self.assertEqual(written_j, p.with_suffix(".html"))
            self.assertEqual(sorted(x.name for x in Path(td).iterdir()), ["a.html"])


if __name__ == "__main__":
    unittest.main()
