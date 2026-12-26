# -*- coding: utf-8 -*-
"""技能命中范围 HTML 热力图报告：动态像素换算、精确计数、分色/可靠边框、切换控件与点选详情。"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
from hit_rate_report import (  # noqa: E402
    RECENT_UNAVAILABLE, build_hit_report_model, format_percent, hit_report_path_for,
    horizontal_label, render_hit_report_html, vertical_label, write_hit_report,
)


def dynamic_doc():
    """故意不用 20px 格子、8 次门槛或真实技能名，验证报告没有写死。"""
    return {
        "version": 1,
        "skill": "测试<技能> & 演示",
        "params": {"cell_width_px": 30.5, "cell_height_px": 10.4, "alpha0": 1.0, "beta0": 1.0,
                   "ucb_weight": 0.5, "reliable_min_attempts": 4},
        "cells": [
            {"ix": 0, "iy": -2, "hits": 8, "attempts": 10},  # 80% 稳中，10>=4 样本足
            {"ix": 2, "iy": -2, "hits": 1, "attempts": 2},   # 50% 一般，样本少
            {"ix": 0, "iy": 0, "hits": 1, "attempts": 2},    # 平齐但档位中心略偏下
            {"ix": 1, "iy": 1, "hits": 2, "attempts": 4},    # 50%，恰好到门槛
            {"ix": 2, "iy": 1, "hits": 3, "attempts": 3},    # 与下一条同格，规范化合并
            {"ix": 2, "iy": 1, "hits": 1, "attempts": 1},    # 合并后 4/4=100%，4 次够用
            {"ix": 2, "iy": 2, "hits": 0, "attempts": 1},    # <50%，样本少
        ],
    }


def measured_buttons(html: str):
    pattern = re.compile(
        r'<button type="button" class="([^"]+)" data-ix="(-?\d+)" data-iy="(-?\d+)" '
        r'data-hits="(\d+)" data-attempts="(\d+)" data-reliable="([01])" data-rate="([^"]+)"'
    )
    return {(int(m[1]), int(m[2])): {"classes": m[0].split(), "hits": int(m[3]), "attempts": int(m[4]),
                                     "reliable": m[5] == "1", "rate": m[6]} for m in pattern.findall(html)}


class HitRateReportModelTests(unittest.TestCase):
    def test_dynamic_totals_coverage_coordinates_and_reliable_subset(self):
        m = build_hit_report_model(dynamic_doc())
        self.assertEqual((m.skill, m.cell_width_px, m.cell_height_px, m.reliable_min_attempts),
                         ("测试<技能> & 演示", 30.5, 10.4, 4))
        # 同格记录合并：8/10 + 1/2 + 1/2 + 2/4 + 4/4 + 0/1
        self.assertEqual((m.total_hits, m.total_attempts, m.total_failures), (16, 23, 7))
        self.assertEqual(m.total_rate_text, "69.6%")
        self.assertEqual(len(m.cells), 6)
        self.assertEqual(m.columns, (0, 1, 2))
        self.assertEqual(m.rows, (-2, -1, 0, 1, 2))
        # 仅有 10 次、4 次、4 次的三个格子达到门槛 4；合并后的 4/4 也只算一个格。
        self.assertEqual((m.reliable_cells, m.reliable_hits, m.reliable_attempts, m.reliable_rate_text),
                         (3, 14, 18, "77.8%"))
        self.assertEqual(m.horizontal_range, (15.25, 76.25))
        self.assertEqual((m.upper_reach_px, m.lower_reach_px), (15.6, 26.0))
        self.assertEqual((m.x_px(0), m.x_px(2), m.y_px(-2), m.y_px(0), m.y_px(2)),
                         (15.25, 76.25, -15.6, 5.2, 26.0))
        self.assertEqual(horizontal_label(m, 0), "前方 15.25 像素")
        self.assertEqual(horizontal_label(m, 2), "前方 76.25 像素")
        self.assertEqual([vertical_label(m, iy) for iy in m.rows],
                         ["上 15.6", "上 5.2", "平齐 0", "下 15.6", "下 26"])
        merged = m.cells[(2, 1)]
        self.assertEqual((merged.hits, merged.attempts, merged.rate_text, merged.rate_kind, merged.reliable),
                         (4, 4, "100.0%", "stable", True))

    def test_colors_are_raw_empirical_rate_not_beta_posterior(self):
        doc = {"params": {"cell_width_px": 10, "cell_height_px": 10, "reliable_min_attempts": 5},
               "cells": [{"ix": 0, "iy": -1, "hits": 4, "attempts": 5},  # 恰好 80% -> 绿
                         {"ix": 1, "iy": -1, "hits": 2, "attempts": 4},  # 50% -> 蓝
                         {"ix": 2, "iy": -1, "hits": 1, "attempts": 3},  # 33.3% -> 红（后验均值虽=0.5 也不能变蓝）
                         {"ix": 3, "iy": -1, "hits": 0, "attempts": 2}]}
        m = build_hit_report_model(doc)
        self.assertEqual([m.cells[(ix, -1)].rate_kind for ix in range(4)], ["stable", "general", "miss", "miss"])
        self.assertEqual([m.cells[(ix, -1)].rate_text for ix in range(4)], ["80.0%", "50.0%", "33.3%", "0.0%"])
        m2 = build_hit_report_model({"params": {"reliable_min_attempts": 8},
                                     "cells": [{"ix": 1, "iy": -1, "hits": 79, "attempts": 100},  # 79.0% 不够 80
                                               {"ix": 1, "iy": 1, "hits": 49, "attempts": 100}]})
        self.assertEqual(m2.cells[(1, -1)].rate_kind, "general")
        self.assertEqual(m2.cells[(1, 1)].rate_kind, "miss")

    def test_percent_rounds_half_up_and_px_format_is_readable(self):
        self.assertEqual(format_percent(1, 16), "6.3%")       # 6.25 -> 6.3，不是银行家舍入 6.2
        self.assertEqual(format_percent(1, 8), "12.5%")
        self.assertEqual(format_percent(2, 3), "66.7%")
        self.assertEqual(format_percent(216, 255), "84.7%")
        self.assertEqual(format_percent(0, 5), "0.0%")
        self.assertEqual(format_percent(0, 0), "暂无")
        m = build_hit_report_model({"params": {"cell_width_px": 20, "cell_height_px": 20}, "cells": []})
        self.assertEqual((m.total_attempts, m.total_rate_text, m.reliable_cells, m.horizontal_range,
                          m.upper_reach_px, m.lower_reach_px), (0, "暂无", 0, None, None, None))

    def test_invalid_records_ignored_but_invalid_params_rejected(self):
        doc = {"params": {"cell_width_px": 20, "cell_height_px": 20, "reliable_min_attempts": 3},
               "cells": ["bad", {"ix": True, "iy": 0, "hits": 1, "attempts": 1},
                         {"ix": -1, "iy": 0, "hits": 1, "attempts": 1},
                         {"ix": 0, "iy": 0, "hits": 2, "attempts": 1},
                         {"ix": 0, "iy": 0, "hits": 0, "attempts": 0},
                         {"ix": 0, "iy": -1, "hits": 2, "attempts": 3}]}
        m = build_hit_report_model(doc)
        self.assertEqual(list(m.cells), [(0, -1)])
        self.assertEqual((m.total_hits, m.total_attempts, m.reliable_cells), (2, 3, 1))
        for bad in ({"cell_width_px": 0}, {"cell_height_px": -1}, {"cell_width_px": True},
                    {"cell_width_px": float("nan")}, {"cell_height_px": float("inf")},
                    {"reliable_min_attempts": 0}, {"reliable_min_attempts": 3.5}, {"reliable_min_attempts": True}):
            params = {"cell_width_px": 20, "cell_height_px": 20, "reliable_min_attempts": 8}
            params.update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_hit_report_model({"params": params, "cells": []})
        with self.assertRaises(ValueError):
            build_hit_report_model({"params": [], "cells": []})


class HitRateReportHtmlTests(unittest.TestCase):
    def setUp(self):
        self.html = render_hit_report_html(dynamic_doc())
        self.buttons = measured_buttons(self.html)

    def test_single_file_self_contained_and_escapes_skill(self):
        self.assertTrue(self.html.startswith("<!DOCTYPE html>") and self.html.rstrip().endswith("</html>"))
        self.assertIn('<meta charset="utf-8">', self.html)
        self.assertIn('<meta name="viewport"', self.html)
        self.assertIn("<title>测试&lt;技能&gt; &amp; 演示 · 技能命中范围报告</title>", self.html)
        self.assertNotIn("测试<技能>", self.html, "技能名必须转义，不能注入标签")
        for forbidden in ("http://", "https://", "<link", "<script src", "@import", "url("):
            self.assertNotIn(forbidden, self.html)
        self.assertEqual(self.html.count("<script>"), 1)
        self.assertEqual(self.html.count("<style>"), 1)

    def test_top_cards_exact_counts_and_recent_unavailable_line(self):
        html = self.html
        # 总次数卡、总命中率与已记录格数、靠谱格数量及这些格子的合格率、实测覆盖范围。
        for text in ("总出手次数", ">23 次<", "命中 16 次 · 打空 7 次", "总命中率", ">69.6%<",
                     "命中 16 次 ÷ 出手 23 次 · 共记录 6 个格子", "样本充足格", ">3 格<",
                     "合计命中率 77.8% · 命中 14 次 / 尝试 18 次", "实测覆盖范围",
                     "横向：前方 15.25 ~ 76.25 像素", "纵向：上方 15.6 ~ 下方 26 像素",
                     "每列宽 30.5 像素 · 每行高 10.4 像素"):
            with self.subTest(text=text):
                self.assertIn(text, html)
        self.assertIn(f"近期命中率：{RECENT_UNAVAILABLE}", html)
        self.assertIn(RECENT_UNAVAILABLE, '暂无法计算（无时间序列）')
        self.assertIn("每格至少 4 次尝试（reliable_min_attempts = 4）", html)
        self.assertEqual(html.count("近期命中率："), 1)
        self.assertNotIn("近期命中率：暂无<", html)

    def test_toggle_controls_and_interaction_wiring(self):
        for text in ("显示内容", "显示命中率 (%)", "显示次数 (命中/尝试)", "样本筛选", "全部格子",
                     "只看靠谱格（≥ 4 次）", 'data-display="rate" aria-pressed="true"',
                     'data-display="count" aria-pressed="false"', 'data-sample="all" aria-pressed="true"',
                     'data-sample="reliable" aria-pressed="false"', 'class="heatmap show-rate" id="heatmap" data-cw="30.5" data-ch="10.4" data-threshold="4"'):
            with self.subTest(text=text):
                self.assertIn(text, self.html)
        # 数字切换：同一格同时带精确百分比与原始命中/尝试，CSS 只显示其中一种。
        self.assertIn(".heatmap.show-count .cell .rate{display:none}", self.html)
        self.assertIn(".heatmap.show-count .cell .count{display:block}", self.html)
        self.assertIn(".cell .rate{font-size:18px", self.html)
        self.assertIn("setDisplay(btn.getAttribute('data-display'))", self.html)
        self.assertIn("heatmap.classList.toggle('show-count',mode==='count')", self.html)
        # 样本筛选：不靠谱格降低不透明度与饱和度，但不 display:none / visibility:hidden，位置和形状保留。
        m = re.search(r"\.heatmap\.only-reliable \.cell\.not-reliable\{([^}]+)\}", self.html)
        self.assertIsNotNone(m)
        self.assertIn("opacity:.16", m.group(1))
        self.assertNotIn("display:none", m.group(1))
        self.assertIn("setSample(btn.getAttribute('data-sample'))", self.html)
        self.assertIn("heatmap.classList.toggle('only-reliable',mode==='reliable')", self.html)

    def test_main_grid_axes_ascending_and_pixel_conversion(self):
        html = self.html
        thead = re.search(r"<thead>(.*?)</thead>", html, re.S).group(1)
        self.assertEqual(re.findall(r'<th scope="col"><span>([^<]+)</span><small>([^<]+)</small></th>', thead),
                         [("前方 15.25 像素", "第 0 列"), ("前方 45.75 像素", "第 1 列"), ("前方 76.25 像素", "第 2 列")])
        tbody = re.search(r"<tbody>(.*?)</tbody>", html, re.S).group(1)
        row_heads = re.findall(r'<th scope="row" class="([^"]*)"><strong>([^<]+)</strong><small>([^<]+)</small></th>', tbody)
        self.assertEqual(row_heads, [("", "上 15.6", "第 -2 行"), ("", "上 5.2", "第 -1 行"),
                                     ("flat", "平齐 0", "平齐的格子"), ("", "下 15.6", "第 1 行"), ("", "下 26", "第 2 行")])
        # 平齐的“0”必须加粗；上负下正，y 行从上往下按 iy 升序，符合屏幕方向。
        self.assertIn(".heatmap th.flat strong{color:#111d36;font-weight:900", html)
        self.assertEqual(len(re.findall(r"<tr><th scope=\"row\"", tbody)), 5)
        self.assertEqual(len(self.buttons), 6)
        self.assertEqual(tbody.count('class="cell untried not-reliable"'), 9, "未测过的行列交叉位置也保留灰格")

    def test_cell_color_classes_and_reliable_thick_border(self):
        b = self.buttons
        self.assertEqual(b[(0, -2)]["classes"], ["cell", "stable", "reliable"])
        self.assertEqual(b[(2, -2)]["classes"], ["cell", "general", "not-reliable"])
        self.assertEqual(b[(0, 0)]["classes"], ["cell", "general", "not-reliable"])
        self.assertEqual(b[(1, 1)]["classes"], ["cell", "general", "reliable"])
        self.assertEqual((b[(2, 1)]["hits"], b[(2, 1)]["attempts"], b[(2, 1)]["rate"], b[(2, 1)]["classes"]),
                         (4, 4, "100.0%", ["cell", "stable", "reliable"]))
        self.assertEqual(b[(2, 2)]["classes"], ["cell", "miss", "not-reliable"])
        for key in ((0, -2), (1, 1), (2, 1)):
            self.assertTrue(b[key]["reliable"])
            self.assertGreaterEqual(b[key]["attempts"], 4)
        for key, cell in b.items():
            self.assertEqual(cell["reliable"], cell["attempts"] >= 4, key)
            self.assertNotIn("untried", cell["classes"])
        html = self.html
        for declaration in (".cell.stable{background:var(--stable-bg);color:var(--stable-ink);border-color:var(--stable-line)}",
                            ".cell.general{background:var(--general-bg);color:var(--general-ink);border-color:var(--general-line)}",
                            ".cell.miss{background:var(--miss-bg);color:var(--miss-ink);border-color:var(--miss-line)}",
                            ".cell.untried{background:#f7f8fb;color:#8a94a8;border:1.5px dashed #b9c3d4}",
                            ".cell.reliable{border:3px solid var(--reliable);box-shadow:0 0 0 1.5px #fff inset}",
                            "--stable-bg:#dbf7e6", "--general-bg:#dfefff", "--miss-bg:#ffe1e1"):
            self.assertIn(declaration, html)
        self.assertIn("width:84px;height:62px;border-radius:12px;border:1.5px solid transparent", html)
        self.assertIn(".heatmap.only-reliable .cell.not-reliable{opacity:.16", html)

    def test_click_detail_fields_consistent_with_grid_values(self):
        html = self.html
        self.assertIn('<div class="detail" id="cell-detail" aria-live="polite">', html)
        self.assertIn("点击任意有数据的格子，查看它的前方距离、上下距离、格子坐标、命中次数和样本是否充足。", html)
        self.assertTrue(all('type="button" class="cell ' in html for _ in [0]))
        # 详情由实测格子自己的 dataset 推导：前方/上下像素、ix/iy、命中尝试、百分比、样本是否够门槛。
        for snippet in ("cell.addEventListener('click'", "describeCell(cell)", "var front=(ix+0.5)*cw, signedY=(iy+0.5)*ch",
                        "vertical='上方 '+pxText(Math.abs(signedY))+' 像素'", "vertical='下方 '+pxText(signedY)+' 像素'",
                        "前方像素距离", "上下像素距离", "格子坐标 (ix, iy)", "命中 / 尝试", "命中率", "样本是否充足",
                        "enough=attempts>=min", "cell.dataset.rate", "'是，样本充足（'+attempts+' 次 ≥ 门槛 '+min+' 次）'",
                        "'否，样本还少（'+attempts+' 次 < 门槛 '+min+' 次）'", "detail.innerHTML="):
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, html)
        # 格子的 data-* 和页面内展示值一致（不靠 JS 重新算一个不同口径）。
        self.assertEqual(self.buttons[(2, -2)], {"classes": ["cell", "general", "not-reliable"], "hits": 1, "attempts": 2,
                                                  "reliable": False, "rate": "50.0%"})
        self.assertIn(">50.0%</span><span class=\"count\">中 1/2</span>", html)
        self.assertIn(">50.0%</span><span class=\"count\">中 2/4</span>", html)
        self.assertIn(">80.0%</span><span class=\"count\">中 8/10</span>", html)

    def test_bottom_concise_legend_explains_colors_and_thick_border(self):
        legend = re.search(r'<div class="legend-line">(.*?)</div>', self.html, re.S).group(1)
        plain = re.sub(r"<[^>]+>", "", legend)
        for phrase in ("图例：", "绿色 ≥80%（稳中）", "浅蓝 50%–79%（一般）", "浅红 &lt;50%（常打空）",
                       "灰色虚线＝没测过", "深色粗边框＝样本充足（尝试 ≥ 4 次）"):
            self.assertIn(phrase, legend)
        # 仍是一句话，没有另起表格/多段说明。
        self.assertLess(len(plain), 130)
        self.assertEqual(plain.count("。"), 1)
        chart_section_start = self.html.index('<section aria-label="二维命中热力图">')
        chart_section_end = self.html.index("</section>", chart_section_start)
        self.assertTrue(chart_section_start < self.html.index('class="legend-line"') < chart_section_end)

    def test_different_dimensions_threshold_and_empty_archive(self):
        doc = {"skill": "另一个技能", "params": {"cell_width_px": 40, "cell_height_px": 15, "reliable_min_attempts": 5},
               "cells": [{"ix": 3, "iy": -1, "hits": 4, "attempts": 5}]}
        html = render_hit_report_html(doc)
        for text in ("另一个技能", 'data-cw="40.0" data-ch="15.0" data-threshold="5"', "前方 140 像素", "上 7.5",
                     ">5 次<", "命中 4 次 · 打空 1 次", ">80.0%<", "命中 4 次 ÷ 出手 5 次 · 共记录 1 个格子", ">1 格<",
                     "合计命中率 80.0% · 命中 4 次 / 尝试 5 次", "横向：前方 140 ~ 140 像素",
                     "纵向：上方 7.5 ~ 下方 0 像素", "只看靠谱格（≥ 5 次）", "每格至少 5 次尝试（reliable_min_attempts = 5）",
                     "深色粗边框＝样本充足（尝试 ≥ 5 次）"):
            self.assertIn(text, html)
        for stale in ("魔法", "测试&lt;技能", "data-ix=\"0\"", "前方 15.25", "<strong>平齐 0</strong>", "≥ 8 次", "≥ 4 次"):
            self.assertNotIn(stale, html)
        self.assertEqual(measured_buttons(html)[(3, -1)]["classes"], ["cell", "stable", "reliable"])
        empty = render_hit_report_html({"skill": "空档案", "params": {"cell_width_px": 25, "cell_height_px": 12,
                                                                     "reliable_min_attempts": 9}, "cells": []})
        for text in ("空档案", ">0 次<", "命中 0 次 · 打空 0 次", ">暂无<", "共记录 0 个格子", ">0 格<",
                     "合计命中率 暂无 · 命中 0 次 / 尝试 0 次", "横向：暂无记录", "纵向：暂无记录",
                     "还没有任何命中范围记录", f"近期命中率：{RECENT_UNAVAILABLE}"):
            self.assertIn(text, empty)
        self.assertNotIn('id="heatmap"', empty)
        self.assertNotIn('data-display=', empty)
        self.assertIn("reliable_min_attempts = 9", empty)


class HitRateReportPersistenceTests(unittest.TestCase):
    def test_sidecar_path_keeps_dots_in_skill_name_and_same_stem(self):
        self.assertEqual(hit_report_path_for(Path("技能.v2.json")), Path("技能.v2.html"))
        g = HitRateGrid(HitRateConfig(persist_path=Path("技能.v2.json")), load=False)
        self.assertEqual(g.preview_path, Path("技能.v2.jpg"))
        self.assertEqual(g.report_path, Path("技能.v2.html"))
        self.assertIsNone(HitRateGrid(HitRateConfig(persist_path=None), load=False).report_path)

    def test_atomic_write_refreshes_same_stem_without_temps(self):
        with tempfile.TemporaryDirectory() as td:
            json_path = Path(td) / "x.y.json"
            report = write_hit_report(json_path, dynamic_doc())
            target = json_path.with_name("x.y.html")
            self.assertEqual(report, target)
            self.assertEqual([p.name for p in Path(td).iterdir()], ["x.y.html"])
            first = target.read_text(encoding="utf-8")
            self.assertIn("共记录 6 个格子", first)
            changed = dynamic_doc()
            changed["cells"] = [{"ix": 0, "iy": -1, "hits": 1, "attempts": 1}]
            write_hit_report(json_path, changed)
            second = target.read_text(encoding="utf-8")
            self.assertNotEqual(first, second)
            self.assertIn("共记录 1 个格子", second)
            self.assertEqual([p.name for p in Path(td).iterdir()], ["x.y.html"], "原子替换不留临时文件")
            # 即使写前已有旧报告，渲染失败也不能改掉旧 HTML 或留下垃圾临时文件。
            with mock.patch("hit_rate_report.render_hit_report_html", side_effect=RuntimeError("render boom")):
                with self.assertRaises(RuntimeError):
                    write_hit_report(json_path, changed)
            self.assertEqual(target.read_text(encoding="utf-8"), second)
            self.assertEqual([p.name for p in Path(td).iterdir()], ["x.y.html"])


if __name__ == "__main__":
    unittest.main()
