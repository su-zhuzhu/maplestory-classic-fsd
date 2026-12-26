# -*- coding: utf-8 -*-
"""rope_report.py —— 把已落盘的爬绳学习档案渲染为自包含中文可视化 HTML（纯离线，无第三方依赖）。

输入是 save_document 即将写入 JSON 的同一份文档；所有数字只从 launch.arms 的整数计数求和，
格子颜色按精确比例判定，不估算、不补齐不存在的近期时间序列。报告默认写到同目录同名 .html。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from html import escape
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping


TRUSTED_ATTEMPTS = 8                    # “样本量够参考”的报告提示门槛，与命中率可靠格默认起点一致；不改学习算法
SIDE_ORDER = (-1, 1)
SIDE_LABELS = {-1: "从左边往右跳", 1: "从右边往左跳"}
HOLD_LABELS = {0: "短按", 1: "中按", 2: "长按"}
RECENT_UNAVAILABLE = "暂无法计算（无时间序列）"


@dataclass(frozen=True)
class CellCounts:
    success: int = 0
    fail: int = 0

    @property
    def attempts(self) -> int:
        return self.success + self.fail

    @property
    def rate_kind(self) -> str:
        if self.attempts == 0:
            return "untried"
        scaled = self.success * 100
        if scaled >= 60 * self.attempts:
            return "easy"
        if scaled >= 40 * self.attempts:
            return "general"
        return "hard"


@dataclass(frozen=True)
class RopeReportModel:
    map_name: str
    updated_at: str
    rope_ids: tuple[str, ...]
    gaps: tuple[float, ...]
    holds: tuple[int, ...]
    cells: dict[tuple[str, int, float, int], CellCounts]
    totals: dict[str, CellCounts]                 # rope_id -> 合计
    overall: CellCounts
    gains: dict[str, float]
    bias: dict[str, float]


def _nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return int(value)


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _rope_natural_key(rope_id: str) -> tuple:
    text = str(rope_id)
    if len(text) >= 2 and text[0] in "rR" and text[1:].isdigit():
        return (0, int(text[1:]), text)
    return (1, 0, text)


def rope_display_name(rope_id: str) -> str:
    text = str(rope_id)
    if len(text) >= 2 and text[0] in "rR" and text[1:].isdigit():
        return f"{int(text[1:])}号绳 ({text})"
    return f"绳索 {text}"


def hold_label(bucket: int) -> str:
    return HOLD_LABELS.get(int(bucket), f"第{int(bucket) + 1}档按住")


def gap_label(gap_mm: float) -> str:
    text = f"{float(gap_mm):.3f}".rstrip("0").rstrip(".")
    return f"离 {text}mm"


def format_percent(success: int, attempts: int, decimals: int = 1) -> str:
    """整数次数精确计算百分比；四舍五入采用十进制定点 HALF_UP，无数据返回“暂无”。"""
    if attempts <= 0:
        return "暂无"
    value = (Decimal(int(success)) * Decimal(100) / Decimal(int(attempts))).quantize(
        Decimal(1).scaleb(-int(decimals)), rounding=ROUND_HALF_UP
    )
    return f"{value:.{int(decimals)}f}%"


def build_report_model(document: Mapping[str, Any], rope_ids: Iterable[str] | None = None) -> RopeReportModel:
    """只从文档计数构造模型；未知 rope_id / gap_mm / hold_bucket 按数据自动扩充维度。"""
    doc = document if isinstance(document, Mapping) else {}
    launch = doc.get("launch", {})
    arms = launch.get("arms", []) if isinstance(launch, Mapping) else []
    merged: dict[tuple[str, int, float, int], list[int]] = {}
    observed_ropes: set[str] = set()
    if isinstance(arms, list):
        for item in arms:
            if not isinstance(item, Mapping):
                continue
            rid = item.get("rope_id")
            side = item.get("side")
            hold = _nonneg_int(item.get("hold_bucket"))
            gap = _finite_number(item.get("gap_mm"))
            success = _nonneg_int(item.get("success"))
            fail = _nonneg_int(item.get("fail"))
            if (not isinstance(rid, str) or not rid or isinstance(side, bool) or side not in SIDE_ORDER
                    or gap is None or gap <= 0.0 or hold is None or success is None or fail is None):
                continue
            key = (rid, int(side), round(float(gap), 3), int(hold))
            counts = merged.setdefault(key, [0, 0])
            counts[0] += success
            counts[1] += fail
            observed_ropes.add(rid)
    requested = {str(r) for r in (rope_ids or ()) if str(r)}
    ordered_ropes = tuple(sorted(observed_ropes | requested, key=_rope_natural_key))
    gaps = tuple(sorted({key[2] for key in merged}))
    holds = tuple(sorted({key[3] for key in merged}))
    cells = {key: CellCounts(vals[0], vals[1]) for key, vals in merged.items()}
    totals: dict[str, CellCounts] = {}
    grand_s = grand_f = 0
    for rid in ordered_ropes:
        s = sum(c.success for key, c in cells.items() if key[0] == rid)
        f = sum(c.fail for key, c in cells.items() if key[0] == rid)
        totals[rid] = CellCounts(s, f)
        grand_s += s
        grand_f += f
    pulse = doc.get("pulse", {})
    raw_gains = pulse.get("gains_mm_s", {}) if isinstance(pulse, Mapping) else {}
    gains: dict[str, float] = {}
    if isinstance(raw_gains, Mapping):
        for name, key in (("左", "-1"), ("右", "1")):
            value = raw_gains.get(key, raw_gains.get(int(key)))
            number = _finite_number(value)
            if number is not None:
                gains[name] = number
    calibration = doc.get("calibration", {})
    raw_bias = calibration.get("bias_mm", {}) if isinstance(calibration, Mapping) else {}
    bias: dict[str, float] = {}
    if isinstance(raw_bias, Mapping):
        for rid, value in raw_bias.items():
            number = _finite_number(value)
            if number is not None and str(rid):
                bias[str(rid)] = number
    return RopeReportModel(
        map_name=str(doc.get("map_name") or "未命名地图"), updated_at=str(doc.get("updated_at") or ""),
        rope_ids=ordered_ropes, gaps=gaps, holds=holds, cells=cells, totals=totals,
        overall=CellCounts(grand_s, grand_f), gains=gains, bias=bias,
    )


def _friendly_time(raw: str) -> str:
    if not raw:
        return "暂无记录"
    try:
        moment = datetime.fromisoformat(raw)
        return moment.strftime("%Y年%m月%d日 %H:%M:%S")
    except (TypeError, ValueError):
        return raw


def _fixed(value: float, decimals: int) -> str:
    if value == 0:
        value = 0.0
    return f"{value:.{decimals}f}"


def _rate_text(counts: CellCounts) -> str:
    return format_percent(counts.success, counts.attempts)


def _rope_summary(model: RopeReportModel, rid: str) -> str:
    """对选中绳子的大白话总结：最稳组合、样本是否够、下一步补哪里。"""
    tried: list[tuple[tuple, str, CellCounts]] = []
    untried: list[str] = []
    for side in SIDE_ORDER:
        for gap in model.gaps:
            for hold in model.holds:
                counts = model.cells.get((rid, side, gap, hold), CellCounts())
                label = f"{SIDE_LABELS[side]}、{gap_label(gap)}、{hold_label(hold)}"
                if counts.attempts > 0:
                    tried.append(((counts.success * 100.0 / counts.attempts, counts.attempts, counts.success, -side, -gap, -hold), label, counts))
                else:
                    untried.append(label)
    rope_total = model.totals.get(rid, CellCounts())
    if not tried:
        first = untried[0] if untried else "任意站位"
        return (f"这根绳子还没有实测记录，谈不上哪种跳法最稳，样本量不够。"
                f"下一步先试「{first}」，并尽量把常用组合各累积到至少 {TRUSTED_ATTEMPTS} 次再比较。")
    # 成功率优先（用精确分数比较），同率时选次数更多的，仍同则按固定顺序保证确定性。
    def better(a, b):
        ca, cb = a[2], b[2]
        lhs, rhs = ca.success * cb.attempts, cb.success * ca.attempts
        if lhs != rhs:
            return lhs > rhs
        if ca.attempts != cb.attempts:
            return ca.attempts > cb.attempts
        if ca.success != cb.success:
            return ca.success > cb.success
        return a[1] < b[1]
    best = tried[0]
    for item in tried[1:]:
        if better(item, best):
            best = item
    _key, best_label, best_counts = best
    best_rate = format_percent(best_counts.success, best_counts.attempts)
    enough = best_counts.attempts >= TRUSTED_ATTEMPTS
    if enough:
        sample_text = (f"这根绳子一共试了 {rope_total.attempts} 次，最稳组合已经试了 {best_counts.attempts} 次，"
                       f"达到单格 {TRUSTED_ATTEMPTS} 次的参考线，样本量够用来下判断。")
    else:
        sample_text = (f"这根绳子一共试了 {rope_total.attempts} 次，但最稳组合只试了 {best_counts.attempts} 次，"
                       f"还不到单格 {TRUSTED_ATTEMPTS} 次的参考线，样本量不够，先别把这个成功率当成定论。")
    under_sampled = [f"「{label}」（{counts.attempts} 次）" for _k, label, counts in tried if counts.attempts < TRUSTED_ATTEMPTS]
    if not enough:
        if untried:
            next_text = (f"下一步先重复「{best_label}」把它补到至少 {TRUSTED_ATTEMPTS} 次；"
                         f"有余力再试还没测过的「{untried[0]}」。")
        else:
            next_text = f"下一步先重复「{best_label}」把它补到至少 {TRUSTED_ATTEMPTS} 次，确认它是不是真的最稳。"
    elif untried:
        examples = "」「".join(untried[:2])
        more = f"等 {len(untried)} 个组合" if len(untried) > 2 else "这些组合"
        next_text = f"下一步重点补还没试过的「{examples}」{more}，看看有没有更高的成功率。"
    elif under_sampled:
        next_text = f"下一步重点复测样本还偏少的「{'」「'.join(under_sampled[:2])}」，每个补到至少 {TRUSTED_ATTEMPTS} 次。"
    else:
        next_text = "所有组合的样本都已达到参考线，可以继续用目前最稳的跳法，并留意实机变化。"
    if best_counts.success == 0:
        best_sentence = (f"这根绳子目前试过的跳法还没有成功过一次，成功率最高也只有 {best_rate}"
                         f"（成功 0 次 / 共 {best_counts.attempts} 次），谈不上哪种最稳。")
    else:
        best_sentence = (f"这根绳子目前最稳的是「{best_label}」，成功率 {best_rate}"
                         f"（成功 {best_counts.success} 次 / 共 {best_counts.attempts} 次）。")
    return f"{best_sentence}{sample_text}{next_text}"


def _cell_html(counts: CellCounts) -> str:
    kind = counts.rate_kind
    if counts.attempts == 0:
        return '<td class="cell untried"><span class="rate muted">未试过</span><span class="detail">还没试过</span></td>'
    rate = format_percent(counts.success, counts.attempts)
    return (f'<td class="cell {kind}"><span class="rate">{escape(rate)}</span>'
            f'<span class="detail">中 {counts.success}/{counts.attempts}</span></td>')


def _table_html(model: RopeReportModel, rid: str, side: int) -> str:
    parts = [f'<table class="grid" aria-label="{escape(SIDE_LABELS[side])}">', "<thead><tr>",
             '<th scope="col" class="corner">按住多久 ＼ 离绳距离</th>']
    for gap in model.gaps:
        parts.append(f'<th scope="col">{escape(gap_label(gap))}</th>')
    parts.append("</tr></thead><tbody>")
    for hold in model.holds:
        parts.append(f'<tr><th scope="row">{escape(hold_label(hold))}</th>')
        for gap in model.gaps:
            parts.append(_cell_html(model.cells.get((rid, side, gap, hold), CellCounts())))
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


_CSS = r"""
:root{--ink:#172033;--muted:#657089;--line:#dfe5ef;--paper:#ffffff;--bg:#f2f5fa;--easy:#dcf7e8;--easy-ink:#11623f;--easy-line:#7fd7aa;--general:#e0efff;--general-ink:#1b5c9e;--general-line:#8dc4f5;--hard:#ffe3e3;--hard-ink:#a63232;--hard-line:#f2a4a4;--accent:#2857d8}
*{box-sizing:border-box}
body{margin:0;background:linear-gradient(180deg,#eef3ff 0,#f7f8fb 300px);color:var(--ink);font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",system-ui,sans-serif;line-height:1.65}
.shell{max-width:1180px;margin:0 auto;padding:32px 20px 56px}
header{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:10px;margin-bottom:22px}
h1{font-size:clamp(25px,3vw,36px);line-height:1.25;margin:0 0 6px;letter-spacing:.02em}
.subtitle{color:var(--muted);font-size:14px}
.badge{display:inline-block;background:#e8efff;color:#244bb3;border-radius:999px;padding:5px 13px;font-size:13px;font-weight:700}
.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:0 0 14px}
.card{background:var(--paper);border:1px solid var(--line);border-radius:18px;padding:18px 18px 16px;box-shadow:0 7px 24px rgba(33,52,94,.07);min-width:0}
.card-title{font-size:13px;color:var(--muted);font-weight:700;letter-spacing:.04em;margin-bottom:6px}
.card-main{font-size:32px;font-weight:800;line-height:1.2;word-break:break-word}
.card-main.small{font-size:19px;line-height:1.45;padding:4px 0}
.card-main.bigtext{font-size:19px;line-height:1.45}
.card-note{font-size:13px;color:var(--muted);margin-top:8px}
.rope-mini{display:flex;justify-content:space-between;gap:10px;padding:4px 0;font-size:14px;border-bottom:1px dashed #edf0f5}
.rope-mini:last-child{border-bottom:0}
.rope-mini strong{font-weight:700;white-space:nowrap}
.rope-mini .rate{color:var(--accent);font-weight:800}
.rate-line{background:#fff;border:1px solid var(--line);border-radius:14px;padding:12px 16px;font-size:14px;color:#36425b;margin-bottom:22px;box-shadow:0 3px 12px rgba(33,52,94,.04)}
.rate-line strong{color:var(--ink)}
.section-head{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:22px 0 14px}
.section-head h2{font-size:20px;margin:0}
.rope-tabs{display:flex;gap:9px;flex-wrap:wrap}
.tab{border:1px solid #cdd8ea;background:#fff;color:#34425e;border-radius:999px;padding:8px 17px;font-size:14px;font-weight:700;cursor:pointer;font-family:inherit;transition:all .15s ease}
.tab:hover{border-color:#8ea8e8;color:var(--accent)}
.tab.active{background:var(--accent);border-color:var(--accent);color:#fff;box-shadow:0 5px 14px rgba(40,87,216,.24)}
.panel{animation:fade .18s ease}
.panel[hidden]{display:none}
@keyframes fade{from{opacity:.35;transform:translateY(3px)}to{opacity:1;transform:none}}
.side-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.side-card{background:#fff;border:1px solid var(--line);border-radius:18px;padding:17px;box-shadow:0 6px 20px rgba(33,52,94,.055);min-width:0}
.side-head{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:6px 12px;margin-bottom:12px}
.side-head h3{font-size:17px;margin:0}
.side-stats{font-size:13px;color:#48556e;background:#f4f7fc;border-radius:999px;padding:4px 11px;font-weight:600}
.grid{width:100%;border-collapse:separate;border-spacing:6px;table-layout:fixed}
.grid th{font-weight:700;color:#43506b;font-size:13px;text-align:center;padding:6px 3px}
.grid th.corner{text-align:left;width:22%;font-weight:600;color:#657089;font-size:12px;line-height:1.4}
.grid tbody th{text-align:left;width:22%;font-size:14px;color:#25314a;padding-left:4px}
.cell{border-radius:12px;padding:12px 5px 10px;text-align:center;border:1.5px solid transparent;min-width:0}
.cell .rate{display:block;font-size:clamp(18px,2.2vw,25px);font-weight:800;line-height:1.25;letter-spacing:-.01em}
.cell .detail{display:block;font-size:12px;margin-top:3px;opacity:.84;white-space:nowrap}
.cell.easy{background:var(--easy);color:var(--easy-ink);border-color:var(--easy-line)}
.cell.general{background:var(--general);color:var(--general-ink);border-color:var(--general-line)}
.cell.hard{background:var(--hard);color:var(--hard-ink);border-color:var(--hard-line)}
.cell.untried{background:#f7f8fb;color:#8a94a8;border:1.5px dashed #bcc5d5}
.cell .muted{font-size:16px}
.summary{margin-top:16px;background:#fffdf2;border:1px solid #f1e2a6;border-radius:16px;padding:15px 17px;color:#51441c;font-size:14.5px}
.summary strong{color:#2b2410}
.summary .tag{display:inline-block;background:#fff3bf;color:#755600;border-radius:999px;padding:2px 10px;font-size:12px;font-weight:800;margin-right:8px;vertical-align:2px}
.legend{display:flex;flex-wrap:wrap;gap:8px 16px;margin:14px 2px 0;color:#5e6a82;font-size:12.5px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.dot{width:12px;height:12px;border-radius:4px;display:inline-block;border:1px solid transparent}
.dot.easy{background:var(--easy);border-color:var(--easy-line)}.dot.general{background:var(--general);border-color:var(--general-line)}.dot.hard{background:var(--hard);border-color:var(--hard-line)}.dot.untried{background:#f7f8fb;border:1px dashed #aeb8c9}
.empty{background:#fff;border:1px dashed #cbd5e4;border-radius:18px;text-align:center;color:var(--muted);padding:42px 20px}
footer{margin-top:24px;color:#7a859b;font-size:12px;line-height:1.8}
@media(max-width:900px){.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:720px){.shell{padding:22px 12px 40px}.cards{grid-template-columns:1fr 1fr}.card{padding:14px;border-radius:15px}.card-main{font-size:26px}.card-main.bigtext{font-size:16px}.side-grid{grid-template-columns:1fr}.side-card{padding:13px 10px}.grid{border-spacing:4px}.cell{padding:11px 2px 9px}.cell .rate{font-size:19px}.side-head{flex-direction:column;align-items:flex-start}}
@media(max-width:430px){.cards{grid-template-columns:1fr}}
@media print{body{background:#fff}.tab{display:none}.panel[hidden]{display:block}.side-grid{grid-template-columns:1fr 1fr}}
"""


def _pulse_line(model: RopeReportModel) -> str:
    gain_parts = []
    for name in ("左", "右"):
        if name in model.gains:
            gain_parts.append(f"{name}移 {_fixed(model.gains[name], 2)} mm/秒")
        else:
            gain_parts.append(f"{name}移 暂无")
    if model.bias:
        bias_parts = []
        for rid in sorted(model.bias, key=_rope_natural_key):
            value = model.bias[rid]
            sign = "+" if value > 0 else ""
            bias_parts.append(f"{rope_display_name(rid)} {sign}{_fixed(value, 3)} mm")
        bias_text = "，".join(bias_parts)
    else:
        bias_text = "暂无"
    return (f"<strong>实测左右微调速度：</strong>{'，'.join(gain_parts)}；"
            f"<strong>校准偏置：</strong>{escape(bias_text)}。")


def render_rope_report(document: Mapping[str, Any], rope_ids: Iterable[str] | None = None) -> str:
    """从同一份已保存文档渲染完整自包含 HTML（无外链脚本、无网络字体）。"""
    model = build_report_model(document, rope_ids)
    total = model.overall
    total_rate = format_percent(total.success, total.attempts)
    rope_rows = []
    for rid in model.rope_ids:
        counts = model.totals.get(rid, CellCounts())
        if counts.attempts:
            note = f"{counts.attempts} 次 · 成功率 {format_percent(counts.success, counts.attempts)}"
        else:
            note = "还没有试过 · 成功率 暂无"
        rope_rows.append(f'<div class="rope-mini"><span>{escape(rope_display_name(rid))}</span><strong class="rate">{escape(note)}</strong></div>')
    rope_card_body = "".join(rope_rows) if rope_rows else '<div class="card-note">暂无绳子记录</div>'
    tabs = []
    panels = []
    if model.rope_ids:
        for index, rid in enumerate(model.rope_ids):
            active = index == 0
            tabs.append(f'<button type="button" class="tab{" active" if active else ""}" role="tab" aria-selected="{"true" if active else "false"}" aria-controls="rope-panel-{index}" id="rope-tab-{index}">{escape(rope_display_name(rid))}</button>')
            sides_html = []
            for side in SIDE_ORDER:
                counts = CellCounts()
                for gap in model.gaps:
                    for hold in model.holds:
                        c = model.cells.get((rid, side, gap, hold), CellCounts())
                        counts = CellCounts(counts.success + c.success, counts.fail + c.fail)
                side_stats = (f"总 {counts.attempts} 次 · 成功 {counts.success} 次 · 成功率 {format_percent(counts.success, counts.attempts)}")
                sides_html.append(f'<section class="side-card"><div class="side-head"><h3>{escape(SIDE_LABELS[side])}</h3><span class="side-stats">{escape(side_stats)}</span></div>{_table_html(model, rid, side)}</section>')
            summary = _rope_summary(model, rid)
            panels.append(f'<section class="panel" id="rope-panel-{index}" role="tabpanel" aria-labelledby="rope-tab-{index}"{" hidden" if not active else ""}><div class="side-grid">{"".join(sides_html)}</div><div class="summary"><span class="tag">这根绳子的结论</span>{escape(summary)}</div></section>')
        body_main = (f'<div class="rope-tabs" role="tablist" aria-label="选择绳子">{"".join(tabs)}</div>'
                     f'<div class="panels" style="margin-top:14px">{"".join(panels)}</div>')
        legend = ('<div class="legend"><span><i class="dot easy"></i>绿色：成功率 60% 及以上，容易抓住</span>'
                  '<span><i class="dot general"></i>浅蓝：成功率 40% 到 59%，表现一般</span>'
                  '<span><i class="dot hard"></i>浅红：成功率低于 40%，经常抓空</span>'
                  '<span><i class="dot untried"></i>灰色虚线：还没试过</span></div>')
    else:
        body_main = '<div class="empty">还没有任何爬绳尝试记录。完成一次上绳尝试并保存后，这里会出现两根绳子的成功率格子和改进建议。</div>'
        legend = ""
    script = r"""
(function(){
  var tabs = Array.prototype.slice.call(document.querySelectorAll('.tab'));
  var panels = Array.prototype.slice.call(document.querySelectorAll('.panel'));
  function select(index){
    tabs.forEach(function(tab,i){var on=i===index;tab.classList.toggle('active',on);tab.setAttribute('aria-selected',on?'true':'false');});
    panels.forEach(function(panel,i){panel.hidden=i!==index;});
  }
  tabs.forEach(function(tab,i){tab.addEventListener('click',function(){select(i);});});
})();
"""
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(model.map_name)} · 爬绳学习报告</title>
<style>{_CSS}</style>
</head>
<body>
<div class="shell">
<header><div><h1>爬绳学习报告</h1><div class="subtitle">{escape(model.map_name)} · 更新时间：{escape(_friendly_time(model.updated_at))}</div></div><span class="badge">根据已保存的爬绳学习记录生成</span></header>
<section class="cards" aria-label="核心指标">
  <div class="card"><div class="card-title">总尝试次数</div><div class="card-main">{total.attempts} 次</div><div class="card-note">成功 {total.success} 次 · 失败 {total.fail} 次</div></div>
  <div class="card"><div class="card-title">总成功率</div><div class="card-main">{escape(total_rate)}</div><div class="card-note">成功 {total.success} 次 ÷ 总共 {total.attempts} 次</div></div>
  <div class="card"><div class="card-title">每根绳子的尝试与成功率</div>{rope_card_body}</div>
  <div class="card"><div class="card-title">近期成功率</div><div class="card-main bigtext">{RECENT_UNAVAILABLE}</div><div class="card-note">记录里只有累计成功和失败次数，没有逐次先后或每次尝试的时间，不能编造“最近”的表现。</div></div>
</section>
<div class="rate-line">{_pulse_line(model)}</div>
<section aria-label="分绳子的详细表现">
<div class="section-head"><h2>每根绳子、每种跳法</h2></div>
{body_main}
{legend}
</section>
<footer>统计口径：只对“抓绳动作的逐臂成功/失败次数”求和；小字“中 成功数/总次数”里的“中”表示成功命中。百分比四舍五入保留 1 位小数，格子颜色按精确比例判定。单个组合累计 {TRUSTED_ATTEMPTS} 次以上才视为样本量较够，仅作提示，不改变学习策略。</footer>
</div>
<script>{script}</script>
</body>
</html>
"""


def report_path_for(profile_path: str | Path) -> Path:
    """报告与 JSON 同目录、同主文件名，后缀 .html。"""
    return Path(profile_path).with_suffix(".html")


def write_rope_report(profile_path: str | Path, document: Mapping[str, Any], rope_ids: Iterable[str] | None = None,
                      *, html: str | None = None) -> Path:
    """原子写 HTML 报告（临时文件 fsync 后替换）；返回报告路径。"""
    target = report_path_for(profile_path)
    payload = render_rope_report(document, rope_ids) if html is None else str(html)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(target.parent), delete=False,
                                         prefix=target.name + ".", suffix=".tmp", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            tmp = Path(handle.name)
        tmp.replace(target)
        tmp = None
        return target
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass


__all__ = [
    "TRUSTED_ATTEMPTS", "RECENT_UNAVAILABLE", "CellCounts", "RopeReportModel", "build_report_model",
    "render_rope_report", "write_rope_report", "report_path_for", "format_percent", "rope_display_name",
]
