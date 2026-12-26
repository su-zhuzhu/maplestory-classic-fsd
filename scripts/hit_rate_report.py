# -*- coding: utf-8 -*-
"""hit_rate_report.py —— 把技能命中范围学习 JSON 渲染为大白话中文 2D 热力图 HTML（单文件，纯标准库）。

只读取已落盘的 cells / params：格子坐标按每格宽高换算为像素距离；命中率只用原始 hits/attempts，
不用 Beta 后验替代实测。没有逐次出招时间序列，因此明确显示近期命中率暂无法计算。
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from html import escape
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping


RECENT_UNAVAILABLE = "暂无法计算（无时间序列）"


@dataclass(frozen=True)
class ReportCell:
    ix: int
    iy: int
    hits: int
    attempts: int
    reliable: bool

    @property
    def failures(self) -> int:
        return self.attempts - self.hits

    @property
    def rate_kind(self) -> str:
        if self.hits * 100 >= 80 * self.attempts:
            return "stable"
        if self.hits * 100 >= 50 * self.attempts:
            return "general"
        return "miss"

    @property
    def rate_text(self) -> str:
        return format_percent(self.hits, self.attempts)


@dataclass(frozen=True)
class HitReportModel:
    skill: str
    cells: dict[tuple[int, int], ReportCell]
    columns: tuple[int, ...]
    rows: tuple[int, ...]
    cell_width_px: float
    cell_height_px: float
    reliable_min_attempts: int
    total_hits: int
    total_attempts: int
    reliable_cells: int
    reliable_hits: int
    reliable_attempts: int

    @property
    def total_failures(self) -> int:
        return self.total_attempts - self.total_hits

    @property
    def total_rate_text(self) -> str:
        return format_percent(self.total_hits, self.total_attempts)

    @property
    def reliable_rate_text(self) -> str:
        return format_percent(self.reliable_hits, self.reliable_attempts)

    def x_px(self, ix: int) -> float:
        """列 ix 的实测代表距离：该格中心 (ix + 0.5) * 格宽。"""
        return round((int(ix) + 0.5) * self.cell_width_px, 10)

    def y_px(self, iy: int) -> float:
        """行 iy 的中心有符号偏移：(iy + 0.5) * 格高；负=上方，正=下方。"""
        return round((int(iy) + 0.5) * self.cell_height_px, 10)

    @property
    def horizontal_range(self) -> tuple[float, float] | None:
        if not self.cells:
            return None
        values = [self.x_px(ix) for ix, _iy in self.cells]
        return min(values), max(values)

    @property
    def upper_reach_px(self) -> float | None:
        if not self.cells:
            return None
        return max([0.0] + [max(0.0, -self.y_px(iy)) for _ix, iy in self.cells])

    @property
    def lower_reach_px(self) -> float | None:
        if not self.cells:
            return None
        return max([0.0] + [max(0.0, self.y_px(iy)) for _ix, iy in self.cells])


def format_percent(hits: int, attempts: int, decimals: int = 1) -> str:
    if attempts <= 0:
        return "暂无"
    value = (Decimal(int(hits)) * Decimal(100) / Decimal(int(attempts))).quantize(
        Decimal(1).scaleb(-int(decimals)), rounding=ROUND_HALF_UP
    )
    return f"{value:.{int(decimals)}f}%"


def format_px(value: float) -> str:
    number = float(value)
    if not math.isfinite(number):
        return "暂无"
    if abs(number - round(number)) < 1e-7:
        return str(int(round(number)))
    return f"{number:.2f}".rstrip("0").rstrip(".")


def _positive_param(params: Mapping[str, Any], name: str, default: float) -> float:
    value = params.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"参数 {name} 必须是正数")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"参数 {name} 必须是正数")
    return number


def build_hit_report_model(document: Mapping[str, Any]) -> HitReportModel:
    raw = document if isinstance(document, Mapping) else {}
    params = raw.get("params", {})
    if not isinstance(params, Mapping):
        raise ValueError("命中范围档案 params 不是对象")
    cw = _positive_param(params, "cell_width_px", 20.0)
    ch = _positive_param(params, "cell_height_px", 20.0)
    threshold_raw = params.get("reliable_min_attempts", 8)
    if isinstance(threshold_raw, bool) or not isinstance(threshold_raw, int) or threshold_raw < 1:
        raise ValueError("reliable_min_attempts 必须是正整数")
    threshold = int(threshold_raw)
    merged: dict[tuple[int, int], list[int]] = {}
    raw_cells = raw.get("cells", [])
    if isinstance(raw_cells, list):
        for item in raw_cells:
            if not isinstance(item, Mapping):
                continue
            ix, iy, hits, attempts = item.get("ix"), item.get("iy"), item.get("hits"), item.get("attempts")
            if any(isinstance(v, bool) or not isinstance(v, int) for v in (ix, iy, hits, attempts)):
                continue
            if ix < 0 or hits < 0 or attempts <= 0 or hits > attempts:
                continue
            counts = merged.setdefault((int(ix), int(iy)), [0, 0])
            counts[0] += int(hits)
            counts[1] += int(attempts)
    cells = {(ix, iy): ReportCell(ix, iy, vals[0], vals[1], vals[1] >= threshold) for (ix, iy), vals in merged.items()}
    columns = tuple(sorted({ix for ix, _iy in cells}))
    rows = tuple(sorted({iy for _ix, iy in cells}))
    if cells:
        columns = tuple(range(min(columns), max(columns) + 1))
        rows = tuple(range(min(rows), max(rows) + 1))
    reliable = [c for c in cells.values() if c.reliable]
    skill = raw.get("skill")
    skill_name = str(skill).strip() if isinstance(skill, str) and skill.strip() else "未命名技能"
    return HitReportModel(
        skill=skill_name, cells=cells, columns=columns, rows=rows, cell_width_px=cw, cell_height_px=ch,
        reliable_min_attempts=threshold,
        total_hits=sum(c.hits for c in cells.values()), total_attempts=sum(c.attempts for c in cells.values()),
        reliable_cells=len(reliable), reliable_hits=sum(c.hits for c in reliable), reliable_attempts=sum(c.attempts for c in reliable),
    )


def horizontal_label(model: HitReportModel, ix: int) -> str:
    return f"前方 {format_px(model.x_px(ix))} 像素"


def vertical_label(model: HitReportModel, iy: int) -> str:
    if iy < 0:
        return f"上 {format_px(abs(model.y_px(iy)))}"
    if iy == 0:
        return "平齐 0"
    return f"下 {format_px(model.y_px(iy))}"


def _cell_html(model: HitReportModel, ix: int, iy: int) -> str:
    cell = model.cells.get((ix, iy))
    if cell is None:
        return '<td class="cell-slot"><div class="cell untried not-reliable" aria-label="没测过"><span class="untried-text">没测过</span></div></td>'
    classes = f"cell {cell.rate_kind} {'reliable' if cell.reliable else 'not-reliable'}"
    return (f'<td class="cell-slot"><button type="button" class="{classes}" data-ix="{ix}" data-iy="{iy}" '
            f'data-hits="{cell.hits}" data-attempts="{cell.attempts}" data-reliable="{1 if cell.reliable else 0}" '
            f'data-rate="{escape(cell.rate_text)}" aria-label="{escape(horizontal_label(model, ix))}，{escape(vertical_label(model, iy))}，命中 {cell.hits} 次，尝试 {cell.attempts} 次，命中率 {escape(cell.rate_text)}">'
            f'<span class="rate">{escape(cell.rate_text)}</span><span class="count">中 {cell.hits}/{cell.attempts}</span></button></td>')


_CSS = r"""
:root{--ink:#182033;--muted:#68738b;--line:#dfe5ef;--blue:#295bd8;--stable-bg:#dbf7e6;--stable-ink:#0f6841;--stable-line:#75d5a2;--general-bg:#dfefff;--general-ink:#185b9f;--general-line:#88c1f3;--miss-bg:#ffe1e1;--miss-ink:#a93131;--miss-line:#f2a1a1;--reliable:#182b52}
*{box-sizing:border-box}body{margin:0;background:linear-gradient(180deg,#eef3ff 0,#f7f8fb 310px);color:var(--ink);font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",system-ui,sans-serif;line-height:1.6}
.shell{max-width:1240px;margin:0 auto;padding:32px 20px 56px}header{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:10px;margin-bottom:22px}h1{font-size:clamp(25px,3vw,36px);line-height:1.25;margin:0 0 6px;letter-spacing:.02em}.subtitle{color:var(--muted);font-size:14px}.top-badge{display:inline-block;background:#e8efff;color:#244bb3;border-radius:999px;padding:5px 13px;font-size:13px;font-weight:700}
.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin-bottom:14px}.card{background:#fff;border:1px solid var(--line);border-radius:18px;padding:18px;box-shadow:0 7px 24px rgba(33,52,94,.07);min-width:0}.card-title{font-size:13px;color:var(--muted);font-weight:700;letter-spacing:.04em;margin-bottom:6px}.card-main{font-size:32px;font-weight:800;line-height:1.25}.card-note{font-size:13px;color:var(--muted);margin-top:7px}.coverage-line{font-size:15px;font-weight:700;color:#283753;line-height:1.85;margin-top:3px}.coverage-line span{display:block;white-space:nowrap}
.fact-line{background:#fff;border:1px solid var(--line);border-radius:14px;padding:11px 16px;font-size:14px;color:#36425b;margin-bottom:18px;box-shadow:0 3px 12px rgba(33,52,94,.04);display:flex;flex-wrap:wrap;gap:6px 20px}.fact-line .recent{color:#8a4b12;font-weight:800}.fact-line strong{color:var(--ink)}
.controls{display:flex;flex-wrap:wrap;gap:10px 22px;margin:6px 0 14px}.control-group{display:inline-flex;flex-wrap:wrap;align-items:center;gap:7px}.control-label{font-size:12.5px;color:var(--muted);font-weight:700;margin-right:2px}.toggle{border:1px solid #ccd7ea;background:#fff;color:#35435e;border-radius:999px;padding:7px 14px;font-size:13px;font-weight:700;font-family:inherit;cursor:pointer;transition:.15s ease}.toggle:hover{border-color:#8fa8e8;color:var(--blue)}.toggle.active{background:var(--blue);border-color:var(--blue);color:#fff;box-shadow:0 4px 13px rgba(41,91,216,.22)}
.canvas{background:#fff;border:1px solid var(--line);border-radius:18px;box-shadow:0 6px 20px rgba(33,52,94,.055);padding:17px;overflow:hidden}.scroll{overflow:auto;padding-bottom:4px}
.heatmap{border-collapse:separate;border-spacing:6px;margin:0 auto}.heatmap th{font-weight:700;color:#43506b;font-size:12.5px;text-align:center;padding:3px 5px;white-space:nowrap}.heatmap th small{display:block;color:#8a94a8;font-size:10.5px;font-weight:500;margin-top:-1px}.heatmap thead th{min-width:82px}.heatmap th.corner{text-align:left;color:#7a859b;font-size:11.5px;font-weight:600;min-width:92px;line-height:1.45}.heatmap tbody th{text-align:right;padding-right:7px;min-width:92px}.heatmap th.flat strong{color:#111d36;font-weight:900;font-size:13.5px}.cell-slot{padding:0}.cell{appearance:none;font-family:inherit;width:84px;height:62px;border-radius:12px;border:1.5px solid transparent;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:1px;line-height:1.25;padding:3px;text-align:center}.cell.stable{background:var(--stable-bg);color:var(--stable-ink);border-color:var(--stable-line)}.cell.general{background:var(--general-bg);color:var(--general-ink);border-color:var(--general-line)}.cell.miss{background:var(--miss-bg);color:var(--miss-ink);border-color:var(--miss-line)}.cell.untried{background:#f7f8fb;color:#8a94a8;border:1.5px dashed #b9c3d4}.cell .rate{font-size:18px;font-weight:800;letter-spacing:-.01em}.cell .count{display:none;font-size:13px;font-weight:800;white-space:nowrap}.heatmap.show-count .cell .rate{display:none}.heatmap.show-count .cell .count{display:block}.cell .untried-text{font-size:13px;font-weight:700}.cell[data-ix]{cursor:pointer;transition:transform .12s ease,box-shadow .12s ease}.cell[data-ix]:hover{transform:translateY(-1px);box-shadow:0 4px 11px rgba(24,43,82,.16)}.cell[data-ix]:focus-visible{outline:3px solid #5b8def;outline-offset:2px}.cell.reliable{border:3px solid var(--reliable);box-shadow:0 0 0 1.5px #fff inset}.cell.reliable[data-ix]:hover{box-shadow:0 0 0 1.5px #fff inset,0 4px 11px rgba(24,43,82,.18)}.cell.selected{outline:3px solid #ffb52e;outline-offset:2px}.heatmap.only-reliable .cell.not-reliable{opacity:.16;filter:saturate(.35)}.heatmap.only-reliable .cell.not-reliable:hover{transform:none;box-shadow:none}
.detail{margin-top:15px;background:#f7f9fd;border:1px solid #dce4f0;border-radius:14px;padding:14px 17px;min-height:78px}.detail-empty{color:#748097;font-size:14px}.detail-title{font-weight:800;font-size:15px;margin-bottom:8px;color:#203155}.detail-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px 20px}.detail-item{font-size:13.5px;color:#52607a}.detail-item strong{display:block;color:#1c2a45;font-size:14.5px;margin-top:1px}.reliable-yes strong{color:#0e6a43}.reliable-no strong{color:#8b5b18}
.legend-line{margin:15px 2px 0;color:#5a667d;font-size:12.8px;line-height:1.8}.legend-line b{color:#2f3b52}.swatch{display:inline-block;width:11px;height:11px;border-radius:3px;vertical-align:-1px;margin:0 3px 0 2px;border:1px solid transparent}.swatch.stable{background:var(--stable-bg);border-color:var(--stable-line)}.swatch.general{background:var(--general-bg);border-color:var(--general-line)}.swatch.miss{background:var(--miss-bg);border-color:var(--miss-line)}.swatch.untried{background:#f7f8fb;border:1px dashed #aeb8c9}.swatch.frame{background:#fff;border:2px solid var(--reliable)}.empty{text-align:center;color:var(--muted);padding:34px 18px}.empty strong{display:block;font-size:17px;color:#33415c;margin-bottom:4px}
footer{margin-top:20px;color:#7a859b;font-size:12px;line-height:1.8}
@media(max-width:900px){.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:720px){.shell{padding:22px 12px 40px}.card{padding:14px;border-radius:15px}.card-main{font-size:27px}.coverage-line{font-size:13px;white-space:normal}.canvas{padding:11px}.detail-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.controls{gap:9px 12px}}
@media(max-width:430px){.cards{grid-template-columns:1fr}.detail-grid{grid-template-columns:1fr}}
@media print{body{background:#fff}.controls{display:none}}
"""

_SCRIPT = r"""
(function(){
  var heatmap = document.getElementById('heatmap');
  if(!heatmap){return;}
  var displayButtons = Array.prototype.slice.call(document.querySelectorAll('[data-display]'));
  var filterButtons = Array.prototype.slice.call(document.querySelectorAll('[data-sample]'));
  var detail = document.getElementById('cell-detail');
  var cells = Array.prototype.slice.call(document.querySelectorAll('.cell[data-ix]'));

  function setDisplay(mode){
    heatmap.classList.toggle('show-count',mode==='count');
    heatmap.classList.toggle('show-rate',mode!=='count');
    displayButtons.forEach(function(btn){var on=btn.getAttribute('data-display')===mode;btn.classList.toggle('active',on);btn.setAttribute('aria-pressed',on?'true':'false');});
  }
  function setSample(mode){
    heatmap.classList.toggle('only-reliable',mode==='reliable');
    filterButtons.forEach(function(btn){var on=btn.getAttribute('data-sample')===mode;btn.classList.toggle('active',on);btn.setAttribute('aria-pressed',on?'true':'false');});
  }
  displayButtons.forEach(function(btn){btn.addEventListener('click',function(){setDisplay(btn.getAttribute('data-display'));});});
  filterButtons.forEach(function(btn){btn.addEventListener('click',function(){setSample(btn.getAttribute('data-sample'));});});

  function pxText(value){
    var rounded = Math.round(value*100)/100;
    return (Math.abs(rounded-Math.round(rounded))<1e-7) ? String(Math.round(rounded)) : String(rounded);
  }
  function describeCell(cell){
    var ix=Number(cell.dataset.ix), iy=Number(cell.dataset.iy), hits=Number(cell.dataset.hits), attempts=Number(cell.dataset.attempts);
    var cw=Number(heatmap.dataset.cw), ch=Number(heatmap.dataset.ch), min=Number(heatmap.dataset.threshold);
    var front=(ix+0.5)*cw, signedY=(iy+0.5)*ch, vertical;
    if(iy<0){vertical='上方 '+pxText(Math.abs(signedY))+' 像素';}
    else if(iy===0){vertical='下方 '+pxText(signedY)+' 像素（平齐档，略偏下方）';}
    else{vertical='下方 '+pxText(signedY)+' 像素';}
    var enough=attempts>=min;
    cells.forEach(function(item){item.classList.remove('selected');});cell.classList.add('selected');
    detail.innerHTML='<div class="detail-title">选中格子：'+frontText(front)+'，'+vertical+'</div><div class="detail-grid">'+
      '<div class="detail-item">前方像素距离<strong>'+pxText(front)+' 像素</strong></div>'+
      '<div class="detail-item">上下像素距离<strong>'+vertical+'</strong></div>'+
      '<div class="detail-item">格子坐标 (ix, iy)<strong>('+ix+', '+iy+')</strong></div>'+
      '<div class="detail-item">命中 / 尝试<strong>命中 '+hits+' 次 / 尝试 '+attempts+' 次（打空 '+(attempts-hits)+' 次）</strong></div>'+
      '<div class="detail-item">命中率<strong>'+cell.dataset.rate+'</strong></div>'+
      '<div class="detail-item '+(enough?'reliable-yes':'reliable-no')+'">样本是否充足<strong>'+(enough?'是，样本充足（'+attempts+' 次 ≥ 门槛 '+min+' 次）':'否，样本还少（'+attempts+' 次 < 门槛 '+min+' 次）')+'</strong></div></div>';
  }
  function frontText(value){return '前方 '+pxText(value)+' 像素';}
  cells.forEach(function(cell){cell.addEventListener('click',function(){describeCell(cell);});});
})();
"""


def render_hit_report_html(document: Mapping[str, Any]) -> str:
    model = build_hit_report_model(document)
    total = model.total_attempts
    hr = model.horizontal_range
    coverage = ("<span>横向：暂无记录</span><span>纵向：暂无记录</span>" if hr is None else
                f"<span>横向：前方 {format_px(hr[0])} ~ {format_px(hr[1])} 像素</span>"
                f"<span>纵向：上方 {format_px(model.upper_reach_px or 0.0)} ~ 下方 {format_px(model.lower_reach_px or 0.0)} 像素</span>")
    reliable_note = (f"合计命中率 {model.reliable_rate_text} · 命中 {model.reliable_hits} 次 / 尝试 {model.reliable_attempts} 次"
                     if model.reliable_cells else "合计命中率 暂无 · 命中 0 次 / 尝试 0 次")
    if model.cells:
        head_cells = []
        for ix in model.columns:
            head_cells.append(f'<th scope="col"><span>{escape(horizontal_label(model, ix))}</span><small>第 {ix} 列</small></th>')
        body_rows = []
        for iy in model.rows:
            flat = iy == 0
            label = escape(vertical_label(model, iy))
            small = "平齐的格子" if flat else f"第 {iy} 行"
            row_head = (f'<th scope="row" class="{"flat" if flat else ""}"><strong>{label}</strong><small>{small}</small></th>')
            body_rows.append(f'<tr>{row_head}{"".join(_cell_html(model, ix, iy) for ix in model.columns)}</tr>')
        heatmap = (f'<div class="scroll"><table class="heatmap show-rate" id="heatmap" data-cw="{model.cell_width_px}" data-ch="{model.cell_height_px}" '
                   f'data-threshold="{model.reliable_min_attempts}" aria-label="技能命中率二维热力图">'
                   f'<thead><tr><th class="corner">上下距离 ＼ 前方距离</th>{"".join(head_cells)}</tr></thead><tbody>{"".join(body_rows)}</tbody></table></div>'
                   f'<div class="detail" id="cell-detail" aria-live="polite"><div class="detail-empty">点击任意有数据的格子，查看它的前方距离、上下距离、格子坐标、命中次数和样本是否充足。</div></div>')
        controls = (f'<div class="controls"><div class="control-group"><span class="control-label">显示内容</span>'
                    f'<button type="button" class="toggle active" data-display="rate" aria-pressed="true">显示命中率 (%)</button>'
                    f'<button type="button" class="toggle" data-display="count" aria-pressed="false">显示次数 (命中/尝试)</button></div>'
                    f'<div class="control-group"><span class="control-label">样本筛选</span>'
                    f'<button type="button" class="toggle active" data-sample="all" aria-pressed="true">全部格子</button>'
                    f'<button type="button" class="toggle" data-sample="reliable" aria-pressed="false">只看靠谱格（≥ {model.reliable_min_attempts} 次）</button></div></div>')
    else:
        heatmap = '<div class="empty"><strong>还没有任何命中范围记录</strong>完成技能攻击并采集到命中/未命中结果后，这里会按像素距离展示热力图。</div>'
        controls = ""
    legend = (f'<div class="legend-line"><b>图例：</b><i class="swatch stable"></i>绿色 ≥80%（稳中）　'
              f'<i class="swatch general"></i>浅蓝 50%–79%（一般）　<i class="swatch miss"></i>浅红 &lt;50%（常打空）　'
              f'<i class="swatch untried"></i>灰色虚线＝没测过　<i class="swatch frame"></i>深色粗边框＝样本充足（尝试 ≥ {model.reliable_min_attempts} 次）。</div>')
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(model.skill)} · 技能命中范围报告</title>
<style>{_CSS}</style>
</head>
<body>
<div class="shell">
<header><div><h1>技能命中范围报告</h1><div class="subtitle">{escape(model.skill)} · 按格子宽高把学习记录换算成实际像素距离</div></div><span class="top-badge">根据已保存的命中范围学习记录生成</span></header>
<section class="cards" aria-label="核心指标">
  <div class="card"><div class="card-title">总出手次数</div><div class="card-main">{total} 次</div><div class="card-note">命中 {model.total_hits} 次 · 打空 {model.total_failures} 次</div></div>
  <div class="card"><div class="card-title">总命中率</div><div class="card-main">{escape(model.total_rate_text)}</div><div class="card-note">命中 {model.total_hits} 次 ÷ 出手 {total} 次 · 共记录 {len(model.cells)} 个格子</div></div>
  <div class="card"><div class="card-title">样本充足格</div><div class="card-main">{model.reliable_cells} 格</div><div class="card-note">{escape(reliable_note)}</div></div>
  <div class="card"><div class="card-title">实测覆盖范围</div><div class="coverage-line">{coverage}</div><div class="card-note">每列宽 {format_px(model.cell_width_px)} 像素 · 每行高 {format_px(model.cell_height_px)} 像素</div></div>
</section>
<div class="fact-line"><span class="recent">近期命中率：{RECENT_UNAVAILABLE}</span><span><strong>可靠格门槛：</strong>每格至少 {model.reliable_min_attempts} 次尝试（reliable_min_attempts = {model.reliable_min_attempts}）</span><span>记录只有每格累计命中与尝试次数，没有出招先后或每次时间，不能编造“最近”的表现。</span></div>
<section aria-label="二维命中热力图">
{controls}
<div class="canvas">{heatmap}{legend}</div>
</section>
<footer>坐标口径：横向距离取该格中心 (列号 + 0.5) × 格宽，左右两侧共用列；纵向取 (行号 + 0.5) × 格高，负数表示目标在玩家上方，正数表示下方，“平齐 0”是靠近脚底的那一档。命中率只用实测命中次数 ÷ 尝试次数，百分比四舍五入保留 1 位小数，颜色按精确比例判定；未测过的位置保留为灰色虚线格，不计入总出手次数。</footer>
</div>
<script>{_SCRIPT}</script>
</body>
</html>
"""


def hit_report_path_for(json_path: str | Path) -> Path:
    path = Path(json_path)
    name = path.name
    stem = name[:-5] if name.lower().endswith(".json") else path.stem
    return path.with_name(stem + ".html")


def write_hit_report(json_path: str | Path, document: Mapping[str, Any], *, html: str | None = None) -> Path:
    """原子写单文件 HTML 到技能 JSON 同目录同名 .html；返回路径。"""
    target = hit_report_path_for(json_path)
    payload = render_hit_report_html(document) if html is None else str(html)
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
    "RECENT_UNAVAILABLE", "ReportCell", "HitReportModel", "build_hit_report_model", "render_hit_report_html",
    "write_hit_report", "hit_report_path_for", "format_percent", "format_px", "horizontal_label", "vertical_label",
]
