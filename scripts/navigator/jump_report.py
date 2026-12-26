# -*- coding: utf-8 -*-
"""jump_report.py —— 把跳跃平台学习档案渲染为自包含中文可视化 HTML（纯离线，无第三方依赖）。

只读取即将落盘的 jump_learning 文档：按 起点+落点+方向 聚合 success/fail 整数计数，
起跳点按 x_mm 排序；所有比例由精确次数计算，没有时间序列就不展示“近期成功率”。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from html import escape
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping

from .rope_report import format_percent


RECENT_UNAVAILABLE = "暂无法计算（无时间序列）"
HIGH_FREQUENCY_ATTEMPTS = 8             # 单起跳点路线累计尝试达到此值视为高频，建议扩展候选起跳点
KIND_LABELS = {
    "JUMP_UP": "向上跳",
    "JUMP_DOWN": "向下跳",
    "JUMP_LEFT": "向左跳",
    "JUMP_RIGHT": "向右跳",
    "DROP_DOWN": "向下落",
    "CLIMB_UP": "向上爬绳",
    "CLIMB_DOWN": "向下爬绳",
}
DIRECTION_LABELS = {"left": "往左跳", "right": "往右跳"}


@dataclass(frozen=True)
class TakeoffPoint:
    x_mm: float
    success: int
    fail: int
    kinds: tuple[str, ...]

    @property
    def attempts(self) -> int:
        return self.success + self.fail

    @property
    def kind(self) -> str:
        if self.success == 0:
            return "failed"
        return "stable" if self.success * 100 >= 60 * self.attempts else "general"


@dataclass(frozen=True)
class JumpRoute:
    source: str
    target: str
    direction: str
    kinds: tuple[str, ...]
    points: tuple[TakeoffPoint, ...]
    success: int
    fail: int

    @property
    def attempts(self) -> int:
        return self.success + self.fail

    @property
    def category(self) -> str:
        if self.success == 0:
            return "failed"
        return "stable" if self.success * 100 >= 60 * self.attempts else "general"

    @property
    def name(self) -> str:
        return f"{self.source} → {self.target}"

    @property
    def full_name(self) -> str:
        return f"{self.name}（{direction_label(self.direction)}）"


@dataclass(frozen=True)
class JumpReportModel:
    map_name: str
    updated_at: str
    routes: tuple[JumpRoute, ...]
    takeoff_count: int
    overall_success: int
    overall_fail: int

    @property
    def overall_attempts(self) -> int:
        return self.overall_success + self.overall_fail

    def category_count(self, category: str) -> int:
        if category == "all":
            return len(self.routes)
        return sum(1 for route in self.routes if route.category == category)


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return int(value)


def _id_key(text: str) -> tuple:
    raw = str(text)
    if len(raw) >= 2 and raw[0] in "pP" and raw[1:].isdigit():
        return (0, int(raw[1:]), raw)
    return (1, 0, raw)


def direction_label(direction: str) -> str:
    return DIRECTION_LABELS.get(str(direction), f"其他方向（{direction}）")


def kind_label(kind: str) -> str:
    return KIND_LABELS.get(str(kind), f"其他跳跃类型（{kind}）")


def _kind_badges(kinds: Iterable[str]) -> str:
    return "、".join(kind_label(kind) for kind in kinds)


def build_jump_report_model(document: Mapping[str, Any]) -> JumpReportModel:
    """按 起点+落点+方向 合并 arms；每个起跳点保留原 kind 列表并按 x_mm 升序。"""
    doc = document if isinstance(document, Mapping) else {}
    raw_arms = doc.get("arms", [])
    # 路线 -> (kind,x) -> [success, fail, set(kinds)]
    grouped: dict[tuple[str, str, str], dict[tuple[str, float], list[Any]]] = {}
    if isinstance(raw_arms, list):
        for item in raw_arms:
            if not isinstance(item, Mapping):
                continue
            source, target = item.get("from"), item.get("to")
            kind, direction = item.get("kind"), item.get("direction")
            x_mm = _finite_number(item.get("x_mm"))
            success, fail = _nonneg_int(item.get("success")), _nonneg_int(item.get("fail"))
            if (not all(isinstance(v, str) and v for v in (source, target, kind, direction))
                    or x_mm is None or success is None or fail is None or success + fail == 0):
                continue
            route_key = (str(source), str(target), str(direction))
            point_key = (str(kind), round(float(x_mm), 4))
            counts = grouped.setdefault(route_key, {}).setdefault(point_key, [0, 0, set()])
            counts[0] += success
            counts[1] += fail
            counts[2].add(str(kind))
    routes: list[JumpRoute] = []
    total_success = total_fail = takeoff_count = 0
    for route_key in sorted(grouped, key=lambda k: (_id_key(k[0]), _id_key(k[1]), 0 if k[2] == "left" else 1, k[2])):
        source, target, direction = route_key
        points: list[TakeoffPoint] = []
        route_kinds: set[str] = set()
        for (kind, x_mm), (s, f, kinds) in sorted(grouped[route_key].items(), key=lambda item: (item[0][1], item[0][0])):
            points.append(TakeoffPoint(float(x_mm), int(s), int(f), tuple(sorted(kinds))))
            route_kinds.update(kinds)
        route = JumpRoute(source, target, direction, tuple(sorted(route_kinds)), tuple(points),
                          sum(p.success for p in points), sum(p.fail for p in points))
        routes.append(route)
        total_success += route.success
        total_fail += route.fail
        takeoff_count += len(route.points)
    return JumpReportModel(str(doc.get("map_name") or "未命名地图"), str(doc.get("updated_at") or ""),
                           tuple(routes), takeoff_count, total_success, total_fail)


def _friendly_time(raw: str) -> str:
    if not raw:
        return "暂无记录"
    try:
        return datetime.fromisoformat(raw).strftime("%Y年%m月%d日 %H:%M:%S")
    except (TypeError, ValueError):
        return raw


def _point_html(point: TakeoffPoint) -> str:
    rate = format_percent(point.success, point.attempts)
    kinds = "" if not point.kinds else f' title="跳跃类型：{escape(_kind_badges(point.kinds))}"'
    return (f'<div class="point {point.kind}"{kinds}><div class="x">x = {point.x_mm:.1f} mm</div>'
            f'<div class="hit">中 {point.success}/{point.attempts} <span>({escape(rate)})</span></div></div>')


def _route_html(route: JumpRoute) -> str:
    rate = format_percent(route.success, route.attempts)
    point_count = len(route.points)
    return f'''<article class="route {route.category}" data-category="{route.category}">
  <div class="route-info"><div class="route-name">{escape(route.name)}</div><div class="badges"><span class="badge direction">{escape(direction_label(route.direction))}</span><span class="badge kind">{escape(_kind_badges(route.kinds))}</span></div><div class="point-count">起跳点 {point_count} 个</div></div>
  <div class="points">{''.join(_point_html(point) for point in route.points)}</div>
  <div class="route-total"><div class="route-rate">{escape(rate)}</div><div class="route-attempts">共 {route.attempts} 次尝试</div><div class="route-detail">成功 {route.success} 次 · 失败 {route.fail} 次</div></div>
</article>'''


def _summary(model: JumpReportModel) -> str:
    routes = list(model.routes)
    if not routes:
        return "还没有任何跳跃学习记录，暂无最稳路线、失败路线或高频起跳点可总结；先实机完成几次跳跃再来看。"
    stable = [r for r in routes if r.category == "stable"]
    failed = [r for r in routes if r.category == "failed"]
    single = sorted((r for r in routes if len(r.points) == 1), key=lambda r: (-r.attempts, _id_key(r.source), _id_key(r.target)))
    high_single = [r for r in single if r.attempts >= HIGH_FREQUENCY_ATTEMPTS]

    if stable:
        stable_txt = "、".join(f"{r.full_name}（{format_percent(r.success, r.attempts)}）" for r in stable)
        clause1 = f"目前比较稳的路线是 {stable_txt}"
    else:
        clause1 = "目前还没有成功率达到 60% 的稳路线"
    if failed:
        failed_txt = "、".join(f"{r.full_name}（共 {r.attempts} 次，全失败）" for r in failed)
        clause2 = f"全失败、需要优先排查的是 {failed_txt}"
    else:
        clause2 = "目前没有全失败路线"
    if high_single:
        single_txt = "、".join(f"{r.full_name}（共 {r.attempts} 次）" for r in high_single)
        clause3 = f"尝试较多但只有一个起跳点的是 {single_txt}，建议优先扩展候选起跳点，避免单点失效就没有备选"
    elif single:
        top = single[0]
        clause3 = (f"目前还没有达到 {HIGH_FREQUENCY_ATTEMPTS} 次的高频单起跳点路线；单起跳点里尝试最多的是 "
                   f"{top.full_name}（共 {top.attempts} 次），也可以考虑补充其它起跳点")
    else:
        clause3 = "目前每条路线都已有多个候选起跳点"
    return f"{clause1}；{clause2}；{clause3}。"


_CSS = r"""
:root{--ink:#182033;--muted:#66718a;--line:#dfe5ef;--blue:#295bd8;--stable-bg:#dbf7e6;--stable-ink:#0f6841;--stable-line:#77d6a5;--general-bg:#dfefff;--general-ink:#185b9f;--general-line:#8ac2f4;--failed-bg:#ffe1e1;--failed-ink:#aa3030;--failed-line:#f3a1a1}
*{box-sizing:border-box}body{margin:0;background:linear-gradient(180deg,#eef3ff 0,#f7f8fb 310px);color:var(--ink);font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",system-ui,sans-serif;line-height:1.6}
.shell{max-width:1180px;margin:0 auto;padding:32px 20px 56px}header{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:10px;margin-bottom:22px}h1{font-size:clamp(25px,3vw,36px);line-height:1.25;margin:0 0 6px;letter-spacing:.02em}.subtitle{color:var(--muted);font-size:14px}.top-badge{display:inline-block;background:#e8efff;color:#244bb3;border-radius:999px;padding:5px 13px;font-size:13px;font-weight:700}
.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin-bottom:14px}.card{background:#fff;border:1px solid var(--line);border-radius:18px;padding:18px;box-shadow:0 7px 24px rgba(33,52,94,.07);min-width:0}.card-title{font-size:13px;color:var(--muted);font-weight:700;letter-spacing:.04em;margin-bottom:6px}.card-main{font-size:32px;font-weight:800;line-height:1.25}.card-main.danger{color:#b12d2d}.card-note{font-size:13px;color:var(--muted);margin-top:7px}.danger-list{font-size:14px;color:#9c2d2d;font-weight:700;margin-top:7px;line-height:1.55;word-break:break-word}.ok-note{color:#176b49;font-weight:700}
.fact-line{background:#fff;border:1px solid var(--line);border-radius:14px;padding:12px 16px;font-size:14px;color:#36425b;margin-bottom:20px;box-shadow:0 3px 12px rgba(33,52,94,.04);display:flex;flex-wrap:wrap;gap:6px 18px}.fact-line strong{color:var(--ink)}.fact-line .recent{color:#8a4b12;font-weight:800}
.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:9px;margin:8px 0 15px}.filter{border:1px solid #ccd7ea;background:#fff;color:#35435e;border-radius:999px;padding:8px 15px;font-size:13.5px;font-weight:700;font-family:inherit;cursor:pointer;transition:.15s ease}.filter:hover{border-color:#8fa8e8;color:var(--blue)}.filter.active{background:var(--blue);border-color:var(--blue);color:#fff;box-shadow:0 5px 14px rgba(41,91,216,.24)}
.routes{display:flex;flex-direction:column;gap:11px}.route{display:grid;grid-template-columns:minmax(170px,225px) minmax(0,1fr) minmax(128px,165px);align-items:center;gap:16px;background:#fff;border:1px solid var(--line);border-left:5px solid var(--line);border-radius:16px;padding:14px 17px;box-shadow:0 5px 18px rgba(33,52,94,.05)}.route.stable{border-left-color:#33b77a}.route.general{border-left-color:#5b9fe6}.route.failed{border-left-color:#e26767}.route[hidden]{display:none}
.route-name{font-size:19px;font-weight:800;letter-spacing:.01em}.badges{display:flex;flex-wrap:wrap;gap:5px;margin:5px 0}.badge{display:inline-block;border-radius:6px;padding:1px 8px;font-size:12px;font-weight:700}.badge.direction{background:#edf2ff;color:#2950aa}.badge.kind{background:#f1ecff;color:#5839a3}.point-count{color:var(--muted);font-size:12.5px}
.points{display:flex;flex-wrap:wrap;gap:8px;align-items:stretch;min-width:0}.point{border-radius:12px;padding:9px 12px 8px;border:1.5px solid transparent;min-width:116px;flex:0 1 auto}.point .x{font-size:13px;font-weight:700;white-space:nowrap}.point .hit{font-size:14px;font-weight:800;margin-top:2px;white-space:nowrap}.point .hit span{font-size:12.5px;font-weight:600;opacity:.86}.point.stable{background:var(--stable-bg);color:var(--stable-ink);border-color:var(--stable-line)}.point.general{background:var(--general-bg);color:var(--general-ink);border-color:var(--general-line)}.point.failed{background:var(--failed-bg);color:var(--failed-ink);border-color:var(--failed-line)}
.route-total{text-align:right}.route-rate{font-size:27px;font-weight:800;line-height:1.2}.route.stable .route-rate{color:var(--stable-ink)}.route.general .route-rate{color:var(--general-ink)}.route.failed .route-rate{color:var(--failed-ink)}.route-attempts{font-size:13px;color:#44516a;font-weight:700;margin-top:2px}.route-detail{font-size:12px;color:var(--muted)}
.empty-filter{display:none;text-align:center;background:#fff;border:1px dashed #cbd5e4;border-radius:16px;padding:36px 16px;color:var(--muted)}.empty-filter.show{display:block}
.summary{margin-top:18px;background:#fffdf2;border:1px solid #f1e2a6;border-radius:16px;padding:15px 17px;color:#51441c;font-size:14.5px}.summary .tag{display:inline-block;background:#fff3bf;color:#755600;border-radius:999px;padding:2px 10px;font-size:12px;font-weight:800;margin-right:8px;vertical-align:2px}
.legend{display:flex;flex-wrap:wrap;gap:8px 16px;margin:14px 2px 0;color:#5e6a82;font-size:12.5px}.legend span{display:inline-flex;align-items:center;gap:6px}.dot{width:12px;height:12px;border-radius:4px;display:inline-block;border:1px solid transparent}.dot.stable{background:var(--stable-bg);border-color:var(--stable-line)}.dot.general{background:var(--general-bg);border-color:var(--general-line)}.dot.failed{background:var(--failed-bg);border-color:var(--failed-line)}
footer{margin-top:22px;color:#7a859b;font-size:12px;line-height:1.8}
@media(max-width:900px){.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:720px){.shell{padding:22px 12px 40px}.route{grid-template-columns:1fr;gap:10px;padding:13px}.points{width:100%}.route-total{text-align:left;display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 12px}.route-rate{font-size:23px}.card{padding:14px;border-radius:15px}.card-main{font-size:27px}}
@media(max-width:430px){.cards{grid-template-columns:1fr}.point{flex:1 1 120px}}
@media print{body{background:#fff}.filters{display:none}.route[hidden]{display:grid}}
"""


def render_jump_report(document: Mapping[str, Any]) -> str:
    """从落盘的同一份跳跃学习文档渲染完整单文件 HTML。"""
    model = build_jump_report_model(document)
    total = model.overall_attempts
    rate = format_percent(model.overall_success, total)
    stable = [r for r in model.routes if r.category == "stable"]
    perfect = [r for r in stable if r.fail == 0]
    failed = [r for r in model.routes if r.category == "failed"]
    perfect_names = "、".join(r.name for r in perfect) if perfect else ""
    if failed:
        danger_text = "、".join(f"{r.name}（{r.attempts} 次）" for r in failed)
        danger_note = f'<div class="danger-list">{escape(danger_text)}</div>'
    else:
        danger_note = '<div class="card-note ok-note">目前没有全失败路线</div>'
    counts = {key: model.category_count(key) for key in ("all", "stable", "general", "failed")}
    filters = [("all", f"全部路线 ({counts['all']})"), ("stable", f"比较稳 ≥60% ({counts['stable']})"),
               ("general", f"不太稳 1%–59% ({counts['general']})"), ("failed", f"全失败 0% ({counts['failed']})")]
    buttons = "".join(f'<button type="button" class="filter{" active" if key == "all" else ""}" data-filter="{key}" aria-pressed="{"true" if key == "all" else "false"}">{escape(label)}</button>' for key, label in filters)
    route_cards = "".join(_route_html(route) for route in model.routes)
    if not route_cards:
        route_cards = '<div class="empty-filter show">还没有任何跳跃学习记录。</div>'
        empty_message = ""
    else:
        empty_message = '<div class="empty-filter">这个分类下暂时没有路线，换一个筛选看看。</div>'
    script = r"""
(function(){
  var buttons = Array.prototype.slice.call(document.querySelectorAll('.filter'));
  var routes = Array.prototype.slice.call(document.querySelectorAll('.route'));
  var empty = document.querySelector('.empty-filter:not(.show)');
  function apply(key){
    var shown = 0;
    buttons.forEach(function(btn){var on=btn.getAttribute('data-filter')===key;btn.classList.toggle('active',on);btn.setAttribute('aria-pressed',on?'true':'false');});
    routes.forEach(function(card){var ok=key==='all'||card.getAttribute('data-category')===key;card.hidden=!ok;if(ok){shown++;}});
    if(empty){empty.classList.toggle('show',shown===0);}
  }
  buttons.forEach(function(btn){btn.addEventListener('click',function(){apply(btn.getAttribute('data-filter'));});});
})();
"""
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(model.map_name)} · 跳跃平台学习报告</title>
<style>{_CSS}</style>
</head>
<body>
<div class="shell">
<header><div><h1>跳跃平台学习报告</h1><div class="subtitle">{escape(model.map_name)} · 更新时间：{escape(_friendly_time(model.updated_at))}</div></div><span class="top-badge">根据已保存的跳跃学习记录生成</span></header>
<section class="cards" aria-label="核心指标">
  <div class="card"><div class="card-title">总尝试次数</div><div class="card-main">{total} 次</div><div class="card-note">成功 {model.overall_success} 次 · 失败 {model.overall_fail} 次</div></div>
  <div class="card"><div class="card-title">总成功率</div><div class="card-main">{escape(rate)}</div><div class="card-note">成功 {model.overall_success} 次 ÷ 总共 {total} 次</div></div>
  <div class="card"><div class="card-title">全中路线数量</div><div class="card-main">{len(perfect)} 条</div><div class="card-note">成功率 100% 的路线{('：' + escape(perfect_names)) if perfect_names else '：目前没有'}</div></div>
  <div class="card"><div class="card-title">高风险 / 全失败路线</div><div class="card-main danger">{len(failed)} 条</div>{danger_note}</div>
</section>
<div class="fact-line"><span class="recent">近期成功率：{RECENT_UNAVAILABLE}</span><span><strong>起跳点总数：</strong>{model.takeoff_count} 个</span><span><strong>更新时间：</strong>{escape(_friendly_time(model.updated_at))}</span></div>
<section aria-label="按路线查看起跳点">
<div class="toolbar" aria-label="按成功率筛选">{buttons}</div>
<div class="routes">{route_cards}</div>{empty_message}
<div class="legend"><span><i class="dot stable"></i>绿色：成功率 60% 及以上，比较稳</span><span><i class="dot general"></i>浅蓝：成功率 1% 到 59%，表现一般</span><span><i class="dot failed"></i>浅红：成功率 0%，全失败</span></div>
<div class="summary"><span class="tag">一句话小结</span>{escape(_summary(model))}</div>
</section>
<footer>统计口径：每条路线按“起点 + 落点 + 方向”合并；起跳点按世界坐标 x 从小到大排列；次数直接取自学习记录的整数成功/失败数，百分比四舍五入保留 1 位小数，颜色按精确比例判定。记录只有累计次数和单个更新时间，没有逐次先后，所以不计算“近期成功率”。单一起跳点路线累计达到 {HIGH_FREQUENCY_ATTEMPTS} 次视为高频并建议增加候选点。</footer>
</div>
<script>{script}</script>
</body>
</html>
"""


def jump_report_path_for(profile_path: str | Path) -> Path:
    return Path(profile_path).with_suffix(".html")


def write_jump_report(profile_path: str | Path, document: Mapping[str, Any], *, html: str | None = None) -> Path:
    """原子写单文件 HTML 到 JSON 同目录同名 .html；返回路径。"""
    target = jump_report_path_for(profile_path)
    payload = render_jump_report(document) if html is None else str(html)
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
    "RECENT_UNAVAILABLE", "HIGH_FREQUENCY_ATTEMPTS", "KIND_LABELS", "TakeoffPoint", "JumpRoute", "JumpReportModel",
    "build_jump_report_model", "render_jump_report", "write_jump_report", "jump_report_path_for",
    "direction_label", "kind_label",
]
