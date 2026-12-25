# -*- coding: utf-8 -*-
"""build_map.py —— 地图三阶段管线总入口：先调用两个只写 JSON 的构建器，再融合并生成唯一预览 HTML。

默认执行：
  1) subprocess 调用 build_init_map.py：data/maps/images/*.webp -> data/init_maps/<地图名>.json（不写 HTML）
  2) subprocess 调用 build_learned_map.py：data/recordings/*.jsonl -> data/learned_maps/<地图名>.json（不写 HTML）
  3) 融合两份 JSON -> data/maps/<地图名>.json（运行时 load_map 只读这里）+ data/maps/<地图名>.html
HTML 由唯一 map_preview_template.html 渲染，单文件内同时包含“合成图(maps) / 底图(init_maps) / 自学习图(learned_maps)”三份数据。
`--skip-builders` 可跳过 1)2) 直接用现有 JSON 融合（调试/离线单测）。

口径（policy=verified_first）：
  * learned 项 source="learned", verified=true 是实测几何，原 ID(pN)/坐标/连通观察保持不变；
  * init 项是 WebP 像素坐标（coord_space=webp_px），未验证 ID 为 up<数字> / ur<数字>；用 init 文档自带的 calibration
    换成运行时小地图绝对像素：mx = origin_x + X / scale, my = origin_y + Y / scale；
  * 平台按“实测覆盖区间”替换：learned 折线下方 0.0..4.5 小图像素内的 init 上边缘视为同一表面被实测覆盖
    （实测草皮轮廓通常比玩家位置低约 0.9..3.6px），覆盖段去掉，init 其余 x 区间切成 verified=false 回退片段
    （成图内按 up0..upN 连续重编号，origin_id 指回 init 的 upN）；
  * 绳按整根匹配：|dx|<=1.5px 且可爬纵向区间重叠/相距<=1.0px 时 learned 绳取代 init 绳，其余 init 绳保留为回退；
  * 只要还有冷启动回退项，就用经典几何连通器重算最终 connectivity（保留 learned 的 observed_jump 证据）；
    没有任何回退时直接沿用 learned 文档的 connectivity。
  * 只有 learned 时透传；只有 init 且有标定时全部转成回退并几何建图；有 init 无标定又无 learned 时拒绝输出。
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import copy
from dataclasses import dataclass
import html
import json
import math
import os
from pathlib import Path
import subprocess
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (SCRIPTS_DIR, PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import config as cfg  # noqa: E402
from navigator import NavigatorConfig, compute_platform_connectivity, map_data_from_document  # noqa: E402

FUSION_VERSION = 1
FUSION_POLICY = "verified_first"
LEARNED_SOURCE = "learned"
INIT_SOURCE = "v6_cold_start"
INIT_COORD_SPACE = "webp_px"
RUNTIME_COORD_SPACE = "minimap"
PREVIEW_TEMPLATE_PATH = SCRIPTS_DIR / "map_preview_template.html"
_NAV_DEFAULTS = NavigatorConfig()
_EPS = 1e-9


@dataclass(frozen=True)
class FusionConfig:
    platform_sample_step_px: float = 0.05       # learned x 覆盖区间采样步长（小图像素）
    platform_dy_min_px: float = 0.0             # y_init - y_learned 下界（y 向下；init 上轮廓应在玩家轨迹下方）
    platform_dy_max_px: float = 4.5             # 上界：实测约 0.9..3.6px，留噪声余量
    platform_gap_bridge_px: float = 0.5         # 覆盖带内短暂越界的小孔 <=此宽度则并回
    min_fallback_fragment_width_px: float = 0.5 # 切剩的冷启动平台片段窄于此值则丢弃
    rope_max_dx_px: float = 1.5                 # 绳心水平匹配容差（小图像素）
    rope_max_interval_gap_px: float = 1.0       # 可爬纵向区间允许的最大间隙（重叠时为负）
    round_digits: int = 2


@dataclass(frozen=True)
class MinimapCalibration:
    """init 文档内的标定：WebP px -> 运行时小地图绝对 px。"""
    webp_px_per_minimap_px: float
    origin_x: float
    origin_y: float

    @classmethod
    def from_document(cls, doc: dict) -> "MinimapCalibration":
        raw = doc.get("calibration")
        if not isinstance(raw, dict):
            raise ValueError("init 文档缺少 calibration")
        scale = float(raw.get("webp_px_per_minimap_px", 0.0))
        origin = raw.get("minimap_origin_abs")
        if not isinstance(origin, (list, tuple)) or len(origin) != 2:
            raise ValueError("init.calibration.minimap_origin_abs 必须是 [mx,my]")
        ox, oy = float(origin[0]), float(origin[1])
        if not all(math.isfinite(v) for v in (scale, ox, oy)) or scale <= 0.0:
            raise ValueError(f"init.calibration 非法：scale={scale!r} origin={origin!r}")
        return cls(scale, ox, oy)

    def to_minimap(self, x: float, y: float) -> tuple[float, float]:
        return self.origin_x + float(x) / self.webp_px_per_minimap_px, self.origin_y + float(y) / self.webp_px_per_minimap_px

    def to_webp(self, mx: float, my: float) -> tuple[float, float]:
        return (float(mx) - self.origin_x) * self.webp_px_per_minimap_px, (float(my) - self.origin_y) * self.webp_px_per_minimap_px


def _r(value: float, digits: int = 2) -> float:
    return round(float(value), int(digits))


def _poly_y(points: list[tuple[float, float]] | list[list[float]], x: float) -> float:
    """在 x 严格递增的折线上线性插值；超出端点钳制（与 Platform.y_at 同口径）。"""
    if x <= points[0][0]:
        return float(points[0][1])
    if x >= points[-1][0]:
        return float(points[-1][1])
    xs = [float(p[0]) for p in points]
    j = bisect_right(xs, float(x))
    x0, y0 = float(points[j - 1][0]), float(points[j - 1][1])
    x1, y1 = float(points[j][0]), float(points[j][1])
    if x == x0:
        return y0
    return y0 + (y1 - y0) * (float(x) - x0) / (x1 - x0)


def _platform_source_points(item: dict) -> list[tuple[float, float]]:
    raw = item.get("points")
    if raw is None:
        raw = item.get("polyline")
    if raw is not None:
        pts = [(float(p[0]), float(p[1])) for p in raw]
    else:
        pts = [(float(item["x1"]), float(item["y"])), (float(item["x2"]), float(item["y"]))]
    if len(pts) < 2 or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
        raise ValueError(f"平台 {item.get('id')!r} 折线需要至少 2 点且 x 严格递增")
    return pts


def _merge_intervals(intervals: list[tuple[float, float]], bridge_gap: float) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((float(a), float(b)) for a, b in intervals if b > a + _EPS)
    merged: list[list[float]] = []
    for a, b in ordered:
        if not merged or a - merged[-1][1] > bridge_gap + _EPS:
            merged.append([a, b])
        else:
            merged[-1][1] = max(merged[-1][1], b)
    return [(a, b) for a, b in merged]


def _subtract_intervals(lo: float, hi: float, covered: list[tuple[float, float]], min_width: float) -> list[tuple[float, float]]:
    remain: list[tuple[float, float]] = []
    cursor = float(lo)
    for a, b in sorted(covered):
        a, b = max(float(a), lo), min(float(b), hi)
        if b <= cursor + _EPS:
            continue
        if a > cursor + _EPS:
            remain.append((cursor, a))
        cursor = max(cursor, b)
        if cursor >= hi - _EPS:
            break
    if cursor < hi - _EPS:
        remain.append((cursor, float(hi)))
    return [(a, b) for a, b in remain if b - a >= min_width - _EPS]


def _clip_polyline(points: list[tuple[float, float]], x_lo: float, x_hi: float, digits: int) -> list[list[float]]:
    """把折线裁到 [x_lo,x_hi]（保留内部原顶点，两端线性插值），按 digits 舍入并保持 x 严格递增。"""
    if x_hi - x_lo <= _EPS:
        return []
    first = [_r(x_lo, digits), _r(_poly_y(points, x_lo), digits)]
    last = [_r(x_hi, digits), _r(_poly_y(points, x_hi), digits)]
    if last[0] <= first[0]:
        return []
    interior: list[list[float]] = []
    for x, y in points:
        rx, ry = _r(x, digits), _r(y, digits)
        if first[0] < rx < last[0] and (not interior or rx > interior[-1][0]):
            interior.append([rx, ry])
    return [first] + interior + [last]


def _runtime_platform(pid: str, origin_id: str, points: list[list[float]] | list[tuple[float, float]],
                      source: str, verified: bool, digits: int) -> dict:
    pts = [[_r(x, digits), _r(y, digits)] for x, y in points]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    y_min, y_max = min(ys), max(ys)
    x1, x2 = xs[0], xs[-1]
    y_rep = _r(_poly_y(pts, (x1 + x2) / 2.0), digits)
    return {
        "id": str(pid),
        "source": str(source),
        "verified": bool(verified),
        "origin_id": str(origin_id),
        "x1": x1,
        "x2": x2,
        "y_min": y_min,
        "y_max": y_max,
        "is_slope": bool(y_max - y_min > 1e-6),
        "points": pts,
        "y": y_rep,
    }


def _runtime_rope(rid: str, origin_id: str, x: float, top_y: float, bottom_y: float, source: str, verified: bool, digits: int) -> dict:
    rx, rt, rb = _r(x, digits), _r(top_y, digits), _r(bottom_y, digits)
    if rb <= rt:
        raise ValueError(f"绳 {rid!r} 的 bottom_y 必须大于 top_y（{rt}..{rb}）")
    return {
        "id": str(rid),
        "source": str(source),
        "verified": bool(verified),
        "origin_id": str(origin_id),
        "mx": rx,
        "x": rx,
        "y_top": rt,
        "y_bottom": rb,
        "top_y": rt,
        "bottom_y": rb,
        "climb_top_y": rt,
        "climb_bottom_y": rb,
    }


def _converted_init_platforms(init_doc: dict, cal: MinimapCalibration) -> list[dict]:
    out = []
    for item in init_doc.get("platforms", []):
        origin = str(item["id"])
        raw = [(float(p[0]), float(p[1])) for p in item["polyline"]]
        if len(raw) < 2 or any(b[0] <= a[0] for a, b in zip(raw, raw[1:])):
            raise ValueError(f"init 平台 {origin!r} 的 polyline 非法")
        mm = [cal.to_minimap(x, y) for x, y in raw]
        out.append({"origin_id": origin, "meta": item, "mm_points": mm})
    return out


def _learned_platforms_normalized(learned_doc: dict, digits: int) -> list[dict]:
    out = []
    for item in learned_doc.get("platforms", []):
        rec = copy.deepcopy(item)
        rec.setdefault("source", LEARNED_SOURCE)
        rec["verified"] = True
        rec.setdefault("origin_id", str(rec["id"]))
        _platform_source_points(rec)  # 校验可解析
        out.append(rec)
    return out


def _normalize_learned_rope(item: dict) -> dict:
    rec = copy.deepcopy(item)
    rec.setdefault("source", LEARNED_SOURCE)
    rec["verified"] = True
    rec.setdefault("origin_id", str(rec["id"]))
    if "top_y" not in rec:
        rec["top_y"] = rec["y_top"]
    if "bottom_y" not in rec:
        rec["bottom_y"] = rec["y_bottom"]
    return rec


def _fuse_core(init_doc: dict, learned_doc: dict, name: str, config: FusionConfig) -> tuple[dict, dict]:
    warnings: list[str] = []
    cal: MinimapCalibration | None = None
    if init_doc is not None:
        if not isinstance(init_doc, dict) or init_doc.get("coord_space") != INIT_COORD_SPACE:
            raise ValueError(f"{name}: init 文档需要 coord_space={INIT_COORD_SPACE}")
        try:
            cal = MinimapCalibration.from_document(init_doc)
        except ValueError as exc:
            if learned_doc is None:
                raise ValueError(f"{name}: {exc}，且没有 learned_maps 可成图") from None
            warnings.append(f"init 文档缺少/非法 calibration（{exc}）→ 忽略 init，仅输出 learned 成图")
            init_doc = None
    if learned_doc is not None:
        if not isinstance(learned_doc, dict) or learned_doc.get("coord_space") != RUNTIME_COORD_SPACE:
            raise ValueError(f"{name}: learned 文档需要 coord_space={RUNTIME_COORD_SPACE}")

    learned_platforms = _learned_platforms_normalized(learned_doc, config.round_digits) if learned_doc is not None else []
    learned_ropes = [_normalize_learned_rope(r) for r in learned_doc.get("ropes", [])] if learned_doc is not None else []
    if not learned_platforms and learned_ropes and init_doc is None:
        warnings.append("learned 文档没有平台，只有少量绳几何")
    learned_ids = [str(p["id"]) for p in learned_platforms]
    if len(set(learned_ids)) != len(learned_ids):
        raise ValueError(f"{name}: learned 平台 id 重复")

    fallback_platforms: list[dict] = []
    replaced_intervals_total = 0
    init_platforms_replaced = init_platforms_split = init_platforms_untouched = 0
    init_platforms_total = 0
    fallback_ropes: list[dict] = []
    matched_init_ropes = 0
    init_ropes_total = 0

    if init_doc is not None and cal is not None:
        digits = int(config.round_digits)
        init_items = _converted_init_platforms(init_doc, cal)
        init_platforms_total = len(init_items)
        learned_geom = [(str(p["id"]), _platform_source_points(p)) for p in learned_platforms]
        used_ids = set(learned_ids)
        fallback_platform_counter = 0

        def alloc_fallback_platform_id() -> str:
            nonlocal fallback_platform_counter
            while True:
                pid = f"up{fallback_platform_counter}"       # 未验证平台：up<数字>，最终成图内连续编号
                fallback_platform_counter += 1
                if pid not in used_ids:
                    used_ids.add(pid)
                    return pid

        for ci in init_items:
            pts_i = ci["mm_points"]
            lo_i, hi_i = pts_i[0][0], pts_i[-1][0]
            covered: list[tuple[float, float]] = []
            for _lid, pts_l in learned_geom:
                lo, hi = max(lo_i, pts_l[0][0]), min(hi_i, pts_l[-1][0])
                if hi - lo <= _EPS:
                    continue
                steps = int(math.floor((hi - lo) / config.platform_sample_step_px + _EPS))
                xs = [lo + k * config.platform_sample_step_px for k in range(steps + 1)]
                if hi - xs[-1] > 1e-9:
                    xs.append(hi)
                elif hi > xs[-1] + _EPS:
                    xs[-1] = hi
                run_start: float | None = None
                last_true: float | None = None
                for x in xs:
                    dy = _poly_y(pts_i, x) - _poly_y(pts_l, x)
                    ok = config.platform_dy_min_px - _EPS <= dy <= config.platform_dy_max_px + _EPS
                    if ok:
                        if run_start is None:
                            run_start = x
                        last_true = x
                    elif run_start is not None:
                        if last_true is not None and last_true > run_start + _EPS:
                            covered.append((run_start, last_true))
                        run_start = last_true = None
                if run_start is not None and last_true is not None and last_true > run_start + _EPS:
                    covered.append((run_start, last_true))
            merged = _merge_intervals(covered, config.platform_gap_bridge_px)
            merged = _merge_intervals([(max(lo_i, a), min(hi_i, b)) for a, b in merged], config.platform_gap_bridge_px)
            origin = ci["origin_id"]
            if not merged:
                init_platforms_untouched += 1
                pid = alloc_fallback_platform_id()
                fallback_platforms.append(_runtime_platform(pid, origin, pts_i, INIT_SOURCE, False, digits))
                continue
            replaced_intervals_total += len(merged)
            remain = _subtract_intervals(lo_i, hi_i, merged, config.min_fallback_fragment_width_px)
            if not remain:
                init_platforms_replaced += 1
                continue
            init_platforms_split += 1
            for a, b in remain:
                clipped = _clip_polyline(pts_i, a, b, digits)
                if len(clipped) >= 2 and clipped[-1][0] > clipped[0][0] + _EPS:
                    pid = alloc_fallback_platform_id()
                    fallback_platforms.append(_runtime_platform(pid, origin, clipped, INIT_SOURCE, False, digits))

        # 绳：一对一贪心匹配，先水平最近再纵向区间最近。
        init_ropes_raw = []
        for item in init_doc.get("ropes", []):
            init_ropes_total += 1
            cx, ct = cal.to_minimap(item["x"], item.get("y_top", item.get("top_y")))
            _, cb = cal.to_minimap(item["x"], item.get("y_bottom", item.get("bottom_y")))
            init_ropes_raw.append({"origin_id": str(item["id"]), "x": cx, "top": ct, "bottom": cb})
        pairs = []
        for ci, cr in enumerate(init_ropes_raw):
            for li, lr in enumerate(learned_ropes):
                dx = abs(cr["x"] - float(lr["x"]))
                if dx > config.rope_max_dx_px + _EPS:
                    continue
                lt, lb = float(lr["top_y"]), float(lr["bottom_y"])
                gap = max(cr["top"], lt) - min(cr["bottom"], lb)   # 负=重叠，正=两区间净间隙
                if gap <= config.rope_max_interval_gap_px + _EPS:
                    pairs.append((dx, max(0.0, gap), ci, li))
        pairs.sort()
        used_c, used_l = set(), set()
        for _dx, _gap, ci_idx, li_idx in pairs:
            if ci_idx in used_c or li_idx in used_l:
                continue
            used_c.add(ci_idx)
            used_l.add(li_idx)
        matched_init_ropes = len(used_c)
        used_rids = {str(r["id"]) for r in learned_ropes}
        fallback_rope_counter = 0
        for ci_idx, cr in enumerate(init_ropes_raw):
            if ci_idx in used_c:
                continue
            origin = cr["origin_id"]
            while True:
                rid = f"ur{fallback_rope_counter}"             # 未验证绳：ur<数字>
                fallback_rope_counter += 1
                if rid not in used_rids:
                    used_rids.add(rid)
                    break
            rec = _runtime_rope(rid, origin, cr["x"], cr["top"], cr["bottom"], INIT_SOURCE, False, digits)
            fallback_ropes.append(rec)

    final_ropes = learned_ropes + fallback_ropes
    all_rope_ids = [str(r["id"]) for r in final_ropes]
    if len(set(all_rope_ids)) != len(all_rope_ids):
        raise ValueError(f"{name}: 融合后绳 id 重复")
    final_platforms = learned_platforms + fallback_platforms
    all_ids = [str(p["id"]) for p in final_platforms]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError(f"{name}: 融合后平台 id 重复")

    has_fallback = bool(fallback_platforms or fallback_ropes)
    fusion_meta = {
        "version": FUSION_VERSION,
        "policy": FUSION_POLICY,
        "learned": len(learned_platforms) + len(learned_ropes),
        "fallback_init": len(fallback_platforms) + len(fallback_ropes),
        "learned_platforms": len(learned_platforms),
        "learned_ropes": len(learned_ropes),
        "fallback_init_platforms": len(fallback_platforms),
        "fallback_init_ropes": len(fallback_ropes),
    }
    if init_doc is not None:
        fusion_meta["init_platforms"] = init_platforms_total
        fusion_meta["init_platforms_replaced"] = init_platforms_replaced
        fusion_meta["init_platforms_split"] = init_platforms_split
        fusion_meta["init_platforms_untouched"] = init_platforms_untouched
        fusion_meta["replaced_init_intervals"] = replaced_intervals_total
        fusion_meta["init_ropes"] = init_ropes_total
        fusion_meta["init_ropes_matched"] = matched_init_ropes
    doc = {
        "map_name": str(name),
        "coord_space": RUNTIME_COORD_SPACE,
        "platforms": final_platforms,
        "ropes": final_ropes,
    }
    conn_source = "none"
    if not has_fallback and learned_doc is not None and isinstance(learned_doc.get("connectivity"), dict):
        doc["connectivity"] = copy.deepcopy(learned_doc["connectivity"])
        conn_source = "learned_passthrough"
    else:
        md = map_data_from_document(doc, source=f"{name}(fusion)")
        observed = []
        if learned_doc is not None:
            for edge in (learned_doc.get("connectivity") or {}).get("edges", []):
                if edge.get("evidence") == "observed_jump" and edge.get("kind") in ("JUMP_UP", "DROP_DOWN"):
                    observed.append(copy.deepcopy(edge))
        doc["connectivity"] = compute_platform_connectivity(md, _NAV_DEFAULTS, observed_edges=observed)
        conn_source = "recomputed_geometry+observed_jump" if observed else "recomputed_geometry"
    doc["fusion"] = fusion_meta
    stats = {
        "learned_platforms": len(learned_platforms),
        "learned_ropes": len(learned_ropes),
        "init_platforms": init_platforms_total,
        "init_platforms_replaced": init_platforms_replaced,
        "init_platforms_split": init_platforms_split,
        "init_platforms_untouched": init_platforms_untouched,
        "replaced_init_intervals": replaced_intervals_total,
        "fallback_platforms": len(fallback_platforms),
        "init_ropes": init_ropes_total,
        "init_ropes_matched": matched_init_ropes,
        "fallback_ropes": len(fallback_ropes),
        "connectivity_edges": len(doc["connectivity"].get("edges", [])),
        "connectivity_source": conn_source,
        "warnings": warnings,
    }
    return doc, stats


def fuse_documents(init_doc: dict | None, learned_doc: dict | None, *, map_name: str | None = None,
                   config: FusionConfig | None = None) -> tuple[dict, dict]:
    """纯函数融合：返回 (运行时成图文档, 统计)。不读写磁盘；坐标/标定/策略见模块说明。"""
    if init_doc is None and learned_doc is None:
        raise ValueError("init 与 learned 文档至少提供一个")
    config = config or FusionConfig()
    names = []
    for d in (init_doc, learned_doc):
        if isinstance(d, dict) and d.get("map_name"):
            names.append(str(d["map_name"]))
    name = str(map_name or (names[0] if names else "map"))
    return _fuse_core(init_doc, learned_doc, name, config)


FUSED_BACKGROUND_OPACITY = 0.50   # 合成图原图叠加默认背景不透明度 50%（页面滑块可调）
INIT_BACKGROUND_OPACITY = 0.50    # 底图原图叠加默认背景不透明度 50%
MODE_LABELS = {"fused": "合成图", "init": "底图", "learned": "自学习图"}
MODE_SOURCE_DIRS = {"fused": "maps", "init": "init_maps", "learned": "learned_maps"}


def _background_payload(init_doc: dict | None, *, image_src: str, opacity: float, with_transform: bool) -> dict | None:
    if not isinstance(init_doc, dict) or init_doc.get("coord_space") != INIT_COORD_SPACE:
        return None
    try:
        cal = MinimapCalibration.from_document(init_doc) if with_transform else None
        image = init_doc.get("image") or {}
        width, height = int(image["width"]), int(image["height"])
    except (ValueError, KeyError, TypeError):
        return None
    if not image_src:
        return None
    bg = {"src": str(image_src), "width": width, "height": height, "opacity": float(min(1.0, max(0.05, opacity)))}
    if with_transform:
        bg["transform"] = {
            "webp_px_per_minimap_px": float(cal.webp_px_per_minimap_px),
            "origin_x": float(cal.origin_x), "origin_y": float(cal.origin_y),
        }
    return bg


def fused_preview_payload(document: dict, init_doc: dict | None, *, image_src: str = "",
                          background_opacity: float = FUSED_BACKGROUND_OPACITY) -> dict:
    """合成图视图数据：运行时 maps/<图>.json（minimap 绝对 px）+ mode=fused + 可选淡化原图逆变换描述。"""
    payload = copy.deepcopy(document)
    payload["mode"] = "fused"
    payload["preview"] = {"background": _background_payload(init_doc, image_src=image_src, opacity=background_opacity, with_transform=True)}
    return payload


def init_preview_data(init_doc: dict, *, image_src: str, background_opacity: float = INIT_BACKGROUND_OPACITY) -> dict:
    """底图视图数据：只基于 init_maps/<图>.json（webp_px 原生坐标），不混入 learned/合成结果。"""
    payload = copy.deepcopy(init_doc)
    payload["mode"] = "init"
    payload["preview"] = {"background": _background_payload(init_doc, image_src=image_src, opacity=background_opacity, with_transform=False)}
    return payload


def learned_preview_data(learned_doc: dict) -> dict:
    """自学习图视图数据：只基于 learned_maps/<图>.json（minimap 绝对 px），默认展示真实空间叠加图。"""
    payload = copy.deepcopy(learned_doc)
    payload["mode"] = "learned"
    payload.setdefault("connectivity", {"version": 1, "edges": []})
    payload["preview"] = {"background": None}
    return payload


def render_fused_preview(document: dict, init_doc: dict | None, out_path: str | Path, *,
                         learned_doc: dict | None = None, image_path: str | Path | None = None,
                         template_path: str | Path = PREVIEW_TEMPLATE_PATH) -> Path:
    """生成 build_map 唯一 HTML：一个 map_preview_template 内同时含 合成图/底图/自学习图 三份数据。"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    name = str(document.get("map_name", "map"))
    image_src = ""
    if isinstance(init_doc, dict):
        fname = str((init_doc.get("image") or {}).get("file", ""))
        if fname:
            if image_path is not None:
                try:
                    image_src = Path(os.path.relpath(Path(image_path).resolve(), out.parent.resolve())).as_posix()
                except ValueError:  # Windows 不同盘符
                    image_src = ""
            if not image_src:
                image_src = f"images/{fname}"
    modes = [{"key": "fused", "label": MODE_LABELS["fused"], "source": f"{MODE_SOURCE_DIRS['fused']}/{name}.json",
              "data": fused_preview_payload(document, init_doc, image_src=image_src)}]
    if isinstance(init_doc, dict):
        modes.append({"key": "init", "label": MODE_LABELS["init"], "source": f"{MODE_SOURCE_DIRS['init']}/{name}.json",
                      "data": init_preview_data(init_doc, image_src=image_src)})
    if isinstance(learned_doc, dict):
        modes.append({"key": "learned", "label": MODE_LABELS["learned"], "source": f"{MODE_SOURCE_DIRS['learned']}/{name}.json",
                      "data": learned_preview_data(learned_doc)})
    package = {"title": name, "default_mode": "fused", "modes": modes}
    template = Path(template_path).read_text(encoding="utf-8")
    payload = json.dumps(package, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    title = f"{name} · 地图预览"
    page = template.replace("__MAP_TITLE__", html.escape(title)).replace("__MAP_DATA__", payload)
    out.write_text(page, encoding="utf-8")
    return out


def _read_json(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} 顶层必须是 JSON 对象")
    return raw


def discover_map_names(init_dir: Path, learned_dir: Path, names: list[str] | None = None) -> list[str]:
    if names:
        out = []
        for n in names:
            s = str(n).strip()
            if s.lower().endswith(".json"):
                s = Path(s).stem
            if s and s not in out:
                out.append(s)
        return out
    found = set()
    for d in (Path(init_dir), Path(learned_dir)):
        if d.is_dir():
            found.update(p.stem for p in d.glob("*.json") if p.is_file())
    return sorted(found)


def build_one_map(name: str, init_dir: Path, learned_dir: Path, out_dir: Path, *, preview: bool = True,
                  config: FusionConfig | None = None, image_path: str | Path | None = None) -> tuple[dict, dict, Path, Path | None]:
    init_path, learned_path = Path(init_dir) / f"{name}.json", Path(learned_dir) / f"{name}.json"
    init_doc = _read_json(init_path) if init_path.is_file() else None
    learned_doc = _read_json(learned_path) if learned_path.is_file() else None
    if init_doc is None and learned_doc is None:
        raise FileNotFoundError(f"init_maps / learned_maps 都没有 {name}.json")
    doc, stats = fuse_documents(init_doc, learned_doc, map_name=name, config=config)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{name}.json"
    json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    html_out = None
    if preview:
        html_out = render_fused_preview(doc, init_doc, out_dir / f"{name}.html", learned_doc=learned_doc, image_path=image_path)
    stats["map_name"] = name
    return doc, stats, json_path, html_out


def _summary_line(name: str, stats: dict, json_path: Path) -> str:
    s = stats
    return (
        f"[build_map] {name} -> {json_path} | learned 平台={s['learned_platforms']} 绳={s['learned_ropes']} | "
        f"init 平台={s['init_platforms']}（整条取代={s['init_platforms_replaced']} 切分={s['init_platforms_split']} "
        f"未动={s['init_platforms_untouched']} 覆盖区间={s['replaced_init_intervals']}） 绳={s['init_ropes']}（取代={s['init_ropes_matched']}） | "
        f"回退平台片段={s['fallback_platforms']} 回退绳={s['fallback_ropes']} | 连通边={s['connectivity_edges']} ({s['connectivity_source']})"
    )


def _run_stage(script_name: str, args: list[str]) -> int:
    cmd = [sys.executable, str(SCRIPTS_DIR / script_name), *args]
    print(f"[build_map] 调用 {script_name} {' '.join(args)}", flush=True)
    try:
        return int(subprocess.run(cmd, check=False).returncode)
    except OSError as exc:
        print(f"[build_map] ERROR 无法启动 {script_name}: {exc}", file=sys.stderr)
        return 1


def refresh_inputs(*, images_dir: Path, init_dir: Path, recordings_dir: Path, learned_dir: Path) -> bool:
    """先刷新 init_maps JSON（build_init_map.py），再刷新 learned_maps JSON（build_learned_map.py）。

    两个构建器只写 JSON、不写 HTML；任一步非零退出则中止后续融合，避免用半成品覆盖成图。
    """
    webps = sorted(p for p in images_dir.glob("*.webp") if p.is_file()) if images_dir.is_dir() else []
    if webps:
        rc = _run_stage("build_init_map.py", [str(images_dir), "--out-dir", str(init_dir)])
        if rc != 0:
            print(f"[build_map] ERROR build_init_map.py 失败（exit={rc}）→ 中止", file=sys.stderr)
            return False
    else:
        print(f"[build_map] WARN {images_dir} 下没有 .webp，跳过 build_init_map.py（沿用已有 init_maps）", file=sys.stderr, flush=True)
    recordings = sorted(p for p in recordings_dir.glob("*.jsonl") if p.is_file()) if recordings_dir.is_dir() else []
    if recordings:
        rc = _run_stage("build_learned_map.py", [str(recordings_dir), "--out-dir", str(learned_dir)])
        if rc != 0:
            print(f"[build_map] ERROR build_learned_map.py 失败（exit={rc}）→ 中止", file=sys.stderr)
            return False
    else:
        print(f"[build_map] WARN {recordings_dir} 下没有 .jsonl，跳过 build_learned_map.py（沿用已有 learned_maps）", file=sys.stderr, flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="三阶段地图管线：先调用 build_init_map.py / build_learned_map.py 刷新 JSON，再融合为 data/maps/<地图名>.json，并生成包含 合成图/底图/自学习图 的唯一 <地图名>.html")
    parser.add_argument("names", nargs="*", help="要融合的地图名 stem；省略=init_maps 与 learned_maps 文件名并集")
    parser.add_argument("--init-dir", default=str(cfg.INIT_MAPS_DIR), help="冷启动底图目录（默认 data/init_maps）")
    parser.add_argument("--learned-dir", default=str(cfg.LEARNED_MAPS_DIR), help="实机学习目录（默认 data/learned_maps）")
    parser.add_argument("--out-dir", default=str(cfg.MAPS_DIR), help="最终成图目录（默认 data/maps，运行时读取处）")
    parser.add_argument("--images-dir", default=str(cfg.MAP_IMAGES_DIR), help="高清原图目录（默认 data/maps/images；同时传给 build_init_map.py 并供 HTML 叠加）")
    parser.add_argument("--recordings-dir", default=str(Path(cfg.DATA_DIR) / "recordings"), help="录制 JSONL 目录（默认 data/recordings；传给 build_learned_map.py）")
    parser.add_argument("--skip-builders", action="store_true", help="不调用 init/learned 构建器，直接用现有 init_maps/learned_maps JSON 融合（调试/离线单测）")
    parser.add_argument("--no-preview", action="store_true", help="只写 <地图名>.json，不生成 <地图名>.html（默认两者都生成）")
    args = parser.parse_args(argv)
    init_dir, learned_dir, out_dir = Path(args.init_dir), Path(args.learned_dir), Path(args.out_dir)
    images_dir, recordings_dir = Path(args.images_dir), Path(args.recordings_dir)
    if not args.skip_builders:
        if not refresh_inputs(images_dir=images_dir, init_dir=init_dir, recordings_dir=recordings_dir, learned_dir=learned_dir):
            return 1
    names = discover_map_names(init_dir, learned_dir, args.names or None)
    if not names:
        print(f"[build_map] 未找到可用地图（init={init_dir} learned={learned_dir}）", file=sys.stderr)
        return 1
    failed = 0
    for name in names:
        image_path = None
        try:
            img_doc = init_dir / f"{name}.json"
            if img_doc.is_file():
                fname = str((_read_json(img_doc).get("image") or {}).get("file", ""))
                if fname:
                    image_path = images_dir / fname
            doc, stats, json_path, html_path = build_one_map(name, init_dir, learned_dir, out_dir, preview=not args.no_preview, image_path=image_path)
            print(_summary_line(name, stats, json_path), flush=True)
            for w in stats.get("warnings", []):
                print(f"[build_map] WARN {name}: {w}", file=sys.stderr, flush=True)
            if html_path is not None:
                print(f"[build_map]   预览 HTML -> {html_path}", flush=True)
        except Exception as exc:
            failed += 1
            print(f"[build_map] ERROR {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
    if len(names) > 1 or failed:
        print(f"[build_map] 批量完成：成功={len(names) - failed} 失败={failed} / 共{len(names)} -> {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
