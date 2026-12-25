# -*- coding: utf-8 -*-
"""build_init_map.py —— 从带透明通道的高清地图 WebP 离线提取冷启动底图（不缩放、只读原图）。

输入：data/maps/images/<地图名>.webp（RGBA，整块地图的高清渲染）。
输出：只写 data/init_maps/<地图名>.json（coord_space=webp_px，source=v6_cold_start，verified=false，可带 calibration）。
      未验证平台 ID 为 up<数字>，未验证绳 ID 为 ur<数字>；本模块不再生成任何 HTML 预览。
本阶段不读录制、不写运行时 data/maps，也不写 learned_maps；预览与成图统一由 build_map.py 调用本模块后生成。

流程：
  1. 原始前景只由 alpha 决定：fg_raw = (alpha > 40) * 255，不做缩放/颜色抠图/UI 屏蔽。
  2. 实体清理：横向开(11,3) -> 竖向开(1,7) -> 距离变换按连通块去薄/碎 -> 按列去 <7px 残段 -> 去 <500px 小块。
  3. 逐列取长度>=5的白段起点作为候选上边缘，贪心近邻连成轨迹（MAX_GAP=4, MAX_DY=18, 至少28点）。
  4. 插值补小断口 -> 中值滤波11 -> Savitzky-Golay(<=25,2) -> approxPolyDP(epsilon=1.8)。
  5. 从未经开运算的 fg_raw 提取悬垂绳：竖向闭(1,5)减膨胀后的横向宽实体(open 19,3 + dilate 3,3)，
     再竖向开(1,35)，按高度/宽度/边界/正下方无实体/两侧镂空筛选。

冷启动条目统一带 source + verified；本模块不读写运行时 MapData，也不实现已验证数据的融合。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.signal import medfilt, savgol_filter

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (SCRIPTS_DIR, PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import config as cfg  # noqa: E402

COLD_SCHEMA_VERSION = 1
COLD_SOURCE = "v6_cold_start"
COLD_COORD_SPACE = "webp_px"
CALIBRATION_VERSION = 1
# 已实测标定过的地图出厂值：仅用于给 build_init_map 的默认运行播种 calibration，使 init 文档可独立冷启动。
# build_map 只读 init_maps/<地图名>.json 内的 calibration，不读此表；显式 --calibration-json 优先于出厂值。
# 魔法密林北郊：客户端小地图 ROI(6,72,125,120)，WebP 按 1:16 缩小后贴画布 (3,-8)，故 mx=6+3+X/16, my=72-8+Y/16。
DEFAULT_CALIBRATIONS: dict[str, dict] = {
    "魔法密林北郊": {
        "version": CALIBRATION_VERSION,
        "webp_px_per_minimap_px": 16.0,
        "minimap_origin_abs": [9.0, 64.0],
        "canvas_offset": [3, -8],
    },
}


@dataclass(frozen=True)
class ColdMapConfig:
    # ---- 1. alpha 原始前景 ----
    alpha_fg_min: int = 40                        # alpha > 40 才算前景；不做白底合成/UI 屏蔽

    # ---- 2. 实体清理 ----
    open_wide_kernel: tuple[int, int] = (11, 3)   # 抹掉细竖柱、悬垂绳
    open_tall_kernel: tuple[int, int] = (1, 7)    # 抹掉细扶手绳，保留实心桥板/草皮
    dist_mask_size: int = 5                       # cv2.distanceTransform DIST_L2 precision
    global_med_dist_floor_px: float = 2.0
    min_component_area_px: int = 900
    min_component_width_px: int = 32
    min_global_half_thickness_px: float = 8.0
    global_half_thickness_factor: float = 0.75
    min_half_thickness_px: float = 11.0
    min_solid_run_px: int = 7                     # 按列剔除竖直厚度不足的残留段
    min_final_component_area_px: int = 500

    # ---- 3. 上边缘追踪 ----
    min_edge_run_px: int = 5                      # 每列只取竖直白段长度 >=5 的起点
    trace_max_gap_px: int = 4                     # 允许的最大横向断口
    trace_max_dy_per_px: float = 18.0             # abs(y-last_y) <= MAX_DY * (x-last_x)
    min_track_points: int = 28

    # ---- 4. 平滑与折线简化 ----
    median_kernel: int = 11
    savgol_max_window: int = 25
    savgol_polyorder: int = 2
    polyline_epsilon_px: float = 1.8
    polyline_round_digits: int = 2

    # ---- 5. 绳子几何提取 ----
    rope_close_kernel: tuple[int, int] = (1, 5)
    rope_wide_open_kernel: tuple[int, int] = (19, 3)
    rope_wide_dilate_kernel: tuple[int, int] = (3, 3)
    rope_interval_open_kernel: tuple[int, int] = (1, 35)
    rope_min_height_px: int = 50
    rope_max_width_px: int = 14
    rope_boundary_margin_px: int = 20
    rope_below_clear_px: int = 12
    rope_side_span_px: int = 22
    rope_side_self_exclude_px: int = 5
    rope_side_lower_fraction: float = 0.65
    rope_side_max_fg_fraction: float = 0.08


def _rect_kernel(size: tuple[int, int]) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_RECT, (int(size[0]), int(size[1])))


def _pixel_number(value: float) -> int | float:
    """JSON 数值规范化：保留两位小数，整数值写回 int，便于阅读且不丢亚像素。"""
    r = round(float(value), 2)
    return int(r) if float(r).is_integer() else r


def load_rgba_webp(path: str | Path) -> np.ndarray:
    """读取带 alpha 的 WebP（返回 OpenCV 原生 4 通道 BGRA uint8；alpha 位于 [..., 3]）。

    cv2.imread 在 Windows 对中文路径会返回 None，所以用 np.fromfile + cv2.imdecode。
    仅接受真实 4 通道透明图；RGB/灰度图需上游先提供 RGBA，不能静默丢 alpha。
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"WebP 不存在：{p}")
    buf = np.fromfile(str(p), dtype=np.uint8)
    if buf.size == 0:
        raise ValueError(f"WebP 为空：{p}")
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"无法解码 WebP：{p}")
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 4:
        raise ValueError(f"需要 8-bit RGBA WebP（4 通道带 alpha），实际 shape={img.shape} dtype={img.dtype}：{p}")
    return img


def alpha_foreground(rgba: np.ndarray, config: ColdMapConfig | None = None) -> np.ndarray:
    """全分辨率 alpha 阈值前景：返回 0/255 uint8 新数组（fg_raw）。"""
    config = config or ColdMapConfig()
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"alpha_foreground 需要 4 通道 RGBA/BGRA，实际 shape={arr.shape}")
    alpha = arr[..., 3]
    return ((alpha > int(config.alpha_fg_min)).astype(np.uint8)) * 255


def _keep_long_vertical_runs(mask: np.ndarray, min_run: int) -> tuple[np.ndarray, int, int]:
    """对每个 x 列只保留连续前景长度 >= min_run 的竖直段，返回 (新掩码, 删除段数, 删除像素数)。"""
    h, w = mask.shape
    out = np.zeros((h, w), dtype=np.uint8)
    removed_runs = 0
    removed_pixels = 0
    for x in range(w):
        col = mask[:, x] > 0
        padded = np.zeros(h + 2, dtype=np.int8)
        padded[1:-1] = col
        edges = np.diff(padded)
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        for s, e in zip(starts.tolist(), ends.tolist()):
            if e - s >= min_run:
                out[s:e, x] = 255
            else:
                removed_runs += 1
                removed_pixels += e - s
    return out, removed_runs, removed_pixels


def extract_clean_mask(fg_raw: np.ndarray, config: ColdMapConfig | None = None) -> tuple[np.ndarray, dict]:
    """第 2 步：fg_raw -> clean_hd（所有清理按给定顺序执行；不修改 fg_raw）。"""
    config = config or ColdMapConfig()
    src = np.asarray(fg_raw)
    if src.ndim != 2:
        raise ValueError(f"fg_raw 必须是单通道二值掩码，实际 shape={src.shape}")
    src = np.ascontiguousarray(src, dtype=np.uint8)

    opened = cv2.morphologyEx(src, cv2.MORPH_OPEN, _rect_kernel(config.open_wide_kernel))
    solid_hd = cv2.morphologyEx(opened, cv2.MORPH_OPEN, _rect_kernel(config.open_tall_kernel))
    dist = cv2.distanceTransform(solid_hd, cv2.DIST_L2, int(config.dist_mask_size))
    over_two = dist[dist > float(config.global_med_dist_floor_px)]
    global_med_half_t = float(np.median(over_two)) if over_two.size else 0.0
    p75_threshold = max(float(config.min_global_half_thickness_px), global_med_half_t * float(config.global_half_thickness_factor))

    count, labels, cc_stats, _ = cv2.connectedComponentsWithStats(solid_hd, connectivity=8)
    after_dist = np.zeros_like(solid_hd)
    kept = 0
    fail_area = fail_width = fail_p75 = fail_thickness = 0
    for label in range(1, count):
        area = int(cc_stats[label, cv2.CC_STAT_AREA])
        width = int(cc_stats[label, cv2.CC_STAT_WIDTH])
        component_pixels = labels == label
        component_dist = dist[component_pixels]
        p75_full = float(np.percentile(component_dist, 75)) * 2.0
        max_full = float(component_dist.max()) * 2.0
        bad_area = area < int(config.min_component_area_px)
        bad_width = width < int(config.min_component_width_px)
        bad_p75 = p75_full < p75_threshold
        bad_thickness = max_full < float(config.min_half_thickness_px)
        fail_area += int(bad_area)
        fail_width += int(bad_width)
        fail_p75 += int(bad_p75)
        fail_thickness += int(bad_thickness)
        if bad_area or bad_width or bad_p75 or bad_thickness:
            continue
        after_dist[component_pixels] = 255
        kept += 1

    after_columns, removed_runs, removed_column_px = _keep_long_vertical_runs(after_dist, int(config.min_solid_run_px))
    final_count, final_labels, final_stats, _ = cv2.connectedComponentsWithStats(after_columns, connectivity=8)
    clean_hd = np.zeros_like(after_columns)
    final_kept = 0
    small_removed = 0
    small_px = 0
    for label in range(1, final_count):
        area = int(final_stats[label, cv2.CC_STAT_AREA])
        if area < int(config.min_final_component_area_px):
            small_removed += 1
            small_px += area
            continue
        clean_hd[final_labels == label] = 255
        final_kept += 1

    info = {
        "width": int(src.shape[1]),
        "height": int(src.shape[0]),
        "fg_raw_pixels": int(np.count_nonzero(src)),
        "solid_after_open_pixels": int(np.count_nonzero(solid_hd)),
        "global_med_half_t": round(global_med_half_t, 4),
        "p75_full_width_threshold": round(p75_threshold, 4),
        "solid_components": int(count - 1),
        "solid_components_kept": int(kept),
        "solid_failed_area": int(fail_area),
        "solid_failed_width": int(fail_width),
        "solid_failed_p75_thin": int(fail_p75),
        "solid_failed_max_thin": int(fail_thickness),
        "column_removed_runs": int(removed_runs),
        "column_removed_pixels": int(removed_column_px),
        "column_kept_pixels": int(np.count_nonzero(after_columns)),
        "final_small_components_removed": int(small_removed),
        "final_small_pixels_removed": int(small_px),
        "final_components": int(final_kept),
        "clean_pixels": int(np.count_nonzero(clean_hd)),
    }
    return clean_hd, info


def trace_upper_edges(clean_hd: np.ndarray, config: ColdMapConfig | None = None) -> tuple[list[list[tuple[int, int]]], dict]:
    """第 3 步：逐列连续白段起点 -> 贪心近邻轨迹；返回原始轨迹点列（每条 x 严格递增）。"""
    config = config or ColdMapConfig()
    mask = np.ascontiguousarray(clean_hd) > 0
    h, w = mask.shape
    active: list[dict] = []
    finished: list[dict] = []
    candidate_total = 0
    for x in range(w):
        padded = np.zeros(h + 2, dtype=np.int8)
        padded[1:-1] = mask[:, x]
        edges = np.diff(padded)
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        candidates = [(x, int(s)) for s, e in zip(starts.tolist(), ends.tolist()) if e - s >= int(config.min_edge_run_px)]
        candidate_total += len(candidates)

        still_active = []
        for tr in active:
            if x - tr["last_x"] > int(config.trace_max_gap_px):
                finished.append(tr)
            else:
                still_active.append(tr)
        active = still_active
        active.sort(key=lambda tr: x - tr["last_x"])

        used = [False] * len(candidates)
        for tr in active:
            dx = x - tr["last_x"]
            max_dy = float(config.trace_max_dy_per_px) * dx
            best_i = None
            best_key = None
            for i, (_, cy) in enumerate(candidates):
                if used[i]:
                    continue
                dy = abs(cy - tr["last_y"])
                if dy <= max_dy:
                    key = (dy, cy)
                    if best_key is None or key < best_key:
                        best_i, best_key = i, key
            if best_i is not None:
                cx, cy = candidates[best_i]
                tr["points"].append((cx, cy))
                tr["last_x"], tr["last_y"] = cx, cy
                used[best_i] = True
        for i, (cx, cy) in enumerate(candidates):
            if not used[i]:
                active.append({"last_x": cx, "last_y": cy, "points": [(cx, cy)]})
    finished.extend(active)

    tracks: list[list[tuple[int, int]]] = []
    short_dropped = 0
    for tr in finished:
        pts = tr["points"]
        if len(pts) < int(config.min_track_points):
            short_dropped += 1
            continue
        tracks.append(pts)
    info = {
        "columns_scanned": int(w),
        "edge_candidates": int(candidate_total),
        "tracks_raw": len(finished),
        "tracks_too_short_dropped": int(short_dropped),
        "tracks_kept": len(tracks),
    }
    return tracks, info


def smooth_platform_track(track: list[tuple[float, float]], config: ColdMapConfig | None = None, *, height: int | None = None) -> list[list[int | float]] | None:
    """第 4 步：插值 -> medfilt -> savgol -> approxPolyDP；退化返回 None。

    savgol 在曲线端点可能有亚像素过冲；给定图像高度时把平滑结果夹回合法像素行 [0, height-1]，
    避免折线顶点落到画布外（不改变任何阈值）。
    """
    config = config or ColdMapConfig()
    pts = np.asarray(track, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
        return None
    order = np.argsort(pts[:, 0], kind="stable")
    xs = pts[order, 0]
    ys = pts[order, 1]
    if np.any(np.diff(xs) <= 0):
        return None
    x_min, x_max = int(xs[0]), int(xs[-1])
    if x_max <= x_min:
        return None
    grid = np.arange(x_min, x_max + 1, dtype=np.float64)
    interp = np.interp(grid, xs, ys)
    if len(interp) < int(config.median_kernel):
        return None
    smoothed = medfilt(interp, kernel_size=int(config.median_kernel))
    odd_len = len(smoothed) if len(smoothed) % 2 == 1 else len(smoothed) - 1
    max_window = int(config.savgol_max_window)
    if max_window % 2 == 0:
        max_window -= 1
    window = min(max_window, odd_len)
    if window <= int(config.savgol_polyorder) or window < 3:
        return None
    smoothed = savgol_filter(smoothed, window_length=window, polyorder=int(config.savgol_polyorder))
    if height is not None:
        smoothed = np.clip(smoothed, 0.0, float(int(height) - 1))
    contour = np.ascontiguousarray(np.stack([grid, smoothed], axis=1).reshape(-1, 1, 2), dtype=np.float32)
    simplified = cv2.approxPolyDP(contour, float(config.polyline_epsilon_px), False)
    if simplified is None or len(simplified) < 2:
        return None
    digits = int(config.polyline_round_digits)
    out: list[list[int | float]] = []
    for vertex in simplified.reshape(-1, 2):
        vx = round(float(vertex[0]), digits)
        vy = round(float(vertex[1]), digits)
        if not out or vx > out[-1][0]:
            out.append([_pixel_number(vx), _pixel_number(vy)])
    return out if len(out) >= 2 else None


def trace_and_smooth_platforms(clean_hd: np.ndarray, config: ColdMapConfig | None = None) -> tuple[list[list[list[int | float]]], dict]:
    """第 3+4 步串联，返回平滑简化后的平台折线列表及统计。"""
    config = config or ColdMapConfig()
    tracks, trace_info = trace_upper_edges(clean_hd, config)
    height = int(np.asarray(clean_hd).shape[0])
    polylines: list[list[list[int | float]]] = []
    degenerate = 0
    for tr in tracks:
        poly = smooth_platform_track(tr, config, height=height)
        if poly is None:
            degenerate += 1
            continue
        polylines.append(poly)
    trace_info["tracks_degenerate_dropped"] = int(degenerate)
    trace_info["polylines"] = len(polylines)
    trace_info["polyline_vertices"] = int(sum(len(p) for p in polylines))
    return polylines, trace_info


def extract_ropes(fg_raw: np.ndarray, config: ColdMapConfig | None = None) -> tuple[list[dict], dict]:
    """第 5 步：只从原始 fg_raw 提取悬垂绳，返回按 (x,y_top,y_bottom) 排序的 x/y_top/y_bottom 列表。"""
    config = config or ColdMapConfig()
    src = np.ascontiguousarray(fg_raw, dtype=np.uint8)
    if src.ndim != 2:
        raise ValueError(f"fg_raw 必须是单通道掩码，实际 shape={src.shape}")
    h, w = src.shape
    closed = cv2.morphologyEx(src, cv2.MORPH_CLOSE, _rect_kernel(config.rope_close_kernel))
    wide = cv2.morphologyEx(closed, cv2.MORPH_OPEN, _rect_kernel(config.rope_wide_open_kernel))
    wide_dilated = cv2.dilate(wide, _rect_kernel(config.rope_wide_dilate_kernel))
    thin = cv2.subtract(closed, wide_dilated)
    candidates = cv2.morphologyEx(thin, cv2.MORPH_OPEN, _rect_kernel(config.rope_interval_open_kernel))
    count, _, cc_stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)

    ropes: list[dict] = []
    fail_height = fail_width = fail_margin = fail_below = fail_sides = 0
    for label in range(1, count):
        left = int(cc_stats[label, cv2.CC_STAT_LEFT])
        top = int(cc_stats[label, cv2.CC_STAT_TOP])
        rw = int(cc_stats[label, cv2.CC_STAT_WIDTH])
        rh = int(cc_stats[label, cv2.CC_STAT_HEIGHT])
        if rh < int(config.rope_min_height_px):
            fail_height += 1
            continue
        if rw > int(config.rope_max_width_px):
            fail_width += 1
            continue
        right = left + rw
        margin = int(config.rope_boundary_margin_px)
        if left <= margin or (w - right) <= margin:
            fail_margin += 1
            continue
        bottom = top + rh
        below = src[bottom:bottom + int(config.rope_below_clear_px), left:right]
        if below.size and np.any(below > 0):
            fail_below += 1
            continue
        cx = left + rw / 2.0
        rows = int(config.rope_side_lower_fraction * rh)
        y0 = bottom - rows
        x_coords = np.arange(w, dtype=np.float64)
        abs_dx = np.abs(x_coords - cx)
        side_cols = (abs_dx > float(config.rope_side_self_exclude_px)) & (abs_dx <= float(config.rope_side_span_px))
        band = src[y0:bottom, side_cols]
        frac = float(np.count_nonzero(band)) / float(band.size) if band.size else 0.0
        if frac >= float(config.rope_side_max_fg_fraction):
            fail_sides += 1
            continue
        ropes.append({
            "x": _pixel_number(cx),
            "y_top": int(top),
            "y_bottom": int(top + rh - 1),
        })
    ropes.sort(key=lambda r: (float(r["x"]), int(r["y_top"]), int(r["y_bottom"])))
    info = {
        "closed_pixels": int(np.count_nonzero(closed)),
        "wide_solid_pixels": int(np.count_nonzero(wide)),
        "thin_pixels": int(np.count_nonzero(thin)),
        "candidate_pixels": int(np.count_nonzero(candidates)),
        "candidate_components": int(count - 1),
        "failed_height": int(fail_height),
        "failed_width": int(fail_width),
        "failed_margin": int(fail_margin),
        "failed_below_clear": int(fail_below),
        "failed_sides": int(fail_sides),
        "ropes_final": len(ropes),
    }
    return ropes, info


def normalize_calibration(raw) -> dict:
    """校验并规范化 WebP px ↔ 小地图绝对坐标标定（只保存标定，不做坐标换算；换算在融合器）。"""
    if not isinstance(raw, dict):
        raise ValueError("calibration 必须是 JSON 对象")
    try:
        scale = float(raw["webp_px_per_minimap_px"])
        origin = raw["minimap_origin_abs"]
        if not isinstance(origin, (list, tuple)) or len(origin) != 2:
            raise ValueError("minimap_origin_abs 必须是 [mx, my]")
        ox, oy = float(origin[0]), float(origin[1])
    except KeyError as exc:
        raise ValueError(f"calibration 缺少字段 {exc}") from None
    except (TypeError, ValueError) as exc:
        if str(exc).startswith("minimap_origin_abs"):
            raise
        raise ValueError(f"calibration 数值格式错误：{exc}") from None
    if not all(math.isfinite(v) for v in (scale, ox, oy)) or scale <= 0.0:
        raise ValueError(f"calibration 需要有限的 scale>0 与 origin，实际 scale={scale!r} origin={origin!r}")
    out = {
        "version": CALIBRATION_VERSION,
        "webp_px_per_minimap_px": scale,
        "minimap_origin_abs": [ox, oy],
    }
    canvas_offset = raw.get("canvas_offset")
    if canvas_offset is not None:
        if not isinstance(canvas_offset, (list, tuple)) or len(canvas_offset) != 2:
            raise ValueError("canvas_offset 必须是 [dx, dy]")
        try:
            cx, cy = float(canvas_offset[0]), float(canvas_offset[1])
        except (TypeError, ValueError):
            raise ValueError("canvas_offset 必须是数字对") from None
        if not all(math.isfinite(v) for v in (cx, cy)):
            raise ValueError("canvas_offset 必须是有限数")
        out["canvas_offset"] = [int(cx) if cx.is_integer() else cx, int(cy) if cy.is_integer() else cy]
    return out


def parse_calibration_arg(value: str | None) -> dict | None:
    """CLI --calibration-json：接受内联 JSON 字符串或 JSON 文件路径。"""
    if value is None:
        return None
    text = str(value).strip()
    p = Path(text)
    try:
        if text.startswith("{") or not p.is_file():
            raw = json.loads(text)
        else:
            raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"--calibration-json 不是合法 JSON 或文件：{exc}") from None
    return normalize_calibration(raw)


def build_init_document(rgba: np.ndarray, map_name: str, image_file: str, config: ColdMapConfig | None = None, *, calibration: dict | None = None) -> tuple[dict, dict]:
    """完整离线管线：返回 (冷启动 init JSON 文档, 各阶段统计)。不写文件、不接触运行时 MapData。"""
    config = config or ColdMapConfig()
    t0 = time.perf_counter()
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"需要 4 通道 RGBA 图像，实际 shape={arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    fg_raw = alpha_foreground(arr, config)
    raw_snapshot = fg_raw.copy()
    clean_hd, solid_info = extract_clean_mask(fg_raw, config)
    polylines, trace_info = trace_and_smooth_platforms(clean_hd, config)
    raw_ropes, rope_info = extract_ropes(fg_raw, config)
    if not np.array_equal(raw_snapshot, fg_raw):  # pragma: no cover - 防未来改动误改只读 fg_raw
        raise RuntimeError("内部不变量被破坏：fg_raw 被后续步骤修改")

    platform_records = []
    for poly in polylines:
        ys = [float(p[1]) for p in poly]
        platform_records.append({
            "y_min": min(ys), "x_min": int(round(float(poly[0][0]))), "x_max": int(round(float(poly[-1][0]))),
            "polyline": poly,
        })
    platform_records.sort(key=lambda p: (p["y_min"], p["x_min"], p["x_max"], tuple(tuple(pt) for pt in p["polyline"])))
    platforms = []
    for i, rec in enumerate(platform_records):
        platforms.append({
            "id": f"up{i}",          # 未验证平台统一 up<数字>
            "source": COLD_SOURCE,
            "verified": False,
            "x_min": rec["x_min"],
            "x_max": rec["x_max"],
            "polyline": rec["polyline"],
        })
    ropes = []
    for i, rec in enumerate(raw_ropes):
        ropes.append({
            "id": f"ur{i}",          # 未验证绳子统一 ur<数字>
            "source": COLD_SOURCE,
            "verified": False,
            "x": rec["x"],
            "y_top": rec["y_top"],
            "y_bottom": rec["y_bottom"],
        })
    doc = {
        "schema_version": COLD_SCHEMA_VERSION,
        "map_name": str(map_name),
        "coord_space": COLD_COORD_SPACE,
        "image": {"file": str(image_file), "width": w, "height": h},
    }
    if calibration is not None:
        doc["calibration"] = normalize_calibration(calibration)
    doc["platforms"] = platforms
    doc["ropes"] = ropes
    stats = {
        "image": {"width": w, "height": h},
        "alpha_fg_min": int(config.alpha_fg_min),
        "solid": solid_info,
        "tracing": trace_info,
        "ropes": rope_info,
        "platforms_final": len(platforms),
        "ropes_final": len(ropes),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return doc, stats


def init_output_path(webp_path: str | Path, out_dir: str | Path | None = None) -> Path:
    p = Path(webp_path)
    out = Path(out_dir) if out_dir is not None else Path(cfg.INIT_MAPS_DIR)
    return out / f"{p.stem}.json"


def _saved_calibration(json_path: Path) -> dict | None:
    """重跑未显式给标定时，沿用已有 init 文档中的 calibration（不读取其他文件）。"""
    if not json_path.is_file():
        return None
    try:
        old = json.loads(json_path.read_text(encoding="utf-8"))
        raw = old.get("calibration") if isinstance(old, dict) else None
        return normalize_calibration(raw) if raw is not None else None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def write_init_outputs(webp_path: str | Path, *, config: ColdMapConfig | None = None,
                       calibration: dict | None = None, out_dir: str | Path | None = None) -> tuple[dict, dict, Path]:
    """只写 init_maps/<地图名>.json；不产生 HTML。返回 (文档, 统计, JSON 路径)。"""
    p = Path(webp_path)
    json_path = init_output_path(p, out_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    if calibration is not None:
        cal = normalize_calibration(calibration)          # 显式输入最高优先级
    else:
        cal = _saved_calibration(json_path)               # 其次沿用已有 init 文档里的标定
        if cal is None and p.stem in DEFAULT_CALIBRATIONS:
            cal = normalize_calibration(DEFAULT_CALIBRATIONS[p.stem])   # 再回落到已实测地图的出厂标定
    rgba = load_rgba_webp(p)
    doc, stats = build_init_document(rgba, p.stem, p.name, config, calibration=cal)
    json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return doc, stats, json_path


def discover_webps(inputs: list[str] | None) -> list[Path]:
    if not inputs:
        base = Path(cfg.MAP_IMAGES_DIR)
        return sorted((p for p in base.glob("*.webp") if p.is_file()), key=lambda p: p.name) if base.is_dir() else []
    found: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            found.extend(sorted((q for q in p.glob("*.webp") if q.is_file()), key=lambda q: q.name))
        elif p.is_file():
            if p.suffix.lower() != ".webp":
                raise ValueError(f"只接受 .webp 输入：{p}")
            found.append(p)
        else:
            raise FileNotFoundError(f"输入不存在：{p}")
    unique: list[Path] = []
    seen = set()
    for p in found:
        key = str(p.resolve()).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _summary_line(stats: dict, json_path: Path) -> str:
    s = stats["solid"]
    t = stats["tracing"]
    r = stats["ropes"]
    return (
        f"[build_init_map] {json_path.name} | 尺寸={stats['image']['width']}x{stats['image']['height']} "
        f"前景={s['fg_raw_pixels']}px 开运算后={s['solid_after_open_pixels']}px "
        f"实体块={s['solid_components_kept']}/{s['solid_components']} clean={s['clean_pixels']}px "
        f"候选点={t['edge_candidates']} 轨迹={t['tracks_kept']}/{t['tracks_raw']} "
        f"平台={stats['platforms_final']} 绳候选={r['candidate_components']} 绳={stats['ropes_final']} "
        f"耗时={stats['elapsed_sec']:.2f}s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="高清 RGBA WebP 地图 -> data/init_maps/<地图名>.json 冷启动底图（只写 JSON，不生成 HTML；不缩放、不写运行时 data/maps）")
    parser.add_argument("inputs", nargs="*", help=f"WebP 文件或目录；省略则处理 {Path(cfg.MAP_IMAGES_DIR)}/*.webp")
    parser.add_argument("--out-dir", default=None, help="输出目录（默认 data/init_maps）")
    parser.add_argument("--calibration-json", default=None,
                        help='每图标定 JSON 字符串或文件，如 {"webp_px_per_minimap_px":16,"minimap_origin_abs":[9,64],"canvas_offset":[3,-8]}；省略时先用已有 init 文档 calibration，再用已实测地图的出厂标定；未知地图无标定时仅告警')
    args = parser.parse_args(argv)
    try:
        paths = discover_webps(args.inputs or None)
        calibration = parse_calibration_arg(args.calibration_json)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[build_init_map] ERROR {exc}", file=sys.stderr)
        return 1
    if not paths:
        print("[build_init_map] 未找到 .webp 输入", file=sys.stderr)
        return 1
    failures = 0
    for p in paths:
        try:
            doc, stats, json_path = write_init_outputs(p, calibration=calibration, out_dir=args.out_dir)
        except Exception as exc:  # 单图失败不吞掉其他输入
            failures += 1
            print(f"[build_init_map] ERROR {p.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        print(_summary_line(stats, json_path), flush=True)
        if "calibration" not in doc:
            print(f"[build_init_map] WARN {p.name}: init 文档无 calibration；可单独作底图，但 build_map 需标定才能转成运行时坐标", file=sys.stderr, flush=True)
        s, t, r = stats["solid"], stats["tracing"], stats["ropes"]
        print(
            f"[build_init_map]   实体过滤：面积={s['solid_failed_area']} 宽度={s['solid_failed_width']} "
            f"p75薄={s['solid_failed_p75_thin']} 最大厚度不足={s['solid_failed_max_thin']} "
            f"(global_med_half_t={s['global_med_half_t']}, p75全宽阈值={s['p75_full_width_threshold']}) | "
            f"按列去薄段={s['column_removed_runs']}段/{s['column_removed_pixels']}px 小块={s['final_small_components_removed']}个/{s['final_small_pixels_removed']}px",
            flush=True,
        )
        print(
            f"[build_init_map]   轨迹：过短丢弃={t['tracks_too_short_dropped']} 退化={t['tracks_degenerate_dropped']} "
            f"顶点={t['polyline_vertices']} | 绳过滤：高度={r['failed_height']} 宽度={r['failed_width']} "
            f"边界={r['failed_margin']} 下方有实体={r['failed_below_clear']} 两侧不镂空={r['failed_sides']}",
            flush=True,
        )
        print(f"[build_init_map]   JSON -> {json_path}", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
