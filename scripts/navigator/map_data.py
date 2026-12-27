# -*- coding: utf-8 -*-
"""地图数据模型与解析：Platform / Rope / MapData、map.json 读取与校验、绳子附着与怪物平台归属。"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
from typing import Sequence

from humanlike_control import DIR_LEFT, DIR_RIGHT

from .config import NavigatorConfig
from .constants import CLIMB_DOWN, CLIMB_UP, CONNECTIVITY_VERSION, DROP_DOWN, JUMP_UP, _EPS

@dataclass(frozen=True)
class Platform:
    """可走地面线段：覆盖闭区间 [x1, x2]。旧地图/平地只用固定高度 y；
    新地图可带 points 有序折线 [[x, y], ...]（平地两点、斜坡完整折线），用 y_at(x) 取高度。"""
    id: str
    x1: float
    x2: float
    y: float
    points: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", str(self.id))
        x1, x2, y = float(self.x1), float(self.x2), float(self.y)
        if not all(math.isfinite(v) for v in (x1, x2, y)):
            raise ValueError(f"Platform {self.id!r} 坐标必须是有限数")
        if x2 <= x1:
            raise ValueError(f"Platform {self.id!r} 需要 x2 > x1，实际 x1={x1}, x2={x2}")
        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "x2", x2)
        object.__setattr__(self, "y", y)
        pts = self.points
        if pts is not None:
            if isinstance(pts, (str, bytes)):
                raise ValueError(f"Platform {self.id!r}.points 必须是 [[x, y], ...] 折线")
            try:
                norm = tuple((float(p[0]), float(p[1])) for p in pts)
            except (TypeError, ValueError, IndexError, KeyError):
                raise ValueError(f"Platform {self.id!r}.points 必须是有限的 [x, y] 点列") from None
            if len(norm) < 2:
                raise ValueError(f"Platform {self.id!r}.points 至少需要 2 个点")
            if not all(math.isfinite(px) and math.isfinite(py) for px, py in norm):
                raise ValueError(f"Platform {self.id!r}.points 坐标必须是有限数")
            if any(norm[i + 1][0] <= norm[i][0] for i in range(len(norm) - 1)):
                raise ValueError(f"Platform {self.id!r}.points 必须按 x 严格递增")
            object.__setattr__(self, "points", norm)

    def y_at(self, x: float) -> float:
        """世界脚底高度 y(x)：有 points 时在有序折线上线性插值（超出范围钳制到端点），否则固定 y。"""
        x = float(x)
        if not math.isfinite(x):
            raise ValueError(f"Platform {self.id!r}.y_at x 必须是有限数")
        points = self.points
        if not points:
            return self.y
        if x <= points[0][0]:
            return points[0][1]
        if x >= points[-1][0]:
            return points[-1][1]
        xs = [p[0] for p in points]
        j = bisect_right(xs, x)
        x0, y0 = points[j - 1]
        x1, y1 = points[j]
        if x == x0:
            return y0
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    def contains_x(self, x: float, tol: float = 0.0) -> bool:
        return self.x1 - tol <= float(x) <= self.x2 + tol

    def nearest_x(self, x: float) -> float:
        return min(max(float(x), self.x1), self.x2)

    def distance_to(self, x: float, y: float) -> float:
        x = float(x)
        nearest = self.nearest_x(x)
        dx = abs(x - nearest)
        return math.hypot(dx, self.y_at(nearest) - float(y))  # 坡面取最近点处的实际高度，而不是中点代表高度 p.y


@dataclass(frozen=True)
class Rope:
    """地图里的绳子（世界坐标，竖直）。x 是稳定爬行轨迹的绳心；top_y/bottom_y 是地图记录的可爬 y 范围
    （新地图取自实际走过的轨迹，旧地图可能来自历史视觉数据）。拓扑锚点 attach_top_y/attach_bottom_y 与
    low/high_platform_id 显式给出所连的真实上下平台；执行层只读地图，不再接收视觉绳框。"""
    id: str
    x: float
    top_y: float
    bottom_y: float
    attach_top_y: float | None = None
    attach_bottom_y: float | None = None
    low_platform_id: str | None = None
    high_platform_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", str(self.id))
        x, top_y, bottom_y = float(self.x), float(self.top_y), float(self.bottom_y)
        if not all(math.isfinite(v) for v in (x, top_y, bottom_y)):
            raise ValueError(f"Rope {self.id!r} 坐标必须是有限数")
        if bottom_y <= top_y:
            raise ValueError(f"Rope {self.id!r} 需要 bottom_y > top_y（世界 y 向下为正），实际 top_y={top_y}, bottom_y={bottom_y}")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "top_y", top_y)
        object.__setattr__(self, "bottom_y", bottom_y)
        for name in ("attach_top_y", "attach_bottom_y"):
            value = getattr(self, name)
            if value is None:
                continue
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"Rope {self.id!r}.{name} 必须是有限数")
            object.__setattr__(self, name, value)
        for name in ("low_platform_id", "high_platform_id"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, str(value))
        at, ab = self.attach_top_y, self.attach_bottom_y
        if at is not None and ab is not None and ab <= at:
            raise ValueError(f"Rope {self.id!r} 拓扑锚点需要 attach_bottom_y > attach_top_y")


@dataclass(frozen=True)
class MapData:
    platforms: tuple[Platform, ...] = ()
    ropes: tuple[Rope, ...] = ()
    # build_map 持久化的有向平台连通图：(src_id,dst_id) -> 边列表；None=旧地图未生成，只读内核不擅自建图。
    connectivity: dict[tuple[str, str], tuple[dict, ...]] | None = None
    # 加载时保守归一化重复表面的别名（完整原 id -> canonical id，含 identity）；原 platforms 保留作只读诊断。
    platform_aliases: dict[str, str] = field(default_factory=dict)
    raw_platforms: tuple[Platform, ...] = ()


def _freeze_edge_value(value):
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze_edge_value(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_edge_value(v) for v in value)
    return value


def canonicalize_map(md: MapData, cfg: NavigatorConfig | None = None) -> MapData:
    """保守合并被同一片更长表面完全覆盖的重复碎片，返回内存 canonical 地图（不改原 JSON）。

    只合并同时满足：
      * 候选宽度 <= 主平台一半，90% 以上 x 范围被主平台覆盖；
      * 候选全范围 129 个等距采样点上，平均高度差 <= 0.75*平台归属容差，且**最坏点**高度差
        <= 0.50*平台归属容差（防止两条独立近层只在尾端靠拢把平均值拉低，如东部岩山Ⅱ P5/P3）；
      * 两者之间没有任何实测换层证据（observed_jump / observed_traversal，任一方向）——有实测
        跳跃/下落/攀爬边的平台必然是不同平台，不能因几何接近被别名合并。
    多个候选主平台都满足时取平均高度差最小的；连通边端点同步别名映射、自环删除、完全重复边去重。
    """
    if md.platform_aliases:       # 已规范化
        return md
    c = cfg or NavigatorConfig()
    plats = tuple(md.platforms)
    aliases = {str(p.id): str(p.id) for p in plats}
    parent: dict[str, str] = {}
    tol = float(c.same_platform_y_tol_mm)
    mean_limit = tol * 0.75
    max_limit = tol * 0.50
    observed_pairs: set[frozenset[str]] = set()
    for (src, dst), edges in sorted((md.connectivity or {}).items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        if str(src) == str(dst):
            continue
        for edge in edges or ():
            if str(edge.get("evidence", "")) in ("observed_jump", "observed_traversal"):
                observed_pairs.add(frozenset((str(src), str(dst))))
    for p in plats:
        if p.width <= _EPS:
            continue
        candidates = []
        for q in plats:
            if q.id == p.id or q.width < p.width * 2.0 - _EPS:
                continue
            if frozenset((str(p.id), str(q.id))) in observed_pairs:
                continue                           # 有实测换层关系的两个原始平台绝不是同一表面的重复碎片
            overlap = max(0.0, min(p.x2, q.x2) - max(p.x1, q.x1))
            if overlap / p.width + _EPS < 0.90:
                continue
            diffs = []
            n = 128
            for i in range(n + 1):
                x = p.x1 + (p.x2 - p.x1) * i / n
                diffs.append(abs(float(p.y_at(x)) - float(q.y_at(x))))
            mean_diff = sum(diffs) / len(diffs)
            max_diff = max(diffs)
            if mean_diff <= mean_limit + _EPS and max_diff <= max_limit + _EPS:
                candidates.append((mean_diff, max_diff, -q.width, abs(float(q.y_at(p.center_x)) - float(p.y_at(p.center_x))), str(q.id), q))
        if candidates:
            candidates.sort(key=lambda t: t[:5])
            parent[str(p.id)] = str(candidates[0][5].id)
    for pid in list(aliases):
        seen = set()
        root = pid
        while root in parent and root not in seen:
            seen.add(root)
            root = parent[root]
        aliases[pid] = root
    canonical_ids = {str(p.id) for p in plats if aliases[str(p.id)] == str(p.id)}
    canonical = tuple(p for p in plats if str(p.id) in canonical_ids)
    ropes = tuple(replace(r, low_platform_id=aliases.get(str(r.low_platform_id), r.low_platform_id),
                          high_platform_id=aliases.get(str(r.high_platform_id), r.high_platform_id)) for r in md.ropes)
    conn = None
    if md.connectivity is not None:
        rebuilt: dict[tuple[str, str], list[dict]] = {}
        seen_edges: set[tuple] = set()
        for (src, dst), edges in md.connectivity.items():
            cs, cd = aliases.get(str(src), str(src)), aliases.get(str(dst), str(dst))
            if cs == cd or cs not in canonical_ids or cd not in canonical_ids:
                continue
            for edge in edges:
                norm = dict(edge)
                if norm.get("kind") in (CLIMB_UP, CLIMB_DOWN) and "rope_ids" in norm:
                    norm["rope_ids"] = tuple(norm["rope_ids"])
                sig = (cs, cd, _freeze_edge_value(norm))
                if sig in seen_edges:
                    continue
                seen_edges.add(sig)
                rebuilt.setdefault((cs, cd), []).append(norm)
        conn = {k: tuple(v) for k, v in rebuilt.items()}
    return MapData(canonical, ropes, conn, aliases, plats)


def load_map(path: str | Path | None) -> MapData:
    """读取 build_map 生成的平台/绳子/连通图 JSON。path 为 None 或文件不存在 -> 空地图。"""
    if path is None:
        return MapData()
    p = Path(path)
    if not p.is_file():
        return MapData()
    raw = json.loads(p.read_text(encoding="utf-8"))
    return canonicalize_map(map_data_from_document(raw, source=str(p)))


def map_data_from_document(raw, *, source: str = "<map>") -> MapData:
    """把 build_map 文档解析为内存对象；不推断、不补建连通图。缺 connectivity 字段时其值为 None。"""
    if isinstance(raw, list):
        raw_platforms, raw_ropes = raw, []
    elif isinstance(raw, dict):
        raw_platforms = raw.get("platforms", [])
        raw_ropes = raw.get("ropes", [])
    else:
        raise ValueError(f"地图 JSON 顶层必须是平台列表或含 platforms 的对象：{source}")
    if not isinstance(raw_platforms, list) or not isinstance(raw_ropes, list):
        raise ValueError(f"地图 JSON 的 platforms / ropes 必须是列表：{source}")
    platforms: list[Platform] = []
    seen: set[str] = set()
    for i, item in enumerate(raw_platforms):
        if not isinstance(item, dict):
            raise ValueError(f"platforms[{i}] 必须是对象")
        try:
            raw_points = item.get("points")
            points: tuple[tuple[float, float], ...] | None = None
            if raw_points is not None:
                if not isinstance(raw_points, (list, tuple)):
                    raise ValueError(f"platforms[{i}].points 必须是 [[x, y], ...] 列表")
                points = tuple((float(p[0]), float(p[1])) for p in raw_points) if all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in raw_points) else ()
            if "y" in item and item["y"] is not None:
                y_val = item["y"]
            elif points:
                # 只有折线的新格式：y 字段取区间中点处的线性插值作为兼容锚点
                xm = (float(item["x1"]) + float(item["x2"])) / 2.0
                k = 0
                while k + 1 < len(points) and points[k + 1][0] <= xm:
                    k += 1
                if k + 1 < len(points) and points[k + 1][0] > points[k][0]:
                    y_val = points[k][1] + (points[k + 1][1] - points[k][1]) * (xm - points[k][0]) / (points[k + 1][0] - points[k][0])
                else:
                    y_val = points[k][1]
            else:
                raise KeyError("y")
            pf = Platform(item["id"], item["x1"], item["x2"], y_val, points=points)
        except KeyError as exc:
            raise ValueError(f"platforms[{i}] 缺少字段 {exc}") from None
        except (TypeError, ValueError, IndexError) as exc:
            if isinstance(exc, ValueError) and str(exc).startswith(f"platforms[{i}]"):
                raise
            raise ValueError(f"platforms[{i}] 折线/坐标格式错误：{exc}") from None
        if pf.id in seen:
            raise ValueError(f"platform id 重复：{pf.id!r}")
        seen.add(pf.id)
        platforms.append(pf)
    ropes: list[Rope] = []
    rope_ids: set[str] = set()
    for i, item in enumerate(raw_ropes):
        if not isinstance(item, dict):
            raise ValueError(f"ropes[{i}] 必须是对象")
        try:
            extra = {k: item[k] for k in ("attach_top_y", "attach_bottom_y", "low_platform_id", "high_platform_id") if k in item}
            rp = Rope(item.get("id", f"rope_{i}"), item["x"], item["top_y"], item["bottom_y"], **extra)
        except KeyError as exc:
            raise ValueError(f"ropes[{i}] 缺少字段 {exc}") from None
        if rp.id in rope_ids:
            raise ValueError(f"rope id 重复：{rp.id!r}")
        rope_ids.add(rp.id)
        ropes.append(rp)
    conn = None
    raw_conn = raw.get("connectivity") if isinstance(raw, dict) else None
    if raw_conn is not None:
        if not isinstance(raw_conn, dict):
            raise ValueError(f"{source}: connectivity 必须是对象")
        if raw_conn.get("version") != CONNECTIVITY_VERSION:
            raise ValueError(f"{source}: 不支持的 connectivity.version={raw_conn.get('version')!r}，需要 {CONNECTIVITY_VERSION}")
        raw_edges = raw_conn.get("edges")
        if not isinstance(raw_edges, list):
            raise ValueError(f"{source}: connectivity.edges 必须是列表")
        indexed: dict[tuple[str, str], list[dict]] = {}
        platform_ids = set(seen)
        for i, edge in enumerate(raw_edges):
            where = f"{source}: connectivity.edges[{i}]"
            if not isinstance(edge, dict):
                raise ValueError(f"{where} 必须是对象")
            src, dst, kind = str(edge.get("from", "")), str(edge.get("to", "")), str(edge.get("kind", ""))
            if src not in platform_ids or dst not in platform_ids or src == dst:
                raise ValueError(f"{where} 平台端点无效：{src!r} -> {dst!r}")
            if kind == JUMP_UP:
                direction = str(edge.get("direction", ""))
                if direction not in (DIR_LEFT, DIR_RIGHT):
                    raise ValueError(f"{where} JUMP_UP direction 无效：{direction!r}")
                norm = {"kind": kind, "direction": direction, "takeoff_ranges": _parse_x_ranges(edge.get("takeoff_ranges"), where)}
            elif kind == DROP_DOWN:
                norm = {"kind": kind, "drop_ranges": _parse_x_ranges(edge.get("drop_ranges"), where)}
            elif kind in (CLIMB_UP, CLIMB_DOWN):
                ids = edge.get("rope_ids")
                if not isinstance(ids, list) or not ids or not all(isinstance(v, str) and v in rope_ids for v in ids):
                    raise ValueError(f"{where} {kind} rope_ids 必须是已存在的绳子 id 列表")
                norm = {"kind": kind, "rope_ids": tuple(ids)}
            else:
                raise ValueError(f"{where} 未知换层类型：{kind!r}")
            # 保留边来源(observed_jump/observed_traversal/inferred)：规划器据此优先实测边，不能在这里丢失。
            norm["evidence"] = str(edge.get("evidence") or "")
            indexed.setdefault((src, dst), []).append(norm)
        conn = {key: tuple(items) for key, items in indexed.items()}
    return MapData(tuple(platforms), tuple(ropes), conn)


def _parse_x_ranges(raw_ranges, where: str) -> tuple[tuple[float, float], ...]:
    if not isinstance(raw_ranges, (list, tuple)) or not raw_ranges:
        raise ValueError(f"{where} 的 x 区间列表不能为空")
    out = []
    for item in raw_ranges:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"{where} 的 x 区间必须是 [lo, hi]")
        try:
            lo, hi = float(item[0]), float(item[1])
        except (TypeError, ValueError):
            raise ValueError(f"{where} 的 x 区间端点必须是数") from None
        if isinstance(item[0], bool) or isinstance(item[1], bool) or not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(f"{where} 的 x 区间无效：[{lo}, {hi}]")
        out.append((lo, hi))
    return tuple(out)


def _monster_platform(platforms: Sequence[Platform], mx: float, my: float, cfg) -> Platform | None:
    """按世界脚底坐标(迷你地图 mm)归属平台：高度差 <= same_platform_y_tol_mm，x 在范围含 mm 余量内。"""
    margin = float(cfg.monster_platform_x_margin_mm)
    tol = float(cfg.same_platform_y_tol_mm)
    best = None
    best_key = None
    for p in platforms:
        dy = abs(p.y_at(float(mx)) - float(my))   # 坡面按怪的脚底 x 插值实际高度；平地退化为 p.y
        if dy > tol + _EPS or not (p.x1 - margin <= float(mx) <= p.x2 + margin):
            continue
        dx = 0.0 if p.contains_x(mx) else min(abs(float(mx) - p.x1), abs(float(mx) - p.x2))
        key = (dy, dx, p.id)
        if best_key is None or key < best_key:
            best_key, best = key, p
    return best


def resolve_rope_attachments(map_data: MapData, config: NavigatorConfig | None = None) -> dict[str, tuple[Platform, Platform] | None]:
    """每根绳的拓扑附着平台 (low, high)。
    优先采用 map.json 显式 low_platform_id/high_platform_id（悬空短绳仍连真实上下平台）；
    旧地图无显式 ID 时才按 attach_y(缺省 top_y/bottom_y) 在容差内上下各取最近平台。
    """
    cfg = config or NavigatorConfig()
    tol = float(cfg.rope_attach_tol_mm)
    margin = float(cfg.rope_attach_x_margin_mm)
    by_id = {p.id: p for p in map_data.platforms}

    def nearest(platforms: Sequence[Platform], x: float, y: float) -> Platform | None:
        best = None
        best_key = None
        for p in platforms:
            dy = abs(p.y_at(float(x)) - float(y))   # 旧地图无显式附着 ID 时，同样按绳 x 处的坡面高度匹配
            if dy > tol + _EPS or not p.contains_x(float(x), margin):
                continue
            key = (dy, p.id)
            if best_key is None or key < best_key:
                best_key, best = key, p
        return best

    result: dict[str, tuple[Platform, Platform] | None] = {}
    for rope in map_data.ropes:
        if rope.low_platform_id is not None or rope.high_platform_id is not None:
            low = by_id.get(rope.low_platform_id) if rope.low_platform_id is not None else None
            high = by_id.get(rope.high_platform_id) if rope.high_platform_id is not None else None
            result[rope.id] = (low, high) if low is not None and high is not None and low.id != high.id else None
            continue
        y_low = rope.attach_bottom_y if rope.attach_bottom_y is not None else rope.bottom_y
        y_high = rope.attach_top_y if rope.attach_top_y is not None else rope.top_y
        low = nearest(map_data.platforms, rope.x, y_low)
        high = nearest(map_data.platforms, rope.x, y_high)
        result[rope.id] = (low, high) if low is not None and high is not None and low.id != high.id else None
    return result
