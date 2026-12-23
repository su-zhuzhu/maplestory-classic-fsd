# -*- coding: utf-8 -*-
"""navigator.py —— 极简三状态闭环导航内核（纯逻辑；不抓屏、不加载 ONNX、不 import Win32、不发键）

生产路径只保留三个状态：
    FIGHT_ON_PLATFORM : 当前注意力框内、当前平台同层最近的怪 -> 持续靠近 / 进 D 射程出招。
    PATROL            : 当前框内先同层、后可达异层最近的怪 -> FIGHT 或一步 TRANSITION；
                        框内没有候选时扫当前平台：真实地图上只要该平台的左/右临界点在屏幕内出现过（本次扫描累计），
                        即算该侧扫到；左右都出现过就完成当前平台扫描，不再走到平台两端。完成后待机/去相邻平台。
    TRANSITION(target): JUMP_UP / DROP_DOWN / CLIMB_UP / CLIMB_DOWN 统一换层；只按物理闭环退出，没有 forced_* 兜底。

本模块只做决策并产出“要执行的按键动作”（NavCommand，内部是 humanlike_control.KeyTimeline）。
真正发送仍由 main.py 交给原样的 keyboard_executor；D 出招、命中归因、在线射程学习、名字牌锚点恢复也仍在 main.py。

坐标约定
--------
* 世界坐标：x 向右为正、y 向下为正；玩家位置用“脚底” (WorldPos.x, WorldPos.y)。
* 屏幕坐标：YOLO 的 monster / rope 框、名字牌锚点都是客户区像素。动作逻辑不读取小地图像素：
  只向 WorldPositionProvider.get_world_pos() 要 WorldPos；小地图黄点/未来 phaseCorrelate 都藏在提供器后面。
* 屏幕/世界换算：世界坐标 = 玩家世界脚底 + (检测屏幕坐标 - 玩家屏幕位置)。
* 可扩展局部注意力框：以名字牌锚点为中心，|cx-ax|<=rx 且 |cy-ay|<=ry 才进入当前档位候选；
  rx/ry=base_rx/base_ry * scale。当前默认固定单档大框 base_rx=1600/base_ry=900（全客户区可见怪都入选）；
  多档/full_screen 的扩大机制保留但默认不触发；锁定目标后仍复位档位。

地图 JSON（可选，data/platforms.json 或 --map 指定；不存在时退化为临时平台）：
    {"platforms": [{"id": "p1", "x1": 0, "x2": 600, "y": 500}, ...],
     "ropes":     [{"id": "r1", "x": 300, "top_y": 300, "bottom_y": 500}, ...]}
ropes 可省略；top_y/bottom_y 为视觉绳身范围。拓扑优先读显式 low_platform_id/high_platform_id（build_map 对悬空短绳保留真实接地平台）；
旧地图无显式 ID 时按 attach_y 或 top_y/bottom_y 上下各吸附最近平台（容差 NavigatorConfig.rope_attach_tol_mm，迷你地图单位）。
单位：平台/绳子/世界位置用迷你地图坐标(mm)；名字牌/YOLO/注意力框用屏幕 px；换算见 NavigatorConfig.px_per_mm_x/y。
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig, KeyTimeline, MotionComposer


# =============================================================================
# 1. 对外常量
# =============================================================================
FIGHT_ON_PLATFORM = "FIGHT_ON_PLATFORM"
PATROL = "PATROL"
TRANSITION = "TRANSITION"

JUMP_UP = "JUMP_UP"
DROP_DOWN = "DROP_DOWN"
CLIMB_UP = "CLIMB_UP"
CLIMB_DOWN = "CLIMB_DOWN"
CONNECTIVITY_VERSION = 1

TEMP_PLATFORM_ID = "__temp__"
FULL_SCREEN = "full_screen"
_EPS = 1e-9


# =============================================================================
# 2. 数据抽象：平台 / 粗绳 / 世界位置 / 观测 / 指令
# =============================================================================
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
    """地图里的绳子（世界坐标，竖直）。x 为绳心；top_y/bottom_y 是视觉绳身上下端；
    拓扑锚点 attach_top_y/attach_bottom_y 与 low/high_platform_id 可显式给出悬空绳所连的真实平台。"""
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


def load_map(path: str | Path | None) -> MapData:
    """读取 build_map 生成的平台/绳子/连通图 JSON。path 为 None 或文件不存在 -> 空地图。"""
    if path is None:
        return MapData()
    p = Path(path)
    if not p.is_file():
        return MapData()
    raw = json.loads(p.read_text(encoding="utf-8"))
    return map_data_from_document(raw, source=str(p))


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


# =============================================================================
# 3. build_map 专用：从最终平台折线/绳子拓扑静态生成有向连通图（离线产物，不参与实时决策）
# =============================================================================
def _true_x_intervals(lo: float, hi: float, predicate, samples: int = 800) -> tuple[tuple[float, float], ...]:
    if hi <= lo + _EPS:
        return ((lo, hi),) if predicate((lo + hi) / 2.0) else ()
    out: list[list[float]] = []
    cur: list[float] | None = None
    for i in range(samples + 1):
        x = lo + (hi - lo) * i / samples
        if predicate(x):
            if cur is None:
                cur = [x, x]
            else:
                cur[1] = x
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return tuple((a, b) for a, b in out)


def _static_jump_takeoff_ranges(src: Platform, dst: Platform, direction: str, cfg: NavigatorConfig) -> tuple[tuple[float, float], ...]:
    """在 src 上朝 direction 跳跃可上到更高的 dst 的起跳 x 区间（按两条实际坡面折线高度差）。"""
    px_x = float(cfg.px_per_mm_x)
    band_px = float(cfg.jump_band_max_px)
    jmax_mm = float(cfg.jump_max_height_px) / float(cfg.px_per_mm_y)
    if direction == DIR_RIGHT:
        def ok(x: float) -> bool:
            if (float(dst.x1) - x) * px_x > band_px + _EPS or not (float(dst.x2) > x + _EPS):
                return False
            dy = float(src.y_at(x)) - float(dst.y_at(x))
            return _EPS < dy <= jmax_mm + _EPS
    else:
        def ok(x: float) -> bool:
            if (x - float(dst.x2)) * px_x > band_px + _EPS or not (float(dst.x1) < x - _EPS):
                return False
            dy = float(src.y_at(x)) - float(dst.y_at(x))
            return _EPS < dy <= jmax_mm + _EPS
    return _true_x_intervals(float(src.x1), float(src.x2), ok)


def _static_drop_ranges(src: Platform, dst: Platform, platforms: Sequence[Platform]) -> tuple[tuple[float, float], ...]:
    """在 src/dst 的 x 重叠段内，dst 是 src 正下方最近一层可落脚面的下跳 x 区间；被中间层挡住的不算直达边。"""
    lo, hi = max(float(src.x1), float(dst.x1)), min(float(src.x2), float(dst.x2))
    if lo > hi + _EPS:
        return ()

    def ok(x: float) -> bool:
        sy, dy = float(src.y_at(x)), float(dst.y_at(x))
        if dy <= sy + _EPS:
            return False
        for other in platforms:
            if other.id == src.id or other.id == dst.id or not other.contains_x(x, _EPS):
                continue
            oy = float(other.y_at(x))
            if sy + _EPS < oy < dy - _EPS:
                return False
        return True

    return _true_x_intervals(lo, hi, ok)


def compute_platform_connectivity(map_data: MapData, config: NavigatorConfig | None = None) -> dict:
    """离线生成待写入 map.json 的 connectivity 文档。纯函数，只读最终平台/绳子和物理阈值。"""
    cfg = config or NavigatorConfig()
    platforms = tuple(map_data.platforms)
    ropes = tuple(map_data.ropes)
    rope_by_id = {r.id: r for r in ropes}
    attachments = resolve_rope_attachments(map_data, cfg)
    ropes_by_pair: dict[tuple[str, str, str], list[str]] = {}
    for rope in ropes:
        ends = attachments.get(rope.id)
        if ends is None:
            continue
        low, high = ends
        ropes_by_pair.setdefault((str(low.id), str(high.id), CLIMB_UP), []).append(str(rope.id))
        ropes_by_pair.setdefault((str(high.id), str(low.id), CLIMB_DOWN), []).append(str(rope.id))
    edges: list[dict] = []
    for src in platforms:
        for dst in platforms:
            if src.id == dst.id:
                continue
            for direction in (DIR_RIGHT, DIR_LEFT):
                ranges = _static_jump_takeoff_ranges(src, dst, direction, cfg)
                if ranges:
                    edges.append({"from": str(src.id), "to": str(dst.id), "kind": JUMP_UP, "direction": direction,
                                  "takeoff_ranges": [[round(a, 4), round(b, 4)] for a, b in ranges]})
            drops = _static_drop_ranges(src, dst, platforms)
            if drops:
                edges.append({"from": str(src.id), "to": str(dst.id), "kind": DROP_DOWN,
                              "drop_ranges": [[round(a, 4), round(b, 4)] for a, b in drops]})
            for kind in (CLIMB_UP, CLIMB_DOWN):
                rids = ropes_by_pair.get((str(src.id), str(dst.id), kind), [])
                if rids:
                    edges.append({"from": str(src.id), "to": str(dst.id), "kind": kind, "rope_ids": list(rids)})
    return {
        "version": CONNECTIVITY_VERSION,
        "params": {
            "jump_max_height_px": float(cfg.jump_max_height_px),
            "jump_band_max_px": float(cfg.jump_band_max_px),
            "px_per_mm_x": float(cfg.px_per_mm_x),
            "px_per_mm_y": float(cfg.px_per_mm_y),
        },
        "edges": edges,
    }


@dataclass(frozen=True)
class WorldPos:
    """玩家脚底的世界坐标。source 仅用于诊断（minimap_yellow_dot / screen_local / test 等）。"""
    x: float
    y: float
    source: str = ""

    def __post_init__(self) -> None:
        if not (math.isfinite(float(self.x)) and math.isfinite(float(self.y))):
            raise ValueError("WorldPos 必须是有限坐标")
        object.__setattr__(self, "x", float(self.x))
        object.__setattr__(self, "y", float(self.y))


class WorldPositionProvider:
    """全局坐标接口。动作逻辑只依赖 get_world_pos()；返回 None 表示本帧无全局位置。"""
    def get_world_pos(self, frame, now: float) -> WorldPos | None:  # pragma: no cover - 接口
        raise NotImplementedError


def locate_minimap_roi(frame) -> tuple[int, int, int, int] | None:
    """定位本帧小地图的可绘制内框 -> (left, top, width, height)，失败返回 None。

    地图不同，小地图内框的宽高也不同，不能固定裁一块。面板本身是像素风白边：内框上方一条纯白横边，
    右端依次是 3 列纯白内边、#557799 蓝灰分隔列、1 列纯白外边；右边框的纯白竖线从顶边一直延续到内框底部。
    用这些连续边框同时量出右边和底边，不依赖地图内部的底色/地形（各图内容不同）。
    """
    import numpy as np

    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    arr = arr[..., :3]
    h, w = arr.shape[:2]
    if h < 80 or w < 80:
        return None
    white_min = 245
    separator = np.array((153, 119, 85), dtype=np.int16)   # BGR #557799
    # 客户区抓帧的面板顶边在 y=71；也允许带窗口标题栏的截图（整体下移）。
    for y in range(min(h - 40, 256)):
        row = arr[y]
        pure = np.all(row >= white_min, axis=1)
        if int(pure.sum()) < 29:
            continue
        padded = np.zeros(w + 2, dtype=np.int8)
        padded[1:-1] = pure
        edges = np.diff(padded)
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1) - 1
        row_i = None
        for a, b in zip(starts.tolist(), ends.tolist()):
            width = b - a - 5                               # 去掉左右各 3 列内白边
            if width < 24 or a < 2 or b + 2 >= w:
                continue
            if not np.all(row[a - 2] >= white_min) or not np.all(row[b + 2] >= white_min):
                continue
            if row_i is None:
                row_i = row.astype(np.int16)
            if not np.all(np.abs(row_i[a - 1] - separator) <= 24):
                continue
            if not np.all(np.abs(row_i[b + 1] - separator) <= 24):
                continue
            left, x_right = a + 3, b - 2
            col = arr[y:, x_right]
            not_white = np.flatnonzero(~np.all(col >= white_min, axis=1))
            if not len(not_white):
                continue
            height = int(not_white[0]) - 3                 # 顶白边 + 内框 + 底部 2 行纯白边
            top = y + 1
            bottom = top + height
            if height < 24 or bottom + 1 >= h or x_right + 4 >= w:
                continue
            # 右边框、下边框、左边框必须连续闭合；右外侧蓝灰线 + 纯白线也要贯穿内框高度。
            if not np.all(arr[top:bottom + 2, x_right:x_right + 3] >= white_min):
                continue
            if not np.all(arr[bottom:bottom + 2, left:x_right + 3] >= white_min):
                continue
            if not np.all(arr[top:bottom, left - 3:left] >= white_min):
                continue
            blue = arr[top:bottom, x_right + 3].astype(np.int16)
            if float(np.mean(np.all(np.abs(blue - separator) <= 24, axis=1))) < 0.9:
                continue
            outer = arr[top:bottom, x_right + 4]
            if float(np.mean(np.all(outer >= white_min, axis=1))) < 0.9:
                continue
            return int(left), int(top), int(width), int(height)
    return None


@dataclass(frozen=True)
class MinimapCalibration:
    """小地图黄点 -> 世界坐标的标定（全部是提供器内部像素/标定参数，不进入动作逻辑）。

    默认 auto_roi=True：每帧用 locate_minimap_roi 量出当前小地图内框；只有找不到面板时才退回 roi。
    roi 是旧版/assets/full.png 的 1366x768 客户区小地图内框，兼容无面板的合成帧或手动关闭自动定位。
    HSV 用放宽的黄色候选范围兼容抗锯齿/染色；是否玩家点由 MinimapYellowDotProvider 的面积/圆度/颜色质量评分
    与时间连续性决定，而不是"亮黄最大块"。默认 scale=1、origin=0 时 WorldPos 即黄点在客户区的像素坐标。
    """
    roi: tuple[int, int, int, int] = (6, 72, 144, 110)   # 仅 auto_roi=False 或无面板时的后备框
    hue_min: int = 17
    hue_max: int = 40
    sat_min: int = 120
    val_min: int = 150
    min_area_px: int = 2
    # 高置信亮黄核心：真实玩家点抗锯齿后核心仍是高饱和亮黄(H≈28~35,S≈200+,V≈230+)；橙色干草/装饰多停在 S≈160~180,V≈180~200
    core_hue_min: int = 28
    core_hue_max: int = 35
    core_sat_min: int = 190
    core_val_min: int = 215
    core_min_pixels: int = 3
    origin_px: tuple[float, float] = (0.0, 0.0)
    world_origin: tuple[float, float] = (0.0, 0.0)
    scale_x: float = 1.0
    scale_y: float = 1.0
    auto_roi: bool = True                               # 每帧按小地图边框量内框；关闭后只用上面的 roi


class MinimapYellowDotProvider(WorldPositionProvider):
    """小地图黄色玩家点检测：本帧定位内框 -> 候选生成(放宽HSV) -> 面积/形状/颜色质量评分 -> 静态装饰过滤 -> 最大跳转门控 -> 时间连续性择优。

    detect_dot 返回本帧认可的客户区黄点中心；返回 None 时 last_status 标记 occluded_no_candidate / occluded_jump，
    last_debug 保存当帧内框、来源、候选与打分（record_map --debug 可逐帧打印）。get_world_pos 在短暂无认可点时沿用上一点
    （source=minimap_yellow_dot_hold）至 hold_last_sec，绝不吸附远处其他黄色装饰。
    """

    def __init__(self, calibration: MinimapCalibration | None = None, *, hold_last_sec: float = 0.30) -> None:
        self.calibration = calibration or MinimapCalibration()
        self.hold_last_sec = float(hold_last_sec)
        # ---- 面积/形状优先的评分参数 ----
        self.area_reference_px = 20.0
        self.area_hard_min_px = 6.0
        self.area_hard_max_px = 45.0
        self.hard_area_factor = 0.05          # <6 或 >45：质量乘0.05（重扣）
        self.min_quality = 0.35
        self.fill_ideal = 0.68
        # ---- 时间连续性与遮挡保护 ----
        self.max_jump_base_px = 4.0
        self.max_jump_speed_px_per_sec = 30.0
        self.max_jump_gate_px = 25.0
        self.default_dt_sec = 0.04
        self.continuity_weight = 0.45
        # ---- 静态装饰：仅 按住方向移动键 且 锚点累计位移 > 阈值 时生效 ----
        self.anchor_move_threshold_px = 30.0
        self.static_position_tol_px = 0.60
        self.static_match_tol_px = 1.00
        self.static_min_observations = 3
        self._last_pos: WorldPos | None = None
        self._last_at: float | None = None
        self._last_dot: tuple[float, float] | None = None
        self._last_dot_at: float | None = None
        self._frame_seq = 0
        self._move_accum_px = 0.0
        self._move_prev_anchor: tuple[float, float] | None = None
        self._move_tracks: list[dict] = []
        self.last_status = "init"
        self.last_debug: dict = {}

    # ------------------------------------------------------------------ 候选块与质量评分
    def _yellow_blobs(self, frame, roi: tuple[int, int, int, int] | None = None) -> list[dict]:
        import cv2
        import numpy as np

        cal = self.calibration
        h, w = frame.shape[:2]
        rx, ry, rw, rh = (int(v) for v in (roi if roi is not None else cal.roi))
        left, top = max(0, rx), max(0, ry)
        right, bottom = min(w, rx + rw), min(h, ry + rh)
        if right - left < 1 or bottom - top < 1:
            return []
        crop = np.ascontiguousarray(frame[top:bottom, left:right, :3])
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (int(cal.hue_min), int(cal.sat_min), int(cal.val_min)), (int(cal.hue_max), 255, 255))
        core_mask = cv2.inRange(hsv, (int(cal.core_hue_min), int(cal.core_sat_min), int(cal.core_val_min)),
                                (int(cal.core_hue_max), 255, 255))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out: list[dict] = []
        for i in range(1, count):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < float(cal.min_area_px):
                continue
            # 放宽HSV块可能与橙色干草/地形粘连成一大块；若内部有高置信亮黄核心，用核心像素重塑几何，抗粘连。
            sel = labels == i
            cys, cxs = np.nonzero(sel & (core_mask > 0))
            if len(cxs) >= int(cal.core_min_pixels):
                area = float(len(cxs))
                bw, bh = float(cxs.max() - cxs.min() + 1), float(cys.max() - cys.min() + 1)
                cx, cy = float(left + cxs.mean()), float(top + cys.mean())
                mean_h, mean_s, mean_v = (float(v) for v in hsv[cys, cxs].mean(axis=0))
                source = "core"
            else:
                bw, bh = float(stats[i, cv2.CC_STAT_WIDTH]), float(stats[i, cv2.CC_STAT_HEIGHT])
                cx, cy = float(left + centroids[i][0]), float(top + centroids[i][1])
                pix = hsv[sel]
                mean_h, mean_s, mean_v = (float(v) for v in pix.mean(axis=0)) if len(pix) else (0.0, 0.0, 0.0)
                source = "relaxed"
            # 1) 面积：参考约20px；偏离越多扣越多，<6 或 >45 重扣
            hard_area = area < self.area_hard_min_px or area > self.area_hard_max_px
            area_score = math.exp(-0.5 * ((area - self.area_reference_px) / (0.6 * self.area_reference_px)) ** 2)
            if hard_area:
                area_score *= self.hard_area_factor
            # 2) 形状：近圆（长宽比近1、填充率近圆点）优先于单纯亮黄
            aspect = min(bw, bh) / max(bw, bh) if max(bw, bh) > 0 else 0.0
            fill = area / max(bw * bh, 1.0)
            fill_score = math.exp(-0.5 * ((fill - self.fill_ideal) / 0.28) ** 2)
            shape_score = 0.55 * aspect + 0.45 * fill_score
            # 3) 颜色：仅在放宽范围(120..255, 150..255)内归一；权重仍小于面积+形状(0.70 > 0.30)
            sat_score = max(0.0, min(1.0, (mean_s - float(cal.sat_min)) / max(1.0, 255.0 - float(cal.sat_min))))
            val_score = max(0.0, min(1.0, (mean_v - float(cal.val_min)) / max(1.0, 255.0 - float(cal.val_min))))
            hue_score = max(0.0, 1.0 - abs(mean_h - 30.5) / 13.0)
            quality = 0.40 * area_score + 0.30 * shape_score + 0.12 * sat_score + 0.08 * val_score + 0.10 * hue_score
            if hard_area:
                quality *= self.hard_area_factor
            out.append({"x": cx, "y": cy, "area": area, "w": bw, "h": bh, "fill": fill, "hue": mean_h, "sat": mean_s,
                        "val": mean_v, "area_score": area_score, "shape_score": shape_score, "quality": quality,
                        "source": source, "relaxed_area": float(stats[i, cv2.CC_STAT_AREA])})
        return out

    # ------------------------------------------------------------------ 静态装饰跟踪（严格触发）
    def _update_static_tracks(self, blobs: list[dict], ax, ay, held_keys) -> list[tuple[float, float]]:
        self._frame_seq += 1
        try:
            held = {str(k).strip().lower() for k in (held_keys or ())}
        except TypeError:
            held = {str(held_keys).lower()}
        directional = bool(held & {"left", "right", "up", "down"})
        try:
            anchor_ok = ax is not None and ay is not None and math.isfinite(float(ax)) and math.isfinite(float(ay))
        except (TypeError, ValueError):
            anchor_ok = False
        if not directional or not anchor_ok:
            self._move_accum_px = 0.0
            self._move_prev_anchor = None
            self._move_tracks = []
            return []
        anchor = (float(ax), float(ay))
        if self._move_prev_anchor is None:
            self._move_accum_px = 0.0
        else:
            self._move_accum_px += math.hypot(anchor[0] - self._move_prev_anchor[0], anchor[1] - self._move_prev_anchor[1])
        self._move_prev_anchor = anchor
        tol = self.static_match_tol_px
        used: set[int] = set()
        for b in blobs:
            best_i, best_d = None, None
            for ti, tr in enumerate(self._move_tracks):
                if ti in used:
                    continue
                d = math.hypot(b["x"] - tr["x"], b["y"] - tr["y"])
                if d <= tol and (best_d is None or d < best_d):
                    best_i, best_d = ti, d
            if best_i is None:
                self._move_tracks.append({"x": b["x"], "y": b["y"], "minx": b["x"], "maxx": b["x"], "miny": b["y"],
                                          "maxy": b["y"], "first_accum": self._move_accum_px, "seen": 1, "miss": 0,
                                          "flagged": False})
                used.add(len(self._move_tracks) - 1)
            else:
                tr = self._move_tracks[best_i]
                tr.update({"x": b["x"], "y": b["y"], "minx": min(tr["minx"], b["x"]), "maxx": max(tr["maxx"], b["x"]),
                           "miny": min(tr["miny"], b["y"]), "maxy": max(tr["maxy"], b["y"]), "seen": tr["seen"] + 1, "miss": 0})
                used.add(best_i)
        for ti, tr in enumerate(self._move_tracks):
            if ti not in used:
                tr["miss"] += 1
        self._move_tracks = [tr for tr in self._move_tracks if tr["miss"] <= 2]
        if self._move_accum_px > self.anchor_move_threshold_px + _EPS:
            for tr in self._move_tracks:
                if (not tr["flagged"] and tr["first_accum"] <= 1e-6 and tr["seen"] >= self.static_min_observations
                        and tr["miss"] == 0 and (tr["maxx"] - tr["minx"]) <= self.static_position_tol_px + _EPS
                        and (tr["maxy"] - tr["miny"]) <= self.static_position_tol_px + _EPS):
                    tr["flagged"] = True
        return [((tr["minx"] + tr["maxx"]) / 2.0, (tr["miny"] + tr["maxy"]) / 2.0) for tr in self._move_tracks if tr["flagged"]]

    # ------------------------------------------------------------------ 检测主入口
    def detect_dot(self, frame, *, ax=None, ay=None, held_keys=(), now: float | None = None) -> tuple[float, float] | None:
        debug: dict = {"status": "", "chosen": None, "anchor_path_px": 0.0, "candidates": [],
                       "roi": None, "roi_source": "invalid_frame"}
        self.last_debug = debug
        if frame is None or getattr(frame, "ndim", 0) < 2:
            self.last_status = debug["status"] = "rejected_invalid_frame"
            return None
        detected = locate_minimap_roi(frame) if self.calibration.auto_roi else None
        if detected is not None:
            roi, debug["roi_source"] = detected, "minimap_frame"
        else:
            roi, debug["roi_source"] = tuple(int(v) for v in self.calibration.roi), "configured_fallback"
        debug["roi"] = roi
        blobs = self._yellow_blobs(frame, roi=roi)
        flagged = self._update_static_tracks(blobs, ax, ay, held_keys)
        debug["anchor_path_px"] = self._move_accum_px
        # 之前若误跟了某个静态装饰，一旦它被确认拉黑，清掉旧轨迹和世界保持点，重新捕获真正玩家点。
        if self._last_dot is not None and any(math.hypot(self._last_dot[0] - fx, self._last_dot[1] - fy) <= self.static_match_tol_px for fx, fy in flagged):
            self._last_dot = None
            self._last_dot_at = None
            self._last_pos = None
            self._last_at = None
        prev = self._last_dot
        if prev is not None and now is not None and self._last_dot_at is not None:
            dt = max(0.0, float(now) - self._last_dot_at)
        else:
            dt = self.default_dt_sec if prev is not None else 0.0
        gate = min(self.max_jump_gate_px, self.max_jump_base_px + self.max_jump_speed_px_per_sec * dt)
        best, best_score = None, -1.0
        for b in blobs:
            is_static = any(math.hypot(b["x"] - fx, b["y"] - fy) <= self.static_match_tol_px for fx, fy in flagged)
            dist = None if prev is None else math.hypot(b["x"] - prev[0], b["y"] - prev[1])
            quality = b["quality"]
            cont = 0.0
            if prev is not None and dist is not None:
                cont = max(0.0, 1.0 - dist / gate) if gate > 0 else 0.0
            score = quality + self.continuity_weight * cont
            b.update({"static": is_static, "dist": dist, "quality": quality, "score": score})
            if b["area"] >= 3 or quality >= self.min_quality:
                debug["candidates"].append({"x": round(b["x"], 2), "y": round(b["y"], 2), "area": int(b["area"]), "w": int(b["w"]),
                                            "h": int(b["h"]), "hsv": (round(b["hue"], 1), round(b["sat"], 1), round(b["val"], 1)),
                                            "quality": round(quality, 3), "score": round(score, 3), "static": is_static,
                                            "dist": None if dist is None else round(dist, 2), "source": b["source"]})
            if is_static or quality < self.min_quality:
                continue
            if prev is not None and dist is not None and dist > gate + _EPS:
                continue
            if score > best_score:
                best, best_score = b, score
        debug["gate_px"] = round(gate, 2)
        if best is None:
            reason = "occluded_jump" if (prev is not None and any(not c["static"] and c["quality"] >= self.min_quality for c in debug["candidates"])) else "occluded_no_candidate"
            self.last_status = debug["status"] = reason
            return None
        self._last_dot = (best["x"], best["y"])
        self._last_dot_at = None if now is None else float(now)
        debug["chosen"] = (round(best["x"], 2), round(best["y"], 2))
        self.last_status = debug["status"] = "accepted"
        return self._last_dot

    def format_debug(self) -> str:
        d = self.last_debug or {}
        parts = []
        for c in d.get("candidates", []):
            parts.append(f"({c['x']},{c['y']} A{c['area']} {c['w']}x{c['h']} HSV{c['hsv']} q{c['quality']} s{c['score']}"
                         f"{' static' if c['static'] else ''}{' d'+str(c['dist']) if c['dist'] is not None else ''})")
        return (f"[dot] status={d.get('status')} chosen={d.get('chosen')} roi={d.get('roi')}({d.get('roi_source')}) "
                f"anchor_move={d.get('anchor_path_px', 0.0):.1f}px gate={d.get('gate_px')} cands=[{' '.join(parts)}]")

    def get_world_pos(self, frame, now: float, *, anchor=None, held_keys=()) -> WorldPos | None:
        now = float(now)
        ax = ay = None
        if anchor is not None:
            try:
                ax, ay = float(anchor[0]), float(anchor[1])
            except (TypeError, ValueError, IndexError):
                ax = ay = None
        dot = self.detect_dot(frame, ax=ax, ay=ay, held_keys=held_keys, now=now)
        if dot is not None:
            cal = self.calibration
            wx = float(cal.world_origin[0]) + (dot[0] - float(cal.origin_px[0])) * float(cal.scale_x)
            wy = float(cal.world_origin[1]) + (dot[1] - float(cal.origin_px[1])) * float(cal.scale_y)
            if math.isfinite(wx) and math.isfinite(wy):
                pos = WorldPos(wx, wy, "minimap_yellow_dot")
                self._last_pos, self._last_at = pos, now
                return pos
        if self._last_pos is not None and self._last_at is not None and now - self._last_at <= self.hold_last_sec + _EPS:
            return WorldPos(self._last_pos.x, self._last_pos.y, "minimap_yellow_dot_hold")
        return None


@dataclass(frozen=True)
class Observation:
    """main 每帧喂给 Navigator 的只读观测。active_token 是执行器当前真正在播放的导航动作 token（无则 None）。"""
    now: float
    anchor: tuple[float, float] | None = None
    world: WorldPos | None = None
    monsters: Sequence[Any] = ()
    ropes: Sequence[Any] = ()
    active_token: int | None = None
    viewport_width: float = 1366.0


@dataclass(frozen=True)
class FightIntent:
    """FIGHT_ON_PLATFORM 内的战斗意图；runtime 据此排 D 技能或确认正在持续靠近。"""
    action: str                    # attack / approach
    target_id: int
    direction: str
    dx: float                      # 怪框中心x - 锚点x（带符号）
    dy: float                      # 怪框中心y - 锚点y（带符号，喂学习器同旧口径）
    abs_dx: float
    exploratory: bool = False
    probe: bool = False
    attack_reason: str = ""
    reason: str = ""


@dataclass(frozen=True)
class _TargetCandidate:
    track: Any
    track_id: int
    dx: float                              # 怪框中心 - 锚点（选最近用 abs(dx)，并列小 ID）
    route_type: str                        # same_platform / jump / drop / <rope_id>
    target_platform: Platform | None = None
    transition_kind: str | None = None
    rope: Rope | None = None


_TARGET_HOLD = object()   # _choose_target：已锁怪短暂漏检，宽限内保留锁但本帧不出招/不移动


@dataclass(frozen=True)
class NavCommand:
    """一次按键动作。timeline 的偏移相对动作启动时刻；continuous=True 由 Navigator 闭环请求释放。"""
    token: int
    kind: str
    keys: tuple[str, ...]
    timeline: KeyTimeline
    continuous: bool = True


@dataclass(frozen=True)
class NavStep:
    state: str
    phase: str
    command: NavCommand | None = None
    release: bool = False
    fight: FightIntent | None = None
    events: tuple[str, ...] = ()
    transition_kind: str | None = None
    target_platform_id: str | None = None


@dataclass(frozen=True)
class NavigatorConfig:
    """全部可调参数集中一处。除 40/75/35~85/5~10/15~30/80/0.3/2/1.2/0.08/0.4/0.8/0.35/0.15~0.55/10~15 外，
    其余小窗口（稳定判定、吸附容差等）是离线起点，均未实机标定，实机可按日志只调这里。"""
    # ---- 实测单位换算：1 迷你地图坐标单位 = 多少屏幕像素（data/recordings/射手训练场1.jsonl）----
    # x: 相机不跟滚的 ax←→mx 行走段 OLS 斜率中位数；y: 原地跳起跳→最高点 ay/my 位移比中位数。
    px_per_mm_x: float = 15.73
    px_per_mm_y: float = 14.08
    # ---- 局部注意力框（屏幕 px）：当前固定单档大框，1600x900 半幅覆盖整个 1366x768 客户区 ----
    base_rx: float = 1600.0
    base_ry: float = 900.0
    bubble_scales: tuple[float | str, ...] = (1.0,)
    # ---- 同层确认（屏幕 px，怪框底边 vs 名字牌锚点脚底）/ 平台归属（迷你地图 mm）----
    same_layer_y_tol_px: float = 40.0
    same_platform_y_tol_mm: float = 2.84
    feet_offset_y_px: float = 22.0
    confirm_hits: int = 4
    confirm_age_sec: float = 0.20
    target_lock_grace_sec: float = 0.30     # 已锁定怪短暂漏检/仅预测帧时保留锁的宽限；期间不出招不重选，超时才 TARGET_LOST
    provisional_range_px: float = 120.0
    attack_skill_name: str = "skill_d"
    # ---- PATROL ----
    platform_cooldown_min_sec: float = 5.0
    platform_cooldown_max_sec: float = 10.0
    idle_wake_min_sec: float = 0.0   # 已取消原地等待：保留字段仅兼容旧配置，实际始终立即选邻台
    idle_wake_max_sec: float = 0.0
    # ---- PATROL IDLE 邻台选择：来源记忆 / 重访惩罚 / 未探索优先（只影响 _pick_idle_destination）----
    idle_revisit_cooldown_sec: float = 25.0   # 刚离开的平台在 PATROL 待机选邻台时的额外禁选冷却（从出发时刻算；0=关闭硬禁选）
    idle_revisit_penalty_mm: float = 30.0     # 刚来自的平台（_came_from）在硬冷却已过后仍追加的距离惩罚（迷你地图 mm；0=只按距离）
    idle_prefer_unvisited: bool = True        # True=待机选邻台时所有未到过的可达平台都优先于已到过的平台
    # ---- 换层失败学习：实际落在别的平台后，暂时封锁该有向路线（只在本次 Navigator 实例内记忆）----
    failed_transition_cooldown_sec: float = 180.0  # JUMP_UP/DROP_DOWN/绳上跳离落错平台后，source->target 该路线冷却秒数；0=不记忆
    jump_retry_count: int = 2                     # JUMP_UP 落地失败后，基于实际落点对同一目标再尝试的次数（默认再2次=最多3次尝试）
    jump_reverse_pause_sec: float = 0.10          # 沿平台走到起跳区后需反向起跳（如向左助跑位移后向右跳）时先松方向消惯性再起跳的短停秒数
    platform_end_tol_mm: float = 0.38        # 绑台/平台端点的基础容差（迷你地图 mm）；约为原 6px 意图按 px_per_mm_x 换算
    platform_end_tol_ratio: float = 0.25     # 到端容差/扫描安全内缩都不超过平台宽度的25%（小地图窄平台不能直接判成单点待机）
    patrol_scan_edge_safety_mm: float = 5.0  # PATROL 扫描判定“到端”时离真实坡边的内缩安全距离(mm≈79px)：提前松方向，防惯性/控制延迟冲下平台边
    scan_stall_sec: float = 0.80              # 扫描按住方向却连续这么久没有 >=0.13mm 前进 -> 该端视作到头/被挡
    scan_stall_min_progress_mm: float = 0.13 # 迷你地图 x(mm)；原屏幕 2px / px_per_mm_x
    patrol_viewport_edge_px: float = 420.0    # 屏幕锚点 ax(px)：到达外侧边缘带说明横版卷轴已到尽头
    monster_platform_x_margin_mm: float = 1.53  # 怪归属平台的 x 边缘余量(minimap mm)；原屏幕 24px / px_per_mm_x
    # ---- 平台几何 / 换层可达 ----
    jump_max_height_px: float = 75.0          # 屏幕物理像素；比较前除以 px_per_mm_y 换成 mm
    jump_band_min_px: float = 35.0            # 屏幕物理像素
    jump_band_max_px: float = 85.0            # 屏幕物理像素；平台 x 距离先 *px_per_mm_x 换 px 再比较
    rope_attach_tol_mm: float = 6.0           # 绳端点与平台 y 的迷你地图单位容差；上下各只取最近平台
    rope_attach_x_margin_mm: float = 1.53     # 绳 x 落在平台范围内的余量(minimap mm)；原屏幕 24px 换算
    platform_land_y_tol_mm: float = 1.70      # 落地/绑台世界 y 容差(minimap mm)；原屏幕 24px / px_per_mm_y
    platform_land_x_margin_mm: float = 1.53   # 落地世界 x 余量(minimap mm)；原屏幕 24px / px_per_mm_x
    # ---- 落地 y 稳定判定（JUMP_UP / DROP_DOWN / 下绳跳离 / 到顶后横移）----
    land_stable_tol_px: float = 2.5
    land_stable_sec: float = 0.12
    land_min_air_sec: float = 0.30
    # ---- DROP_DOWN ----
    drop_point_tol_mm: float = 0.38           # 下跳定位世界 x 容差(minimap mm)；原屏幕 6px / px_per_mm_x
    drop_release_pause_sec: float = 0.06
    drop_total_sec: float = 0.38
    drop_pre_sec: float = 0.06
    # ---- CLIMB_UP / CLIMB_DOWN 粗->细对齐 ----
    rope_coarse_run_px: float = 80.0
    rope_stuck_sec: float = 0.30
    rope_stuck_min_move_px: float = 2.0
    rope_release_pause_sec: float = 0.08
    rope_tol_min_px: float = 8.0             # 软 tol=max(min_px, 绳宽*ratio)：行进中据此预测滑行并提前松键
    rope_tol_width_ratio: float = 0.35
    rope_tol_hard_factor: float = 1.2         # 停稳后的最终硬带=软tol*该系数；带内可抓绳，带外严禁Up+Jump并冷却绳
    rope_coast_lead_sec: float = 0.10          # 估计松键后惯性滑行：vx * lead；未标定起点
    rope_velocity_window_sec: float = 0.20
    rope_velocity_min_span_sec: float = 0.04
    rope_stop_window_sec: float = 0.06
    rope_stop_disp_px: float = 1.0
    rope_settle_timeout_sec: float = 0.45
    rope_visual_timeout_sec: float = 0.80
    # ---- 抓绳闭环 ----
    rope_cooldown_min_sec: float = 10.0
    rope_cooldown_max_sec: float = 15.0
    rope_grab_retries: int = 1
    rope_grab_leave_px: float = 2.0
    rope_grab_fallback_tol_px: float = 2.0
    rope_grab_near_tol_px: float = 4.0
    rope_grab_still_fail_sec: float = 0.40
    rope_top_min_elapsed_sec: float = 0.80
    rope_top_no_improve_sec: float = 0.35
    rope_top_min_rise_px: float = 6.0
    rope_top_progress_eps_px: float = 0.25
    # ---- 下绳 ----
    climb_down_leave_px: float = 2.5
    climb_down_slide_min_sec: float = 0.15
    climb_down_slide_max_sec: float = 0.55
    climb_down_target_tol_mm: float = 0.85    # 下绳接近目标高度的世界 y 容差(mm)；原屏幕 12px / px_per_mm_y
    climb_down_grab_timeout_sec: float = 0.60
    # ---- 持续按键时间线安全上限（不是退出条件；退出永远由上面的物理闭环决定）----
    hold_max_sec: float = 60.0

    def __post_init__(self) -> None:
        for name in ("px_per_mm_x", "px_per_mm_y", "base_rx", "base_ry", "same_layer_y_tol_px", "same_platform_y_tol_mm",
                     "confirm_age_sec", "target_lock_grace_sec", "provisional_range_px", "platform_end_tol_mm", "platform_end_tol_ratio",
                     "scan_stall_sec", "scan_stall_min_progress_mm", "patrol_viewport_edge_px", "jump_max_height_px",
                     "jump_band_min_px", "jump_band_max_px", "rope_attach_tol_mm", "rope_attach_x_margin_mm",
                     "platform_land_y_tol_mm", "platform_land_x_margin_mm", "land_stable_tol_px", "land_stable_sec",
                     "land_min_air_sec", "drop_point_tol_mm", "drop_total_sec", "drop_pre_sec", "rope_coarse_run_px", "rope_stuck_sec",
                     "rope_stuck_min_move_px", "rope_release_pause_sec", "rope_tol_min_px", "rope_tol_width_ratio",
                     "rope_tol_hard_factor", "rope_coast_lead_sec", "rope_velocity_window_sec",
                     "rope_velocity_min_span_sec", "rope_stop_window_sec", "rope_stop_disp_px",
                     "rope_settle_timeout_sec", "rope_visual_timeout_sec", "rope_cooldown_min_sec",
                     "rope_cooldown_max_sec", "rope_grab_leave_px", "rope_grab_fallback_tol_px",
                     "rope_grab_near_tol_px", "rope_grab_still_fail_sec", "rope_top_min_elapsed_sec",
                     "rope_top_no_improve_sec", "rope_top_min_rise_px", "rope_top_progress_eps_px",
                     "climb_down_leave_px", "climb_down_slide_min_sec", "climb_down_slide_max_sec",
                     "climb_down_target_tol_mm", "climb_down_grab_timeout_sec", "hold_max_sec",
                     "idle_revisit_cooldown_sec", "idle_revisit_penalty_mm", "failed_transition_cooldown_sec",
                     "patrol_scan_edge_safety_mm", "jump_reverse_pause_sec"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"NavigatorConfig.{name} 必须是非负有限数，实际 {value!r}")
        if float(self.hold_max_sec) <= 0.0 or float(self.drop_total_sec) <= 0.0:
            raise ValueError("hold_max_sec / drop_total_sec 必须 > 0")
        if float(self.base_rx) <= 0.0 or float(self.base_ry) <= 0.0:
            raise ValueError("base_rx / base_ry 必须 > 0")
        if float(self.px_per_mm_x) <= 0.0 or float(self.px_per_mm_y) <= 0.0:
            raise ValueError("px_per_mm_x / px_per_mm_y 必须 > 0")
        scales = tuple(self.bubble_scales)
        if not scales:
            raise ValueError("bubble_scales 不能为空")
        for scale in scales:
            if scale == FULL_SCREEN:
                continue
            try:
                value = float(scale)
            except (TypeError, ValueError):
                raise ValueError(f"bubble_scales 档位无效：{scale!r}") from None
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"bubble_scales 档位必须是正有限数或 {FULL_SCREEN!r}，实际 {scale!r}")
        object.__setattr__(self, "bubble_scales", scales)
        if float(self.jump_band_max_px) < float(self.jump_band_min_px):
            raise ValueError("jump_band_max_px 必须 >= jump_band_min_px")
        if int(self.confirm_hits) < 1 or isinstance(self.confirm_hits, bool):
            raise ValueError("confirm_hits 必须是 >=1 的整数")
        if int(self.rope_grab_retries) < 0:
            raise ValueError("rope_grab_retries 必须 >=0")
        if isinstance(self.jump_retry_count, bool) or int(self.jump_retry_count) < 0:
            raise ValueError("jump_retry_count 必须是 >=0 的整数")
        if float(self.platform_cooldown_max_sec) < float(self.platform_cooldown_min_sec):
            raise ValueError("platform_cooldown_max_sec 必须 >= min")
        if float(self.idle_wake_max_sec) < float(self.idle_wake_min_sec) or float(self.idle_wake_min_sec) < 0.0:
            raise ValueError("idle_wake 范围无效")
        if float(self.rope_cooldown_max_sec) < float(self.rope_cooldown_min_sec) or float(self.rope_cooldown_min_sec) <= 0.0:
            raise ValueError("rope_cooldown 范围无效")
        if float(self.climb_down_slide_max_sec) < float(self.climb_down_slide_min_sec):
            raise ValueError("climb_down_slide 范围无效")


# =============================================================================
# 3. Navigator：唯一的三状态闭环内核
# =============================================================================
class Navigator:
    """喂入 Observation，取出 NavStep。所有状态迁移都在这里；main 只是搬运工。"""

    def __init__(self, map_data: MapData | None = None, *, learner=None, hcfg: HumanlikeConfig | None = None,
                 config: NavigatorConfig | None = None, rng: random.Random | None = None) -> None:
        md = map_data or MapData()
        self.platforms: tuple[Platform, ...] = tuple(md.platforms)
        self.ropes: tuple[Rope, ...] = tuple(md.ropes)
        self.has_map = bool(self.platforms)
        self.learner = learner
        self.hcfg = hcfg or HumanlikeConfig()
        self.cfg = config or NavigatorConfig()
        self.rope_attachments = resolve_rope_attachments(md, self.cfg)
        self.rng = rng if rng is not None else random.Random()
        self.composer = MotionComposer(self.hcfg, self.rng)
        self._token = 0
        # 只消费 build_map 随地图持久化的静态连通图；旧地图无图时走 _available_transition_legacy，实时内核不建拓扑。
        self._has_platform_graph = md.connectivity is not None
        self._platform_edges: dict[tuple[str, str], tuple[dict, ...]] = md.connectivity or {}
        # PATROL 探索记忆（跨前台暂停 reset 保留；换地图/新建 Navigator 才从头开始）：
        self._visited_platform_ids: set[str] = set()      # 已成功到达/绑定的真实平台
        self._came_from_platform_id: str | None = None    # 本次到达当前平台是从哪个平台换层过来的
        self._revisit_cd: dict[str, float] = {}           # 刚离开平台的额外「待机选邻台」禁选截止时刻
        self._failed_transitions: dict[tuple[str, str, str], float] = {}  # (来源,目标,换层类型)->失败学习解禁时刻
        self._jump_retry: dict | None = None              # 当前 JUMP_UP 尝试/落点验证/待重试上下文（成功后保留到下一次换层做落点校验）
        self._last_idle_pick_info: dict | None = None     # 只读诊断：最近一次 _pick_idle_destination 的评分明细
        self.reset()

    def _platform_edges_between(self, src: Platform | None, dst: Platform | None) -> tuple[dict, ...]:
        if src is None or dst is None:
            return ()
        return self._platform_edges.get((str(src.id), str(dst.id)), ())

    # ------------------------------------------------------------------ 生命周期
    def reset(self) -> None:
        """前台暂停恢复/重新开始时清除瞬态；token 继续递增避免与旧 Future 混淆。
        注意：探索/失败学习记忆（_visited_platform_ids / _came_from_platform_id / _revisit_cd / _failed_transitions）
        不属于瞬态，reset 不清除；换地图新建 Navigator 才重新开始。_jump_retry 属于当前动作重试状态，reset 时清除。"""
        self.state = PATROL
        self.phase = "ENTER"
        self._jump_retry = None
        self.current_platform: Platform | None = None
        self.facing = DIR_RIGHT
        self._events: list[str] = []
        self._last_now: float | None = None
        self._local_fallback = False      # 有地图但小地图黄点暂缺：临时退化为屏幕局部平台，不换层
        self._ax_hist: list[tuple[float, float]] = []
        # 可扩展注意力框：档位索引 0..len(scales)-1；锁定并追击/战斗后复位到 0。
        self.bubble_level = 0
        self._target_id: int | None = None     # 当前锁定目标（允许暂时在复位后的小框外继续追）
        self._target_last_seen_at: float | None = None   # 锁定怪最近一次 observed+confirmed 的时刻（漏检宽限计时）
        self._target_hold_announced = False               # 本次漏检宽限是否已记录 TARGET_LOCK_HOLD（避免逐帧刷日志）
        # FIGHT
        self._fight_hold: tuple[int, str] | None = None
        # PATROL
        self._patrol_hold: tuple[int, str] | None = None
        self._scan_done = {"left": False, "right": False}
        self._scan_ref_x: float | None = None
        self._scan_ref_t: float | None = None
        self._idle_elapsed = 0.0
        self._idle_last_t: float | None = None
        self._idle_delay = 0.0
        self._idle_keep_sig: tuple | None = None
        # 冷却
        self._platform_cd: dict[str, float] = {}
        self._rope_cd: dict[str, float] = {}
        # TRANSITION 公共
        self.transition_kind: str | None = None
        self.target_platform: Platform | None = None
        self._rope: Rope | None = None
        self._t0: float | None = None
        self._phase_token: int | None = None
        self._land_samples: list[tuple[float, float]] = []
        self._land_started_at: float | None = None
        # JUMP_UP
        self._jump_dir: str | None = None
        self._jump_move_token: int | None = None
        self._jump_takeoff_x: float | None = None
        self._jump_approach_dir: str | None = None
        self._jump_settle_until: float | None = None
        # DROP_DOWN
        self._drop_x: float | None = None
        self._drop_move_token: int | None = None
        self._drop_dir: str | None = None
        self._drop_release_at: float | None = None
        # 绳子对齐 / 抓取
        self._align_hold: tuple[int, str] | None = None
        self._align_seen_active = False
        self._align_ref_x: float | None = None
        self._align_ref_t: float | None = None
        self._align_settling = False
        self._align_release_at: float | None = None
        self._align_no_visual_since: float | None = None
        self._align_tol: float | None = None
        self._align_width: float | None = None
        self._align_pause_until: float | None = None
        self._grab_token: int | None = None
        self._grab_failures = 0
        self._grab_started_at: float | None = None
        self._grab_start_y: float | None = None
        self._grab_best_y: float | None = None
        self._grab_last_progress_at: float | None = None
        self._grab_peak_rise = 0.0
        self._grab_rose = False
        self._grab_near_since: float | None = None
        # 下绳
        self._descent_token: int | None = None
        self._descent_started_at: float | None = None
        self._descent_start_y: float | None = None
        self._descent_left = False
        self._descent_left_at: float | None = None
        self._descent_delay: float | None = None

    @property
    def token(self) -> int:
        return self._token

    @property
    def target_id(self) -> int | None:
        return self._target_id

    def cooldown_until(self, *, platform_id: str | None = None, rope_id: str | None = None) -> float | None:
        """只读诊断：某平台/绳子的冷却截止时刻。"""
        if platform_id is not None:
            return self._platform_cd.get(str(platform_id))
        if rope_id is not None:
            return self._rope_cd.get(str(rope_id))
        return None

    # ------------------------------------------------------------------ 小工具
    def _emit(self, message: str) -> None:
        self._events.append(f"[nav] {message}")

    def _step(self, command: NavCommand | None = None, release: bool = False,
              fight: FightIntent | None = None) -> NavStep:
        return NavStep(
            state=self.state, phase=self.phase, command=command, release=bool(release), fight=fight,
            events=tuple(self._events), transition_kind=self.transition_kind if self.state == TRANSITION else None,
            target_platform_id=(self.target_platform.id if (self.state == TRANSITION and self.target_platform is not None) else None),
        )

    def _dir_key(self, direction: str) -> str:
        return self.hcfg.key_left if direction == DIR_LEFT else self.hcfg.key_right

    def _next_token(self) -> int:
        self._token += 1
        return self._token

    def _make_command(self, kind: str, timeline: KeyTimeline, *, continuous: bool = True) -> NavCommand:
        keys = tuple(dict.fromkeys(str(h.key) for h in timeline.holds))
        return NavCommand(self._next_token(), kind, keys, timeline, continuous)

    def _dir_timeline(self, direction: str, tag: str = "hold_direction") -> KeyTimeline:
        tl = KeyTimeline()
        tl.add(self._dir_key(direction), 0.0, float(self.cfg.hold_max_sec), tag)
        return tl

    def _tap_len(self) -> float:
        return max(0.02, float(self.composer.jitter.scale(self.hcfg.jump_tap_sec, self.rng)))

    def _jump_timeline(self, direction: str) -> KeyTimeline:
        """方向键从 0 持续按住 + 同时点跳；空中不掉方向。"""
        tl = self._dir_timeline(direction, "run_jump_direction_hold")
        tl.add(self.hcfg.key_jump, 0.0, self._tap_len(), "jump_tap")
        return tl

    def _grab_timeline(self) -> KeyTimeline:
        """Up + Jump 起抓，随后持续按住 Up（直到闭环松键）。"""
        tl = KeyTimeline()
        tl.add(self.hcfg.key_up, 0.0, float(self.cfg.hold_max_sec), "hold_up_climb")
        tl.add(self.hcfg.key_jump, 0.0, self._tap_len(), "jump_tap_while_up")
        return tl

    def _down_timeline(self) -> KeyTimeline:
        tl = KeyTimeline()
        tl.add("down", 0.0, float(self.cfg.hold_max_sec), "hold_down_slide")
        return tl

    def _drop_timeline(self) -> KeyTimeline:
        cfg = self.cfg
        total = max(float(cfg.drop_pre_sec) + 0.10, float(self.composer.jittered_wait(cfg.drop_total_sec)))
        pre = min(float(self.composer.jittered_wait(cfg.drop_pre_sec)), total * 0.4)
        tap = max(0.03, float(self.composer.jittered_wait(self.hcfg.jump_tap_sec)))
        tl = KeyTimeline()
        tl.add("down", 0.0, total, "hold_down_for_drop")
        tl.add(self.hcfg.key_jump, pre, min(total, pre + tap), "jump_tap_while_down")
        return tl

    # ------------------------------------------------------------------ 观测与坐标换算
    @staticmethod
    def _valid_anchor(anchor) -> tuple[float, float] | None:
        if anchor is None:
            return None
        try:
            ax, ay = float(anchor[0]), float(anchor[1])
        except (TypeError, ValueError, IndexError):
            return None
        return (ax, ay) if math.isfinite(ax) and math.isfinite(ay) else None

    def _local_world(self, anchor: tuple[float, float], source: str = "screen_local") -> WorldPos:
        return WorldPos(anchor[0], anchor[1] + float(self.cfg.feet_offset_y_px), source)

    def _effective_world(self, obs: Observation, anchor: tuple[float, float], now: float) -> WorldPos:
        # 无地图，或有地图但黄点暂缺：临时平台用屏幕局部坐标；有地图且黄点有效时才用地图世界坐标。
        if not self.has_map or obs.world is None:
            return self._local_world(anchor)
        return obs.world

    def _make_temp_platform(self, anchor: tuple[float, float], world: WorldPos, viewport_width: float) -> Platform:
        ax = float(anchor[0])
        x1 = float(world.x) - ax
        x2 = x1 + float(viewport_width)
        return Platform(TEMP_PLATFORM_ID, x1, x2, float(world.y))

    def _match_map_platform(self, world: WorldPos | None) -> Platform | None:
        """用世界脚底 (wx, wy) 匹配真实地图平台；坡面按该 x 处的折线高度 y_at(x) 比较，而不是中点代表高度 p.y。"""
        if not self.has_map or world is None:
            return None
        wx, wy = float(world.x), float(world.y)
        if not (math.isfinite(wx) and math.isfinite(wy)):
            return None
        tol = float(self.cfg.platform_land_y_tol_mm)
        x_tol = float(self.cfg.platform_end_tol_mm)
        chosen: Platform | None = None
        best_key = None
        for p in self.platforms:
            if not p.contains_x(wx, tol=x_tol):
                continue
            dy = abs(p.y_at(wx) - wy)              # y_at 对平台端点外自动钳制到最近端点高度
            if dy > tol + _EPS:
                continue
            dx = 0.0 if p.contains_x(wx) else min(abs(wx - p.x1), abs(wx - p.x2))
            key = (dy, dx, p.id)
            if best_key is None or key < best_key:
                best_key, chosen = key, p
        return chosen

    def _note_platform_visited(self, platform: Platform | None) -> None:
        """记录已探索的真实地图平台；临时平台 __temp__ 不算探索。"""
        if platform is not None and platform.id != TEMP_PLATFORM_ID:
            self._visited_platform_ids.add(str(platform.id))

    def _bind_current_platform(self, anchor: tuple[float, float], world: WorldPos) -> None:
        chosen = self._match_map_platform(world)
        if chosen is None:
            chosen = self._make_temp_platform(anchor, world, 1366.0)
        else:
            self._platform_cd.pop(str(chosen.id), None)
            self._revisit_cd.pop(str(chosen.id), None)
            self._note_platform_visited(chosen)
        self.current_platform = chosen

    def _platform_matches_world(self, platform: Platform | None, world: WorldPos | None) -> bool:
        """当前真实地图平台是否仍与观测世界脚底一致（坡面按 x 插值）。"""
        if platform is None or world is None or platform.id == TEMP_PLATFORM_ID or not self.has_map:
            return False
        wx, wy = float(world.x), float(world.y)
        if not (math.isfinite(wx) and math.isfinite(wy)):
            return False
        tol = float(self.cfg.platform_land_y_tol_mm) + _EPS
        if abs(wy - float(platform.y_at(wx))) > tol:
            return False
        return platform.contains_x(wx, tol=float(self.cfg.platform_land_x_margin_mm))

    def _platform_by_id(self, platform_id: str | None) -> Platform | None:
        for p in self.platforms:
            if str(p.id) == str(platform_id):
                return p
        return None

    def _begin_jump_tracking(self, cur: Platform | None, target: Platform, kind: str) -> None:
        """换层开始：JUMP_UP 建立/沿用重试上下文；非跳跃换层清掉上一次跳跃校验上下文。"""
        if kind != JUMP_UP:
            self._jump_retry = None
            return
        target_id = str(target.id)
        ctx = self._jump_retry
        reuse = bool(ctx is not None and ctx.get("active") and ctx.get("target_id") == target_id)
        if not reuse:
            ctx = {
                "target_id": target_id,
                "failures": 0,                         # 已失败的落地尝试次数
                "attempted_sources": [],               # 试过的起跳平台（最终放弃时一并封锁）
                "active": True,
                "landed": False,
                "awaiting_retry": False,
                "prev_came_from": self._came_from_platform_id,       # 首次尝试前来源记忆，误判落地回滚时恢复
                "target_was_visited": target_id in self._visited_platform_ids,
                "last_source": None,
            }
            self._jump_retry = ctx
        else:
            ctx["landed"] = False
            ctx["awaiting_retry"] = False
            ctx["active"] = True
        if cur is not None and cur.id != TEMP_PLATFORM_ID:
            sid = str(cur.id)
            if sid not in ctx["attempted_sources"]:
                ctx["attempted_sources"].append(sid)
            ctx["last_source"] = sid

    def _finish_jump_failure(self, target: Platform, now: float, reason: str) -> None:
        """重试次数耗尽或从实际落点无法再发起同一跳跃：冷却目标并封锁实际试过的每条 source->target 路线。"""
        ctx = self._jump_retry or {}
        attempts = int(ctx.get("failures", 0))
        sources = list(ctx.get("attempted_sources") or ())
        total = int(self.cfg.jump_retry_count) + 1
        self._cool_platform(target, now, reason)
        for sid in sources:
            src = self._platform_by_id(sid)
            if src is not None and str(src.id) != str(target.id):
                self._note_failed_transition(src, target, JUMP_UP, now)
        self._emit(f"JUMP_RETRY_EXHAUSTED target={target.id} attempts={attempts}/{total} sources={','.join(sources) or '-'} reason={reason} -> 放弃该目标并进入路线冷却")
        self._jump_retry = None

    def _record_jump_failure(self, target: Platform, now: float, reason: str, *, source_id: str | None = None) -> None:
        """记录一次 JUMP_UP 失败：未超过 jump_retry_count 则挂起等待从实际落点重试同一目标，否则最终冷却+封锁路线。"""
        target_id = str(target.id)
        ctx = self._jump_retry
        if ctx is None or ctx.get("target_id") != target_id:
            ctx = {
                "target_id": target_id, "failures": 0, "attempted_sources": [], "active": True,
                "landed": False, "awaiting_retry": False,
                "prev_came_from": self._came_from_platform_id,
                "target_was_visited": target_id in self._visited_platform_ids,
                "last_source": None,
            }
            self._jump_retry = ctx
        if source_id is not None and str(source_id) != TEMP_PLATFORM_ID:
            sid = str(source_id)
            if sid not in ctx["attempted_sources"]:
                ctx["attempted_sources"].append(sid)
            ctx["last_source"] = sid
        ctx["failures"] = int(ctx.get("failures", 0)) + 1
        ctx["landed"] = False
        ctx["awaiting_retry"] = False
        ctx["active"] = True
        total = int(self.cfg.jump_retry_count) + 1
        failures = int(ctx["failures"])
        if failures < total:
            ctx["awaiting_retry"] = True
            remaining = total - failures
            self._emit(f"JUMP_RETRY_PENDING target={target.id} failed_attempts={failures}/{total} retries_left={remaining} reason={reason} -> 将基于实际落点重试")
        else:
            self._finish_jump_failure(target, now, reason)

    def _resync_actual_platform(self, world: WorldPos | None, now: float) -> Platform | None:
        """用观测世界坐标纠正内部 current_platform（只在地图模式、当前平台与观测明显不一致时切到实际匹配平台）。
        例：从 p8 尝试跳 p7 失败、实际掉回 p9：不能继续拿陈旧 p8 当当前平台，否则会把 p8 上的怪误判 same_platform。
        平台曲线交叠区当前平台仍吻合时绝不切换，避免在交叉点抖动。返回纠正后的实际平台；无需纠正返回 None。
        若刚被 JUMP_UP 误判为“已落上 target”，随后发现实际在别的平台：回滚到达记忆并记为一次跳跃失败（进入重试）。
        """
        cur = self.current_platform
        if not self.has_map or self._local_fallback or world is None or cur is None or cur.id == TEMP_PLATFORM_ID:
            return None
        if self._platform_matches_world(cur, world):
            return None
        actual = self._match_map_platform(world)
        if actual is None or actual.id == cur.id:
            return None
        old_id = str(cur.id)
        ctx = self._jump_retry
        rollback_jump = bool(ctx is not None and ctx.get("landed") and ctx.get("target_id") == old_id)
        self.current_platform = actual
        # 落点纠正认定人已实际到达 actual：同样清除该台此前残留的巡逻/重访冷却。
        self._platform_cd.pop(str(actual.id), None)
        self._revisit_cd.pop(str(actual.id), None)
        self._note_platform_visited(actual)
        if rollback_jump:
            # _finish_transition 曾把 old_id 当成成功目标：撤销误记的已探索/来源，恢复起跳前来源记忆，不把 old_id 当“刚离开”。
            if not ctx.get("target_was_visited"):
                self._visited_platform_ids.discard(old_id)
            self._came_from_platform_id = ctx.get("prev_came_from")
            self._emit(f"PLATFORM_CORRECTED platform={actual.id} was={old_id} world=({float(world.x):.2f},{float(world.y):.2f}) reason=jump_landing_mismatch")
            target = self._platform_by_id(old_id)
            if target is not None:
                self._record_jump_failure(target, now, "landing_platform_mismatch")
        else:
            self._came_from_platform_id = old_id
            revisit_sec = float(self.cfg.idle_revisit_cooldown_sec)
            if revisit_sec > 0.0:
                self._revisit_cd[old_id] = max(self._revisit_cd.get(old_id, float("-inf")), float(now) + revisit_sec)
            self._emit(f"PLATFORM_CORRECTED platform={actual.id} was={old_id} world=({float(world.x):.2f},{float(world.y):.2f}) reason=world_position")
        return actual

    def _transition_blocked(self, source: Platform | None, target: Platform | None, kind: str, now: float) -> bool:
        if source is None or target is None:
            return False
        key = (str(source.id), str(target.id), str(kind))
        return self._failed_transitions.get(key, float("-inf")) > float(now) + _EPS

    def _note_failed_transition(self, source: Platform | None, target: Platform | None, kind: str, now: float) -> None:
        """换层落错平台：把 source->target 的有向路线记入失败学习冷却，避免反复尝试明知落不到的跳/落。"""
        sec = float(self.cfg.failed_transition_cooldown_sec)
        if sec <= 0.0 or source is None or target is None:
            return
        key = (str(source.id), str(target.id), str(kind))
        until = float(now) + sec
        self._failed_transitions[key] = max(self._failed_transitions.get(key, float("-inf")), until)
        self._emit(f"TRANSITION_COOLDOWN {source.id}->{target.id} [{kind}] {sec:.2f}s reason=landed_off_target")

    def _recover_landed_off_target(self, target: Platform, world: WorldPos | None, now: float, reason: str):
        """JUMP_UP / DROP_DOWN / CLIMB_DOWN 空中脱离后脚底稳定但未落在预期目标：
        1) 用实际世界位置纠正 current_platform；2) JUMP_UP 先按重试策略（基于实际落点再试 jump_retry_count 次），
           次数耗尽才冷却目标并封锁路线；其他换层直接冷却+封锁；3) 回 PATROL（有待重试时下一帧自动从实际落点再跳）。"""
        kind = str(self.transition_kind or "")
        source = self.current_platform
        source_id = None if source is None else str(source.id)
        if kind != JUMP_UP:
            self._cool_platform(target, now, reason)
            self._note_failed_transition(source, target, kind, now)
        self._resync_actual_platform(world, now)
        actual_id = "unknown"
        if self._platform_matches_world(self.current_platform, world):
            actual_id = str(self.current_platform.id)
        else:
            matched = self._match_map_platform(world)
            if matched is not None:
                actual_id = str(matched.id)
        expected_id = str(getattr(target, "id", "?"))
        self._emit(f"LANDED_OFF_TARGET expected={expected_id} actual={actual_id} reason={reason}")
        if kind == JUMP_UP:
            self._record_jump_failure(target, now, reason, source_id=source_id)
        return self._return_to_patrol(reason)

    def _record_ax(self, now: float, ax: float) -> None:
        self._ax_hist.append((now, float(ax)))
        horizon = float(self.cfg.rope_velocity_window_sec)
        while len(self._ax_hist) > 2 and now - self._ax_hist[0][0] > horizon + _EPS:
            self._ax_hist.pop(0)

    def _velocity_x(self) -> float:
        if len(self._ax_hist) < 2:
            return 0.0
        t0, x0 = self._ax_hist[0]
        t1, x1 = self._ax_hist[-1]
        dt = t1 - t0
        if dt + _EPS < float(self.cfg.rope_velocity_min_span_sec):
            return 0.0
        return (x1 - x0) / dt

    def _displacement_over_window(self, now: float, window: float) -> float:
        xs = [x for t, x in self._ax_hist if t >= now - window - _EPS]
        if len(xs) < 2:
            return 0.0
        return max(xs) - min(xs)

    # ------------------------------------------------------------------ 怪物过滤
    def _confirmed(self, m, now: float) -> bool:
        if not bool(getattr(m, "observed", False)):
            return False
        try:
            hits = int(getattr(m, "hits", 0))
            first_seen = float(getattr(m, "first_seen", now + 1.0))
        except (TypeError, ValueError):
            return False
        if hits < int(self.cfg.confirm_hits):
            return False
        return (float(now) - first_seen) + _EPS >= float(self.cfg.confirm_age_sec)

    @staticmethod
    def _box(m) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = float(m.x1), float(m.y1), float(m.x2), float(m.y2)
        return x1, y1, x2, y2

    def _on_current_screen_layer(self, y2: float, anchor: tuple[float, float]) -> bool:
        feet_screen = float(anchor[1]) + float(self.cfg.feet_offset_y_px)
        return abs(float(y2) - feet_screen) <= float(self.cfg.same_layer_y_tol_px) + _EPS

    def bubble_radii(self, level: int | None = None) -> tuple[float, float]:
        """当前/指定档位的半宽半高（以名字牌锚点为中心）；full_screen 返回 (inf, inf)。"""
        scales = self.cfg.bubble_scales
        idx = self.bubble_level if level is None else int(level)
        idx = max(0, min(idx, len(scales) - 1))
        scale = scales[idx]
        if scale == FULL_SCREEN:
            return math.inf, math.inf
        return float(self.cfg.base_rx) * float(scale), float(self.cfg.base_ry) * float(scale)

    def _in_bubble(self, m, anchor: tuple[float, float], rx: float, ry: float) -> bool:
        ax, ay = anchor
        x1, y1, x2, y2 = self._box(m)
        return (abs((x1 + x2) / 2.0 - ax) <= rx + _EPS
                and abs((y1 + y2) / 2.0 - ay) <= ry + _EPS)

    def _target_candidate(self, m, anchor: tuple[float, float], world: WorldPos, now: float) -> _TargetCandidate | None:
        """单只已确认怪 -> 同层直接追击；异层仅当当前平台存在一步可用换层（jump/drop/rope）。"""
        cur = self.current_platform
        if cur is None:
            return None
        ax, ay = anchor
        x1, y1, x2, y2 = self._box(m)
        cx = (x1 + x2) / 2.0
        tid = int(m.track_id)
        dx = cx - ax
        if self._local_fallback or cur.id == TEMP_PLATFORM_ID or not self.has_map:
            if not self._on_current_screen_layer(y2, anchor):
                return None
            return _TargetCandidate(m, tid, dx, "same_platform", cur)
        cfg = self.cfg
        # 怪框相对名字牌的屏幕 px 偏移 -> 迷你地图 mm 位移，再叠加玩家 mm 世界坐标。
        mx = float(world.x) + dx / float(cfg.px_per_mm_x)
        my = float(world.y) + (y2 - (ay + float(cfg.feet_offset_y_px))) / float(cfg.px_per_mm_y)
        p = _monster_platform(self.platforms, mx, my, cfg)
        if p is None:
            return None      # 悬空/缝隙/误检不归属任何平台
        if p.id == cur.id:
            return _TargetCandidate(m, tid, dx, "same_platform", cur)
        # 战斗资格不看过路用的 _platform_cd/_revisit_cd：巡逻冷却只决定空闲时优先去哪台。
        # 真正不能走的路线由静态图 + _transition_blocked 的失败学习负责；不能因平台刚冷却就把上面的怪当不存在。
        avail = self._available_transition(p, float(world.x), now, require_rope_bubble=True, world=world)
        if avail is None:
            return None
        kind, rope = avail
        route = rope.id if rope is not None else ("jump" if kind == JUMP_UP else "drop")
        return _TargetCandidate(m, tid, dx, route, p, kind, rope)

    def _choose_target(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float,
                       *, same_only: bool = False):
        """框内：同层最近优先；其次可达异层按水平距离最近。已锁怪短暂漏检时保留锁但暂停出招。
        返回 _TargetCandidate / _TARGET_HOLD（FIGHT 漏检宽限中）/ None；same_only 仅供跳跃重试前优先处理当前台怪。"""
        if self._target_id is not None:
            old = self._target_id
            missed = True
            for m in obs.monsters or ():
                if int(getattr(m, "track_id", -1)) != old:
                    continue
                if self._confirmed(m, now):
                    locked = self._target_candidate(m, anchor, world, now)
                    if locked is not None:
                        if not same_only or locked.route_type == "same_platform":
                            self._target_last_seen_at = float(now)
                            self._target_hold_announced = False
                            return locked
                        if same_only:
                            return None     # 只询问当前台紧急目标：不改动已有的异层锁
                    missed = False          # 本帧确实看见了同 ID 怪，但归属/路线不可达：不是漏检，立即释放
                elif bool(getattr(m, "observed", False)):
                    missed = False          # 有观测但未达确认门槛（例如配置变更/刚恢复）：不冒充漏检
                break
            # 仅“本帧未观测到该 ID / tracker 仅保留预测框”允许短暂保留锁，防止 YOLO 单帧闪断造成弃台。
            grace = float(self.cfg.target_lock_grace_sec)
            last_seen = self._target_last_seen_at
            within_grace = bool(missed and last_seen is not None and float(now) - float(last_seen) <= grace + _EPS
                                and float(now) >= float(last_seen) - _EPS)
            if within_grace and not same_only:
                if not self._target_hold_announced:
                    self._target_hold_announced = True
                    self._emit(f"TARGET_LOCK_HOLD #{old} missed={float(now) - float(last_seen):.2f}s<=grace {grace:.2f}s -> 短暂保留锁定，不出招不重选")
                return _TARGET_HOLD
            self._target_id = None
            self._target_last_seen_at = None
            self._target_hold_announced = False
            self._emit(f"TARGET_LOST #{old} -> 重选")
        rx, ry = self.bubble_radii()
        same: list[_TargetCandidate] = []
        other: list[_TargetCandidate] = []
        for m in obs.monsters or ():
            if not self._confirmed(m, now) or not self._in_bubble(m, anchor, rx, ry):
                continue
            cand = self._target_candidate(m, anchor, world, now)
            if cand is None:
                continue
            if cand.route_type == "same_platform":
                same.append(cand)
            elif not same_only:
                other.append(cand)
        pool = same or other
        if not pool:
            return None
        best = min(pool, key=lambda c: (abs(c.dx), c.track_id))
        chosen_level = self.bubble_level
        self._target_id = best.track_id
        self._target_last_seen_at = float(now)
        self._target_hold_announced = False
        if chosen_level > 0:
            self.bubble_level = 0
            self._emit(f"BUBBLE_RESET level={chosen_level}->0 target=#{best.track_id}")
        self._emit(f"TARGET #{best.track_id} route={best.route_type} bubble_level={chosen_level}")
        return best

    # ------------------------------------------------------------------ 战斗决策（skill_d 学习器适配，保持旧 ReactiveCombat 口径）
    def _fight_intent(self, target, anchor: tuple[float, float], now: float) -> FightIntent:
        ax, ay = anchor
        x1, y1, x2, y2 = self._box(target)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        dx, dy = cx - ax, cy - ay
        abs_dx = abs(dx)
        direction = DIR_RIGHT if dx > 0 else (DIR_LEFT if dx < 0 else self.facing)
        tid = int(target.track_id)
        exploratory = probe = False
        attack_reason = ""
        should_attack = False
        cfg = self.cfg
        if self.learner is not None:
            d = self.learner.decide_attack(str(cfg.attack_skill_name), abs_dx, dy, now=now)
            est = d.estimate
            if est.ready:
                should_attack = bool(d.attack)
                exploratory = bool(d.attack and d.exploratory)
                probe = bool(d.attack and d.probe)
                attack_reason = str(d.mode)
            elif d.mode == "collect" and d.attack:
                should_attack = abs_dx <= float(cfg.provisional_range_px)
                attack_reason = "collect" if should_attack else "approach_for_collect"
            else:
                should_attack = False
                attack_reason = str(d.mode)
        else:
            should_attack = abs_dx <= float(cfg.provisional_range_px)
            attack_reason = "provisional" if should_attack else "approach_provisional"
        # 出招意图必须和 main 的 D 按下前复核同口径：同层看“怪框底边 y2 vs 玩家屏幕脚底”的绝对容差。
        # 坡面上同一平台的怪在上坡方向会天然高于玩家；平台归属用 y_at 判定虽正确，但若这里只看水平射程发 attack，
        # main 会每帧以 target_left_same_layer 取消（方向键被反复短按→一顿一顿）。未过屏显同层门控时改为持续 approach，
        # 走近后坡差变小、底边差进入容差，下一帧自然出招；不需要放宽或修改 main 的复核。
        if should_attack and not self._on_current_screen_layer(float(target.y2), anchor):
            should_attack = False
            attack_reason = "approach_layer_tolerance"
        if should_attack:
            return FightIntent("attack", tid, direction, dx, dy, abs_dx, exploratory, probe, attack_reason,
                               f"attack #{tid} {attack_reason}")
        return FightIntent("approach", tid, direction, dx, dy, abs_dx, False, False, attack_reason,
                           f"approach #{tid} abs_dx={abs_dx:.1f} {attack_reason}")

    # ------------------------------------------------------------------ 主入口
    def update(self, obs: Observation) -> NavStep:
        now = float(obs.now)
        self._events = []
        anchor = self._valid_anchor(obs.anchor)
        if anchor is not None:
            self._record_ax(now, anchor[0])
        else:
            self._ax_hist.clear()
        world = self._effective_world(obs, anchor, now) if anchor is not None else None
        if anchor is None or world is None:
            release = self._on_tracking_lost(now)
            return self._step(None, release, None)
        if self.has_map and obs.world is None and not self._local_fallback:
            release = self._enter_local_fallback(anchor, world, now, obs.viewport_width)
            return self._step(None, release, None)
        if self.has_map and obs.world is not None and self._local_fallback:
            release = self._exit_local_fallback(anchor, obs.world, now, obs.viewport_width)
            return self._step(None, release, None)
        if self.current_platform is None:
            self._bind_current_platform(anchor, world)
        elif (self.state in (PATROL, FIGHT_ON_PLATFORM) and self.current_platform.id == TEMP_PLATFORM_ID
              and self.has_map and not self._local_fallback and obs.world is not None):
            # 初始几帧可能还在空中/刚落地：绑台失败退到 __temp__ 后不能永久卡死；站稳到真实平台就转正。
            # 若已在临时平台上进入 FIGHT，也先松掉旧持续键并回到 PATROL ENTER，下一帧按真实坡面平台重新选怪/战斗。
            chosen = self._match_map_platform(obs.world)
            if chosen is not None:
                was_state = self.state
                self.current_platform = chosen
                self._note_platform_visited(chosen)
                self._reset_patrol_to_enter()
                self._emit(f"PLATFORM_BOUND platform={chosen.id} from={TEMP_PLATFORM_ID} prev_state={was_state}")
                return self._step(None, True, None)
        if self.state in (PATROL, FIGHT_ON_PLATFORM) and self._resync_actual_platform(obs.world, now) is not None:
            # 实际角色已经不在内部认定的平台（落错层/被地形带下等）：松旧保持，按真实平台回 PATROL ENTER 重新开始。
            self._reset_patrol_to_enter()
            return self._step(None, True, None)
        if self.state == FIGHT_ON_PLATFORM:
            cmd, release, fight = self._update_fight(obs, anchor, world, now)
        elif self.state == PATROL:
            cmd, release, fight = self._update_patrol(obs, anchor, world, now)
        else:
            cmd, release = self._update_transition(obs, anchor, world, now)
            fight = None
        return self._step(cmd, release, fight)

    def _reset_patrol_to_enter(self) -> None:
        self.state = PATROL
        self.phase = "ENTER"
        self._patrol_hold = None
        self._fight_hold = None
        self._scan_done = {"left": False, "right": False}
        self._scan_ref_x = None
        self._scan_ref_t = None
        self._idle_elapsed = 0.0
        self._idle_last_t = None
        self._target_id = None
        self._target_last_seen_at = None
        self._target_hold_announced = False
        self.bubble_level = 0

    def _enter_local_fallback(self, anchor: tuple[float, float], world: WorldPos, now: float, viewport_width: float) -> bool:
        """有地图但本帧黄点缺失：不再静默冻结，切到脚底高度的屏幕局部临时平台（只层内战斗/巡逻，不换层）。"""
        self._local_fallback = True
        self._emit("WORLD_POS_LOST 小地图黄点缺失 -> 退化为屏幕局部临时平台（只层内战斗/巡逻，不换层；黄点恢复自动回地图）")
        if self.state == TRANSITION:
            kind = self.transition_kind
            if kind in (CLIMB_UP, CLIMB_DOWN) and self._rope is not None:
                self._cool_rope(self._rope, now, "tracking_lost")
            elif self.target_platform is not None:
                self._cool_platform(self.target_platform, now, "tracking_lost")
            self._clear_transition_fields()
            self._reset_patrol_to_enter()
        elif self.state == PATROL:
            self._reset_patrol_to_enter()
        elif self.state == FIGHT_ON_PLATFORM:
            had_hold = self._fight_hold is not None
            self._fight_hold = None          # 松开旧持续保持；下一帧局部坐标下重新发 approach
            self._target_id = None
            self._target_last_seen_at = None
            self._target_hold_announced = False
            self.bubble_level = 0
            self._ax_hist = [(now, float(anchor[0]))]
            self.current_platform = self._make_temp_platform(anchor, world, float(viewport_width))
            return had_hold
        self._ax_hist = [(now, float(anchor[0]))]
        self.current_platform = self._make_temp_platform(anchor, world, float(viewport_width))
        return True

    def _exit_local_fallback(self, anchor: tuple[float, float], world: WorldPos, now: float, viewport_width: float) -> bool:
        """黄点恢复：重新绑定地图平台；战斗方向保持有效，巡逻从新平台头开始。"""
        self._local_fallback = False
        self.current_platform = None
        self._bind_current_platform(anchor, world)
        if self.current_platform.id == TEMP_PLATFORM_ID:
            # 该世界坐标没落在所载地图任何平台附近：继续用局部临时平台，不拿错位坐标做换层。
            self._local_fallback = True
            self._ax_hist = [(now, float(anchor[0]))]
            self.current_platform = self._make_temp_platform(anchor, self._local_world(anchor, "screen_local_unmapped"), viewport_width)
            return False
        self._emit(f"WORLD_POS_RESTORED 恢复地图全局坐标 -> platform={self.current_platform.id}")
        self._ax_hist = [(now, float(anchor[0]))]
        if self.state == PATROL:
            self._reset_patrol_to_enter()
            return True
        return False

    def _on_tracking_lost(self, now: float) -> bool:
        """锚点/全局位置缺失：立刻松开导航长按并冻结决策；若正在换层则放弃并回 PATROL。"""
        if self.state == TRANSITION:
            kind = self.transition_kind
            if kind in (CLIMB_UP, CLIMB_DOWN) and self._rope is not None:
                self._cool_rope(self._rope, now, "tracking_lost")
            elif self.target_platform is not None:
                self._cool_platform(self.target_platform, now, "tracking_lost")
            self._return_to_patrol("tracking_lost")
            return True
        if self.state == FIGHT_ON_PLATFORM:
            if self._fight_hold is not None:
                self._fight_hold = None
                return True
            return False
        if self.state == PATROL and self._patrol_hold is not None:
            self._patrol_hold = None
            return True
        return False

    # ================================================================== 状态 1：FIGHT_ON_PLATFORM
    def _enter_fight(self, reason: str, now: float) -> None:
        prev = self.state
        self.state = FIGHT_ON_PLATFORM
        self.phase = "FIGHT"
        self._jump_retry = None          # 已进入战斗：上次跳跃落点验证/重试上下文结束
        self._fight_hold = None
        self._patrol_hold = None
        self._grab_token = None
        self._emit(f"STATE {prev} -> {FIGHT_ON_PLATFORM} reason={reason}")

    def _release_fight_hold(self) -> bool:
        if self._fight_hold is not None:
            self._fight_hold = None
            return True
        return False

    def _begin_candidate_transition(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float,
                                     cand: _TargetCandidate) -> NavCommand | None:
        if cand.target_platform is None or cand.transition_kind is None:
            return None
        reason = f"target #{cand.track_id} route={cand.route_type}"
        return self._begin_transition(obs, anchor, world, now, cand.target_platform, cand.transition_kind, cand.rope, reason=reason)

    def _update_fight(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float):
        cand = self._choose_target(obs, anchor, world, now)
        if cand is _TARGET_HOLD:
            # 短时漏检：保持 FIGHT 和锁，先松开持续靠近键、本帧不出招；重新 observed 后同 ID 继续。
            release = self._release_fight_hold()
            return None, release, None
        if cand is not None and cand.route_type != "same_platform":
            release = self._release_fight_hold()
            self._enter_patrol("target_route_changed")
            cmd = self._begin_candidate_transition(obs, anchor, world, now, cand)
            return cmd, bool(release or cmd is not None), None
        if cand is None:
            release = self._release_fight_hold()
            self._enter_patrol("platform_cleared")
            # 清空后同帧立即按 PATROL 规则处理（可能马上选另一层目标进 TRANSITION）。
            cmd2, release2, fight2 = self._update_patrol(obs, anchor, world, now)
            return cmd2, bool(release or release2), fight2
        target = cand.track
        intent = self._fight_intent(target, anchor, now)
        if intent.action == "attack":
            release = self._release_fight_hold()
            return None, release, intent
        want = intent.direction
        cmd = None
        if self._fight_hold is None or self._fight_hold[1] != want:
            cmd = self._make_command("MOVE", self._dir_timeline(want))
            self._fight_hold = (cmd.token, want)
            self.facing = want
        return cmd, False, intent

    # ================================================================== 状态 2：PATROL
    def _enter_patrol(self, reason: str) -> None:
        prev = self.state
        self.state = PATROL
        self.phase = "ENTER"
        self._patrol_hold = None
        self._scan_done = {"left": False, "right": False}
        self._scan_ref_x = None
        self._scan_ref_t = None
        self._idle_elapsed = 0.0
        self._idle_last_t = None
        if prev != PATROL:
            self._emit(f"STATE {prev} -> {PATROL} reason={reason}")

    def _clear_patrol_hold(self) -> bool:
        self._scan_ref_x = None
        self._scan_ref_t = None
        if self._patrol_hold is not None:
            self._patrol_hold = None
            return True
        return False

    def _platform_cooled(self, p: Platform, now: float) -> bool:
        return self._platform_cd.get(p.id, -1.0) > now + _EPS

    def _platform_in_cooldown(self, p: Platform, now: float) -> bool:
        """当前台是否仍在普通冷却或额外重访冷却期内（两种冷却任一有效即算）。"""
        return self._platform_cooled(p, now) or self._revisit_cd.get(str(p.id), -1.0) > now + _EPS

    def _rope_cooled(self, r: Rope, now: float) -> bool:
        return self._rope_cd.get(r.id, -1.0) > now + _EPS

    def _jump_direction(self, cur: Platform, target: Platform, wx: float) -> str | None:
        """JUMP_UP 水平可达性：朝目标近边跑，跑到距该边 <= 起跳带上限(85px) 时顺势跳。

        目标在右：从左侧接近 target.x1，要求目标不是完全在身后、且与当前平台右端的间隙(mm→px) <= jump_band_max_px。
        目标在左：对称地接近 target.x2。方向优先朝目标中心相对玩家的那一侧，其次当前朝向。
        """
        # 平台边缘/间隙均为 minimap mm；把屏幕 px 的跳跃带阈值换算成 mm 再比较。
        reach = float(self.cfg.jump_band_max_px) / float(self.cfg.px_per_mm_x)
        right_ok = (target.x2 > cur.x1 + _EPS) and (max(0.0, target.x1 - cur.x2) <= reach + _EPS)
        left_ok = (target.x1 < cur.x2 - _EPS) and (max(0.0, cur.x1 - target.x2) <= reach + _EPS)
        if not right_ok and not left_ok:
            return None
        if target.center_x > wx + _EPS:
            preferred = DIR_RIGHT
        elif target.center_x < wx - _EPS:
            preferred = DIR_LEFT
        else:
            preferred = self.facing
        if preferred == DIR_RIGHT and right_ok:
            return DIR_RIGHT
        if preferred == DIR_LEFT and left_ok:
            return DIR_LEFT
        if right_ok:
            return DIR_RIGHT
        if left_ok:
            return DIR_LEFT
        return None

    def _rope_in_bubble(self, rope: Rope, world: WorldPos) -> bool:
        """绳子是否有部分落在当前注意力框（世界 mm→屏幕 px 后与 rx/ry 比较）；full_screen 恒为真。"""
        rx, ry = self.bubble_radii()
        cfg = self.cfg
        if abs(rope.x - float(world.x)) * float(cfg.px_per_mm_x) > rx + _EPS:
            return False
        rel_top = (rope.top_y - float(world.y)) * float(cfg.px_per_mm_y)
        rel_bottom = (rope.bottom_y - float(world.y)) * float(cfg.px_per_mm_y)
        if rel_top <= 0.0 <= rel_bottom:
            dy = 0.0
        else:
            dy = min(abs(rel_top), abs(rel_bottom))
        return dy <= ry + _EPS

    def _nearest_rope(self, lower: Platform, upper: Platform, wx: float, now: float, *,
                      require_bubble: bool = False, world: WorldPos | None = None) -> Rope | None:
        """只遍历真正附着在 lower↔upper 这对平台上的可用绳（rope_attachments 已上下各取最近平台）。"""
        best = None
        best_key = None
        for r in self.ropes:
            if self._rope_cooled(r, now):
                continue
            ends = self.rope_attachments.get(r.id)
            if ends is None or ends[0].id != lower.id or ends[1].id != upper.id:
                continue
            if require_bubble and (world is None or not self._rope_in_bubble(r, world)):
                continue
            key = (abs(r.x - wx), r.id)
            if best_key is None or key < best_key:
                best_key, best = key, r
        return best

    def _transition_dy_up(self, cur: Platform, target: Platform, wx: float) -> float:
        """两平台换层的垂直关系：>0 目标更高、<0 目标更低（minimap mm，世界 y 向下为正）。
        有 x 重叠时在重叠区间内离玩家最近的 x（下跳落点/重叠参考点）比较两条折线的实际高度；
        无重叠时比较相向的最近端点高度；平地 y_at 恒等于 p.y，自然退化为旧的 cur.y - target.y。"""
        wx = float(wx)
        lo, hi = max(cur.x1, target.x1), min(cur.x2, target.x2)
        if lo <= hi + _EPS:
            x = min(max(wx, lo), hi)
            return float(cur.y_at(x)) - float(target.y_at(x))
        if target.x1 > cur.x2:              # 目标在右：当前平台右端 vs 目标左端
            return float(cur.y_at(cur.x2)) - float(target.y_at(target.x1))
        if target.x2 < cur.x1:              # 目标在左：当前平台左端 vs 目标右端
            return float(cur.y_at(cur.x1)) - float(target.y_at(target.x2))
        return float(cur.y_at(wx)) - float(target.y_at(wx))

    def _pick_edge_rope(self, cur: Platform, target: Platform, edge: dict, wx: float, now: float, *,
                        require_rope_bubble: bool, world: WorldPos | None) -> Rope | None:
        by_id = {r.id: r for r in self.ropes}
        best = None
        best_key = None
        for rid in edge.get("rope_ids", ()):
            r = by_id.get(rid)
            if r is None or self._rope_cooled(r, now):
                continue
            if require_rope_bubble and (world is None or not self._rope_in_bubble(r, world)):
                continue
            key = (abs(float(r.x) - float(wx)), str(rid))
            if best_key is None or key < best_key:
                best_key, best = key, r
        return best

    def _best_jump_plan(self, cur: Platform, target: Platform, wx: float) -> dict | None:
        """在当前平台上选一条已存在的 JUMP_UP 图边，并把玩家当前位置映射为执行动作：
        已在起跳区内 -> 原地朝 jump_direction 起跳；在区间外 -> 先沿平台走到最近的可行起跳点。
        可达性来自图边；wx 只决定走多远、是否先反向对准，不决定边的有无。"""
        wx = float(wx)
        if target.center_x > wx + _EPS:
            preferred = DIR_RIGHT
        elif target.center_x < wx - _EPS:
            preferred = DIR_LEFT
        else:
            preferred = self.facing
        best = None
        best_key = None
        for edge_order, edge in enumerate(self._platform_edges_between(cur, target)):
            if edge.get("kind") != JUMP_UP:
                continue
            direction = str(edge["direction"])
            for lo, hi in edge.get("takeoff_ranges", ()):
                lo, hi = float(lo), float(hi)
                if wx < lo - _EPS:
                    approach, x, travel = DIR_RIGHT, lo, lo - wx
                elif wx > hi + _EPS:
                    approach, x, travel = DIR_LEFT, hi, wx - hi
                else:
                    approach, x, travel = None, wx, 0.0
                reverse = approach is not None and approach != direction
                key = (int(reverse), travel, 0 if direction == preferred else 1, edge_order, x)
                if best_key is None or key < best_key:
                    best_key = key
                    best = {"direction": direction, "takeoff_x": x, "approach": approach, "travel": travel,
                            "reverse_pause": bool(reverse), "range": (lo, hi)}
        return best

    def _best_drop_x(self, cur: Platform, target: Platform, wx: float) -> float | None:
        """在当前平台上为一条已存在的 DROP_DOWN 图边选离玩家最近的可下跳 x。"""
        wx = float(wx)
        best = None
        best_key = None
        for edge_order, edge in enumerate(self._platform_edges_between(cur, target)):
            if edge.get("kind") != DROP_DOWN:
                continue
            for lo, hi in edge.get("drop_ranges", ()):
                lo, hi = float(lo), float(hi)
                if wx < lo - _EPS:
                    x, travel = lo, lo - wx
                elif wx > hi + _EPS:
                    x, travel = hi, wx - hi
                else:
                    x, travel = wx, 0.0
                key = (travel, edge_order, x)
                if best_key is None or key < best_key:
                    best_key, best = key, x
        return best

    def _available_transition(self, target: Platform, wx: float, now: float, *, require_rope_bubble: bool = False,
                              world: WorldPos | None = None) -> tuple[str, Rope | None] | None:
        """当前平台 -> target 是否一步连通，以及此刻最适合执行哪种已有边。
        可达性只看 build_map 持久化的静态有向图（与 wx 无关）；wx 仅用于在多种可行边/多个起跳落点中选最省位移的执行方式。
        动态约束：失败学习、冷却中的绳、选怪时绳须落在注意力框始终生效；绳冷却期间禁止再按方向硬顶重试。旧地图无图才退回 legacy。"""
        cur = self.current_platform
        if self._local_fallback or cur is None or target is None or target.id == cur.id:
            return None
        if not self.has_map or not self._has_platform_graph or cur.id == TEMP_PLATFORM_ID or target.id == TEMP_PLATFORM_ID:
            return self._available_transition_legacy(target, wx, now, require_rope_bubble=require_rope_bubble, world=world)
        edges = self._platform_edges_between(cur, target)
        priority = {JUMP_UP: 0, DROP_DOWN: 1, CLIMB_UP: 2, CLIMB_DOWN: 3}
        candidates: list[tuple[float, int, str, Rope | None]] = []
        if not self._transition_blocked(cur, target, JUMP_UP, now):
            plan = self._best_jump_plan(cur, target, wx)
            if plan is not None:
                candidates.append((float(plan["travel"]), priority[JUMP_UP], JUMP_UP, None))
        for edge_order, edge in enumerate(edges):
            kind = str(edge["kind"])
            if kind == DROP_DOWN:
                if self._transition_blocked(cur, target, DROP_DOWN, now):
                    continue
                drop_x = self._best_drop_x(cur, target, wx)
                if drop_x is not None:
                    candidates.append((abs(drop_x - float(wx)), priority[DROP_DOWN], DROP_DOWN, None))
            elif kind in (CLIMB_UP, CLIMB_DOWN):
                if kind == CLIMB_DOWN and self._transition_blocked(cur, target, CLIMB_DOWN, now):
                    continue
                rope = self._pick_edge_rope(cur, target, edge, wx, now, require_rope_bubble=require_rope_bubble, world=world)
                if rope is not None:
                    candidates.append((abs(float(rope.x) - float(wx)), priority[kind], kind, rope))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        _travel, _order, kind, rope = candidates[0]
        return kind, rope

    def _available_transition_legacy(self, target: Platform, wx: float, now: float, *, require_rope_bubble: bool = False,
                                     world: WorldPos | None = None) -> tuple[str, Rope | None] | None:
        """无地图/临时局部平台后备：没有静态图，沿用按当前 wx 的坡面高度/近端绳判定。"""
        """当前平台 -> target 的一步换层：可跳上/下跳，或经可用绳子；选怪时绳子还须落在当前注意力框内。"""
        cur = self.current_platform
        if self._local_fallback or cur is None or target is None or target.id == cur.id:
            return None
        dy_up = self._transition_dy_up(cur, target, wx)   # >0：目标更高，单位 minimap mm（坡面按 x 插值）
        cfg = self.cfg
        if dy_up > _EPS:
            jump_max_height_mm = float(cfg.jump_max_height_px) / float(cfg.px_per_mm_y)
            # 失败学习：该 source->target 的 JUMP_UP 曾落错平台且仍在冷却 -> 不再把它当可达跳点。
            if (dy_up <= jump_max_height_mm + _EPS and self._jump_direction(cur, target, wx) is not None
                    and not self._transition_blocked(cur, target, JUMP_UP, now)):
                return JUMP_UP, None
            rope = self._nearest_rope(cur, target, wx, now, require_bubble=require_rope_bubble, world=world)
            if rope is not None:
                return CLIMB_UP, rope
            return None
        if dy_up < -_EPS:                  # 目标更低
            lo, hi = max(cur.x1, target.x1), min(cur.x2, target.x2)
            if lo <= hi + _EPS and not self._transition_blocked(cur, target, DROP_DOWN, now):
                return DROP_DOWN, None    # 正下方有重叠区间且该下跳路线未被失败学习封锁 -> 可下跳
            rope = self._nearest_rope(target, cur, wx, now, require_bubble=require_rope_bubble, world=world)
            if rope is not None and not self._transition_blocked(cur, target, CLIMB_DOWN, now):
                return CLIMB_DOWN, rope
            return None
        return None

    def _pick_idle_destination(self, world: WorldPos, now: float):
        """PATROL 无战斗候选时立即选下一个可达平台；冷却只影响优先级，绝不原地等冷却解禁。

        选择优先级（只影响本函数，不改战斗选怪/换层判定）：
          1. 未访问过的可达平台（_visited_platform_ids）最优先；即使它带有普通/重访冷却也照去（失败路线由 _available_transition 的失败学习单独封锁）；
          2. 其次已访问且当前不在普通/重访冷却中的平台；
          3. 若可达平台全都还在冷却：不等待，仍立即从这些平台中按 score 选一个离开当前台；
          4. 同级 score = distance_to(玩家) + (是刚来的 _came_from_platform_id ? revisit_penalty_mm : 0)，并列按 id 字典序。
        """
        cur = self.current_platform
        self._last_idle_pick_info = info = {
            "current": None if cur is None else str(cur.id),
            "came_from": self._came_from_platform_id,
            "revisit_blocked": [],      # 可达但仍在重访冷却中的候选（仅诊断；不再是硬禁选）
            "normal_blocked": [],       # 可达但仍在普通冷却中的候选（仅诊断）
            "next_ready_at": None,      # 仅诊断：若硬等，最早何时有冷却候选；调度不再使用
            "candidates": [],
        }
        if cur is None:
            return None
        cfg = self.cfg
        wx, wy = float(world.x), float(world.y)
        prefer_unvisited = bool(cfg.idle_prefer_unvisited)
        penalty_mm = float(cfg.idle_revisit_penalty_mm)
        best = None
        best_key = None
        ready_times: list[float] = []
        for p in self.platforms:
            pid = str(p.id)
            if pid == str(cur.id):
                continue
            normal_until = float(self._platform_cd.get(pid, float("-inf")))
            revisit_until = float(self._revisit_cd.get(pid, float("-inf")))
            normal_cooled = normal_until > float(now) + _EPS
            revisit_cooled = revisit_until > float(now) + _EPS
            # 绳冷却必须是硬门控：对准失败后若把冷却绳当兜底反复重选，会每0.3s重按方向形成按键风暴。
            # 平台冷却可以只降优先级；绳冷却期间此静态边暂不可用，无其他边时原地保持且不发任何键，等安全冷却结束再由每帧重试自动接管。
            avail = self._available_transition(p, wx, now)
            if avail is None:
                continue
            cooled = normal_cooled or revisit_cooled
            if normal_cooled:
                info["normal_blocked"].append(pid)
            if revisit_cooled:
                info["revisit_blocked"].append(pid)
            if normal_cooled or revisit_cooled:
                ready_times.append(max(normal_until if normal_cooled else float(now),
                                       revisit_until if revisit_cooled else float(now)))
            dist = float(p.distance_to(wx, wy))
            unvisited = pid not in self._visited_platform_ids
            revisit = pid == self._came_from_platform_id
            score = dist + (penalty_mm if revisit else 0.0)
            if prefer_unvisited and unvisited:
                tier = 0
            elif not cooled or unvisited:
                tier = 1
            else:
                tier = 2                       # 已访问且冷却：最后备选，但宁可立刻换台也不原地等
            key = (tier, score, pid)
            info["candidates"].append({"id": pid, "distance": dist, "score": score, "unvisited": unvisited,
                                       "revisit": revisit, "kind": avail[0], "cooled": cooled, "tier": tier,
                                       "normal_cooled": normal_cooled, "revisit_cooled": revisit_cooled,
                                       "rope_id": None if avail[1] is None else avail[1].id})
            if best_key is None or key < best_key:
                best_key = key
                best = (p, avail[0], avail[1])
                info.update({"chosen": pid, "distance": dist, "score": score, "unvisited": unvisited,
                             "revisit": revisit, "penalty": penalty_mm if revisit else 0.0, "cooled": cooled,
                             "normal_cooled": normal_cooled, "revisit_cooled": revisit_cooled,
                             "rope_id": None if avail[1] is None else avail[1].id, "tier": tier})
        info["next_ready_at"] = min(ready_times) if ready_times else None
        return best

    def _platform_end_tolerance(self, p: Platform) -> float:
        """PATROL 扫描判定到端的内缩距离：同时受绝对容差、扫描边缘安全距离与平台宽度比例约束。
        - 基础容差 platform_end_tol_mm；
        - 扫描安全内缩 patrol_scan_edge_safety_mm（默认 5mm≈79px），提前松方向避免冲过坡边跌落；
        - 两者都不得超过平台宽度的 platform_end_tol_ratio 倍，窄平台仍能扫到两端而不被误判成单点。
        合成单测里 platform_end_tol_mm=6 大于默认安全距离 5 时结果与旧逻辑完全一致。
        """
        ratio = float(self.cfg.platform_end_tol_ratio)
        base = min(float(self.cfg.platform_end_tol_mm), p.width * ratio)
        safety = min(float(self.cfg.patrol_scan_edge_safety_mm), p.width * ratio)
        return max(1e-6, base, safety)

    def _uses_screen_visibility_scan(self, p: Platform | None) -> bool:
        """真实地图且正常地图模式：PATROL 扫描按“平台左右临界点是否在屏幕内出现过”判定。"""
        return bool(self.has_map and p is not None and p.id != TEMP_PLATFORM_ID and not self._local_fallback)

    def _platform_end_screen_x(self, p: Platform, anchor: tuple[float, float], world: WorldPos) -> tuple[float, float]:
        """把当前平台世界 x 的左右端点投到客户区像素：与怪/平台绘制同一套 ax + (world_x - player_world_x)*px_per_mm_x。"""
        ax = float(anchor[0])
        wx = float(world.x)
        scale = float(self.cfg.px_per_mm_x)
        return ax + (float(p.x1) - wx) * scale, ax + (float(p.x2) - wx) * scale

    def _mark_screen_visible_ends(self, p: Platform, anchor: tuple[float, float], world: WorldPos,
                                  viewport_width: float, now: float) -> bool:
        """只要左/右临界点在屏幕 [0, viewport_width] 内出现过就永久记该侧已扫到（本次平台扫描内累计）。
        两侧都出现过即算扫完当前平台；不再要求角色走到平台两端。返回本次是否有新端点首次入屏。"""
        if viewport_width <= 0.0:
            return False
        left_x, right_x = self._platform_end_screen_x(p, anchor, world)
        changed = False
        if not self._scan_done["left"] and -_EPS <= left_x <= viewport_width + _EPS:
            self._scan_done["left"] = True
            changed = True
            self._emit(f"PATROL_ENDPOINT_VISIBLE platform={p.id} side=LEFT screen_x={left_x:.1f} viewport=[0,{viewport_width:g}]")
        if not self._scan_done["right"] and -_EPS <= right_x <= viewport_width + _EPS:
            self._scan_done["right"] = True
            changed = True
            self._emit(f"PATROL_ENDPOINT_VISIBLE platform={p.id} side=RIGHT screen_x={right_x:.1f} viewport=[0,{viewport_width:g}]")
        return changed

    def _init_scan(self, anchor: tuple[float, float], world: WorldPos, now: float, viewport_width: float = 1366.0) -> None:
        cur = self.current_platform
        assert cur is not None
        if self._uses_screen_visibility_scan(cur):
            # 真实地图：屏幕上已出现过的左右临界点直接算扫到；宽台若两端当前同时可见 -> 当帧完成，零步数待机。
            self._scan_done = {"left": False, "right": False}
            self._mark_screen_visible_ends(cur, anchor, world, float(viewport_width), now)
            if self._scan_done["left"] and self._scan_done["right"]:
                self._enter_idle(now, "platform_ends_visible")
            else:
                self.phase = "SCAN"
            return
        # 无地图/临时局部平台没有可靠世界平台几何：保留原来的世界 x 到端判定。
        tol = self._platform_end_tolerance(cur)
        wx = float(world.x)
        self._scan_done = {"left": wx <= cur.x1 + tol + _EPS, "right": wx >= cur.x2 - tol - _EPS}
        if self._scan_done["left"] and self._scan_done["right"]:
            self._enter_idle(now, "platform_single_point")
        else:
            self.phase = "SCAN"

    def _enter_idle(self, now: float, reason: str) -> None:
        self.phase = "IDLE"
        self._patrol_hold = None
        self._scan_ref_x = None
        self._scan_ref_t = None
        self._idle_elapsed = 0.0
        self._idle_last_t = float(now)
        self._idle_delay = 0.0             # 取消原地等待：本帧/下一拍立即尝试离开去相邻平台
        self._idle_keep_sig = None
        pid = self.current_platform.id if self.current_platform is not None else "?"
        self._emit(f"PATROL_SCAN_DONE platform={pid} reason={reason} -> IDLE（无原地等待，立即选邻台离开）")
        # 完成一轮巡逻仍无候选：扩大一档注意力框（下一帧按新框重选；上限 full_screen）。
        old_level = self.bubble_level
        if old_level + 1 < len(self.cfg.bubble_scales):
            self.bubble_level = old_level + 1
            rx, ry = self.bubble_radii()
            span = "full_screen" if math.isinf(rx) else f"rx={rx:g} ry={ry:g}"
            self._emit(f"BUBBLE_EXPAND level={old_level}->{self.bubble_level} {span} reason={reason}")

    def _continue_pending_jump_retry(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float):
        """上一次 JUMP_UP 失败且还有重试额度：以当前实际落点平台为新起跳点，对同一目标重新发起 JUMP_UP。
        返回 (cmd, release, fight) 或 None（无待重试/无法从当前落点再跳时已收尾并返回 None 让正常 PATROL 继续）。"""
        ctx = self._jump_retry
        if not ctx or not ctx.get("awaiting_retry"):
            return None
        target = self._platform_by_id(ctx.get("target_id"))
        cur = self.current_platform
        if target is None or cur is None or cur.id == target.id or cur.id == TEMP_PLATFORM_ID or self._platform_cooled(target, now):
            if target is not None:
                self._finish_jump_failure(target, now, "retry_unavailable_from_landing")
            else:
                self._jump_retry = None
            return None
        avail = self._available_transition(target, float(world.x), now, world=world)
        if avail is None or avail[0] != JUMP_UP:
            self._finish_jump_failure(target, now, "retry_jump_unavailable_from_landing")
            return None
        total = int(self.cfg.jump_retry_count) + 1
        failures = int(ctx.get("failures", 0))
        attempt_no = failures + 1                       # 第1次失败后下一次是第2次尝试
        self._emit(f"JUMP_RETRY target={target.id} attempt={attempt_no}/{total} from={cur.id} based_on_landing={cur.id} world=({float(world.x):.2f},{float(world.y):.2f})")
        ctx["awaiting_retry"] = False
        cmd = self._begin_transition(obs, anchor, world, now, target, JUMP_UP, None, reason="jump_retry")
        if self.state == TRANSITION:
            return cmd, True, None
        # 理论上 _available_transition 已校验方向，不会失败；兜底清上下文避免悬挂。
        self._jump_retry = None
        return None

    def _update_patrol(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float):
        # 0a) 即使有待执行的跳跃重试，也先处理实际落点平台（当前台）上已经确认的怪：先打眼前的，不为重试弃战。
        pending_retry = bool(self._jump_retry and self._jump_retry.get("awaiting_retry"))
        if pending_retry:
            urgent = self._choose_target(obs, anchor, world, now, same_only=True)
            if urgent is not None and urgent is not _TARGET_HOLD:
                release = self._clear_patrol_hold()
                self._enter_fight("monster_on_landing_platform", now)   # 进入战斗会丢弃旧跳跃重试上下文
                cmd2, release2, fight2 = self._update_fight(obs, anchor, world, now)
                return cmd2, bool(release or release2), fight2
        # 0b) 当前台没有已确认可打的怪：上一跳失败且仍有重试额度时，再从实际落点重跳原目标平台。
        retry_result = self._continue_pending_jump_retry(obs, anchor, world, now)
        if retry_result is not None:
            return retry_result
        # 1) 当前注意力框内选怪：同层最近优先 -> FIGHT；只有同层为空才选可达异层最近 -> 一步 TRANSITION。
        cand = self._choose_target(obs, anchor, world, now)
        if cand is _TARGET_HOLD:
            return None, False, None
        if cand is not None:
            if cand.route_type == "same_platform":
                release = self._clear_patrol_hold()
                self._enter_fight("monster_reachable_on_platform", now)
                cmd2, release2, fight2 = self._update_fight(obs, anchor, world, now)
                return cmd2, bool(release or release2), fight2
            cmd = self._begin_candidate_transition(obs, anchor, world, now, cand)
            return cmd, True, None
        # 2) 当前框内没有任何可达怪 -> 当前平台扫描（真实地图：左右临界点在屏幕上出现过即算扫到）；扫完才待机/找邻台。
        if self.phase == "ENTER":
            cur = self.current_platform
            if self._uses_screen_visibility_scan(cur) and self._platform_in_cooldown(cur, now):
                # 人已经回到仍在冷却的平台（兜底回访/落点纠正等）：不再花时间重扫一遍，立刻找别的平台离开。
                self._emit(f"PATROL_SKIP platform={cur.id} reason=current_platform_cooling -> 不重扫冷却中的当前台，立即离开去别的平台")
                self._enter_idle(now, "current_platform_cooling")
            else:
                self._init_scan(anchor, world, now, float(obs.viewport_width))
        if self.phase == "SCAN":
            return self._update_scan(anchor, world, now, float(obs.viewport_width))
        if self.phase == "IDLE":
            return self._update_idle(obs, anchor, world, now)
        return None, False, None

    def _update_scan(self, anchor: tuple[float, float], world: WorldPos, now: float, viewport_width: float = 1366.0):
        cur = self.current_platform
        assert cur is not None
        tol = self._platform_end_tolerance(cur)
        wx = float(world.x)
        ax = float(anchor[0])
        viewport_width = float(viewport_width)
        use_visibility = self._uses_screen_visibility_scan(cur)
        if use_visibility:
            # 新规则（真实地图）：左右临界点只要在屏幕内出现过就记该侧完成；两端都出现过立即结束扫描，不要求走到端头。
            self._mark_screen_visible_ends(cur, anchor, world, viewport_width, now)
        else:
            # 无地图/局部临时平台后备：没有世界平台 x1/x2 可信投影，仍按世界 x 近端 + 屏幕边缘带近似。
            if wx <= cur.x1 + tol + _EPS:
                self._scan_done["left"] = True
            if wx >= cur.x2 - tol - _EPS:
                self._scan_done["right"] = True
            edge = float(self.cfg.patrol_viewport_edge_px)
            if edge > 0.0 and viewport_width > 0.0:
                if not self._scan_done["right"] and ax >= viewport_width - edge:
                    self._scan_done["right"] = True
                    self._emit(f"PATROL_VIEWPORT_EDGE dir=RIGHT ax={ax:.1f}>={viewport_width - edge:.1f} 卷轴已到最右 -> 不再向右走")
                if not self._scan_done["left"] and ax <= edge:
                    self._scan_done["left"] = True
                    self._emit(f"PATROL_VIEWPORT_EDGE dir=LEFT ax={ax:.1f}<={edge:.1f} 卷轴已到最左 -> 不再向左走")
        # 闭式防无限走：方向键确实按着却长时间没有前进 -> 该端视作到头/被挡，扫另一端；两端都如此则待机。
        if self._patrol_hold is not None and self._scan_ref_x is not None and self._scan_ref_t is not None:
            if abs(wx - self._scan_ref_x) >= float(self.cfg.scan_stall_min_progress_mm) - _EPS:
                self._scan_ref_x, self._scan_ref_t = wx, now
            elif now - self._scan_ref_t + _EPS >= float(self.cfg.scan_stall_sec):
                stuck_dir = self._patrol_hold[1]
                self._scan_done[stuck_dir] = True
                self._emit(f"PATROL_SCAN_STALL dir={stuck_dir.upper()} 连续{float(self.cfg.scan_stall_sec):g}s前进<{float(self.cfg.scan_stall_min_progress_mm):g}mm -> 该端视作到头/受阻")
                self._patrol_hold = None
                self._scan_ref_x = None
                self._scan_ref_t = None
                if self._scan_done["left"] and self._scan_done["right"]:
                    self._enter_idle(now, "both_ends_visited_or_stalled")
                    return None, True, None
        if self._scan_done["left"] and self._scan_done["right"]:
            release = self._clear_patrol_hold()
            self._enter_idle(now, "platform_ends_visible" if use_visibility else "both_ends_visited")
            return None, release, None
        candidates: list[tuple[float, int, str]] = []
        if not self._scan_done["left"]:
            dist = abs(wx - cur.x1)
            candidates.append((dist, 0 if self.facing == DIR_LEFT else 1, DIR_LEFT))
        if not self._scan_done["right"]:
            dist = abs(cur.x2 - wx)
            candidates.append((dist, 0 if self.facing == DIR_RIGHT else 1, DIR_RIGHT))
        want = min(candidates)[2]
        cmd = None
        if self._patrol_hold is None or self._patrol_hold[1] != want:
            cmd = self._make_command("MOVE", self._dir_timeline(want, "patrol_scan_hold"))
            self._patrol_hold = (cmd.token, want)
            self._scan_ref_x, self._scan_ref_t = wx, now
            self.facing = want
            self._emit(f"PATROL_SCAN platform={cur.id} dir={want.upper()} remaining_ends="
                       f"{','.join(k for k in ('left', 'right') if not self._scan_done[k])}")
        return cmd, False, None

    def _update_idle(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float):
        last = self._idle_last_t if self._idle_last_t is not None else now
        dt = max(0.0, now - last)
        self._idle_last_t = now
        self._idle_elapsed += dt
        if self._idle_elapsed + _EPS < self._idle_delay:
            return None, False, None
        dest = self._pick_idle_destination(world, now)
        info = self._last_idle_pick_info or {}
        if dest is None:
            # 没有任何一步可达邻台（单台/所有路线都被失败学习封锁）：只能原地保持，但绝不按倒计时睡等冷却；
            # 每帧仍会优先检查刷怪，同样的不可达状态只记录一次避免刷屏。
            pid = self.current_platform.id if self.current_platform is not None else "?"
            sig = (pid, tuple(info.get("revisit_blocked") or ()), tuple(info.get("normal_blocked") or ()))
            if sig != self._idle_keep_sig:
                self._idle_keep_sig = sig
                self._emit(f"IDLE_KEEP platform={pid} reason=no_adjacent_available -> 无可达邻台，原地保持（不等待冷却，每帧重试）")
            return None, False, None
        self._idle_keep_sig = None
        target, kind, rope = dest
        tags = ["unvisited" if info.get("unvisited") else "visited"]
        cooled_tags = []
        if info.get("normal_cooled"):
            cooled_tags.append("normal")
        if info.get("revisit_cooled"):
            cooled_tags.append("revisit")
        if cooled_tags:
            tags.append("cooled_ignored_to_leave=" + "+".join(cooled_tags))
        if info.get("revisit"):
            tags.append(f"came_from_penalty={float(info.get('penalty', 0.0)):g}mm")
        tags.append(f"dist={float(info.get('distance', 0.0)):.2f}mm score={float(info.get('score', 0.0)):.2f}mm")
        blocked = list(info.get("revisit_blocked") or ())
        if blocked:
            tags.append("revisit_cooling=" + ",".join(blocked))
        self._emit(f"IDLE_WAKE waited={self._idle_elapsed:.2f}s -> 立即选择相邻平台 {target.id} ({' '.join(tags)})")
        cmd = self._begin_transition(obs, anchor, world, now, target, kind, rope, reason="idle_timeout")
        return cmd, True, None

    # ================================================================== 状态 3：TRANSITION
    def _cool_platform(self, p: Platform, now: float, reason: str) -> float:
        cfg = self.cfg
        cd = float(self.rng.uniform(cfg.platform_cooldown_min_sec, cfg.platform_cooldown_max_sec))
        until = now + cd
        self._platform_cd[p.id] = until
        self._emit(f"COOLDOWN platform={p.id} {cd:.2f}s reason={reason}")
        return until

    def _cool_rope(self, r: Rope, now: float, reason: str) -> float:
        cfg = self.cfg
        cd = float(self.rng.uniform(cfg.rope_cooldown_min_sec, cfg.rope_cooldown_max_sec))
        until = now + cd
        self._rope_cd[r.id] = until
        self._emit(f"COOLDOWN rope={r.id} {cd:.2f}s reason={reason}")
        return until

    def _clear_transition_fields(self) -> None:
        self.transition_kind = None
        self.target_platform = None
        self._rope = None
        self._t0 = None
        self._phase_token = None
        self._land_samples = []
        self._land_started_at = None
        self._jump_dir = None
        self._jump_move_token = None
        self._jump_takeoff_x = None
        self._jump_approach_dir = None
        self._jump_settle_until = None
        self._drop_x = None
        self._drop_move_token = None
        self._drop_dir = None
        self._drop_release_at = None
        self._align_hold = None
        self._align_seen_active = False
        self._align_ref_x = None
        self._align_ref_t = None
        self._align_settling = False
        self._align_release_at = None
        self._align_no_visual_since = None
        self._align_tol = None
        self._align_width = None
        self._align_pause_until = None
        self._grab_token = None
        self._descent_token = None

    def _return_to_patrol(self, reason: str):
        kind = self.transition_kind
        ctx = self._jump_retry
        if ctx is not None and not ctx.get("awaiting_retry") and not ctx.get("landed"):
            self._jump_retry = None      # 非“已排队的跳跃重试”（如 tracking_lost/方向异常中止）：丢弃本次跳跃上下文
        self._clear_transition_fields()
        self.state = PATROL
        self.phase = "ENTER"
        self._patrol_hold = None
        self._fight_hold = None
        self._target_id = None
        self._target_last_seen_at = None
        self._target_hold_announced = False
        self.bubble_level = 0
        self._scan_done = {"left": False, "right": False}
        self._scan_ref_x = None
        self._scan_ref_t = None
        self._idle_elapsed = 0.0
        self._idle_last_t = None
        pid = self.current_platform.id if self.current_platform is not None else "?"
        self._emit(f"STATE {TRANSITION}[{kind}] -> {PATROL} reason={reason} platform={pid}")
        return None, True

    def _finish_transition(self, target: Platform, reason: str):
        kind = self.transition_kind
        old = self.current_platform
        old_id = None if old is None else str(old.id)
        self.current_platform = target
        # 成功落到目标台：此前对它的巡逻/重访冷却已消费完毕，清除旧冷却；以后从这台离开才重新计时。
        self._platform_cd.pop(str(target.id), None)
        self._revisit_cd.pop(str(target.id), None)
        # 换层成功才更新“刚来自哪个平台”；失败 _return_to_patrol 不会污染来源记忆/已访问集合。
        if old is not None and old_id != TEMP_PLATFORM_ID and old_id != str(target.id):
            self._came_from_platform_id = old_id
        elif old is not None and old_id == TEMP_PLATFORM_ID:
            self._came_from_platform_id = None
        self._note_platform_visited(target)
        self._target_id = None
        self._target_last_seen_at = None
        self._target_hold_announced = False
        if kind == JUMP_UP:
            ctx = self._jump_retry
            if ctx is not None and ctx.get("target_id") == str(target.id) and ctx.get("active"):
                # 先记为“已落上”，但保留上下文：若随后实际世界坐标显示落点并不是 target，_resync 会回滚并计为跳跃失败。
                ctx["landed"] = True
                ctx["awaiting_retry"] = False
                ctx["active"] = False
        self._clear_transition_fields()
        self.state = PATROL
        self.phase = "ENTER"
        self._patrol_hold = None
        self._fight_hold = None
        self._scan_done = {"left": False, "right": False}
        self._scan_ref_x = None
        self._scan_ref_t = None
        self._idle_elapsed = 0.0
        self._idle_last_t = None
        self._emit(f"STATE {TRANSITION}[{kind}] -> {PATROL} reason={reason} on={target.id}")
        return None, True

    def _begin_transition(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float,
                          target: Platform, kind: str, rope: Rope | None, *, reason: str) -> NavCommand | None:
        cur = self.current_platform
        assert cur is not None
        self._begin_jump_tracking(cur, target, kind)
        prev = self.state
        self.state = TRANSITION
        self.transition_kind = kind
        self.target_platform = target
        self._rope = rope
        self._t0 = now
        self._phase_token = None
        self._land_samples = []
        self._land_started_at = None
        self._ax_hist = [(now, float(anchor[0]))]
        self.facing = DIR_RIGHT
        # 离开当前平台 -> 当前平台进 5~10s 冷却，之后选目标时跳过它
        self._cool_platform(cur, now, "left")
        # 额外「刚离开」记忆：仅供 PATROL 待机选邻台时避免马上原路返回，比普通目标冷却更长且独立。
        revisit_sec = float(self.cfg.idle_revisit_cooldown_sec)
        if revisit_sec > 0.0 and cur.id != TEMP_PLATFORM_ID:
            until = float(now) + revisit_sec
            prev_until = self._revisit_cd.get(str(cur.id), float("-inf"))
            self._revisit_cd[str(cur.id)] = max(prev_until, until)
            self._emit(f"REVISIT_HOLD platform={cur.id} {revisit_sec:.2f}s reason=just_left")
        rope_txt = f" rope={rope.id}" if rope is not None else ""
        self._emit(f"STATE {prev} -> {TRANSITION}[{kind}] target={target.id}{rope_txt} reason={reason}")
        ax, ay = anchor
        wx = float(world.x)
        feet = ay + float(self.cfg.feet_offset_y_px)
        if kind == JUMP_UP:
            self._jump_move_token = None
            self._jump_settle_until = None
            self._jump_takeoff_x = None
            self._jump_approach_dir = None
            self.phase = "JUMP_RUN"
            if self._has_platform_graph:
                plan = self._best_jump_plan(cur, target, wx)
                if plan is None:            # 理论不会发生：_available_transition 已校验静态图边
                    self._cool_platform(target, now, "jump_no_graph_plan")
                    return self._return_to_patrol("jump_no_graph_plan")[0]
                self._jump_dir = str(plan["direction"])
                self._jump_takeoff_x = float(plan["takeoff_x"])
                self._jump_approach_dir = plan["approach"]
                approach_txt = "原地" if self._jump_approach_dir is None else f"沿平台向{self._jump_approach_dir.upper()}走到"
                self._emit(f"JUMP_PLAN target={target.id} jump_dir={self._jump_dir.upper()} takeoff_x={self._jump_takeoff_x:.2f} "
                           f"range=[{plan['range'][0]:.2f},{plan['range'][1]:.2f}] approach={self._jump_approach_dir or 'NONE'} "
                           f"travel={float(plan['travel']):.2f}mm ({approach_txt}可行起跳区)")
            else:
                self._jump_dir = self._jump_direction(cur, target, wx)
                if self._jump_dir is None:  # 旧地图/合成无图：沿用实时方向判定
                    self._cool_platform(target, now, "jump_no_direction")
                    return self._return_to_patrol("jump_no_direction")[0]
        elif kind == DROP_DOWN:
            if self._has_platform_graph:
                self._drop_x = self._best_drop_x(cur, target, wx)
                if self._drop_x is None:
                    self._cool_platform(target, now, "drop_no_graph_point")
                    return self._return_to_patrol("drop_no_graph_point")[0]
            else:
                lo, hi = max(cur.x1, target.x1), min(cur.x2, target.x2)
                self._drop_x = min(max(wx, lo), hi)
            self._drop_move_token = None
            self._drop_release_at = None
            self.phase = "DROP_POSITION" if abs(wx - self._drop_x) > float(self.cfg.drop_point_tol_mm) + _EPS else "DROP_WAIT_RELEASE"
        elif kind == CLIMB_UP:
            self.phase = "ROPE_ALIGN"
            self._reset_align_fields()
            self._grab_failures = 0
            self._grab_token = None
        elif kind == CLIMB_DOWN:
            self.phase = "ROPE_ALIGN"
            self._reset_align_fields()
        else:
            raise ValueError(f"未知换层类型 {kind!r}")
        return self._update_transition(obs, anchor, world, now)[0]

    def _reset_align_fields(self) -> None:
        self._align_hold = None
        self._align_seen_active = False
        self._align_ref_x = None
        self._align_ref_t = None
        self._align_settling = False
        self._align_release_at = None
        self._align_no_visual_since = None
        self._align_tol = None
        self._align_width = None
        self._align_pause_until = None

    def _update_transition(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float):
        kind = self.transition_kind
        if kind == JUMP_UP:
            return self._update_jump_up(obs, anchor, world, now)
        if kind == DROP_DOWN:
            return self._update_drop_down(obs, anchor, world, now)
        if kind == CLIMB_UP:
            return self._update_climb_up(obs, anchor, world, now)
        if kind == CLIMB_DOWN:
            return self._update_climb_down(obs, anchor, world, now)
        return None, True

    # ------------------------------------------------------------------ 落地 y 稳定 / 落点确认
    def _push_land_sample(self, now: float, feet: float) -> None:
        self._land_samples.append((float(now), float(feet)))
        cutoff = now - 0.8
        while len(self._land_samples) > 4 and self._land_samples[0][0] < cutoff:
            self._land_samples.pop(0)

    def _landing_stable(self, now: float) -> bool:
        """脚底 y 在最近 land_stable_sec 窗口内极差 <= land_stable_tol_px，且已过最短腾空观察窗。"""
        cfg = self.cfg
        if self._land_started_at is None or now - self._land_started_at + _EPS < float(cfg.land_min_air_sec):
            return False
        window = float(cfg.land_stable_sec)
        recent = [(t, y) for t, y in self._land_samples if t >= now - window - _EPS]
        if len(recent) < 3:
            return False
        span = recent[-1][0] - recent[0][0]
        if span + _EPS < window * 0.70:
            return False
        ys = [y for _t, y in recent]
        return (max(ys) - min(ys)) <= float(cfg.land_stable_tol_px) + _EPS

    def _landed_on(self, target: Platform, world: WorldPos) -> bool:
        cfg = self.cfg
        if world is None:
            return False
        wx = float(world.x)
        # 坡面：落点高度取落点 x 处的平台折线高度；平地 y_at 恒为 p.y，保持旧行为。
        if abs(float(world.y) - float(target.y_at(wx))) > float(cfg.platform_land_y_tol_mm) + _EPS:
            return False
        margin = float(cfg.platform_land_x_margin_mm)
        return target.x1 - margin <= wx <= target.x2 + margin

    def _direction_into_platform(self, target: Platform, wx: float) -> str:
        wx = float(wx)
        if wx < target.x1 - _EPS:
            return DIR_RIGHT
        if wx > target.x2 + _EPS:
            return DIR_LEFT
        if wx < target.center_x - _EPS:
            return DIR_RIGHT
        if wx > target.center_x + _EPS:
            return DIR_LEFT
        return self.facing

    # ------------------------------------------------------------------ JUMP_UP
    def _update_jump_up(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float):
        target = self.target_platform
        assert target is not None
        cfg = self.cfg
        direction = self._jump_dir
        assert direction in (DIR_LEFT, DIR_RIGHT)
        ax, ay = anchor
        feet = ay + float(cfg.feet_offset_y_px)
        wx = float(world.x)
        if self.phase == "JUMP_RUN":
            approach = self._jump_approach_dir
            planned_x = self._jump_takeoff_x
            if approach is not None and planned_x is not None:
                reached = wx >= planned_x - _EPS if approach == DIR_RIGHT else wx <= planned_x + _EPS
                if not reached:
                    cmd = None
                    if self._jump_move_token is None:
                        cmd = self._make_command("MOVE", self._dir_timeline(approach, "jump_reposition_hold"))
                        self._jump_move_token = cmd.token
                        self.facing = approach
                    return cmd, False
                if approach != direction:
                    pause = float(cfg.jump_reverse_pause_sec)
                    if self._jump_settle_until is None:
                        self._jump_settle_until = now + pause
                        self._jump_move_token = None
                        self._emit(f"JUMP_REPOSITION_DONE target={target.id} x={wx:.2f} takeoff_x={planned_x:.2f} "
                                   f"-> 松开{approach.upper()} {pause:.2f}s后反向{direction.upper()}+jump")
                        return None, True
                    if now + _EPS < self._jump_settle_until:
                        return None, False
            dist = (target.x1 - wx) if direction == DIR_RIGHT else (wx - target.x2)   # minimap mm
            dist_px = dist * float(cfg.px_per_mm_x)
            # 有图：已到规划起跳点（或规划为原地）即起跳；旧地图无图仍按实时触发带阈值。
            if planned_x is not None or dist_px <= float(cfg.jump_band_max_px) + _EPS:
                cmd = self._make_command(JUMP_UP, self._jump_timeline(direction), continuous=True)
                self._phase_token = cmd.token
                self._jump_move_token = None
                self.phase = "JUMP_AIR"
                self._land_started_at = now
                self._land_samples = [(now, feet)]
                self.facing = direction
                self._emit(f"JUMP_UP takeoff dir={direction.upper()} target={target.id} dist_to_edge={dist:.2f}mm({dist_px:.1f}px) -> 方向+jump 顺势起跳")
                return cmd, False
            cmd = None
            if self._jump_move_token is None:
                cmd = self._make_command("MOVE", self._dir_timeline(direction, "jump_run_up_hold"))
                self._jump_move_token = cmd.token
                self.facing = direction
            return cmd, False
        # JUMP_AIR：空中保持方向，脚底 y 重新稳定后结束
        self._push_land_sample(now, feet)
        if self._landing_stable(now):
            if self._landed_on(target, world):
                return self._finish_transition(target, "landed")
            return self._recover_landed_off_target(target, world, now, "jump_landed_off_target")
        return None, False

    # ------------------------------------------------------------------ DROP_DOWN
    def _update_drop_down(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float):
        target = self.target_platform
        assert target is not None
        cfg = self.cfg
        wx = float(world.x)
        ax, ay = anchor
        feet = ay + float(cfg.feet_offset_y_px)
        if self.phase == "DROP_POSITION":
            drop_x = float(self._drop_x)
            tol = float(cfg.drop_point_tol_mm)
            if abs(wx - drop_x) <= tol + _EPS:
                self.phase = "DROP_WAIT_RELEASE"
                self._drop_move_token = None
                return None, True       # 松开左右键
            direction = DIR_RIGHT if drop_x > wx else DIR_LEFT
            cmd = None
            if self._drop_move_token is None or self._drop_dir != direction:
                cmd = self._make_command("MOVE", self._dir_timeline(direction, "drop_position_hold"))
                self._drop_move_token = cmd.token
                self._drop_dir = direction
                self.facing = direction
            return cmd, False
        if self.phase == "DROP_WAIT_RELEASE":
            # 等执行器确认左右键已全部松开；期间不叠发 Down+Jump
            if obs.active_token is not None:
                return None, True
            self._drop_release_at = now
            self.phase = "DROP_PAUSE"
            return None, False
        if self.phase == "DROP_PAUSE":
            if now - float(self._drop_release_at if self._drop_release_at is not None else now) + _EPS < float(cfg.drop_release_pause_sec):
                return None, False
            cmd = self._make_command(DROP_DOWN, self._drop_timeline(), continuous=False)
            self._phase_token = cmd.token
            self._land_started_at = now
            self._land_samples = [(now, feet)]
            self.phase = "DROP_AIR"
            self._emit(f"DROP_DOWN release_dir_then_down+jump at x={self._drop_x:.1f} target={target.id}")
            return cmd, False
        # DROP_AIR：落地 y 稳定即结束
        self._push_land_sample(now, feet)
        if self._landing_stable(now):
            if self._landed_on(target, world):
                return self._finish_transition(target, "landed")
            return self._recover_landed_off_target(target, world, now, "drop_landed_off_target")
        return None, False

    # ------------------------------------------------------------------ 绳子粗->细对齐（CLIMB_UP / CLIMB_DOWN 共用）
    def _match_visible_rope(self, obs: Observation, anchor: tuple[float, float], world: WorldPos):
        """进入视野后用 YOLO rope 的精确 center_x/width：选离粗坐标投影最近的绳框。"""
        rope = self._rope
        if rope is None:
            return None
        expected_x = float(anchor[0]) + (rope.x - float(world.x)) * float(self.cfg.px_per_mm_x)
        best = None
        best_key = None
        for det in obs.ropes or ():
            try:
                x1, y1, x2, y2 = float(det.x1), float(det.y1), float(det.x2), float(det.y2)
            except (AttributeError, TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 + _EPS or y2 <= y1 + _EPS:
                continue
            cx, width = (x1 + x2) / 2.0, x2 - x1
            key = (abs(cx - expected_x), abs(width), cx)
            if best_key is None or key < best_key:
                best_key, best = key, (cx, width)
        return best

    def _rope_tolerance(self, width: float) -> float:
        return max(float(self.cfg.rope_tol_min_px), float(width) * float(self.cfg.rope_tol_width_ratio))

    def _issue_align_hold(self, direction: str, ax: float, now: float) -> NavCommand:
        cmd = self._make_command("CLIMB_ALIGN", self._dir_timeline(direction, "rope_align_hold"))
        self._align_hold = (cmd.token, direction)
        self._align_seen_active = False
        self._align_ref_x = float(ax)
        self._align_ref_t = float(now)
        self._align_settling = False
        self._align_release_at = None
        self._align_no_visual_since = None
        self._align_pause_until = None
        self._ax_hist = [(float(now), float(ax))]
        self.facing = direction
        return cmd

    def _release_align_hold(self, now: float) -> bool:
        self._align_hold = None
        self._align_seen_active = False
        self._align_settling = True
        self._align_release_at = float(now)
        self._align_ref_x = None
        self._align_ref_t = None
        return True

    def _fail_climb_align(self, now: float, reason: str, *, error: float | None = None, tol: float | None = None) -> tuple[None, bool]:
        rope = self._rope
        assert rope is not None
        self._cool_rope(rope, now, reason)
        gap_txt = "?" if error is None else f"{error:+.1f}px"
        tol_txt = "?" if tol is None else f"±{tol:.1f}px"
        hard = ""
        if error is not None and tol is not None and abs(error) > tol * float(self.cfg.rope_tol_hard_factor) + _EPS:
            hard = f" > tol*{float(self.cfg.rope_tol_hard_factor):g}"
        if reason == "misaligned_stop":
            self._emit(f"CLIMB_ALIGN_FAILED rope={rope.id} anchor-rope={gap_txt} tol={tol_txt}{hard} -> 未对齐严禁 Up+Jump，放弃并冷却")
        elif reason == "align_blocked":
            self._emit(f"CLIMB_ALIGN_FAILED rope={rope.id} reason=blocked 连续{float(self.cfg.rope_stuck_sec):g}s水平位移<{float(self.cfg.rope_stuck_min_move_px):g}px -> 不硬顶，放弃并冷却")
        else:
            self._emit(f"CLIMB_ALIGN_FAILED rope={rope.id} reason={reason} gap={gap_txt} tol={tol_txt} -> 放弃并冷却")
        return self._return_to_patrol(reason)

    def _update_rope_align(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float):
        rope = self._rope
        assert rope is not None
        cfg = self.cfg
        ax = float(anchor[0])
        # ---------- A. 正按着方向键接近 ----------
        if self._align_hold is not None:
            token, direction = self._align_hold
            if obs.active_token == token:
                if not self._align_seen_active:
                    self._align_seen_active = True
                    self._align_ref_x = ax
                    self._align_ref_t = now
                # 被挡住：连续 0.3s 水平位移 < 2px -> 直接失败退出，不硬顶
                if self._align_ref_x is not None and self._align_ref_t is not None:
                    if abs(ax - self._align_ref_x) >= float(cfg.rope_stuck_min_move_px) - _EPS:
                        self._align_ref_x, self._align_ref_t = ax, now
                    elif now - self._align_ref_t + _EPS >= float(cfg.rope_stuck_sec):
                        return self._fail_climb_align(now, "align_blocked")
            fine = self._match_visible_rope(obs, anchor, world)
            if fine is not None:
                self._align_tol = self._rope_tolerance(fine[1])
                self._align_width = fine[1]
                error = fine[0] - ax
                sign = 1.0 if direction == DIR_RIGHT else -1.0
                e_along = sign * error                      # 目标在行进方向前方为正
                v_along = max(0.0, sign * self._velocity_x())
                coast = v_along * float(cfg.rope_coast_lead_sec)
                predicted = e_along - coast                 # 现在松键，靠惯性滑行后的预计余量
                if predicted <= float(self._align_tol) + _EPS:
                    # 提前松方向，让惯性把角色滑进 ±tol
                    return None, self._release_align_hold(now)
            else:
                # 细坐标暂不可用：只在还很远（>80px）时按粗坐标持续跑；进入80px内先松键等待 YOLO 出现
                coarse_dist_px = abs(rope.x - float(world.x)) * float(cfg.px_per_mm_x)
                if coarse_dist_px <= float(cfg.rope_coarse_run_px) + _EPS:
                    return None, self._release_align_hold(now)
            return None, False
        # ---------- B. 已松键：等惯性停稳 ----------
        settled_now = False
        if self._align_settling:
            released_at = float(self._align_release_at if self._align_release_at is not None else now)
            window = float(cfg.rope_stop_window_sec)
            elapsed = now - released_at
            stopped = elapsed + _EPS >= window and self._displacement_over_window(now, window) <= float(cfg.rope_stop_disp_px) + _EPS
            if not stopped and elapsed + _EPS < float(cfg.rope_settle_timeout_sec):
                return None, False
            self._align_settling = False
            self._align_release_at = None
            settled_now = True
        # ---------- C. 静止：用 YOLO 细坐标做最终判定 ----------
        fine = self._match_visible_rope(obs, anchor, world)
        if fine is None:
            coarse_dist_px = abs(rope.x - float(world.x)) * float(cfg.px_per_mm_x)
            if coarse_dist_px > float(cfg.rope_coarse_run_px) + _EPS:
                self._align_no_visual_since = None
                return self._issue_align_hold(DIR_RIGHT if rope.x > float(world.x) else DIR_LEFT, ax, now), False
            if self._align_no_visual_since is None:
                self._align_no_visual_since = now
            if now - self._align_no_visual_since + _EPS >= float(cfg.rope_visual_timeout_sec):
                return self._fail_climb_align(now, "rope_not_visible")
            return None, False
        self._align_no_visual_since = None
        center_x, width = fine
        tol = self._rope_tolerance(width)
        self._align_tol, self._align_width = tol, width
        error = center_x - ax
        # 制动松开阈值用软 tol；停下后的最终判定允许硬带 tol*rope_tol_hard_factor（默认1.2倍）。
        # 主动对准按 vx*lead 预估滑行，实际停点可能比软 tol 多偏几像素；硬带内仍可安全抓绳，超过硬带才严禁 Up+Jump。
        hard_tol = tol * float(cfg.rope_tol_hard_factor)
        if abs(error) <= hard_tol + _EPS:
            self._align_pause_until = now + float(cfg.rope_release_pause_sec)
            self.phase = "ALIGN_PAUSE"
            band = "soft" if abs(error) <= tol + _EPS else "hard"
            self._emit(f"ROPE_ALIGNED rope={rope.id} anchor_x={ax:.1f} yolo_center_x={center_x:.1f} gap={error:+.1f}px<=hard±{hard_tol:.1f}px (soft±{tol:.1f}px, {band}) -> 短停{float(cfg.rope_release_pause_sec):g}s消惯性")
            return None, False
        # 静止后仍在硬带外：绝不发 Up+Jump。
        if settled_now:
            return self._fail_climb_align(now, "misaligned_stop", error=error, tol=tol)
        # 初始站位/补试等待后尚未移动：朝偏差方向起跑，再由上面的预测提前松键闭环滑入 tol。
        return self._issue_align_hold(DIR_RIGHT if error > 0 else DIR_LEFT, ax, now), False

    # ------------------------------------------------------------------ CLIMB_UP：抓绳闭环
    def _update_climb_up(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float):
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        if self.phase == "ROPE_ALIGN":
            return self._update_rope_align(obs, anchor, world, now)
        if self.phase == "ALIGN_PAUSE":
            if self._align_pause_until is not None and now + _EPS < self._align_pause_until:
                return None, False
            return self._issue_grab(anchor, now)
        if self.phase == "RETRY_WAIT":
            if obs.active_token is not None:
                return None, True            # 等 Up 真正松开
            fine = self._match_visible_rope(obs, anchor, world)
            dev_txt = ""
            if fine is not None:
                err = fine[0] - float(anchor[0])
                dev_txt = f" deviation={err:+.1f}px dir={'RIGHT' if err > 0 else ('LEFT' if err < 0 else 'CENTER')}"
            self._emit(f"CLIMB_RETRY rope={rope.id} attempt={self._grab_failures + 1}{dev_txt} -> 已松 Up，按偏差方向干净补试 1 次")
            self._reset_align_fields()
            self._ax_hist = [(now, float(anchor[0]))]
            self.phase = "ROPE_ALIGN"
            return self._update_rope_align(obs, anchor, world, now)
        if self.phase == "GRAB":
            return self._update_grab(obs, anchor, world, now)
        if self.phase == "CLIMB_DISMOUNT":
            ax, ay = anchor
            feet = ay + float(cfg.feet_offset_y_px)
            self._push_land_sample(now, feet)
            target = self.target_platform
            assert target is not None
            if self._landing_stable(now) and self._landed_on(target, world):
                return self._finish_transition(target, "climbed_to_top")
            return None, False
        return None, True

    def _issue_grab(self, anchor: tuple[float, float], now: float):
        cfg = self.cfg
        ax, ay = anchor
        feet = ay + float(cfg.feet_offset_y_px)
        cmd = self._make_command(CLIMB_UP, self._grab_timeline(), continuous=True)
        self._grab_token = cmd.token
        self.phase = "GRAB"
        self._grab_started_at = now
        self._grab_start_y = feet
        self._grab_best_y = feet
        self._grab_last_progress_at = now
        self._grab_peak_rise = 0.0
        self._grab_rose = False
        self._grab_near_since = now
        self._emit(f"CLIMB_GRAB rope={self._rope.id} anchor_x={ax:.1f} -> Up+Jump 起抓并持续按住 Up（闭环监控 y）")
        return cmd, False

    def _update_grab(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float):
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        ax, ay = anchor
        feet = ay + float(cfg.feet_offset_y_px)
        start = float(self._grab_start_y if self._grab_start_y is not None else feet)
        rise = start - feet
        self._grab_peak_rise = max(self._grab_peak_rise, rise)
        if rise >= float(cfg.rope_grab_leave_px) - _EPS:
            self._grab_rose = True
        best_y = float(self._grab_best_y if self._grab_best_y is not None else feet)
        if feet < best_y - float(cfg.rope_top_progress_eps_px) + _EPS:
            self._grab_best_y = feet
            self._grab_last_progress_at = now
        if abs(feet - start) <= float(cfg.rope_grab_near_tol_px) + _EPS:
            if self._grab_near_since is None:
                self._grab_near_since = now
        else:
            self._grab_near_since = None
        started = float(self._grab_started_at if self._grab_started_at is not None else now)
        elapsed = now - started
        # ---- 到顶：持续上升且运行>=0.8s 后，按住Up但脚底y连续0.35s不再变小 -> 立即松Up，切目标平台方向 ----
        last_progress = float(self._grab_last_progress_at if self._grab_last_progress_at is not None else started)
        still_sec = now - last_progress
        if (elapsed + _EPS >= float(cfg.rope_top_min_elapsed_sec)
                and rise >= float(cfg.rope_top_min_rise_px) - _EPS
                and still_sec + _EPS >= float(cfg.rope_top_no_improve_sec)):
            target = self.target_platform
            assert target is not None
            direction = self._direction_into_platform(target, float(world.x))
            cmd = self._make_command("CLIMB_DISMOUNT", self._dir_timeline(direction, "climb_top_direction_hold"), continuous=True)
            self._phase_token = cmd.token
            self._grab_token = None
            self.phase = "CLIMB_DISMOUNT"
            self._land_started_at = now
            self._land_samples = [(now, feet)]
            self.facing = direction
            self._emit(f"CLIMB_UP_TOP rope={rope.id} elapsed={elapsed:.2f}s>={float(cfg.rope_top_min_elapsed_sec):g}s "
                       f"net_up={rise:.1f}px y_no_longer_decreasing={still_sec:.2f}s>={float(cfg.rope_top_no_improve_sec):g}s "
                       f"-> 立即松 Up，无缝切目标平台方向 {direction.upper()} target={target.id}")
            return cmd, True
        # ---- 没抓上 A：离开起跳点后 y 回落 ----
        if self._grab_rose and feet >= start - float(cfg.rope_grab_fallback_tol_px) - _EPS:
            return self._grab_missed(now, "fell_back_to_takeoff", feet)
        # ---- 没抓上 B：起跳后在起跳点附近停留 >=0.4s ----
        if self._grab_near_since is not None and now - self._grab_near_since + _EPS >= float(cfg.rope_grab_still_fail_sec):
            return self._grab_missed(now, "stayed_near_takeoff", feet)
        return None, False

    def _grab_missed(self, now: float, reason: str, feet: float):
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        self._grab_failures += 1
        started = float(self._grab_started_at if self._grab_started_at is not None else now)
        self._emit(f"CLIMB_GRAB_MISS rope={rope.id} attempt={self._grab_failures} reason={reason} elapsed={now - started:.2f}s "
                   f"rise={self._grab_peak_rise:.1f}px -> 立即松开 Up")
        self._grab_token = None
        if self._grab_failures <= int(cfg.rope_grab_retries):
            self.phase = "RETRY_WAIT"
            return None, True
        self._cool_rope(rope, now, "grab_failed")
        return self._return_to_patrol("grab_failed")

    # ------------------------------------------------------------------ CLIMB_DOWN：下绳中途脱离
    def _update_climb_down(self, obs: Observation, anchor: tuple[float, float], world: WorldPos, now: float):
        cfg = self.cfg
        rope = self._rope
        assert rope is not None
        if self.phase == "ROPE_ALIGN":
            return self._update_rope_align(obs, anchor, world, now)
        if self.phase == "ALIGN_PAUSE":
            if self._align_pause_until is not None and now + _EPS < self._align_pause_until:
                return None, False
            ax, ay = anchor
            feet = ay + float(cfg.feet_offset_y_px)
            cmd = self._make_command(CLIMB_DOWN, self._down_timeline(), continuous=True)
            self._descent_token = cmd.token
            self._descent_started_at = now
            self._descent_start_y = feet
            self._descent_left = False
            self._descent_left_at = None
            self._descent_delay = None
            self.phase = "DESCEND"
            self._emit(f"CLIMB_DOWN rope={rope.id} anchor_x={float(anchor[0]):.1f} -> 按住 Down 滑下")
            return cmd, False
        if self.phase == "DESCEND":
            ax, ay = anchor
            feet = ay + float(cfg.feet_offset_y_px)
            start = float(self._descent_start_y if self._descent_start_y is not None else feet)
            moved = feet - start
            if not self._descent_left:
                if moved >= float(cfg.climb_down_leave_px) - _EPS:
                    self._descent_left = True
                    self._descent_left_at = now
                    self._descent_delay = float(self.rng.uniform(cfg.climb_down_slide_min_sec, cfg.climb_down_slide_max_sec))
                    self._emit(f"CLIMB_DOWN_SLIDING rope={rope.id} left_at={now - float(self._descent_started_at):.2f}s -> 计划滑行 {self._descent_delay:.2f}s 或接近目标高度时中途脱离")
                else:
                    started = float(self._descent_started_at if self._descent_started_at is not None else now)
                    if now - started + _EPS >= float(cfg.climb_down_grab_timeout_sec):
                        self._cool_rope(rope, now, "down_not_sliding")
                        self._emit(f"CLIMB_DOWN_FAILED rope={rope.id} reason=no_descent_after_{now - started:.2f}s -> 松开 Down，退出回 PATROL")
                        return self._return_to_patrol("down_not_sliding")
                    return None, False
            target = self.target_platform
            assert target is not None
            elapsed = now - float(self._descent_left_at if self._descent_left_at is not None else now)
            near_target = float(world.y) >= float(target.y_at(float(world.x))) - float(cfg.climb_down_target_tol_mm) - _EPS
            if elapsed + _EPS >= float(self._descent_delay if self._descent_delay is not None else cfg.climb_down_slide_min_sec) or near_target:
                direction = self._direction_into_platform(target, float(world.x))
                cmd = self._make_command("CLIMB_DISMOUNT", self._jump_timeline(direction), continuous=True)
                self._phase_token = cmd.token
                self._descent_token = None
                self.phase = "CLIMB_DOWN_AIR"
                self._land_started_at = now
                self._land_samples = [(now, feet)]
                self.facing = direction
                self._emit(f"CLIMB_DOWN_DETACH rope={rope.id} slid={elapsed:.2f}s near_target={near_target} -> 松开 Down，按 {direction.upper()}+Jump 中途脱离")
                return cmd, True
            return None, False
        if self.phase == "CLIMB_DOWN_AIR":
            ax, ay = anchor
            feet = ay + float(cfg.feet_offset_y_px)
            self._push_land_sample(now, feet)
            target = self.target_platform
            assert target is not None
            if self._landing_stable(now):
                if self._landed_on(target, world):
                    return self._finish_transition(target, "jump_off_landed")
                return self._recover_landed_off_target(target, world, now, "down_jump_off_missed_target")
            return None, False
        return None, True
