# -*- coding: utf-8 -*-
"""build_map 专用：从最终平台折线/绳子拓扑静态生成有向连通图（离线产物，不参与实时决策）。"""
from __future__ import annotations

from typing import Sequence

from humanlike_control import DIR_LEFT, DIR_RIGHT

from .config import NavigatorConfig
from .constants import CLIMB_DOWN, CLIMB_UP, CONNECTIVITY_VERSION, DROP_DOWN, JUMP_UP, _EPS
from .map_data import MapData, Platform, resolve_rope_attachments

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


def _merge_ranges(ranges, gap: float = 1e-9) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for lo, hi in sorted((float(a), float(b)) for a, b in ranges):
        if hi < lo:
            continue
        if out and lo <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(a, b) for a, b in out]


def _subtract_ranges(ranges, blocked) -> list[tuple[float, float]]:
    """从推断区间中扣掉已有跳跃观察覆盖的范围，返回剩余未观察部分。"""
    out = [(float(a), float(b)) for a, b in ranges]
    for blo, bhi in blocked:
        nxt: list[tuple[float, float]] = []
        for lo, hi in out:
            if bhi <= lo + 1e-9 or blo >= hi - 1e-9:
                nxt.append((lo, hi))
                continue
            if blo > lo + 1e-9:
                nxt.append((lo, blo))
            if bhi < hi - 1e-9:
                nxt.append((bhi, hi))
        out = nxt
    return out


def compute_platform_connectivity(map_data: MapData, config: NavigatorConfig | None = None,
                                  observed_edges: tuple[dict, ...] | list[dict] = ()) -> dict:
    """离线生成 map.json 连通图。优先级：实际跳跃观察 > 几何推断；推断只补观察未覆盖范围。

    observed_edges 由 build_map 从 AIR_JUMP 起落点提取；纯几何调用方不传时保持旧输出语义。
    observed 同时存在会裁剪同源同起跳范围内的几何猜测，避免同一位置同时输出互相竞争的多条线。
    """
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
    # 已观察跳跃：按源/类型/方向汇总真实起跳区间；落点平台由最终走路平台解析，未解析的调用方不会传入。
    obs_by_key: dict[tuple[str, str, str, str | None], list[list[float]]] = {}
    for ob in observed_edges or ():
        kind = str(ob.get("kind"))
        direction = None if kind == DROP_DOWN else str(ob.get("direction", DIR_RIGHT))
        key = (str(ob.get("from")), str(ob.get("to")), kind, direction)
        raw = ob.get("takeoff_ranges") if kind == JUMP_UP else ob.get("drop_ranges")
        obs_by_key.setdefault(key, []).extend([float(a), float(b)] for a, b in (raw or ()))
    # 观察占用的起跳范围：只裁剪同源推断，不跨源平台误伤。普通跳只裁剪同方向的 JUMP_UP；
    # down+jump 明确说明该范围没有向上跳，连带裁剪同源两个方向的 JUMP_UP 推断。
    blocked_jump: dict[tuple[str, str], list[tuple[float, float]]] = {}
    blocked_drop: dict[str, list[tuple[float, float]]] = {}
    for (sid, _did, kind, direction), rs in obs_by_key.items():
        merged = _merge_ranges(rs)
        if kind == JUMP_UP:
            blocked_jump.setdefault((sid, str(direction)), []).extend(merged)
        elif kind == DROP_DOWN:
            blocked_drop.setdefault(sid, []).extend(merged)
            for d in (DIR_RIGHT, DIR_LEFT):
                blocked_jump.setdefault((sid, d), []).extend(merged)

    observed_out: list[dict] = []
    for (sid, did, kind, direction) in sorted(obs_by_key, key=lambda k: (k[0], k[2], k[3] or "", k[1])):
        rs = _merge_ranges(obs_by_key[(sid, did, kind, direction)])
        if not rs:
            continue
        edge = {"from": sid, "to": did, "kind": kind,
                "takeoff_ranges" if kind == JUMP_UP else "drop_ranges": [[round(a, 4), round(b, 4)] for a, b in rs],
                "evidence": "observed_jump"}
        if kind == JUMP_UP:
            edge["direction"] = direction
        observed_out.append(edge)

    edges: list[dict] = []
    for src in platforms:
        for dst in platforms:
            if src.id == dst.id:
                continue
            for direction in (DIR_RIGHT, DIR_LEFT):
                ranges = _static_jump_takeoff_ranges(src, dst, direction, cfg)
                ranges = _subtract_ranges(ranges, blocked_jump.get((str(src.id), direction), ()))
                if ranges:
                    edges.append({"from": str(src.id), "to": str(dst.id), "kind": JUMP_UP, "direction": direction,
                                  "takeoff_ranges": [[round(a, 4), round(b, 4)] for a, b in ranges],
                                  "evidence": "inferred"})
            drops = _subtract_ranges(_static_drop_ranges(src, dst, platforms), blocked_drop.get(str(src.id), ()))
            if drops:
                edges.append({"from": str(src.id), "to": str(dst.id), "kind": DROP_DOWN,
                              "drop_ranges": [[round(a, 4), round(b, 4)] for a, b in drops],
                              "evidence": "inferred"})
            for kind in (CLIMB_UP, CLIMB_DOWN):
                rids = ropes_by_pair.get((str(src.id), str(dst.id), kind), [])
                if rids:
                    edges.append({"from": str(src.id), "to": str(dst.id), "kind": kind, "rope_ids": list(rids),
                                  "evidence": "observed_traversal"})
    edges = observed_out + edges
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
