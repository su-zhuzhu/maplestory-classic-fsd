# -*- coding: utf-8 -*-
"""scripts/build_map.py —— 离线把 record_map JSONL 推断为可走地面折线平台（平地/缓坡）+ 绳子：data/maps/<地图>.json + preview.png。

平台推断（2026-12-22 四步重构）：
  1. 帧级动作状态标注，严格剔除非地面帧：
     * 主动 jump / down+jump / up+jump：按键下降沿即进入空中态；必须观察到飞离、下落/回落，并在
       my 稳定窗 + ay 未继续快速下坠后，才结束到地面。松键不影响，直到重新连续稳定落地。
     * 爬绳：up 按键 / 稳态爬绳帧覆盖加速进入、稳态爬升、到顶与松手过渡；录制结束仍挂在绳上不算地面。
     * 被动/疑似击飞/走落：无 jump 触发键但屏幕 ay 向下速度异常（或退化用世界 y 速度），整段剔除；
       包括上抛顶点、下坠、落地确认帧。
     * 无 left/right 输入却明显自移（超过量化抖动的 x/y 位移）整段剔除。
     只有 GROUND 帧进入拟合，非地面帧绝不参与平台拟合，也不用于扩展任何平台边界。
  2. 剩余地面帧按时间连续性（相邻有效帧且 x 连续）分成连续轨迹段；每段内按 x 分箱取中位数 y，
     做轻量 [1,2,1]/4 平滑，输出有序折线。过滤 x 跨度极小的原地抖动碎段。
  3. 轨迹聚类：比较两条折线在 x 重叠区的实际插值 y(x) 差值、局部回归斜率差；紧邻段比较端点 y、
     局部斜率及外推一致性。不使用固定 |Δy_ref|。平地输出两点固定 y；缓坡输出完整有序 points。
  4. map.json 每个平台含 id, x1, x2, y_min, y_max, is_slope, points（另保留兼容字段 y：平地高度 /
     斜坡中点插值高度）。navigator.load_map 读 points 到 Platform，Platform.y_at(x) 提供线性插值。

绳子分离三套 y：attach_top_y/attach_bottom_y + low/high_platform_id 是拓扑连通锚点；
climb_top_y/climb_bottom_y 是剔除起跳/惯性后的持续爬升轨迹；visual_top_y/visual_bottom_y 是爬升帧 YOLO 框投影中位数。
兼容别名 x/top_y/bottom_y 与 y_top/y_bottom 指向视觉绳身；needs_jump_grab 标记 up+jump 抓悬空绳。
输出可直接被 navigator.load_map 加载。无参数运行批量处理 data/recordings 顶层全部 *.jsonl。
预览图的地图本体只画原始轨迹/平台/绳子；若已生成 connectivity，则在右侧图例下方增加 Node-Link Diagram：
  节点=平台，带箭头连线=聚合后的有向可达关系（JUMP_UP 青绿实线、DROP_DOWN 紫色虚线、CLIMB 蓝色点线、混合类型灰色点划线）。
"""

from __future__ import annotations

import argparse
import bisect
from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import statistics
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (SCRIPTS_DIR, PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import config as cfg  # noqa: E402
from minimap_name import sanitize_map_name  # noqa: E402
from navigator import NavigatorConfig, compute_platform_connectivity, map_data_from_document  # noqa: E402

_EPS = 1e-9
_NAV_DEFAULTS = NavigatorConfig()


@dataclass(frozen=True)
class BuildConfig:
    # ---- 爬绳：先剔除起跳/坠落后惯性，只用稳定的真实垂直爬速段 ----
    rope_min_vertical_span_px: float = 2.0          # 迷你地图 mm（历史字段名保留）
    rope_max_horizontal_drift_px: float = 1.5
    rope_max_frame_gap_sec: float = 0.50
    rope_merge_dx_px: float = 2.0
    yolo_near_anchor_px: float = 80.0
    rope_velocity_half_window_sec: float = 0.22      # 居中回归半窗：识别稳定爬速
    rope_velocity_causal_window_sec: float = 0.24    # 短回溯回归窗：及时剔除到顶/落地前的加速惯性
    rope_causal_edge_tolerance_sec: float = 0.05
    rope_velocity_min_samples: int = 4
    rope_climb_speed_min_mm_s: float = 3.0            # 实测稳态爬绳约 5~7mm/s；过低是量化平台/停顿
    rope_climb_speed_max_mm_s: float = 9.0            # 实测 up+jump 起跳/离绳下坠约 15~28mm/s
    px_per_mm_x: float = float(_NAV_DEFAULTS.px_per_mm_x)   # 实测 YOLO 屏幕 px -> 迷你地图 mm
    px_per_mm_y: float = float(_NAV_DEFAULTS.px_per_mm_y)
    yolo_feet_offset_px: float = float(_NAV_DEFAULTS.feet_offset_y_px)
    rope_jump_grab_gap_mm: float = 1.0               # 视觉绳底高于起跳平台超过约14px且 up+jump -> needs_jump_grab
    rope_anchor_snap_tol_mm: float = 6.0
    rope_anchor_x_margin_mm: float = 2.0
    # ---- 帧级动作状态标注 ----
    jump_stable_window_sec: float = 0.16      # 落地确认：世界 y 需连续稳定这么久（约4帧@25Hz）
    jump_stable_my_range_mm: float = 1.4      # 稳定窗内 my 极差容差（抗小地图 ±1mm 量化抖动）
    jump_launch_ay_px: float = 6.0            # 起跳证据：锚点 ay 相对按下沿的位移
    jump_launch_my_mm: float = 1.2            # 无可用 ay 时的起跳证据：my 位移
    jump_rebound_my_mm: float = 1.25          # 离开发射谷底后的世界 y 回升（已进入下落段）
    jump_rebound_ay_px: float = 10.0          # 屏幕 ay 自飞行最低点回升（向上跳的回落证据）
    jump_descent_ay_guard_px: float = 8.0     # 近0.10s内 ay 仍快速增大（正在下坠）时不得宣告落地
    jump_descent_ay_guard_sec: float = 0.10
    ay_informative_span_px: float = 10.0      # 录制内 ay 变化幅度超过此值才把 ay 当垂直运动证据
    # ---- 被动/自然腾空：无 jump/down+jump 触发但垂直速度异常 ----
    passive_ay_half_window_sec: float = 0.13
    passive_ay_down_speed_px_s: float = 150.0 # 帧外无触发键时，屏幕 ay 向下速度达到此值视为坠落/击飞段种子
    passive_fallback_my_speed_mm_s: float = 5.0   # 无可用 ay 的录制（合成测试）改用世界 y 速度
    passive_seed_gap_frames: int = 3
    passive_ay_fall_tol_px: float = 3.0       # 回溯起跳：自局部极小值回升超过此值才认为有上抛阶段
    passive_max_back_frames: int = 8
    # ---- 无输入自移：无 left/right 时明显漂移（超过原地量化抖动） ----
    self_motion_x_range_mm: float = 1.2
    self_motion_y_range_mm: float = 1.2
    # ---- 地面轨迹 -> 折线 ----
    min_track_x_span_mm: float = 1.5          # 过滤 x 跨度极小的原地抖动碎段
    ground_bin_width_mm: float = 1.0          # 每段内按 x 分箱取中位数 y（抗 ±1px 量化）
    ground_smooth_passes: int = 1             # 轻量 3 点平滑 [1,2,1]/4
    flat_y_range_mm: float = 0.8              # 平滑折线 y 极差 <= 此值且最大局部坡度很小 -> 平地
    flat_max_grade: float = 0.012
    slope_min_local_tol: float = 0.50         # 合并时局部坡度差上限（dy/dx）；3.5mm 回归窗抗分箱抖动
    # ---- 平台聚类合并：比较重叠/紧邻处 y(x) 与局部斜率，不用固定 |Δy_ref| ----
    merge_overlap_y_tol_mm: float = 1.10      # 重叠区实际插值 y(x) 的最大允许偏差（观测噪声可达 ~1mm）
    merge_adjacent_y_tol_mm: float = 1.30     # 紧邻端点 y 的最大允许偏差
    merge_extrap_y_tol_mm: float = 0.90       # 用局部斜率外推到对方端点后的偏差上限
    merge_x_gap_mm: float = 6.0               # 仅重叠或间距 <=6mm 才比较；不跨大空档猜连通
    merge_overlap_min_mm: float = 0.0
    max_ground_x_step_mm: float = 8.0         # 相邻地面帧 x 跳变超过此值视为不连续，另起一段
    # ---- 旧参数（仅保留命令行/旧调用兼容，新平台算法不使用“持续2s同y”口径） ----
    min_stable_sec: float = 2.0
    max_stable_gap_sec: float = 0.50
    duration_grace_sec: float = 0.05
    min_platform_x_span_px: float = 0.5
    stable_y_tol_px: float = 1.0
    merge_y_tol_px: float = 0.8


@dataclass(frozen=True)
class RawFrame:
    t: float
    mx: float
    my: float
    ax: float | None
    ay: float | None
    keys: frozenset
    ropes: tuple = ()


@dataclass
class RopeRun:
    x_center: float
    y_top: float
    y_bottom: float
    widths: list[float] = field(default_factory=list)
    frame_indices: set[int] = field(default_factory=set)
    visual_tops: list[float] = field(default_factory=list)
    visual_bottoms: list[float] = field(default_factory=list)
    anchors: list[tuple[float, float]] = field(default_factory=list)   # 起爬前最后接地 + 结束后的第一接地 (mx,my)
    launch_jump: bool = False


@dataclass
class StableFragment:
    frames: list[RawFrame]
    y_ref: float
    x1: float
    x2: float
    duration: float
    qualified: bool


@dataclass
class FlatCluster:
    frames: list[RawFrame]
    y_ref: float
    x1: float
    x2: float
    seeds: int = 1

    def refresh(self) -> None:
        xs = [f.mx for f in self.frames]
        self.y_ref = float(statistics.median(f.my for f in self.frames))
        self.x1, self.x2 = float(min(xs)), float(max(xs))


# =============================================================================
# 1. 读日志
# =============================================================================
def load_frames(path: str | Path) -> tuple[list[RawFrame], dict]:
    stats = {"lines": 0, "bad_lines": 0, "missing_dot": 0}
    frames: list[tuple[float, int, RawFrame]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh):
            s = line.strip()
            if not s:
                continue
            stats["lines"] += 1
            try:
                obj = json.loads(s)
            except Exception:
                stats["bad_lines"] += 1
                continue
            if not isinstance(obj, dict):
                stats["bad_lines"] += 1
                continue
            try:
                t = float(obj.get("t"))
                mx_raw, my_raw = obj.get("mx"), obj.get("my")
                if mx_raw is None or my_raw is None:
                    stats["missing_dot"] += 1
                    continue
                mx, my = float(mx_raw), float(my_raw)
            except (TypeError, ValueError):
                stats["bad_lines"] += 1
                continue
            if not all(math.isfinite(v) for v in (t, mx, my)):
                stats["bad_lines"] += 1
                continue
            try:
                ax = None if obj.get("ax") is None else float(obj.get("ax"))
                ay = None if obj.get("ay") is None else float(obj.get("ay"))
                if ax is not None and not math.isfinite(ax):
                    ax = None
                if ay is not None and not math.isfinite(ay):
                    ay = None
            except (TypeError, ValueError):
                ax = ay = None
            raw_keys = obj.get("keys") if isinstance(obj.get("keys"), list) else []
            keys = frozenset(str(k).strip().lower() for k in raw_keys)
            ropes: list[dict] = []
            raw_ropes = obj.get("ropes") if isinstance(obj.get("ropes"), list) else []
            for r in raw_ropes:
                if not isinstance(r, dict):
                    continue
                try:
                    cx, w = float(r.get("cx")), float(r.get("w"))
                    y1 = float(r.get("y1", 0.0))
                    y2 = float(r.get("y2", 0.0))
                except (TypeError, ValueError):
                    continue
                if all(math.isfinite(v) for v in (cx, w, y1, y2)) and w > 0.0:
                    ropes.append({"cx": cx, "w": w, "y1": y1, "y2": y2})
            frames.append((t, lineno, RawFrame(t, mx, my, ax, ay, keys, tuple(ropes))))
    frames.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in frames], stats


# =============================================================================
# 2. 爬绳识别（从粗轨迹纯垂直单调段提取，与平台完全独立）
# =============================================================================
def _slope_mm_per_s(times: list[float], ys: list[float], min_samples: int) -> float | None:
    n = len(times)
    if n < min_samples:
        return None
    tm = sum(times) / n
    ym = sum(ys) / n
    den = sum((t - tm) ** 2 for t in times)
    if den <= _EPS:
        return None
    return sum((t - tm) * (y - ym) for t, y in zip(times, ys)) / den


def detect_rope_runs(frames: list[RawFrame], cfg: BuildConfig) -> list[RopeRun]:
    """只保留真正持续垂直爬升/下降的帧。

    1) 当前帧须按 up(向上 y 减小) 或 down(向下 y 增大)，且不含相反垂直键；
    2) 居中窗口与回溯因果窗口算出的 my 速度(迷你地图 mm/s)均须同向且落在稳态爬速带：
       起跳抛物线/离绳坠落速度远高于稳态带，被自然剔除；平台量化停顿速度近0也被剔除；
    3) 连续通过筛选的帧组成爬绳段；前后各回看最后一个非垂直按键帧的位置作为接地锚点；
    4) 同时把匹配 YOLO 绳框 y1/y2 投影到迷你地图 mm，保存所有样本供 merge 用 median 聚合。
    """
    n = len(frames)
    if n < cfg.rope_velocity_min_samples:
        return []
    ts = [float(f.t) for f in frames]

    def direction_of(keys) -> int:
        up, down = "up" in keys, "down" in keys
        if up == down:
            return 0
        return -1 if up else 1

    def slope_range(lo: int, hi: int) -> float | None:
        return _slope_mm_per_s(ts[lo:hi], [float(frames[k].my) for k in range(lo, hi)], cfg.rope_velocity_min_samples)

    half = float(cfg.rope_velocity_half_window_sec)
    causal_w = float(cfg.rope_velocity_causal_window_sec)
    edge_tol = float(cfg.rope_causal_edge_tolerance_sec)
    vmin, vmax = float(cfg.rope_climb_speed_min_mm_s), float(cfg.rope_climb_speed_max_mm_s)
    centered: list[float | None] = [None] * n
    causal: list[float | None] = [None] * n
    for i, f in enumerate(frames):
        if direction_of(f.keys) == 0:
            continue
        l = bisect.bisect_left(ts, ts[i] - half - _EPS)
        r = bisect.bisect_right(ts, ts[i] + half + _EPS)
        centered[i] = slope_range(l, r)
        l = bisect.bisect_left(ts, ts[i] - causal_w - _EPS)
        if ts[i] - ts[l] >= causal_w - edge_tol - _EPS:
            causal[i] = slope_range(l, i + 1)

    good: list[tuple[int, int]] = []
    for i, f in enumerate(frames):
        direction = direction_of(f.keys)
        vc, vb = centered[i], causal[i]
        if direction == 0 or vc is None or vb is None:
            continue
        if vmin - _EPS <= abs(vc) <= vmax + _EPS and vmin - _EPS <= abs(vb) <= vmax + _EPS and vc * direction > 0 and vb * direction > 0:
            good.append((i, direction))
    groups: list[tuple[list[int], int]] = []
    for i, direction in good:
        if groups and groups[-1][1] == direction and ts[i] - ts[groups[-1][0][-1]] <= float(cfg.rope_max_frame_gap_sec) + _EPS:
            groups[-1][0].append(i)
        else:
            groups.append(([i], direction))

    def anchor_from(start: int, ref_t: float, step: int) -> tuple[int, tuple[float, float]] | None:
        """沿连续的起跳/抓绳/惯性帧回看或前看，遇到首个非垂直帧即接地锚点；记录断档则不强猜。"""
        k = start
        prev_t = float(ref_t)
        while 0 <= k < n:
            f = frames[k]
            if abs(float(f.t) - prev_t) > float(cfg.rope_max_frame_gap_sec) + _EPS:
                return None
            if not ({"up", "down", "jump"} & f.keys):
                return k, (float(f.mx), float(f.my))
            prev_t = float(f.t)
            k += step
        return None

    runs: list[RopeRun] = []
    for idxs, direction in groups:
        seg = [frames[i] for i in idxs]
        xs = [float(f.mx) for f in seg]
        ys = [float(f.my) for f in seg]
        net = ys[-1] - ys[0]
        if abs(net) + _EPS < float(cfg.rope_min_vertical_span_px) or net * direction <= 0:
            continue
        if max(xs) - min(xs) > float(cfg.rope_max_horizontal_drift_px) + _EPS:
            continue
        x_center = float(statistics.median(xs))
        before = anchor_from(idxs[0] - 1, ts[idxs[0]], -1)
        after = anchor_from(idxs[-1] + 1, ts[idxs[-1]], 1)
        anchors: list[tuple[float, float]] = []
        if before is not None:
            anchors.append(before[1])
        if after is not None:
            anchors.append(after[1])
        launch_jump = bool(direction < 0 and before is not None
                           and any("jump" in frames[k].keys for k in range(before[0] + 1, idxs[0] + 1)))
        widths: list[float] = []
        vtops: list[float] = []
        vbots: list[float] = []
        for f in seg:
            if not f.ropes:
                continue
            chosen = None
            if f.ax is not None:
                expected_x = float(f.ax) + (x_center - float(f.mx)) * float(cfg.px_per_mm_x)
                cands = [r for r in f.ropes if abs(float(r["cx"]) - expected_x) <= float(cfg.yolo_near_anchor_px) + _EPS]
                if cands:
                    chosen = min(cands, key=lambda r: (abs(float(r["cx"]) - expected_x), float(r["cx"]), float(r["w"])))
            elif len(f.ropes) == 1:
                chosen = f.ropes[0]
            if chosen is None:
                continue
            widths.append(float(chosen["w"]))
            if f.ay is not None:
                y1, y2 = float(chosen.get("y1", 0.0)), float(chosen.get("y2", 0.0))
                if y2 > y1:
                    feet = float(f.ay) + float(cfg.yolo_feet_offset_px)
                    wt = float(f.my) + (y1 - feet) / float(cfg.px_per_mm_y)
                    wb = float(f.my) + (y2 - feet) / float(cfg.px_per_mm_y)
                    if math.isfinite(wt) and math.isfinite(wb) and wb > wt:
                        vtops.append(wt)
                        vbots.append(wb)
        runs.append(RopeRun(x_center, float(min(ys)), float(max(ys)), widths, set(idxs), vtops, vbots, anchors, launch_jump))
    return runs


def merge_rope_runs(runs: list[RopeRun], cfg: BuildConfig) -> list[dict]:
    n = len(runs)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(n):
        for b in range(a + 1, n):
            if abs(runs[a].x_center - runs[b].x_center) <= cfg.rope_merge_dx_px + _EPS:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
    groups: dict[int, list[RopeRun]] = defaultdict(list)
    for idx, run in enumerate(runs):
        groups[find(idx)].append(run)
    merged: list[dict] = []
    for group in groups.values():
        widths = [w for run in group for w in run.widths]
        merged.append({
            "mx": sum(r.x_center for r in group) / len(group),
            "y_top": min(r.y_top for r in group),           # climb_y：清洗后的真实爬升轨迹
            "y_bottom": max(r.y_bottom for r in group),
            "avg_yolo_w": (sum(widths) / len(widths)) if widths else None,
            "visual_tops": [v for r in group for v in r.visual_tops],
            "visual_bottoms": [v for r in group for v in r.visual_bottoms],
            "anchors": [a for r in group for a in r.anchors],
            "launch_jump": any(r.launch_jump for r in group),
        })
    merged.sort(key=lambda r: (r["mx"], r["y_top"], r["y_bottom"]))
    return merged


# =============================================================================
# 3. 帧级动作状态标注 + 地面轨迹拟合平地/斜坡折线
# =============================================================================
GROUND = "ground"
AIR_JUMP = "air_jump"          # 主动 jump / down+jump / up+jump：从按下沿到重新稳定落地
ROPE = "rope"                  # 爬绳：加速进入、稳态、到顶/松手过渡（含仍挂在绳上的无输入帧）
AIR_PASSIVE = "air_passive"    # 疑似击飞/击退/走落/自然坠落：无跳跃触发键的快速垂直轨迹
SELF_MOTION = "self_motion"    # 无方向键输入却明显自移（排除击飞滞空后的残余滑行段）
_NON_GROUND_STATES = (AIR_JUMP, ROPE, AIR_PASSIVE, SELF_MOTION)


@dataclass
class GroundTrack:
    frames: list[RawFrame]


@dataclass
class GroundCluster:
    frames: list[RawFrame]
    polyline: list[tuple[float, float]] = field(default_factory=list)
    sources: int = 1

    def refresh(self, cfg: "BuildConfig") -> None:
        self.polyline = _fit_track_polyline(self.frames, cfg)


def _roll_ts(frames: list[RawFrame]) -> list[float]:
    return [float(f.t) for f in frames]


def detect_jump_air_frames(frames: list[RawFrame], cfg: BuildConfig) -> list[bool]:
    """主动跳跃状态机：按键下降沿进入空中态；必须观察到离开发射点、下落/回落，再连续稳定才结束。

    * 按键按住时间很短也不影响：结束由垂直轨迹决定，而不是由 jump 是否还按着决定。
    * 到顶脱离/绳上再起跳：新的 jump 下降沿会重置本次飞行的起跳点与谷值追踪。
    * up 出现过代表已进入爬绳；只有当 up 松开且已有水平方向键（离开绳体）时，稳定地面才可结束该段。
      录制结束时仍挂在绳上的无输入帧不会误判为地面。
    """
    n = len(frames)
    ts = _roll_ts(frames)
    out = [False] * n
    win = float(cfg.jump_stable_window_sec)
    tol = float(cfg.jump_stable_my_range_mm)

    def stable(i: int) -> bool:
        t = ts[i]
        k = i
        while k > 0 and t - ts[k - 1] <= win + _EPS:
            k -= 1
        if t - ts[k] < win - 0.03:
            return False
        yy = [frames[j].my for j in range(k, i + 1)]
        if max(yy) - min(yy) > tol + _EPS:
            return False
        # 屏幕锚点仍在快速向下（+y）说明还在下落/绳上惯性下降，不能宣告落地
        if frames[i].ay is not None:
            j = i
            gsec = float(cfg.jump_descent_ay_guard_sec)
            while j > 0 and t - ts[j - 1] <= gsec + _EPS:
                j -= 1
            aa = [frames[q].ay for q in range(j, i + 1) if frames[q].ay is not None]
            if len(aa) >= 2 and aa[-1] - aa[0] > float(cfg.jump_descent_ay_guard_px) + _EPS:
                return False
        return True

    active = False
    for i, f in enumerate(frames):
        keys = f.keys
        ay = f.ay
        if not active:
            prev_jump = i > 0 and "jump" in frames[i - 1].keys
            if "jump" in keys and not prev_jump:
                active = True
                start = i
                launched = False
                launch_idx = -1
                start_ay = ay
                start_my = f.my
                min_my = f.my
                min_ay = ay
                seen_up = "up" in keys
                out[i] = True
            continue
        if "jump" in keys and "jump" not in frames[i - 1].keys:
            # 新的跳跃/下跳按下沿：重新开始追踪这一次飞行的起跳点
            start = i
            launched = False
            launch_idx = -1
            start_ay = ay
            start_my = f.my
            min_my = f.my
            min_ay = ay
            seen_up = False
            out[i] = True
            continue
        out[i] = True
        if not launched:
            dy_ay = abs(ay - start_ay) if ay is not None and start_ay is not None else 0.0
            dy_my = abs(f.my - start_my)
            if dy_ay >= float(cfg.jump_launch_ay_px) - _EPS or dy_my >= float(cfg.jump_launch_my_mm) - _EPS:
                launched = True
                launch_idx = i
                min_my = f.my
                min_ay = ay
            continue
        if f.my < min_my:
            min_my = f.my
        if ay is not None and (min_ay is None or ay < min_ay):
            min_ay = ay
        my_rebound = f.my - min_my
        ay_rebound = 0.0 if (ay is None or min_ay is None) else ay - min_ay
        aa_hist = [frames[q].ay for q in range(start, i + 1) if frames[q].ay is not None]
        ay_informative = len(aa_hist) >= 3 and (max(aa_hist) - min(aa_hist)) > 2.0 and ay is not None
        if "up" in keys:
            seen_up = True
        progress_my = my_rebound >= float(cfg.jump_rebound_my_mm) - _EPS
        progress_ay = ay_informative and ay_rebound >= float(cfg.jump_rebound_ay_px) - _EPS
        # 爬绳：up 已松开且出现水平方向键 = 离开绳体；此后地面稳定即可结束（连续爬升本身不会误判）
        off_rope = seen_up and "up" not in keys and bool({"left", "right"} & keys)
        if (progress_my or progress_ay or off_rope) and i - launch_idx >= 3 \
                and "jump" not in keys and "up" not in keys and stable(i):
            active = False
    return out


def _centered_slope(frames: list[RawFrame], i: int, half: float, attr: str, only: list[bool] | None = None) -> float | None:
    t = float(frames[i].t)
    lo = i
    while lo > 0 and t - float(frames[lo - 1].t) <= half + _EPS:
        lo -= 1
    hi = i
    n = len(frames)
    while hi < n - 1 and float(frames[hi + 1].t) - t <= half + _EPS:
        hi += 1
    if only is not None and any(not only[j] for j in range(lo, hi + 1)):
        return None       # 回归窗不得跨入已标注的跳跃/爬绳帧，避免把相邻地面帧带成“被动飞行”
    ts: list[float] = []
    ys: list[float] = []
    for j in range(lo, hi + 1):
        v = getattr(frames[j], attr)
        if v is None:
            continue
        ts.append(float(frames[j].t))
        ys.append(float(v))
    if len(ts) < 3:
        return None
    return _slope_mm_per_s(ts, ys, 3)


def _passive_seed_expand(seed_lo: int, seed_hi: int, frames: list[RawFrame], base: list[bool], cfg: BuildConfig, use_ay: bool) -> tuple[int, int]:
    n = len(frames)
    a, b = seed_lo, seed_hi
    if use_ay:
        # 若下坠前刚有一次上抛（ay 先降到局部极小再回升），把加速上升/抛物线顶点也纳入同一段。
        back = int(cfg.passive_max_back_frames)
        prior = [j for j in range(max(0, a - back), a + 1) if frames[j].ay is not None]
        if prior and frames[a].ay is not None:
            mn = min(prior, key=lambda j: frames[j].ay)
            interior = mn > max(0, a - back) and mn < a
            fell = interior and frames[mn - 1].ay is not None and frames[mn - 1].ay > frames[mn].ay
            if fell and frames[a].ay - frames[mn].ay >= float(cfg.passive_ay_fall_tol_px) - _EPS:
                a = mn
        # 下坠种子止于下降途中；向后延伸到 ay 的落地峰值（允许一个平台采样）即落地时刻。
        eq = 0
        while b + 1 < n and frames[b + 1].ay is not None and frames[b].ay is not None \
                and frames[b + 1].ay >= frames[b].ay - _EPS:
            if frames[b + 1].ay == frames[b].ay:
                eq += 1
                if eq > 1:
                    break
            else:
                eq = 0
            b += 1
    else:
        # 无 ay 证据的合成录制：沿种子两端各扩一帧，保证起飞/落地沿完整剔除。
        if a > 0 and base[a - 1]:
            a -= 1
        if b + 1 < n and base[b + 1]:
            b += 1
    return a, b


def annotate_frame_actions(frames: list[RawFrame], rope_runs: list[RopeRun], cfg: BuildConfig) -> tuple[list[int], list[str], dict]:
    """逐个有效采样帧输出动作状态；只有 GROUND 帧可用于平台拟合/扩展边界。"""
    n = len(frames)
    jump = detect_jump_air_frames(frames, cfg)
    rope_idx: set[int] = set()
    for run in rope_runs:
        rope_idx |= set(run.frame_indices)
    # up：爬绳加速进入/稳态/到顶/松手过渡（含抓绳腾空里的 up+jump）；detect_rope_runs 稳态索引兜底。
    rope = [("up" in frames[i].keys) or (i in rope_idx) for i in range(n)]
    base = [(not jump[i]) and (not rope[i]) for i in range(n)]

    ays = [f.ay for f in frames if f.ay is not None]
    use_ay = len(ays) >= max(3, n // 2) and (max(ays) - min(ays)) > float(cfg.ay_informative_span_px) + _EPS
    half = float(cfg.passive_ay_half_window_sec)
    seeds_raw: list[int] = []
    if use_ay:
        for i in range(n):
            if not base[i] or frames[i].ay is None:
                continue
            v = _centered_slope(frames, i, half, "ay", only=base)
            if v is not None and v >= float(cfg.passive_ay_down_speed_px_s) - _EPS:
                seeds_raw.append(i)
    else:
        for i in range(n):
            if not base[i]:
                continue
            v = _centered_slope(frames, i, half, "my", only=base)
            if v is not None and abs(v) >= float(cfg.passive_fallback_my_speed_mm_s) - _EPS:
                seeds_raw.append(i)
    groups: list[list[int]] = []
    for i in seeds_raw:
        if groups and i - groups[-1][-1] <= int(cfg.passive_seed_gap_frames):
            groups[-1].append(i)
        else:
            groups.append([i])
    passive = [False] * n
    passive_eps: list[tuple[int, int]] = []
    for gidx in groups:
        a, b = _passive_seed_expand(gidx[0], gidx[-1], frames, base, cfg, use_ay)
        passive_eps.append((a, b))
        for j in range(a, b + 1):
            if base[j]:
                passive[j] = True

    # 无 left/right 输入的自移段：在 base 上先按最大连续中性段统计位移，超过量化抖动即整段非地面。
    self_motion = [False] * n
    run: list[int] = []
    xtol = float(cfg.self_motion_x_range_mm)
    ytol = float(cfg.self_motion_y_range_mm)

    def close_neutral(run_idx: list[int]) -> None:
        if not run_idx:
            return
        xs = [frames[j].mx for j in run_idx]
        ys = [frames[j].my for j in run_idx]
        if max(xs) - min(xs) > xtol + _EPS or max(ys) - min(ys) > ytol + _EPS:
            for j in run_idx:
                self_motion[j] = True

    for i in range(n):
        if base[i] and not ({"left", "right"} & frames[i].keys):
            run.append(i)
        else:
            close_neutral(run)
            run = []
    close_neutral(run)

    ground_idx: list[int] = []
    states: list[str] = []
    for i in range(n):
        if rope[i]:
            st = ROPE
        elif jump[i]:
            st = AIR_JUMP
        elif passive[i]:
            st = AIR_PASSIVE
        elif self_motion[i]:
            st = SELF_MOTION
        else:
            st = GROUND
            ground_idx.append(i)
        states.append(st)
    info = {
        "frames_total": n,
        "ground_frames": len(ground_idx),
        "jump_frames": sum(st == AIR_JUMP for st in states),
        "rope_frames": sum(st == ROPE for st in states),
        "passive_frames": sum(st == AIR_PASSIVE for st in states),
        "self_motion_frames": sum(st == SELF_MOTION for st in states),
        "passive_episodes": [(round(frames[a].t, 3), round(frames[b].t, 3)) for a, b in passive_eps],
        "ay_used_for_actions": bool(use_ay),
    }
    return ground_idx, states, info


# -----------------------------------------------------------------------------
# 3.1 连续地面轨迹分段 + 每段折线（x 分箱中位数 + 轻量平滑）
# -----------------------------------------------------------------------------
def _ground_segments(frames: list[RawFrame], ground_idx: list[int], cfg: BuildConfig) -> tuple[list[list[RawFrame]], int]:
    """按时间连续性与 x 连续性把 GROUND 帧切成连续轨迹段。"""
    segments: list[list[RawFrame]] = []
    cur: list[RawFrame] = []
    prev_i: int | None = None
    for i in ground_idx:
        f = frames[i]
        if cur and prev_i is not None:
            prev = cur[-1]
            # 被任一非地面态/缺失帧隔开的两个 GROUND 片段不属于同一连续轨迹
            if i != prev_i + 1 or f.t - prev.t > float(cfg.max_stable_gap_sec) + _EPS \
                    or abs(f.mx - prev.mx) > float(cfg.max_ground_x_step_mm) + _EPS:
                segments.append(cur)
                cur = []
        cur.append(f)
        prev_i = i
    if cur:
        segments.append(cur)
    kept: list[list[RawFrame]] = []
    dust = 0
    for seg in segments:
        xs = [f.mx for f in seg]
        if max(xs) - min(xs) + _EPS < float(cfg.min_track_x_span_mm):
            dust += 1
            continue
        kept.append(seg)
    return kept, dust


def _fit_track_polyline(gframes: list[RawFrame], cfg: BuildConfig) -> list[tuple[float, float]]:
    """段内按 x 分箱取中位数 y，再做 [1,2,1]/4 轻量平滑；返回按 x 递增的有序点。"""
    if not gframes:
        return []
    x_min = min(f.mx for f in gframes)
    x_max = max(f.mx for f in gframes)
    bw = float(cfg.ground_bin_width_mm)
    bins: dict[int, list[RawFrame]] = defaultdict(list)
    for f in gframes:
        bins[int(math.floor((f.mx - x_min) / bw + _EPS))].append(f)
    keys = sorted(bins)
    xs: list[float] = []
    ys: list[float] = []
    for k in keys:
        arr = bins[k]
        xs.append(float(statistics.median(f.mx for f in arr)))
        ys.append(float(statistics.median(f.my for f in arr)))
    # 端点用观测到的真实极值 x，内部用分箱中位 x
    if xs:
        xs[0] = float(x_min)
        xs[-1] = float(x_max)
    for _ in range(int(cfg.ground_smooth_passes)):
        if len(ys) < 3:
            break
        old = list(ys)
        ys[0] = (3.0 * old[0] + old[1]) / 4.0
        ys[-1] = (3.0 * old[-1] + old[-2]) / 4.0
        for j in range(1, len(old) - 1):
            ys[j] = (old[j - 1] + 2.0 * old[j] + old[j + 1]) / 4.0
    pts: list[tuple[float, float]] = []
    for x, y in zip(xs, ys):
        if pts and x <= pts[-1][0] + _EPS:
            # 同一极值 x（抖动碎点）：保留更靠后的中位 y，不出重复 x
            pts[-1] = (max(x, pts[-1][0]), y)
        else:
            pts.append((float(x), float(y)))
    return pts


def _poly_y_at(points: list[tuple[float, float]] | list[list[float]], x: float) -> float:
    """折线线性插值；超出 [x1,x2] 时钳制到端点值。"""
    if not points:
        raise ValueError("empty polyline")
    x = float(x)
    if x <= float(points[0][0]):
        return float(points[0][1])
    if x >= float(points[-1][0]):
        return float(points[-1][1])
    xs = [float(p[0]) for p in points]
    j = bisect.bisect_right(xs, x)
    x0, y0 = float(points[j - 1][0]), float(points[j - 1][1])
    x1, y1 = float(points[j][0]), float(points[j][1])
    if x1 - x0 <= _EPS:
        return y1
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def _poly_slope_at(points: list[tuple[float, float]], x: float, half_window: float = 3.5) -> float:
    """局部斜率：对 x 附近 ±half_window(mm) 内的折线点做最小二乘 dy/dx。"""
    x = float(x)
    pts = [(float(p[0]), float(p[1])) for p in points]
    sel = [(px, py) for px, py in pts if abs(px - x) <= half_window + _EPS]
    if len(sel) < 2:
        # 极短折线：取最近线段/端点的斜率
        if x <= pts[0][0]:
            sel = pts[: min(len(pts), 2)]
        elif x >= pts[-1][0]:
            sel = pts[max(0, len(pts) - 2):]
        else:
            sel = pts
    if len(sel) < 2:
        return 0.0
    mx = sum(p[0] for p in sel) / len(sel)
    my = sum(p[1] for p in sel) / len(sel)
    den = sum((p[0] - mx) ** 2 for p in sel)
    if den <= _EPS:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in sel) / den


def _domains_compatible(a: list[tuple[float, float]], b: list[tuple[float, float]], cfg: BuildConfig) -> bool:
    """比较两条已拟合折线在重叠/紧邻处的实际 y(x) 与局部斜率连续性。"""
    ax1, ax2 = a[0][0], a[-1][0]
    bx1, bx2 = b[0][0], b[-1][0]
    lo, hi = max(ax1, bx1), min(ax2, bx2)
    slope_tol = float(cfg.slope_min_local_tol)
    if lo <= hi + _EPS:
        span = max(0.0, hi - lo)
        ns = 1 if span <= _EPS else max(2, int(math.ceil(span / 0.75)) + 1)
        xs = [lo + span * j / (ns - 1) for j in range(ns)] if ns > 1 else [lo]
        max_dy = max(abs(_poly_y_at(a, x) - _poly_y_at(b, x)) for x in xs)
        if max_dy > float(cfg.merge_overlap_y_tol_mm) + _EPS:
            return False
        for x in xs:
            if abs(_poly_slope_at(a, x) - _poly_slope_at(b, x)) > slope_tol + _EPS:
                return False
        return True
    gap = lo - hi  # > 0: x ranges disjoint
    if gap > float(cfg.merge_x_gap_mm) + _EPS:
        return False
    # a 在左、b 在右（按 x 排序）
    left, right = (a, b) if ax2 <= bx1 else (b, a)
    lx, ly = left[-1]
    rx, ry = right[0]
    if abs(ly - ry) > float(cfg.merge_adjacent_y_tol_mm) + _EPS:
        return False
    sl = _poly_slope_at(left, lx)
    sr = _poly_slope_at(right, rx)
    if abs(sl - sr) > slope_tol + _EPS:
        return False
    d = rx - lx
    if abs((ly + sl * d) - ry) > float(cfg.merge_extrap_y_tol_mm) + _EPS:
        return False
    if abs((ry - sr * d) - ly) > float(cfg.merge_extrap_y_tol_mm) + _EPS:
        return False
    return True


def _finalize_platform(points: list[tuple[float, float]], cfg: BuildConfig) -> tuple[bool, list[list[float]], float, float, float, float]:
    ys = [p[1] for p in points]
    y_lo, y_hi = min(ys), max(ys)
    x1, x2 = points[0][0], points[-1][0]
    if y_hi - y_lo <= float(cfg.flat_y_range_mm) + _EPS:
        y = round(float(statistics.median(ys)), 2)
        rx1, rx2 = round(x1, 2), round(x2, 2)
        return False, [[rx1, y], [rx2, y]], rx1, rx2, y, y
    pts = [[round(float(x), 2), round(float(y), 2)] for x, y in points]
    # 舍入后保持严格递增
    clean: list[list[float]] = []
    for pt in pts:
        if clean and pt[0] <= clean[-1][0]:
            continue
        clean.append(pt)
    if len(clean) < 2:
        y = round(float(statistics.median(ys)), 2)
        rx1, rx2 = round(x1, 2), round(x2, 2)
        return False, [[rx1, y], [rx2, y]], rx1, rx2, y, y
    ys_r = [p[1] for p in clean]
    return True, clean, clean[0][0], clean[-1][0], min(ys_r), max(ys_r)


def build_platforms(frames: list[RawFrame], rope_runs: list[RopeRun], cfg: BuildConfig) -> tuple[list[dict], dict]:
    ground_idx, states, act_info = annotate_frame_actions(frames, rope_runs, cfg)
    tracks, dust = _ground_segments(frames, ground_idx, cfg)
    clusters: list[GroundCluster] = []
    for tr in tracks:
        c = GroundCluster(list(tr), sources=1)
        c.refresh(cfg)
        if len(c.polyline) >= 2:
            clusters.append(c)
    seeds = len(clusters)
    merges = 0
    changed = True
    while changed:
        changed = False
        nc = len(clusters)
        for i in range(nc):
            for j in range(i + 1, nc):
                if _domains_compatible(clusters[i].polyline, clusters[j].polyline, cfg):
                    clusters[i].frames += clusters[j].frames
                    clusters[i].sources += clusters[j].sources
                    clusters[i].refresh(cfg)
                    clusters.pop(j)
                    merges += 1
                    changed = True
                    break
            if changed:
                break
    platforms: list[dict] = []
    for c in clusters:
        is_slope, pts, x1, x2, ylo, yhi = _finalize_platform(c.polyline, cfg)
        if x2 <= x1 + _EPS:
            continue
        if is_slope:
            y_rep = round(_poly_y_at(pts, (x1 + x2) / 2.0), 2)
        else:
            y_rep = ylo
        platforms.append({
            "id": "", "x1": x1, "x2": x2, "y_min": ylo, "y_max": yhi,
            "is_slope": bool(is_slope), "points": pts, "y": y_rep,
            "_sources": int(c.sources),
        })
    platforms.sort(key=lambda p: (p["y_min"], p["x1"], p["x2"]))
    for idx, p in enumerate(platforms):
        p["id"] = f"p{idx}"
        p.pop("_sources", None)
    info = dict(act_info)
    info.update({
        "stable_episodes": len(tracks) + dust,          # 兼容旧键：连续地面轨迹段总数
        "qualified_seeds": seeds,                        # 兼容旧键：通过跨度过滤的地面轨迹数
        "ignored_unqualified": dust,                     # 兼容旧键：被过滤的极小抖动碎段
        "merged_seed_clusters": merges,
        "attached_short_fragments": 0,
        "platforms": len(platforms),
        "flats": sum(not p["is_slope"] for p in platforms),
        "slopes": sum(p["is_slope"] for p in platforms),
    })
    return platforms, info


def _anchor_platform(anchor: tuple[float, float], platforms: list[dict], cfg: BuildConfig) -> dict | None:
    ax, ay = float(anchor[0]), float(anchor[1])
    best = None
    best_key = None
    for p in platforms:
        py = _poly_y_at(p["points"], ax) if p.get("points") else float(p["y"])
        dy = abs(py - ay)
        if dy > float(cfg.rope_anchor_snap_tol_mm) + _EPS:
            continue
        if not (float(p["x1"]) - float(cfg.rope_anchor_x_margin_mm) <= ax <= float(p["x2"]) + float(cfg.rope_anchor_x_margin_mm)):
            continue
        dx = 0.0 if float(p["x1"]) <= ax <= float(p["x2"]) else min(abs(ax - float(p["x1"])), abs(ax - float(p["x2"])))
        key = (dy, dx, str(p["id"]))
        if best_key is None or key < best_key:
            best_key, best = key, p
    return best


def build_ropes(rope_out: list[dict], platforms: list[dict], cfg: BuildConfig) -> list[dict]:
    """分离输出三类 y：
      attach_*_y + low/high_platform_id : 爬绳前/结束后的接地帧 -> 拓扑连通；
      climb_*_y  : 清洗后的持续爬升轨迹范围（仅诊断/对照）；
      visual_*_y : 真正爬升帧期间匹配 YOLO 框 y1/y2 的迷你地图投影中位数 -> 视觉绳身。
    兼容别名 y_top/y_bottom/top_y/bottom_y 指向视觉绳身（无视觉样本时退回 climb）；拓扑另存不被缩短。
    """
    ropes: list[dict] = []
    for idx, r in enumerate(rope_out):
        mx = round(float(r["mx"]), 2)
        climb_top, climb_bottom = round(float(r["y_top"]), 2), round(float(r["y_bottom"]), 2)
        if climb_bottom <= climb_top:
            continue
        vtops = list(r.get("visual_tops") or [])
        vbots = list(r.get("visual_bottoms") or [])
        vtop = float(statistics.median(vtops)) if vtops else None
        vbot = float(statistics.median(vbots)) if vbots else None
        has_visual = vtop is not None and vbot is not None and vbot > vtop
        body_top = round(vtop, 2) if has_visual else climb_top
        body_bottom = round(vbot, 2) if has_visual else climb_bottom
        anchors = list(r.get("anchors") or [])
        grounded_ys = [float(a[1]) for a in anchors] + [climb_bottom, climb_top]
        attach_bottom_y = max(grounded_ys)
        attach_top_y = min(grounded_ys)
        matched = [(a, p) for a in anchors for p in [_anchor_platform(a, platforms, cfg)] if p is not None]
        low_platform_id = high_platform_id = None
        if matched:
            low_anchor, low_p = max(matched, key=lambda item: (float(item[0][1]), str(item[1]["id"])))
            high_anchor, high_p = min(matched, key=lambda item: (float(item[0][1]), str(item[1]["id"])))
            if low_p["id"] != high_p["id"]:
                low_platform_id, high_platform_id = str(low_p["id"]), str(high_p["id"])
                attach_bottom_y, attach_top_y = float(low_anchor[1]), float(high_anchor[1])
        attach_bottom_y, attach_top_y = round(attach_bottom_y, 2), round(attach_top_y, 2)
        jump_gap = None if vbot is None else (attach_bottom_y - vbot)
        needs_jump_grab = bool(r.get("launch_jump") and jump_gap is not None and jump_gap > float(cfg.rope_jump_grab_gap_mm) + _EPS)
        ropes.append({
            "id": f"r{idx}", "mx": mx, "x": mx,
            "y_top": body_top, "y_bottom": body_bottom, "top_y": body_top, "bottom_y": body_bottom,
            "climb_top_y": climb_top, "climb_bottom_y": climb_bottom,
            "visual_top_y": None if vtop is None else round(vtop, 2),
            "visual_bottom_y": None if vbot is None else round(vbot, 2),
            "attach_top_y": attach_top_y, "attach_bottom_y": attach_bottom_y,
            "low_platform_id": low_platform_id, "high_platform_id": high_platform_id,
            "launch_jump": bool(r.get("launch_jump")),
            "needs_jump_grab": needs_jump_grab,
            "avg_yolo_w": None if r["avg_yolo_w"] is None else round(r["avg_yolo_w"], 2),
        })
    return ropes


def infer_map(frames: list[RawFrame], cfg: BuildConfig | None = None) -> tuple[list[dict], list[dict], dict]:
    cfg = cfg or BuildConfig()
    runs = detect_rope_runs(frames, cfg)
    platforms, info = build_platforms(frames, runs, cfg)
    rope_out = merge_rope_runs(runs, cfg)
    ropes = build_ropes(rope_out, platforms, cfg)
    return platforms, ropes, info


# =============================================================================
# 4. 预览图（蓝色平地 + 橙色斜坡折线 + 绿色竖绳 + 原始轨迹淡色点）
# =============================================================================
def render_preview(frames: list[RawFrame], platforms: list[dict], ropes: list[dict], out_png: Path, title: str = "Map preview",
                   connectivity: dict | None = None) -> None:
    """原始轨迹/平台/绳子底图保持纯净；传入 map.json 的 connectivity 时，只在右侧图例下方增加一个
    Node-Link Diagram（节点=平台，带箭头连线=有向可达关系），不往地图本体上叠连通箭头/标签。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(15.0, 8.5) if connectivity is not None else (12, 7.5), dpi=130)
    if frames:
        ax.scatter([f.mx for f in frames], [f.my for f in frames], s=4, c="#9aa7b8", alpha=0.22, linewidths=0, label="raw trajectory (incl. non-ground)")
    used = set()
    for p in platforms:
        xs = [pt[0] for pt in p["points"]]
        ys = [pt[1] for pt in p["points"]]
        if p.get("is_slope"):
            color, label = "#d95f02", "slope platform (fitted polyline)"
            ax.plot(xs, ys, "-", marker="o", color=color, lw=2.6, ms=3.0, label=label if label not in used else None)
            used.add(label)
        else:
            color, label = "#1f77b4", "flat platform"
            ax.plot(xs, ys, "-", color=color, lw=3.0, label=label if label not in used else None)
            used.add(label)
        mid = len(xs) // 2
        ax.annotate(str(p["id"]), (xs[mid], ys[mid]), textcoords="offset points", xytext=(0, 8), fontsize=9, color=color, fontweight="bold")
    for r in ropes:
        mx = r["mx"]
        # 实线=视觉绳身（YOLO 中位数投影）；点线+端点=实际承接上下平台的拓扑连通（可含悬空距离）。
        ax.plot([mx, mx], [r["attach_top_y"], r["attach_bottom_y"]], ":", color="#8fbf98", lw=1.4, label="topology anchors" if r is ropes[0] else None)
        ax.plot([mx, mx], [r["y_top"], r["y_bottom"]], "-", color="#16851d", lw=2.8, label="visual rope body" if r is ropes[0] else None)
        ax.plot([mx, mx], [r["attach_top_y"], r["attach_bottom_y"]], "^", color="#4c9a58", ms=4.5, label="attach_y" if r is ropes[0] else None)
        tag = f"{r['id']}" + (" (jump grab)" if r.get("needs_jump_grab") else "")
        ax.annotate(tag, (mx, r["y_top"]), textcoords="offset points", xytext=(4, 0), fontsize=8, color="#1b7f1b")

    # ---- 连通性只在图例下方用 Node-Link Diagram 展示（不在地图本体叠加箭头） ----
    edge_counts = {"JUMP_UP": 0, "DROP_DOWN": 0, "CLIMB_UP": 0, "CLIMB_DOWN": 0}
    if connectivity is not None:
        for edge in connectivity.get("edges") or []:
            kind = str(edge.get("kind"))
            if kind in edge_counts:
                edge_counts[kind] += 1

    n_slopes = sum(bool(p.get("is_slope")) for p in platforms)
    edge_title = ""
    if connectivity is not None:
        edge_title = (f" | edges={len(connectivity.get('edges') or [])}"
                      f" (jump={edge_counts['JUMP_UP']}, drop={edge_counts['DROP_DOWN']}, climb={edge_counts['CLIMB_UP'] + edge_counts['CLIMB_DOWN']})")
    ax.set_title(f"{title} | platforms={len(platforms)} (flat={len(platforms) - n_slopes}, slopes={n_slopes}) ropes={len(ropes)}{edge_title}")
    ax.set_xlabel("mx (minimap px)")
    ax.set_ylabel("my (minimap px, down positive)")
    ax.invert_yaxis()
    ax.grid(True, alpha=0.2)
    if connectivity is not None:
        legend = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, borderaxespad=0.0)
    else:
        legend = ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    # ---- 右侧图例下方：Node-Link Diagram（节点=平台；有向边按平台对聚合，多类边合并为 mixed） ----
    if connectivity is not None and platforms:
        fig.canvas.draw()
        legend_box = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        node_ids = [str(p["id"]) for p in platforms]
        node_pos: dict[str, tuple[float, float]] = {}
        n_nodes = len(node_ids)
        for i, pid in enumerate(node_ids):
            if n_nodes == 1:
                node_pos[pid] = (0.0, 0.10)
            elif n_nodes == 2:
                node_pos[pid] = (-0.72 if i == 0 else 0.72, 0.10)
            else:
                theta = 2.0 * math.pi * i / n_nodes
                node_pos[pid] = (math.sin(theta) * 0.98, 0.12 + math.cos(theta) * 0.94)
        pair_kinds: dict[tuple[str, str], set[str]] = {}
        for edge in connectivity.get("edges") or []:
            sid, did = str(edge.get("from")), str(edge.get("to"))
            if sid in node_pos and did in node_pos and sid != did:
                pair_kinds.setdefault((sid, did), set()).add(str(edge.get("kind")))
        side_w = max(float(legend_box.width), 0.17)
        side_h = min(0.52, side_w * 15.0 / 8.5)
        side_bottom = max(0.06, float(legend_box.y0) - 0.065 - side_h)
        node_ax = fig.add_axes([float(legend_box.x0), side_bottom, side_w, side_h])
        node_ax.set_facecolor("#f7f9fb")
        for spine in node_ax.spines.values():
            spine.set_color("#d5dde3")
        node_ax.set_xticks([])
        node_ax.set_yticks([])
        edge_styles = [
            ("JUMP_UP only", "#00897b", "-"),
            ("DROP_DOWN only", "#8e24aa", (0, (3.2, 1.8))),
            ("CLIMB only", "#1565c0", (0, (1.2, 1.5))),
            ("mixed kinds", "#546e7a", "-."),
        ]
        for (sid, did), kinds in sorted(pair_kinds.items()):
            if kinds == {"JUMP_UP"}:
                color, ls = edge_styles[0][1], edge_styles[0][2]
            elif kinds == {"DROP_DOWN"}:
                color, ls = edge_styles[1][1], edge_styles[1][2]
            elif kinds <= {"CLIMB_UP", "CLIMB_DOWN"}:
                color, ls = edge_styles[2][1], edge_styles[2][2]
            else:
                color, ls = edge_styles[3][1], edge_styles[3][2]
            both_ways = (did, sid) in pair_kinds
            rad = 0.18 if both_ways else 0.0
            node_ax.annotate("", xy=node_pos[did], xytext=node_pos[sid], zorder=2,
                             arrowprops=dict(arrowstyle="-|>", color=color, lw=1.15, alpha=0.72, linestyle=ls,
                                             shrinkA=14, shrinkB=14, mutation_scale=8.5, connectionstyle=f"arc3,rad={rad}"))
        nx = [node_pos[pid][0] for pid in node_ids]
        ny = [node_pos[pid][1] for pid in node_ids]
        node_ax.scatter(nx, ny, s=560, c="#2f3e46", edgecolors="white", linewidths=1.1, zorder=5)
        for pid, (px, py) in node_pos.items():
            node_ax.annotate(pid, (px, py), ha="center", va="center", color="white", zorder=6,
                             fontsize=8.0 if len(pid) <= 3 else 6.2, fontweight="bold")
        node_ax.set_xlim(-1.30, 1.30)
        node_ax.set_ylim(-1.72, 1.30)
        node_ax.set_aspect("equal", adjustable="box")
        node_ax.set_title(f"Node-Link Diagram\n{len(pair_kinds)} directed links / {len(connectivity.get('edges') or [])} edges", fontsize=8.2, pad=4)
        proxies = [Line2D([0], [0], color=color, lw=1.6, ls=ls, label=label) for label, color, ls in edge_styles]
        node_ax.legend(handles=proxies, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=2, fontsize=5.7,
                       frameon=False, handlelength=2.2, columnspacing=0.75, handletextpad=0.45, labelspacing=0.35)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def _default_map_name(input_path: Path) -> str:
    stem = input_path.stem
    return re.sub(r"_\d{8}_\d{6}(?:_\d+)?$", "", stem) or stem


def discover_recordings(input_path: str | Path | None = None) -> list[Path]:
    if input_path is None:
        base = cfg.DATA_DIR / "recordings"
        return sorted((p for p in base.glob("*.jsonl") if p.is_file()), key=lambda p: p.name) if base.is_dir() else []
    path = Path(input_path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted((p for p in path.glob("*.jsonl") if p.is_file()), key=lambda p: p.name)
    return []


def build_one_recording(in_path: Path, map_name: str, out_dir: Path, cfg_build: BuildConfig, *, preview: bool = True) -> dict:
    frames, stats = load_frames(in_path)
    platforms, ropes, info = infer_map(frames, cfg_build)
    doc = {"map_name": map_name, "coord_space": "minimap", "platforms": platforms, "ropes": ropes}
    # 平台/绳子最终定稿后离线生成有向连通图并随地图持久化；运行时 Navigator 只读，不再按玩家位置推断可达性。
    connectivity = compute_platform_connectivity(map_data_from_document(doc, source=f"{map_name}(build)"), _NAV_DEFAULTS)
    doc["connectivity"] = connectivity
    json_path = out_dir / f"{map_name}.json"
    json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[build_map] {in_path.name} -> {json_path} | 平台={len(platforms)}（平地={info['flats']}，斜坡={info['slopes']}） 绳子={len(ropes)} 连通边={len(connectivity['edges'])}")
    print(f"[build_map]   原始行={stats['lines']} 坏行={stats['bad_lines']} 缺黄点跳过={stats['missing_dot']} 有效={len(frames)} | 地面帧={info['ground_frames']} 跳跃空中={info['jump_frames']} 爬绳={info['rope_frames']} 被动/坠落={info['passive_frames']} 无输入自移={info['self_motion_frames']} | 地面轨迹={info['stable_episodes']} 采用={info['qualified_seeds']} 碎段过滤={info['ignored_unqualified']} 合并={info['merged_seed_clusters']}")
    if ropes:
        print("[build_map]   绳子对比报告 attach_y(接地拓扑) vs climb_y(纯持续爬升) vs visual_y(YOLO框投影中位数):")
    for r in ropes:
        visual = ("n/a" if r["visual_top_y"] is None or r["visual_bottom_y"] is None
                  else f"{r['visual_top_y']:.2f}..{r['visual_bottom_y']:.2f} mm")
        link = f"{r['low_platform_id']}<->{r['high_platform_id']}"
        print(f"[build_map]   {r['id']} x={r['mx']:.2f} 拓扑={link} | attach_y={r['attach_top_y']:.2f}..{r['attach_bottom_y']:.2f} mm"
              f" | climb_y={r['climb_top_y']:.2f}..{r['climb_bottom_y']:.2f} mm | visual_y={visual}"
              f" | needs_jump_grab={str(bool(r['needs_jump_grab'])).lower()} | avg_yolo_w={r['avg_yolo_w']}px")
    preview_path = None
    if preview:
        preview_path = out_dir / f"{map_name}_preview.png"
        try:
            render_preview(frames, platforms, ropes, preview_path, title=map_name if map_name.isascii() else "Map preview",
                           connectivity=connectivity)
            print(f"[build_map]   预览图 -> {preview_path}")
        except Exception as exc:
            print(f"[build_map] WARN 预览图生成失败（{in_path.name}）：{type(exc).__name__}: {exc}", file=sys.stderr)
            preview_path = None
    return {"platforms": len(platforms), "slopes": info["slopes"], "ropes": len(ropes), "json": json_path, "preview": preview_path, "info": info}


def main() -> int:
    parser = argparse.ArgumentParser(description="离线把 record_map JSONL 推断为平地/斜坡折线平台 + 绳子 map.json + preview.png；无参数批量处理 data/recordings 全部 *.jsonl")
    parser.add_argument("input", nargs="?", default=None, help="可选：单个 .jsonl 或目录；默认 data/recordings 下全部 *.jsonl")
    parser.add_argument("--name", default=None, help="可选覆盖地图名（仅单文件时可用；默认直接用录制文件名 stem）")
    parser.add_argument("--out-dir", default=None, help="输出目录（默认 data/maps）")
    parser.add_argument("--rope-min-span", type=float, default=BuildConfig.rope_min_vertical_span_px)
    parser.add_argument("--min-stable-sec", type=float, default=BuildConfig.min_stable_sec, help="已弃用（旧平地算法参数，仅为兼容保留；新算法按地面轨迹拟合折线）")
    parser.add_argument("--stable-y-tol", type=float, default=BuildConfig.stable_y_tol_px, help="已弃用（旧平地算法参数，仅为兼容保留）")
    parser.add_argument("--no-preview", action="store_true", help="只写 JSON，不画 preview.png")
    args = parser.parse_args()
    recordings = discover_recordings(args.input)
    if not recordings:
        if args.input is None:
            print(f"[build_map] {cfg.DATA_DIR / 'recordings'} 下没有 *.jsonl 录制")
            return 0
        print(f"[build_map] 找不到录制输入：{args.input}", file=sys.stderr)
        return 2
    if args.name and len(recordings) != 1:
        parser.error("--name 仅可用于单个录制文件；批量模式地图名取自各录制文件名")
    cfg_build = BuildConfig(
        rope_min_vertical_span_px=float(args.rope_min_span),
        min_stable_sec=float(args.min_stable_sec),
        stable_y_tol_px=float(args.stable_y_tol),
    )
    out_dir = Path(args.out_dir) if args.out_dir else (cfg.DATA_DIR / "maps")
    out_dir.mkdir(parents=True, exist_ok=True)
    totals = {"platforms": 0, "slopes": 0, "ropes": 0}
    ok = failed = 0
    for in_path in recordings:
        map_name = sanitize_map_name(args.name) if args.name else _default_map_name(in_path)
        try:
            result = build_one_recording(in_path, map_name, out_dir, cfg_build, preview=not args.no_preview)
            ok += 1
            totals["platforms"] += result["platforms"]
            totals["slopes"] += result["slopes"]
            totals["ropes"] += result["ropes"]
        except Exception as exc:
            failed += 1
            print(f"[build_map] ERROR {in_path.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
    if len(recordings) > 1 or failed:
        print(f"[build_map] 批量完成：成功={ok} 失败={failed} / 共{len(recordings)} | 合计 平台={totals['platforms']}（斜坡={totals['slopes']}） 绳子={totals['ropes']} -> {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
