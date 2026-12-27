# -*- coding: utf-8 -*-
"""scripts/build_map.py —— 离线把 record_map JSONL 推断为可走地面折线平台（平地/缓坡）+ 绳子：data/maps/<地图>.json + preview.html（不再生成 PNG）。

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

绳子完全来自玩家自身轨迹，不读取任何视觉标注：按 up/down 且小地图 y 稳定爬升/下降发现爬绳段，
x 取这段世界 x 的中位数，可爬范围取实际经过的 y；只有爬前、爬后都稳定吸附到不同平台的轨迹才输出为
可通行绳，带显式 attach_top_y/attach_bottom_y + low/high_platform_id。兼容别名 x/top_y/bottom_y 与
y_top/y_bottom/climb_* 都指向这段已走过的可爬范围，不再声称是整根绳的视觉端点。旧录制多余的键直接忽略。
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
from logger import get_logger  # noqa: E402

_EPS = 1e-9
_NAV_DEFAULTS = NavigatorConfig()
log = get_logger("build_map")


@dataclass(frozen=True)
class BuildConfig:
    # ---- 爬绳：先剔除起跳/坠落后惯性，只用稳定的真实垂直爬速段 ----
    rope_min_vertical_span_px: float = 2.0          # 迷你地图 mm（历史字段名保留）
    rope_max_horizontal_drift_px: float = 1.5
    rope_max_frame_gap_sec: float = 0.50
    rope_merge_dx_px: float = 2.0
    rope_velocity_half_window_sec: float = 0.22      # 居中回归半窗：识别稳定爬速
    rope_velocity_causal_window_sec: float = 0.24    # 短回溯回归窗：及时剔除到顶/落地前的加速惯性
    rope_causal_edge_tolerance_sec: float = 0.05
    rope_velocity_min_samples: int = 4
    rope_climb_speed_min_mm_s: float = 3.0            # 实测稳态爬绳约 5~7mm/s；过低是量化平台/停顿
    rope_climb_speed_max_mm_s: float = 9.0            # 实测 up+jump 起跳/离绳下坠约 15~28mm/s
    rope_anchor_snap_tol_mm: float = 6.0
    rope_anchor_x_margin_mm: float = 2.0
    observed_takeoff_halfwidth_mm: float = 0.25   # 实际起跳点的测量不确定带；观察区间覆盖的推断被裁剪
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
    # 帧外无触发键时，屏幕 ay 向下速度达到此值视为坠落/击飞段种子。实测正常主动跳跃/高速坠落约>150px/s，
    # 但按住方向走出平台边缘的慢速走落只有约80~125px/s；150会把这种慢走落误留为 GROUND，把下落轨迹拟合进
    # 源平台尾端（如东部岩山Ⅱ P3 尾端混入 P5 轨迹）。降到80可分离慢走落，同时真正坡面行走通常<50px/s。
    passive_ay_down_speed_px_s: float = 80.0
    passive_fallback_my_speed_mm_s: float = 5.0   # 无可用 ay 的旧/合成录制：世界 y 垂直速度绝对值阈值
    passive_my_down_speed_mm_s: float = 10.0      # ay 可用时额外用世界 y 向下速度补抓镜头跟随后的真坠落；高于普通下坡行走速度，避免把正常地形走成腾空
    passive_my_max_half_window_sec: float = 0.55  # 世界 my 斜率窗口自适应上限：低帧率时至少覆盖4个实际样本，25Hz 仍用原 ±half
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
    merge_overlap_sample_step_mm: float = 0.25   # 重叠区鲁棒统计采样步长
    merge_overlap_quantile: float = 0.90         # 高度/局部斜率差的 P90 必须落入门限
    merge_overlap_median_frac: float = 0.50      # 中位差必须 <= 原门限的此比例，避免系统性偏移靠少数点混层
    max_ground_x_step_mm: float = 8.0         # 相邻地面帧 x 跳变超过此值视为不连续，另起一段
    max_ground_y_step_mm: float = 2.5         # 相邻地面帧突然向下跳超过此值（而非常规坡度行走）视为台阶/失足断点，另起段
    min_ground_track_frames: int = 4          # 有效地面轨迹最低帧数（剔除两三帧瞬态落地/滑落）
    min_ground_track_duration_sec: float = 0.30  # 有效地面轨迹最短持续时间（保留0.4s级真实短桥接轨迹，剔除3帧/0.2s级失足残片）
    short_track_duration_sec: float = 0.60     # 短于此时长的轨迹必须覆盖足够横向跨度，才可独立成为平台证据
    short_track_min_x_span_mm: float = 3.0     # 短轨迹横向覆盖门槛；真正桥接段可并入主平台，1~2mm擦边小块不足以自证新平台
    max_platform_grade: float = 0.85          # 最终平台整体 |dy|/|dx| 上限：挡住混合近垂直坠落残影；常规坡实测约0.17~0.36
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


@dataclass
class RopeRun:
    x_center: float
    y_top: float
    y_bottom: float
    frame_indices: set[int] = field(default_factory=set)
    anchors: list[tuple[float, float]] = field(default_factory=list)   # 起爬前最后接地 + 结束后的第一接地 (mx,my)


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
def parse_recording_lines(lines) -> tuple[list[RawFrame], dict, list[tuple[float, float]]]:
    """把 JSONL 文本行解析为推断用 RawFrame，同时返回实际写盘的有限原始黄点。

    - RawFrame 会按原规则把 idle_skipped 展开为等间隔重复帧，供平台/绳推断。
    - raw_points 是每行实际写入的 (mx,my)：不包含空闲压缩恢复出的重复帧，也不包含
      null/非有限黄点；实时预览的原始轨迹圆点直接消费它。
    """
    stats = {"lines": 0, "bad_lines": 0, "missing_dot": 0, "idle_skipped_lines": 0, "idle_restored_frames": 0}
    frames: list[tuple[float, int, RawFrame]] = []
    raw_points: list[tuple[float, float]] = []
    prev_phys: RawFrame | None = None
    for lineno, line in enumerate(lines):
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
        # 攀爬只来自轨迹与按键 telemetry；旧录制即使带 ropes 键也不解析、不读取。
        raw = RawFrame(t, mx, my, ax, ay, keys)
        raw_points.append((mx, my))
        # 空闲写盘压缩：N 个被略去的样本必为空闲、坐标与上一真实样本完全相同（keys 为空）。
        # 仅在内存里按真实时间区间均匀恢复，当前物理行的实际读数原样保留；旧录制没有此键。
        skipped_raw = obj.get("idle_skipped", 0)
        skipped = 0
        if isinstance(skipped_raw, int) and not isinstance(skipped_raw, bool) and skipped_raw > 0:
            skipped = skipped_raw
        if skipped and prev_phys is not None and t > prev_phys.t:
            stats["idle_skipped_lines"] += 1
            stats["idle_restored_frames"] += skipped
            span = t - prev_phys.t
            for j in range(1, skipped + 1):
                tj = prev_phys.t + span * j / (skipped + 1)
                frames.append((tj, lineno, RawFrame(tj, prev_phys.mx, prev_phys.my, prev_phys.ax, prev_phys.ay, frozenset())))
        frames.append((t, lineno, raw))
        prev_phys = raw
    frames.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in frames], stats, raw_points


def load_frames(path: str | Path) -> tuple[list[RawFrame], dict]:
    with open(path, "r", encoding="utf-8") as fh:
        frames, stats, _raw_points = parse_recording_lines(fh)
    return frames, stats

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
    3) 连续通过筛选的帧组成爬绳段；前后各回看最后一个非垂直按键帧的位置作为接地锚点。
       不读任何视觉标注；x、y 全部来自玩家自己的小地图轨迹和按键。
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
        runs.append(RopeRun(x_center, float(min(ys)), float(max(ys)), set(idxs), anchors))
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
        merged.append({
            "mx": sum(r.x_center for r in group) / len(group),
            "y_top": min(r.y_top for r in group),           # 观察到的可爬范围，不是视觉绳端
            "y_bottom": max(r.y_bottom for r in group),
            "anchors": [a for r in group for a in r.anchors],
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


def _centered_slope(frames: list[RawFrame], i: int, half: float, attr: str, only: list[bool] | None = None,
                    *, min_samples: int = 3, max_half: float | None = None) -> float | None:
    t = float(frames[i].t)
    n = len(frames)
    h = float(half)
    while True:
        lo = i
        while lo > 0 and t - float(frames[lo - 1].t) <= h + _EPS:
            lo -= 1
        hi = i
        while hi < n - 1 and float(frames[hi + 1].t) - t <= h + _EPS:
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
        if len(ts) >= int(min_samples):
            return _slope_mm_per_s(ts, ys, int(min_samples))
        # 固定半窗在低帧率下可能一个邻点都覆盖不到：仅对显式允许的中心回归逐级扩窗，直到有足够实际样本。
        if max_half is None or h >= float(max_half) - _EPS:
            return None
        h = min(float(max_half), h * 1.5 + _EPS)


def _passive_seed_expand(seed_lo: int, seed_hi: int, frames: list[RawFrame], base: list[bool], cfg: BuildConfig, use_ay: bool) -> tuple[int, int]:
    """无按键被动飞行/坠落的种子扩展：屏幕 ay 可补抓上抛前段，世界 my 必须负责镜头跟随后直到真正落地。"""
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
    # 世界 my 向下为正：向任一种子前方回溯连续下落帧；y 向下的真实位移不受镜头跟随影响。
    while a > 0 and base[a - 1] and frames[a].my - frames[a - 1].my > _EPS:
        a -= 1

    def world_landed(k: int) -> bool:
        """从 k 起未来稳定窗内世界 y 已稳定，说明 k 是落地确认帧而非仍在下降。"""
        win = float(cfg.jump_stable_window_sec)
        t0 = frames[k].t
        ys = [frames[k].my]
        j = k + 1
        while j < n and frames[j].t - t0 <= win + _EPS:
            ys.append(frames[j].my)
            j += 1
        if len(ys) < 3 or frames[j - 1].t - t0 < win * 0.65:
            return False
        return max(ys) - min(ys) <= float(cfg.flat_y_range_mm) + _EPS

    # 向后沿世界 y 持续下降推进到落地：ay 峰值在镜头跟随后会饱和/回落，不能作为终点。
    while b + 1 < n and base[b + 1]:
        cur, nxt = frames[b], frames[b + 1]
        if nxt.my - cur.my <= _EPS or world_landed(b + 1):
            break
        b += 1
    if not use_ay:
        # 无屏幕证据的合成录制：起飞/落地的量化边界各多剔除一帧。
        if a > 0 and base[a - 1]:
            a -= 1
        if b + 1 < n and base[b + 1] and not world_landed(b + 1):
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
    seed_set: set[int] = set()
    my_thr = float(cfg.passive_my_down_speed_mm_s if use_ay else cfg.passive_fallback_my_speed_mm_s)
    for i in range(n):
        if not base[i]:
            continue
        # 屏幕锚点证据与地图世界 y 证据取并集：镜头跟随后 ay 可饱和，但世界 my 仍真实下降。
        if use_ay and frames[i].ay is not None:
            v_ay = _centered_slope(frames, i, half, "ay", only=base)
            if v_ay is not None and v_ay >= float(cfg.passive_ay_down_speed_px_s) - _EPS:
                seed_set.add(i)
        v_my = _centered_slope(frames, i, half, "my", only=base, min_samples=4,
                               max_half=float(cfg.passive_my_max_half_window_sec))
        if v_my is not None and (v_my >= my_thr - _EPS if use_ay else abs(v_my) >= my_thr - _EPS):
            seed_set.add(i)
    seeds_raw = sorted(seed_set)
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
                    or abs(f.mx - prev.mx) > float(cfg.max_ground_x_step_mm) + _EPS \
                    or f.my - prev.my > float(cfg.max_ground_y_step_mm) + _EPS:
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
        duration = float(seg[-1].t) - float(seg[0].t)
        x_span = max(xs) - min(xs)
        weak = (len(seg) < int(cfg.min_ground_track_frames)
                or duration + _EPS < float(cfg.min_ground_track_duration_sec)
                or (duration + _EPS < float(cfg.short_track_duration_sec)
                    and x_span + _EPS < float(cfg.short_track_min_x_span_mm)))
        if x_span + _EPS < float(cfg.min_track_x_span_mm) or weak:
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


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    k = max(0.0, min(1.0, float(q))) * (len(ordered) - 1)
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _domains_compatible(a: list[tuple[float, float]], b: list[tuple[float, float]], cfg: BuildConfig) -> bool:
    """比较两条已拟合折线在重叠/紧邻处的实际 y(x) 与局部斜率连续性。

    重叠区用鲁棒统计（中位差 + P90）而非单点最大值：重复走过的同一坡面允许端点/分箱平滑造成少量离群，
    但中间至少一半采样和 90% 采样必须分别稳定落入门限，系统性偏移的另一层不会仅靠少数点混入。
    """
    ax1, ax2 = a[0][0], a[-1][0]
    bx1, bx2 = b[0][0], b[-1][0]
    lo, hi = max(ax1, bx1), min(ax2, bx2)
    slope_tol = float(cfg.slope_min_local_tol)
    if lo <= hi + _EPS:
        span = max(0.0, hi - lo)
        step = max(0.05, float(cfg.merge_overlap_sample_step_mm))
        ns = 1 if span <= _EPS else max(2, int(math.ceil(span / step)) + 1)
        xs = [lo + span * j / (ns - 1) for j in range(ns)] if ns > 1 else [lo]
        dys = [abs(_poly_y_at(a, x) - _poly_y_at(b, x)) for x in xs]
        sds = [abs(_poly_slope_at(a, x) - _poly_slope_at(b, x)) for x in xs]
        q = float(cfg.merge_overlap_quantile)
        frac = float(cfg.merge_overlap_median_frac)
        y_tol = float(cfg.merge_overlap_y_tol_mm)
        if _quantile(dys, 0.5) > y_tol * frac + _EPS or _quantile(dys, q) > y_tol + _EPS:
            return False
        if _quantile(sds, 0.5) > slope_tol * frac + _EPS or _quantile(sds, q) > slope_tol + _EPS:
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
    steep_dropped = 0
    for c in clusters:
        is_slope, pts, x1, x2, ylo, yhi = _finalize_platform(c.polyline, cfg)
        if x2 <= x1 + _EPS:
            continue
        if (yhi - ylo) / max(x2 - x1, _EPS) > float(cfg.max_platform_grade) + _EPS:
            steep_dropped += 1
            continue                   # 输出前物理合理性兜底：近垂直残影不是可行走平台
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
    info["_states"] = states
    info.update({
        "stable_episodes": len(tracks) + dust,          # 兼容旧键：连续地面轨迹段总数
        "qualified_seeds": seeds,                        # 兼容旧键：通过跨度过滤的地面轨迹数
        "ignored_unqualified": dust,                     # 兼容旧键：被过滤的极小抖动碎段
        "merged_seed_clusters": merges,
        "steep_dropped": steep_dropped,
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


def extract_observed_jumps(frames: list[RawFrame], states: list[str], platforms: list[dict],
                           cfg: BuildConfig) -> tuple[list[dict], dict]:
    """从 AIR_JUMP 段提取实际起跳→落稳证据；弧线不产生任何平台样本。

    只接受前后都明确是 GROUND、起落点都能吸附最终走路平台的跨平台跳跃。落点未被
    平稳走过时仅计入未解析观察，不伪造平台；补录走路后全量重建即可解析成观察边。
    """
    out: list[dict] = []
    stats = {"jump_episodes": 0, "jump_resolved": 0, "jump_landing_unresolved": 0,
             "jump_same_platform": 0, "jump_unbounded": 0, "jump_without_key_rejected": 0}
    n = len(frames)
    i = 0
    half = float(cfg.observed_takeoff_halfwidth_mm)
    while i < n:
        if states[i] != AIR_JUMP:
            i += 1
            continue
        start = i
        while i < n and states[i] == AIR_JUMP:
            i += 1
        end = i                                   # exclusive
        stats["jump_episodes"] += 1
        # 只有显式按下跳跃键起始的 AIR_JUMP 才能成为连通性证据。AIR_JUMP 状态机在个别低帧率/边界帧
        # 可能残留覆盖到无 jump 的碎片段；被击飞/自然走落的 AIR_PASSIVE 更绝不在此登记为跳跃边。
        if "jump" not in frames[start].keys:
            stats["jump_without_key_rejected"] += 1
            continue
        if start == 0 or end >= n:
            stats["jump_unbounded"] += 1
            continue
        take_i, land_i = start - 1, end - 1
        if states[take_i] != GROUND or states[end] != GROUND:
            stats["jump_unbounded"] += 1
            continue
        take, land = frames[take_i], frames[land_i]
        src = _anchor_platform((take.mx, take.my), platforms, cfg)
        dst = _anchor_platform((land.mx, land.my), platforms, cfg)
        if src is None:
            stats["jump_unbounded"] += 1
            continue
        if dst is None:
            stats["jump_landing_unresolved"] += 1
            continue
        if str(src["id"]) == str(dst["id"]):
            stats["jump_same_platform"] += 1
            continue
        first_keys = frames[start].keys
        # down 与 jump 同时/先后在起跳首帧出现才是主动下跳；普通走落没有 jump，不会走到这里。
        kind = "DROP_DOWN" if "down" in first_keys else "JUMP_UP"
        dx = float(land.mx) - float(take.mx)
        seen = set().union(*(frames[k].keys for k in range(start, end)))
        # 实际按住的方向键优先于落点差值（空中可松键/被击退）；方向键不唯一时才用落点符号。
        if "right" in seen and "left" not in seen:
            direction = "right"
        elif "left" in seen and "right" not in seen:
            direction = "left"
        elif dx < -0.2:
            direction = "left"
        else:
            direction = "right"
        x = float(take.mx)
        rng = [[round(x - half, 4), round(x + half, 4)]]
        edge = {"from": str(src["id"]), "to": str(dst["id"]), "kind": kind, "evidence": "observed_jump"}
        if kind == "JUMP_UP":
            edge["direction"] = direction
            edge["takeoff_ranges"] = rng
        else:
            edge["drop_ranges"] = rng
        out.append(edge)
        stats["jump_resolved"] += 1
    return out, stats


def build_ropes(rope_out: list[dict], platforms: list[dict], cfg: BuildConfig) -> list[dict]:
    """把实际走过的攀爬段变成可通行绳；不读取视觉框、不推测未观察的端点。

    x / 可爬 y 范围全部来自稳定爬行轨迹；low/high 平台只取爬前、爬后确实接地并被平台吸附的两端。
    单端、同平台往返或吸附不到平台的轨迹不生成绳，避免仅凭长度猜测拓扑。
    """
    ropes: list[dict] = []
    for r in rope_out:
        mx = round(float(r["mx"]), 2)
        climb_top, climb_bottom = round(float(r["y_top"]), 2), round(float(r["y_bottom"]), 2)
        if climb_bottom <= climb_top:
            continue
        anchors = list(r.get("anchors") or [])
        matched = [(a, p) for a in anchors for p in [_anchor_platform(a, platforms, cfg)] if p is not None]
        if len(matched) < 2:
            continue
        low_anchor, low_p = max(matched, key=lambda item: (float(item[0][1]), str(item[1]["id"])))
        high_anchor, high_p = min(matched, key=lambda item: (float(item[0][1]), str(item[1]["id"])))
        if low_p["id"] == high_p["id"]:
            continue
        ropes.append({
            "id": f"r{len(ropes)}", "mx": mx, "x": mx,
            "y_top": climb_top, "y_bottom": climb_bottom, "top_y": climb_top, "bottom_y": climb_bottom,
            "climb_top_y": climb_top, "climb_bottom_y": climb_bottom,
            "attach_top_y": round(float(high_anchor[1]), 2), "attach_bottom_y": round(float(low_anchor[1]), 2),
            "low_platform_id": str(low_p["id"]), "high_platform_id": str(high_p["id"]),
        })
    return ropes


def infer_map(frames: list[RawFrame], cfg: BuildConfig | None = None) -> tuple[list[dict], list[dict], dict]:
    cfg = cfg or BuildConfig()
    runs = detect_rope_runs(frames, cfg)
    platforms, info = build_platforms(frames, runs, cfg)
    states = info.pop("_states", [])
    observed, obs_stats = extract_observed_jumps(frames, states, platforms, cfg)
    info.update(obs_stats)
    info["observed_transitions"] = observed
    rope_out = merge_rope_runs(runs, cfg)
    ropes = build_ropes(rope_out, platforms, cfg)
    return platforms, ropes, info


# =============================================================================
# 4. 预览图（蓝色平地 + 橙色斜坡折线 + 绿色竖绳 + 原始轨迹淡色点）
# =============================================================================
PREVIEW_TEMPLATE_PATH = SCRIPTS_DIR / "map_preview_template.html"


def render_preview(frames: list[RawFrame], platforms: list[dict], ropes: list[dict], out_path: Path,
                   title: str = "Map preview", connectivity: dict | None = None) -> None:
    """生成自包含预览 HTML（不再画 PNG）：真实空间叠加图 + 邻接矩阵 + 分层拓扑有向图 + 纯几何骨架。

    模板参照 data/maps/demo.html 交互，静态 CSS/JS 内联，地图数据作为唯一注入内容；节点、
    坐标范围、平台/绳数量和最终连通边全部由本次构建产物决定。预览只读最终平台/绳/边，不消费原始帧。
    """
    import html as _html
    template = PREVIEW_TEMPLATE_PATH.read_text(encoding="utf-8")
    doc = {
        "map_name": str(title), "coord_space": "minimap", "platforms": list(platforms), "ropes": list(ropes),
        "connectivity": connectivity if connectivity is not None else {"version": 1, "edges": []},
    }
    # 防止地图名/未来字段中出现 </script> 提前关闭内联数据块。
    payload = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = template.replace("__MAP_TITLE__", _html.escape(str(title))).replace("__MAP_DATA__", payload)
    Path(out_path).write_text(page, encoding="utf-8")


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
    # 先定稿走路平台/绳，再用实际跳跃观察裁剪几何推断；未解析落点不会进入运行期图。
    connectivity = compute_platform_connectivity(map_data_from_document(doc, source=f"{map_name}(build)"), _NAV_DEFAULTS,
                                                 observed_edges=info.get("observed_transitions") or ())
    doc["connectivity"] = connectivity
    json_path = out_dir / f"{map_name}.json"
    json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log.info(f"{in_path.name} -> {json_path} | 平台={len(platforms)}（平地={info['flats']}，斜坡={info['slopes']}） 绳子={len(ropes)} 连通边={len(connectivity['edges'])}")
    log.info(f"  原始行={stats['lines']} 坏行={stats['bad_lines']} 缺黄点跳过={stats['missing_dot']} 有效={len(frames)} | 地面帧={info['ground_frames']} 跳跃空中={info['jump_frames']} 爬绳={info['rope_frames']} 被动/坠落={info['passive_frames']} 无输入自移={info['self_motion_frames']} | 地面轨迹={info['stable_episodes']} 采用={info['qualified_seeds']} 碎段过滤={info['ignored_unqualified']} 合并={info['merged_seed_clusters']}")
    obs_n = sum(1 for e in connectivity["edges"] if e.get("evidence") == "observed_jump")
    inf_n = sum(1 for e in connectivity["edges"] if e.get("evidence") == "inferred")
    log.info(f"  证据优先级：实际跳跃观察={obs_n} 条最终边（解析 {info['jump_resolved']}/{info['jump_episodes']} 段；未解析落点 {info['jump_landing_unresolved']}，同平台 {info['jump_same_platform']}）| 几何推断保留={inf_n} 条；推断只补观察未覆盖范围")
    if ropes:
        log.info("  绳来自走过的轨迹（无视觉标注）：x=稳定爬行世界其中位数，范围=实际经过的可爬 y：")
    for r in ropes:
        link = f"{r['low_platform_id']}<->{r['high_platform_id']}"
        log.info(f"  {r['id']} x={r['mx']:.2f} 拓扑={link} | attach_y={r['attach_top_y']:.2f}..{r['attach_bottom_y']:.2f} mm"
              f" | climb_y={r['climb_top_y']:.2f}..{r['climb_bottom_y']:.2f} mm")
    preview_path = None
    if preview:
        preview_path = out_dir / f"{map_name}_preview.html"
        try:
            render_preview(frames, platforms, ropes, preview_path, title=map_name, connectivity=connectivity)
            log.info(f"  预览 HTML -> {preview_path}")
        except Exception as exc:
            log.warn(f"预览 HTML 生成失败（{in_path.name}）：{type(exc).__name__}: {exc}")
            preview_path = None
    return {"platforms": len(platforms), "slopes": info["slopes"], "ropes": len(ropes), "json": json_path, "preview": preview_path, "info": info}


def main() -> int:
    parser = argparse.ArgumentParser(description="离线把 record_map JSONL 推断为平地/斜坡折线平台 + 绳子 map.json + preview.html；无参数批量处理 data/recordings 全部 *.jsonl")
    parser.add_argument("input", nargs="?", default=None, help="可选：单个 .jsonl 或目录；默认 data/recordings 下全部 *.jsonl")
    parser.add_argument("--name", default=None, help="可选覆盖地图名（仅单文件时可用；默认直接用录制文件名 stem）")
    parser.add_argument("--out-dir", default=None, help="输出目录（默认 data/maps）")
    parser.add_argument("--rope-min-span", type=float, default=BuildConfig.rope_min_vertical_span_px)
    parser.add_argument("--min-stable-sec", type=float, default=BuildConfig.min_stable_sec, help="已弃用（旧平地算法参数，仅为兼容保留；新算法按地面轨迹拟合折线）")
    parser.add_argument("--stable-y-tol", type=float, default=BuildConfig.stable_y_tol_px, help="已弃用（旧平地算法参数，仅为兼容保留）")
    parser.add_argument("--no-preview", action="store_true", help="只写 JSON，不生成 preview.html")
    args = parser.parse_args()
    recordings = discover_recordings(args.input)
    if not recordings:
        if args.input is None:
            log.info(f"{cfg.DATA_DIR / 'recordings'} 下没有 *.jsonl 录制")
            return 0
        log.error(f"找不到录制输入：{args.input}")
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
            log.error(f"{in_path.name}: {type(exc).__name__}: {exc}")
    if len(recordings) > 1 or failed:
        log.info(f"批量完成：成功={ok} 失败={failed} / 共{len(recordings)} | 合计 平台={totals['platforms']}（斜坡={totals['slopes']}） 绳子={totals['ropes']} -> {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
