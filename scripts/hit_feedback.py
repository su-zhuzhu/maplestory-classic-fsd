# -*- coding: utf-8 -*-
"""
hit_feedback.py —— 新栈只读受击证据组件（main.py 命中确认 / debug.py 人工复核共用）：
定位怪物受击时头顶出现的“矩形血条”（有绿色填充或已空血无绿填充都算）。本文件已迁入 scripts/ 自包含，只读取 config。

用户实机纠正（2026-12-20，截图证据）：
  * 旧版找“细长红色填充条”是错的。怪物受击时头顶才出现一个带灰白矩形边框、黑底的血条，已有伤害填充是绿色。
  * 必须实际定位/框出这条矩形血条；不是见绿就算，也不是见红色就算。
  * 只在玩家周围 1.5 × 当前最大攻击距离内找，不在全屏找。超距的怪物即使有血条也不作为本帧命中证据。
  * 血条只显示自己造成的伤害；出现只证明该怪受过自己的伤，不能单独证明恰好是某一次按键命中。
  * 用户补充：绿色填充耗尽为0(=空血)时，只要矩形血条仍在，同样代表受击、同样必须触发；不能以“找到绿像素”为必要条件。
  * 用户再补充（2026-12-20）：血条有时被遮挡一部分，希望模糊匹配不完整的血条。完整条先走原严格定位；严格规则一条都
    找不到时才启用“残缺模糊兜底”：从仍可见的水平/竖直灰白边段提出候选，要求至少两条边有足够覆盖，且估计框内可见的
    近黑/亮绿内槽仍达同一纯度阈值；不把被挡住的部分猜成黑/绿。返回 partial=True 的估计框(可能只是露出的一段)。

实现流程（只读传入的BGR帧+追踪框，不抓屏/不加载模型）：
  1. 以玩家像素位置为中心，只保留半径内的真实非预测怪物框；远处框不做像素检测。
  2. 在各候选的头顶ROI内先按严格规则找“灰白边框+近黑内槽”的完整外框；绿填充是槽内可选内容，不是必要条件。
  3. 严格规则找不到时，若 MONSTER_HPBAR_FUZZY_ENABLED：水平边段锚定(缺角/缺口/上下边缺失) + 横边全遮时左右竖边配对，
     允许只露出半条/中间一段/槽被挡住若干；按部分结构证据评分/NMS，左右断开的两段同带可合并成一条估计框。
  4. 在定位出的估计框内量出可见绿色填充子框/面积：满绿、残血窄绿可检测，空血或绿段被挡时 fill_*=0/area=0仍返回血条。
     内槽只接受近黑底与亮绿填充；普通灰底空心框、红等错误亮色填充框、裸绿块、只有一根白线等均不算；遮挡时不降低内槽纯度。
  config 里的阈值来自用户提供的一张165×147截图的像素观察（外框50×8、RGB243边框；绿色填充15×4、RGB(0,243,0)），
  只是可调起点，不是已用大量实机样本训练/标定的识别器。遮挡模糊阈值只用合成遮挡图离线验证，真实泛化仍待用户实跑核对。
  伤害飘字默认关闭，不参与命中。

对外入口：
    detector = HitFeedbackDetector()
    fb = detector.detect(frame_bgr, state.monsters, state.other_player_count,
                         player_center=(px, py), max_attack_distance_px=当前最大攻击距离)
    fb.hp_bars          # 本帧实际定位到的矩形血条外框（整帧屏幕坐标）+绿色填充几何
    fb.hp_bar_tracks    # 框出自己血条的 track_id 集合
    fb.own_hit_tracks   # 血条 + （若实验启用且允许时的）数字；生产默认仅血条
    fb.search_radius_px # 本次实际使用的1.5×最大攻击距离搜索半径；缺玩家位置/射程则不搜、返回空证据
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable

import cv2
import numpy as np

import config as cfg


@dataclass(frozen=True)
class HPBarBox:
    """一帧中在某只怪物头顶定位到的一条矩形受击血条。

    x/y/width/height 是**整条血条外框**(含灰白边框/黑底槽)的整帧屏幕像素坐标，不是YOLO怪物框或头顶ROI。
    fill_x/fill_y/fill_width/fill_height 是外框内部实际检测到的绿色填充子框；area为该绿填充的像素数。
    空血时槽内没有绿色填充，四个fill_*与area均为0，但外框仍是一条有效受击血条(hp_bar_tracks照常包含该track)。

    partial=True 表示这是“被遮挡/残缺”的模糊匹配：严格外框规则没有命中，由仍可见的边框片段/内槽结构
    推断得到。此时几何是现有可见证据下的估计框：可能只覆盖露出来的一段，也可能跨过已被遮住的部分；
    被挡住的绿色填充无法读取，area/fill_*只统计该估计框内真实可见的亮绿像素。partial=False 时仍是原严格几何。
    partial 不参与相等比较，旧的严格框构造/断言保持兼容。
    """
    track_id: int
    x: int
    y: int
    width: int
    height: int
    area: int = 0
    fill_x: int = 0
    fill_y: int = 0
    fill_width: int = 0
    fill_height: int = 0
    partial: bool = field(default=False, compare=False)

    @property
    def x2(self) -> int:
        return self.x + self.width - 1

    @property
    def y2(self) -> int:
        return self.y + self.height - 1

    @property
    def fill_x2(self) -> int:
        return self.fill_x + self.fill_width - 1

    @property
    def fill_y2(self) -> int:
        return self.fill_y + self.fill_height - 1


@dataclass(frozen=True)
class HitFeedback:
    """一帧的命中证据（track_id 来自调用方传入的怪物框/轨迹，与推理实现解耦）。"""
    hp_bar_tracks: frozenset[int] = frozenset()
    number_tracks: frozenset[int] = frozenset()
    own_hit_tracks: frozenset[int] = frozenset()
    numbers_allowed: bool = True
    hp_bars: tuple[HPBarBox, ...] = ()
    search_radius_px: float | None = None          # 本次1.5×最大攻击距离的搜索半径；None=没有有效范围，未搜
    searched_tracks: frozenset[int] = frozenset()  # 真正进入附近范围的真实怪物track（并非都框到了条）
    max_attack_distance_px: float | None = None    # 本次调用者给出的当前最大攻击距离(半径=factor×此值)


def _hsv_mask(hsv: np.ndarray, hue_ranges, min_sat: int, min_val: int) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    lower = np.array((0, int(min_sat), int(min_val)), dtype=np.uint8)
    for lo, hi in hue_ranges:
        lower[0] = int(lo)
        upper = np.array((int(hi), 255, 255), dtype=np.uint8)
        mask |= cv2.inRange(hsv, lower, upper)
    return mask


def _find_monster_hp_bar_components(crop_bgr: np.ndarray, *, masks=None):
    """在头顶ROI内定位灰白边框+近黑内槽的矩形受击血条，并量出其中可选的绿色填充。

    返回每个合格血条的局部几何 tuple：
      (outer_x, outer_y, outer_w, outer_h, fill_x, fill_y, fill_w, fill_h, dark_ratio, green_area)
    全部相对ROI左上角。空血(无绿填充)时fill_*全0、green_area=0、dark_ratio≈1，外框照常返回。
    先认矩形外框而不是先找绿色：绿色只是“非空血”的填充几何，不是血条是否存在的必要条件。
    本函数是严格路径；只有外框/边段基本完整时命中。masks可传入已算好的(_bar_pixel_masks)，避免模糊兜底时重复计算。
    """
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return []
    if masks is None:
        border, dark, green_mask, _explained = _bar_pixel_masks(crop_bgr)
    else:
        border, dark, green_mask = masks[0], masks[1], masks[2]
    frame_h, frame_w = border.shape
    min_w, max_w = int(cfg.MONSTER_HPBAR_FRAME_MIN_WIDTH_PX), int(cfg.MONSTER_HPBAR_FRAME_MAX_WIDTH_PX)
    min_h, max_h = int(cfg.MONSTER_HPBAR_FRAME_MIN_HEIGHT_PX), int(cfg.MONSTER_HPBAR_FRAME_MAX_HEIGHT_PX)
    found: dict[tuple[int, int, int, int], tuple] = {}
    for bottom in range(frame_h):
        # 每条候选底边必须是连续灰白横线；再沿其左端向上连续量出左侧边框/总高度。
        # 伤害数字可遮住顶边右侧/右上角，所以顶、右允许仅部分可见；底边完整是截图/空血同样成立的结构。
        row = border[bottom]
        x = 0
        while x < frame_w:
            if not bool(row[x]):
                x += 1
                continue
            left = x
            while x < frame_w and bool(row[x]):
                x += 1
            right = x - 1
            width = right - left + 1
            if not (min_w <= width <= max_w):
                continue
            count = 0
            yy = bottom
            while yy >= 0 and bool(border[yy, left]) and count <= max_h:
                count += 1
                yy -= 1
            if not (min_h <= count <= max_h):
                continue
            top = bottom - count + 1
            right_cov = float(border[top:bottom + 1, right].mean())
            top_cov = float(border[top, left:right + 1].mean())
            if right_cov + 1e-9 < float(cfg.MONSTER_HPBAR_BORDER_MIN_RIGHT_COVERAGE):
                continue
            if top_cov + 1e-9 < float(cfg.MONSTER_HPBAR_BORDER_MIN_TOP_COVERAGE):
                continue
            inner_dark = dark[top + 1:bottom, left + 1:right]        # 内槽，不含外框
            if inner_dark.size == 0:
                continue
            inner_green = green_mask[top + 1:bottom, left + 1:right]
            total = int(inner_dark.size)
            dark_count = int(np.count_nonzero(inner_dark))
            green_count = int(np.count_nonzero(inner_green))
            # 满绿时黑底会变少，不能沿用“黑底必须≥30%”误拒满血条；空槽全黑/满绿/残绿都须通过。
            # 同时只认近黑底+亮绿填充，拒绝普通灰底空心框或红色等其它亮色填充冒充。
            explained = int(np.count_nonzero(inner_dark | inner_green))
            if explained / float(total) + 1e-9 < float(cfg.MONSTER_HPBAR_INTERIOR_MIN_DARK_OR_GREEN_RATIO):
                continue
            if green_count > 0:
                ys, xs = np.nonzero(inner_green)
                gx = int(left + 1 + int(xs.min()))
                gy = int(top + 1 + int(ys.min()))
                gw = int(int(xs.max()) - int(xs.min()) + 1)
                gh = int(int(ys.max()) - int(ys.min()) + 1)
                area = green_count
            else:
                gx = gy = gw = gh = area = 0                          # 空血：绿填充为0，但矩形条仍在，照常返回
            key = (int(left), int(top), int(width), int(count))
            found[key] = (int(left), int(top), int(width), int(count), int(gx), int(gy), int(gw), int(gh),
                          float(dark_count) / float(total), int(area))
    # 绿色面积大的优先；空槽(area0)排在后面但不会丢。相同面积按从上到下、从左到右，保证输出/绘制顺序确定。
    return sorted(found.values(), key=lambda c: (-c[-1], c[1], c[0], c[2], c[3]))


@dataclass(frozen=True)
class _LocatedHPBar:
    """内部结果：geometry保持旧的10元组，partial/score供新逻辑区分严格框与模糊框。"""
    geometry: tuple
    partial: bool = False
    score: float = 0.0


@dataclass(frozen=True)
class _FuzzyRect:
    x: int
    y: int
    width: int
    height: int
    score: float
    ring_coverage: float
    interior_fit: float


def _bar_pixel_masks(crop_bgr: np.ndarray):
    """返回(灰白边, 近黑槽, 亮绿填充, 近黑或亮绿)四个ROI内布尔掩码；与严格定位使用同一套阈值。"""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    green = _hsv_mask(hsv, cfg.MONSTER_HPBAR_GREEN_HUE_RANGES,
                      int(cfg.MONSTER_HPBAR_GREEN_MIN_SAT), int(cfg.MONSTER_HPBAR_GREEN_MIN_VAL)) > 0
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    ch_min = rgb.min(axis=2).astype(np.int16)
    ch_max = rgb.max(axis=2).astype(np.int16)
    border = (ch_min >= int(cfg.MONSTER_HPBAR_BORDER_MIN_VAL)) & ((ch_max - ch_min) <= int(cfg.MONSTER_HPBAR_BORDER_MAX_CHROMA))
    dark = ch_max <= int(cfg.MONSTER_HPBAR_INTERIOR_MAX_VAL)
    return border, dark, green, dark | green


def _bridged_runs(line: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """一维bool线上的可见像素段；相距不超过max_gap的1~2px小缺口合并为同一段(端点仍是最外侧真实像素)。"""
    idx = np.flatnonzero(line)
    if idx.size == 0:
        return []
    gap = max(0, int(max_gap))
    runs: list[tuple[int, int]] = []
    start = prev = int(idx[0])
    for raw in idx[1:]:
        pos = int(raw)
        if pos - prev - 1 > gap:
            runs.append((start, prev))
            start = pos
        prev = pos
    runs.append((start, prev))
    return runs


def _fuzzy_candidate_ok(x: int, y: int, w: int, h: int, frame_w: int, frame_h: int) -> bool:
    min_w = int(cfg.MONSTER_HPBAR_FUZZY_MIN_WIDTH_PX)
    min_w = max(min_w, int(cfg.MONSTER_HPBAR_FRAME_MIN_WIDTH_PX) // 2)   # 允许半条，但不允许把阈值乱调到几个像素
    max_w = int(cfg.MONSTER_HPBAR_FRAME_MAX_WIDTH_PX)
    min_h, max_h = int(cfg.MONSTER_HPBAR_FRAME_MIN_HEIGHT_PX), int(cfg.MONSTER_HPBAR_FRAME_MAX_HEIGHT_PX)
    if not (min_w <= w <= max_w and min_h <= h <= max_h):
        return False
    if x < 0 or y < 0 or x + w > frame_w or y + h > frame_h:
        return False
    return (w / float(h)) + 1e-9 >= float(cfg.MONSTER_HPBAR_FUZZY_MIN_ASPECT)


def _horizontal_fuzzy_candidates(border: np.ndarray) -> set[tuple[int, int, int, int]]:
    """由每条可见的水平灰白边段生成假设：它可能是完整条的顶边或底边，完整高度未知时枚举允许高度。

    遮挡把一条边切成几段时，每段都按其实际可见范围成为一个“残缺框”候选；若只有一半可见(例如25px)，
    出来的就是这半段的估计框，不凭空声称知道被挡住的另一半宽度。
    """
    fh, fw = border.shape
    gap = int(cfg.MONSTER_HPBAR_FUZZY_BORDER_GAP_PX)
    min_w = int(cfg.MONSTER_HPBAR_FUZZY_MIN_WIDTH_PX)
    max_w = int(cfg.MONSTER_HPBAR_FRAME_MAX_WIDTH_PX)
    min_h, max_h = int(cfg.MONSTER_HPBAR_FRAME_MIN_HEIGHT_PX), int(cfg.MONSTER_HPBAR_FRAME_MAX_HEIGHT_PX)
    out: set[tuple[int, int, int, int]] = set()
    for row in range(fh):
        for left, right in _bridged_runs(border[row], gap):
            w = right - left + 1
            if not (min_w <= w <= max_w):
                continue
            for h in range(min_h, max_h + 1):
                if row + h <= fh and _fuzzy_candidate_ok(left, row, w, h, fw, fh):
                    out.add((left, row, w, h))              # 该边段是顶边
                top = row - h + 1
                if top >= 0 and _fuzzy_candidate_ok(left, top, w, h, fw, fh):
                    out.add((left, top, w, h))              # 该边段是底边
    return out


def _vertical_pair_fuzzy_candidates(border: np.ndarray) -> set[tuple[int, int, int, int]]:
    """上下横边几乎全被挡住时的补充：左右两条竖边各是一段灰白线，成对给出x范围与可见高度。"""
    fh, fw = border.shape
    gap = int(cfg.MONSTER_HPBAR_FUZZY_BORDER_GAP_PX)
    min_h, max_h = int(cfg.MONSTER_HPBAR_FRAME_MIN_HEIGHT_PX), int(cfg.MONSTER_HPBAR_FRAME_MAX_HEIGHT_PX)
    max_w = int(cfg.MONSTER_HPBAR_FRAME_MAX_WIDTH_PX)
    runs: list[tuple[int, int, int, int]] = []
    for col in range(fw):
        for top, bottom in _bridged_runs(border[:, col], gap):
            length = bottom - top + 1
            if min_h <= length <= max_h:
                runs.append((col, top, bottom, length))
    out: set[tuple[int, int, int, int]] = set()
    for i, (c1, t1, b1, l1) in enumerate(runs):
        for c2, t2, b2, l2 in runs[i + 1:]:
            if c2 <= c1:
                continue
            w = c2 - c1 + 1
            if w > max_w:
                break
            hypotheses: set[tuple[int, int]] = set()
            for top, bottom, length in ((t1, b1, l1), (t2, b2, l2)):
                if top <= b2 and t2 <= bottom:                   # 两条侧边至少在竖直方向有重叠才可能是同一矩形
                    hypotheses.add((top, length))
            uy, uby = min(t1, t2), max(b1, b2)                   # 一侧被遮短、另一侧更长时取并集
            uh = uby - uy + 1
            if min_h <= uh <= max_h:
                hypotheses.add((uy, uh))
            for y, h in hypotheses:
                if _fuzzy_candidate_ok(c1, y, w, h, fw, fh):
                    out.add((c1, y, w, h))
    return out


def _evaluate_fuzzy_rect(border: np.ndarray, dark: np.ndarray, green: np.ndarray, explained: np.ndarray,
                         x: int, y: int, w: int, h: int) -> _FuzzyRect | None:
    """对候选矩形做部分结构评分；不是看“像不像一块绿”，而是看四条边/内槽还留下多少真实矩形证据。"""
    fh, fw = border.shape
    if not _fuzzy_candidate_ok(x, y, w, h, fw, fh):
        return None
    # 四条边(不计四角)各自被真实灰白像素覆盖的比例。碎片可能天然缺一两条边，不要求四边齐全。
    top_cov = float(np.count_nonzero(border[y, x + 1:x + w - 1])) / float(w - 2)
    bottom_cov = float(np.count_nonzero(border[y + h - 1, x + 1:x + w - 1])) / float(w - 2)
    left_cov = float(np.count_nonzero(border[y + 1:y + h - 1, x])) / float(h - 2)
    right_cov = float(np.count_nonzero(border[y + 1:y + h - 1, x + w - 1])) / float(h - 2)
    covs = (top_cov, bottom_cov, left_cov, right_cov)
    side_min = float(cfg.MONSTER_HPBAR_FUZZY_SIDE_MIN_COVERAGE)
    strong = sum(1 for c in covs if c + 1e-9 >= side_min)
    best_two = sorted(covs, reverse=True)[:2]
    if strong < 2 or sum(best_two) + 1e-9 < float(cfg.MONSTER_HPBAR_FUZZY_MIN_TWO_SIDES_COVERAGE):
        return None
    # 外圈总命中：只算真实灰白像素，不把被遮或背景当命中。
    ring_hits = (int(np.count_nonzero(border[y, x:x + w])) + int(np.count_nonzero(border[y + h - 1, x:x + w]))
                 + int(np.count_nonzero(border[y + 1:y + h - 1, x]))
                 + int(np.count_nonzero(border[y + 1:y + h - 1, x + w - 1])))
    ring_len = 2 * w + 2 * (h - 2)
    ring_coverage = float(ring_hits) / float(ring_len)
    inner_dark = dark[y + 1:y + h - 1, x + 1:x + w - 1]
    inner_green = green[y + 1:y + h - 1, x + 1:x + w - 1]
    inner_explained = explained[y + 1:y + h - 1, x + 1:x + w - 1]
    total = int(inner_explained.size)
    explained_count = int(np.count_nonzero(inner_explained))
    interior_fit = float(explained_count) / float(total)
    # 关键防误报：模糊框只统计“估计框内真实可见”的内槽。不能把框任意扩大，再把扩大出来的区域都当成被遮挡：
    # 那样空心灰白框、红填充框都会借“外面被挡住”洗成合法。所以仍要求该框内近黑/亮绿达到同一内槽纯度阈值；
    # 被挡部分不猜测、不计分，估计框只贴合仍可见的那块证据。红填充白框/灰底空心框因此仍全部拒绝。
    if interior_fit + 1e-9 < float(cfg.MONSTER_HPBAR_INTERIOR_MIN_DARK_OR_GREEN_RATIO):
        return None
    # 排序分：偏好在更多位置上同时保留“灰白边+暗/绿槽”的假设；并列时再由面积/坐标稳定决胜。
    score = 0.55 * ring_coverage + 0.45 * min(1.0, interior_fit) + 0.0008 * float(ring_hits + explained_count)
    return _FuzzyRect(int(x), int(y), int(w), int(h), float(score), float(ring_coverage), float(interior_fit))


def _rect_iou(a: _FuzzyRect, b: _FuzzyRect) -> float:
    ix1, iy1 = max(a.x, b.x), max(a.y, b.y)
    ix2, iy2 = min(a.x + a.width, b.x + b.width), min(a.y + a.height, b.y + b.height)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    return float(inter) / float(a.width * a.height + b.width * b.height - inter)


def _rect_covers_smaller(a: _FuzzyRect, b: _FuzzyRect) -> float:
    """交集占较小矩形的比例；用于NMS去掉被另一个高置信假设完整包含的矮框/窄框。"""
    ix1, iy1 = max(a.x, b.x), max(a.y, b.y)
    ix2, iy2 = min(a.x + a.width, b.x + b.width), min(a.y + a.height, b.y + b.height)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    return float(inter) / float(min(a.width * a.height, b.width * b.height))


def _geometry_for_fuzzy_rect(rect: _FuzzyRect, dark: np.ndarray, green: np.ndarray) -> tuple:
    x, y, w, h = rect.x, rect.y, rect.width, rect.height
    inner_dark = dark[y + 1:y + h - 1, x + 1:x + w - 1]
    inner_green = green[y + 1:y + h - 1, x + 1:x + w - 1]
    total = int(inner_dark.size)
    dark_count = int(np.count_nonzero(inner_dark))
    green_count = int(np.count_nonzero(inner_green))
    if green_count > 0:
        ys, xs = np.nonzero(inner_green)
        gx = int(x + 1 + int(xs.min()))
        gy = int(y + 1 + int(ys.min()))
        gw = int(int(xs.max()) - int(xs.min()) + 1)
        gh = int(int(ys.max()) - int(ys.min()) + 1)
        area = green_count
    else:
        gx = gy = gw = gh = area = 0       # 可能是真空血，也可能是绿色段恰好被挡住；只报告可见绿=0
    return (int(x), int(y), int(w), int(h), int(gx), int(gy), int(gw), int(gh),
            float(dark_count) / float(total), int(area))


def _locate_fuzzy_hp_bars(crop_bgr: np.ndarray, *, masks=None) -> list[_LocatedHPBar]:
    """严格规则漏检时的模糊兜底：容忍被遮挡/被截断的边、缺角、边线小缺口。

    只在仍可见的连续证据区域上给出估计框(partial=True)，不把被挡区域猜成黑/绿或当成合法遮挡。
    """
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return []
    if masks is None:
        border, dark, green, explained = _bar_pixel_masks(crop_bgr)
    else:
        border, dark, green, explained = masks[0], masks[1], masks[2], masks[3]
    def accepted(candidates):
        found = []
        for x, y, w, h in candidates:
            rect = _evaluate_fuzzy_rect(border, dark, green, explained, x, y, w, h)
            if rect is not None:
                found.append(rect)
        return found

    candidates = accepted(_horizontal_fuzzy_candidates(border))
    if not candidates:                  # 横边几乎全被遮时才付出竖边两两配对的代价
        candidates = accepted(_vertical_pair_fuzzy_candidates(border))
    if not candidates:
        return []
    # 同一处真实条会由顶/底边、相邻高度产生多个重叠假设：按证据分NMS，只保留最有把握的估计。
    candidates.sort(key=lambda r: (-r.score, -r.width * r.height, r.y, r.x))
    kept: list[_FuzzyRect] = []
    for rect in candidates:
        if any(_rect_iou(rect, other) >= 0.45 or _rect_covers_smaller(rect, other) >= 0.60 for other in kept):
            continue
        kept.append(rect)
    # 中间被竖直遮挡切成左右两段时，把同一水平带上的可见段合成一条估计框：外框取两段的并集，
    # 竖直范围取证据分更高的一段(另一段常因上/下边框同时被挡而略矮或略偏)，被挡的绿不计入area。
    merge_gap = 24
    max_w = int(cfg.MONSTER_HPBAR_FRAME_MAX_WIDTH_PX)
    changed = True
    while changed:
        changed = False
        for i in range(len(kept)):
            for j in range(i + 1, len(kept)):
                a, b = kept[i], kept[j]
                overlap_y = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
                if overlap_y <= 0 or float(overlap_y) / float(min(a.height, b.height)) + 1e-9 < 0.70:
                    continue
                gap = max(a.x, b.x) - min(a.x + a.width, b.x + b.width)
                if gap > merge_gap:
                    continue
                x1, x2 = min(a.x, b.x), max(a.x + a.width, b.x + b.width)
                if x2 - x1 > max_w:
                    continue
                winner = a if (a.score, a.width * a.height) >= (b.score, b.width * b.height) else b
                merged = _FuzzyRect(int(x1), winner.y, int(x2 - x1), winner.height,
                                    float(max(a.score, b.score)), max(a.ring_coverage, b.ring_coverage),
                                    max(a.interior_fit, b.interior_fit))
                kept = [r for k, r in enumerate(kept) if k not in (i, j)] + [merged]
                changed = True
                break
            if changed:
                break
    kept.sort(key=lambda r: (-r.width * r.height, r.y, r.x))
    return [_LocatedHPBar(_geometry_for_fuzzy_rect(r, dark, green), partial=True, score=r.score) for r in kept]


def _locate_monster_hp_bars(crop_bgr: np.ndarray) -> list[_LocatedHPBar]:
    """先走完整/近完整的严格外框定位；仅当严格规则一条都找不到时启用模糊残缺匹配。"""
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return []
    masks = _bar_pixel_masks(crop_bgr)          # 严格/模糊共用一次像素掩码
    strict = _find_monster_hp_bar_components(crop_bgr, masks=masks)
    if strict:
        return [_LocatedHPBar(g, partial=False) for g in strict]
    if not bool(cfg.MONSTER_HPBAR_FUZZY_ENABLED):
        return []
    return _locate_fuzzy_hp_bars(crop_bgr, masks=masks)


def _has_monster_hp_bar(crop_bgr: np.ndarray) -> bool:
    """兼容旧调用：头顶ROI里是否至少定位到一条合格矩形受击血条（含无绿填充的空槽/遮挡残缺的模糊框）。"""
    return bool(_locate_monster_hp_bars(crop_bgr))


def _has_damage_number(crop_bgr: np.ndarray) -> bool:
    """找暖色、偏竖直的成组小连通域（像一排飘字）；不 OCR、不读取数值，也不把单条血条当数字。"""
    if not bool(cfg.MONSTER_DAMAGE_NUMBER_ENABLED):
        return False
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return False
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    mask = _hsv_mask(hsv, cfg.MONSTER_DAMAGE_HUE_RANGES,
                     int(cfg.MONSTER_DAMAGE_MIN_SAT), int(cfg.MONSTER_DAMAGE_MIN_VAL))
    num, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    glyphs: list[tuple[int, int, int, int]] = []
    for i in range(1, num):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not (int(cfg.MONSTER_DAMAGE_GLYPH_MIN_W_PX) <= bw <= int(cfg.MONSTER_DAMAGE_GLYPH_MAX_W_PX)):
            continue
        if not (int(cfg.MONSTER_DAMAGE_GLYPH_MIN_H_PX) <= bh <= int(cfg.MONSTER_DAMAGE_GLYPH_MAX_H_PX)):
            continue
        if area < int(cfg.MONSTER_DAMAGE_GLYPH_MIN_AREA_PX):
            continue
        if bw / float(max(1, bh)) > float(cfg.MONSTER_DAMAGE_GLYPH_MAX_ASPECT):
            continue                         # 横条（血条等）不是竖直数字笔画
        glyphs.append((x, y, x + bw, y + bh))
    if len(glyphs) < int(cfg.MONSTER_DAMAGE_MIN_GLYPHS):
        return False

    glyphs.sort(key=lambda g: g[0])
    max_gap = int(cfg.MONSTER_DAMAGE_MAX_GLYPH_GAP_PX)
    max_width = int(cfg.MONSTER_DAMAGE_MAX_CLUSTER_WIDTH_PX)
    max_dy = int(cfg.MONSTER_DAMAGE_CLUSTER_MAX_DY_PX)
    need = int(cfg.MONSTER_DAMAGE_MIN_GLYPHS)

    def cy(g):
        return (g[1] + g[3]) / 2.0

    # 数字会同时向上飘，不同数字/抗锯齿碎片允许少量 y 差；只要有一组横向相邻、共用一条基线带的笔画即可。
    for i in range(len(glyphs)):
        cluster = [glyphs[i]]
        for j in range(i + 1, len(glyphs)):
            g = glyphs[j]
            prev = cluster[-1]
            if g[0] - prev[2] > max_gap:
                break
            if abs(cy(g) - cy(glyphs[i])) > max_dy:
                continue
            if g[2] - glyphs[i][0] > max_width:
                break
            cluster.append(g)
            if len(cluster) >= need:
                return True
    return False


def _overhead_roi(box, frame_w: int, frame_h: int) -> tuple[int, int, int, int] | None:
    """由怪物框推出其头顶搜索 ROI，返回裁剪后的 (x1, y1, x2, y2)（右下不含）。"""
    cx, cy, bw, bh = float(box.cx), float(box.cy), float(box.w), float(box.h)
    if not all(math.isfinite(v) for v in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
        return None
    left = cx - bw / 2.0
    right = cx + bw / 2.0
    top = cy - bh / 2.0
    pad = bw * float(cfg.MONSTER_OVERHEAD_PAD_X_RATIO)
    x1 = max(0, int(np.floor(left - pad)))
    x2 = min(int(frame_w), int(np.ceil(right + pad)))
    y2 = min(int(frame_h), int(np.floor(top - float(cfg.MONSTER_HPBAR_ABOVE_GAP_PX))))
    y1 = max(0, y2 - int(round(float(cfg.MONSTER_OVERHEAD_HEIGHT_PX))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


class HitFeedbackDetector:
    """只读命中证据检测器；每个感知帧调用一次 detect()，无状态、不抓屏。"""

    def detect(self, frame_bgr: np.ndarray, monsters: Iterable, other_player_count: int = 0, *,
               player_center: tuple[float, float] | None = None,
               max_attack_distance_px: float | None = None) -> HitFeedback:
        """只在玩家周围 factor(1.5)×max_attack_distance_px 内定位绿色矩形受击血条。

        没有玩家像素位置或没有正的最大攻击距离→不搜索、返回空血条证据（绝不退回全屏找）。
        player_center是玩家在BGR帧里的实际像素锚点；max_attack_distance_px是当前认为的最大攻击距离。
        """
        boxes = list(monsters)
        numbers_allowed = not (bool(cfg.COMBAT_NUMBER_REQUIRES_NO_OTHER_PLAYERS) and int(other_player_count) > 0)
        empty = HitFeedback(numbers_allowed=numbers_allowed)
        if not bool(cfg.COMBAT_HIT_FEEDBACK_ENABLED) or not boxes:
            return empty
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
            return empty
        # 搜索半径必须先有有效的玩家位置/攻击距离；失败时宁可无证据，不扫全屏。
        try:
            px, py = float(player_center[0]), float(player_center[1])
            max_attack = float(max_attack_distance_px)
            factor = float(cfg.MONSTER_HPBAR_SEARCH_DISTANCE_FACTOR)
        except (TypeError, ValueError, IndexError):
            return empty
        if not all(math.isfinite(v) for v in (px, py, max_attack, factor)) or max_attack <= 0.0 or factor <= 0.0:
            return empty
        radius = max_attack * factor
        if not math.isfinite(radius) or radius <= 0.0:
            return empty
        frame_h, frame_w = frame_bgr.shape[:2]
        near = []
        for box in boxes:
            if bool(getattr(box, "is_predicted", False)):
                continue                         # 本帧没真检测到框=位置是旧记忆，不用旧框位置硬套当前像素
            try:
                bcx, bcy = float(box.cx), float(box.cy)
            except (TypeError, ValueError, AttributeError):
                continue
            if not all(math.isfinite(v) for v in (bcx, bcy)):
                continue
            # 以玩家锚点为圆心、1.5×最大攻击距离为半径；半径外的怪物ROI不做任何像素检测。
            if math.hypot(bcx - px, bcy - py) > radius + 1e-9:
                continue
            near.append(box)
        searched = frozenset(int(b.track_id) for b in near)
        if not near:
            return HitFeedback(numbers_allowed=numbers_allowed, search_radius_px=radius, searched_tracks=searched,
                               max_attack_distance_px=max_attack)
        hp_tracks: set[int] = set()
        hp_bars: list[HPBarBox] = []
        number_tracks: set[int] = set()
        for box in near:
            roi = _overhead_roi(box, frame_w, frame_h)
            if roi is None:
                continue
            x1, y1, x2, y2 = roi
            crop = frame_bgr[y1:y2, x1:x2]
            tid = int(box.track_id)
            for located in _locate_monster_hp_bars(crop):
                ox, oy, ow, oh, gx, gy, gw, gh, _dark_ratio, area = located.geometry
                # ROI起点还原为整帧坐标；严格路径框完整外框，模糊路径的partial=True表明几何是残缺可见证据的估计。
                hp_tracks.add(tid)
                has_fill = int(area) > 0
                hp_bars.append(HPBarBox(track_id=tid, x=int(x1 + ox), y=int(y1 + oy), width=int(ow), height=int(oh),
                                        area=int(area), fill_x=int(x1 + gx) if has_fill else 0,
                                        fill_y=int(y1 + gy) if has_fill else 0,
                                        fill_width=int(gw) if has_fill else 0, fill_height=int(gh) if has_fill else 0,
                                        partial=bool(located.partial)))
            if _has_damage_number(crop):
                number_tracks.add(tid)
        own = set(hp_tracks)
        if numbers_allowed:
            own.update(number_tracks)
        return HitFeedback(
            hp_bar_tracks=frozenset(hp_tracks),
            number_tracks=frozenset(number_tracks),
            own_hit_tracks=frozenset(own),
            numbers_allowed=numbers_allowed,
            hp_bars=tuple(sorted(hp_bars, key=lambda b: (b.track_id, -b.area, b.y, b.x, b.width, b.height))),
            search_radius_px=radius,
            searched_tracks=searched,
            max_attack_distance_px=max_attack,
        )


if __name__ == "__main__":
    # 纯只读自检：不抓屏、不发键，只打印当前启用的是哪些证据规则。
    print("[hit_feedback] 只读命中证据检测器（不截屏/不发键）。")
    print(f"  血条证据: 启用={bool(cfg.COMBAT_HIT_FEEDBACK_ENABLED)} 灰白矩形外框+近黑内槽；绿填充HSV hue={cfg.MONSTER_HPBAR_GREEN_HUE_RANGES} "
          f"S>={cfg.MONSTER_HPBAR_GREEN_MIN_SAT} V>={cfg.MONSTER_HPBAR_GREEN_MIN_VAL}(满/残/0空血均认)")
    print(f"  模糊残缺匹配: 启用={bool(cfg.MONSTER_HPBAR_FUZZY_ENABLED)} 严格完整条优先；仅严格漏检时兜底(遮挡/缺段/缺角)，"
          f"可见段宽>={max(int(cfg.MONSTER_HPBAR_FUZZY_MIN_WIDTH_PX), int(cfg.MONSTER_HPBAR_FRAME_MIN_WIDTH_PX) // 2)}px、宽高比>={cfg.MONSTER_HPBAR_FUZZY_MIN_ASPECT:g}；"
          f"partial=True表示估计框，只统计框内真实可见像素/绿，被挡部分不猜")
    print(f"  搜索范围: 仅玩家周围 {cfg.MONSTER_HPBAR_SEARCH_DISTANCE_FACTOR:g}×当前最大攻击距离；缺少玩家锚点/距离时不搜；模糊条同样受此限制")
    print(f"  数字证据: 启用={bool(cfg.MONSTER_DAMAGE_NUMBER_ENABLED)} 仅无其他玩家时单独采信="
          f"{bool(cfg.COMBAT_NUMBER_REQUIRES_NO_OTHER_PLAYERS)} 至少{cfg.MONSTER_DAMAGE_MIN_GLYPHS}个类数字笔画")
    print("  注意：绿色矩形阈值来自用户提供的一张截图，仍需用真实预览核对；数字现象不读取具体伤害值。")
