# -*- coding: utf-8 -*-
"""名字牌初始化：主动移动定位 + 无类别遮挡检测 + 安全模板保存。

遮挡判断只回答一个问题：目标名字牌文字是否仍完整可见。
不识别绳子、怪物、技能或任何遮挡物类别。

可见性门控采用同角色的无遮挡字形参考图：
- 对每个 OCR 文字框分别提取亮字、暗字两种局部对比掩膜；不比较名字牌背景 RGB。
- 按字符比较参考笔画与当前笔画，检查缺失/新增的笔画区域。
- LK 仅辅助跨帧对齐，不再要求文字必须通过严格的运动因果往返验证。
- 找到与 HUD 真名匹配的 OCR 候选后，直接对抓取图像执行字形可见性门控。
- 通过门控后保存该抓取帧中的原始文字裁剪，不用参考图替代实机模板。

默认参考图是项目 `assets/clean_reference.webp`（用户提供的无遮挡裁剪，对应角色名“SU猪猪”）。
其他角色请通过 --clean-reference 指定同分辨率、同字体、无遮挡的名字牌裁剪图。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import threading
import time
from typing import Any

import cv2
import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPTS_DIR.parent
for _p in (_SCRIPTS_DIR, _PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# 默认无遮挡字形参考（42x15，由用户提供）；只用于字形可见性比较，不作为生产模板写入。
_DEFAULT_REFERENCE_PATH = _PROJECT_ROOT / "assets" / "clean_reference.webp"
_EMBEDDED_REFERENCE_NAME = "SU猪猪"


@dataclass(frozen=True)
class CausalInitConfig:
    hud_roi: tuple[int, int, int, int] = (100, 745, 100, 23)
    hud_upscale: float = 2.0
    ocr_min_score: float = 0.45
    step_hold_sec: float = 0.20
    max_attempts: int = 10
    retry_wait_sec: float = 0.18
    retry_probe_step_sec: float = 0.04
    max_probe_hold_sec: float = 0.48
    reposition_hold_sec: float = 0.32
    reposition_settle_sec: float = 0.16
    capture_tail_sec: float = 0.12
    settle_before_sec: float = 0.15
    settle_between_sec: float = 0.12
    max_corners: int = 900
    lk_quality: float = 0.01
    lk_min_distance: int = 4
    lk_win_px: int = 21
    lk_max_level: int = 2
    min_motion_px: float = 2.0
    cluster_tol_px: float = 2.0
    cluster_min_points: int = 4
    early_window_sec: float = 0.15
    early_fraction: float = 0.25
    rigidity_std_px: float = 2.0
    return_min_fraction: float = 0.30
    return_residual_px: float = 4.0
    roi_pad_px: int = 10
    name_edit_distance: int = 1
    template_shrink_px: int = 0
    min_template_size: int = 8

    # 通用遮挡质量门控：比较字形，不比较背景，也不判断遮挡物类别。
    visibility_search_px: int = 3
    # Otsu 在 OCR 文字小窗内单独求阈值；局部背景用高斯低频估计。
    # 正负两种局部对比极性都会提取，适配亮字暗底和暗字亮底。
    glyph_local_sigma: float = 2.0
    glyph_min_contrast_pixels: int = 5
    visibility_mean_iou_min: float = 0.86
    visibility_min_glyph_iou: float = 0.72
    visibility_min_ink_pixels_per_glyph: int = 5


@dataclass
class ProbeFrame:
    phase: str
    t: float
    frame_bgr: np.ndarray = field(repr=False)


@dataclass
class MotionField:
    points: np.ndarray
    phases: list[str]
    times: list[float]
    disp: list[np.ndarray]
    alive: np.ndarray


@dataclass(frozen=True)
class MotionCandidate:
    roi_xywh: tuple[int, int, int, int]
    dx: float
    dy: float
    points: int


@dataclass(frozen=True)
class TextBand:
    bbox_xyxy: tuple[int, int, int, int]
    text: str
    score: float


@dataclass
class VerifiedBand:
    band: TextBand
    peak_dx: float
    early_dx: float
    return_delta: float
    residual_dx: float
    rigidity_std: float
    trajectory_dx: list[float] = field(default_factory=list)
    trajectory_dy: list[float] = field(default_factory=list)
    point_indices: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int32), repr=False)


@dataclass
class NameplateTextCandidate:
    """OCR 已找到文字带；LK 点仅用于跨帧对齐，不再作为候选通过条件。"""
    band: TextBand
    point_indices: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int32), repr=False)


@dataclass(frozen=True)
class CleanReference:
    image_bgr: np.ndarray = field(repr=False, compare=False)
    glyph_mask: np.ndarray = field(repr=False, compare=False)
    glyph_bounds: tuple[int, ...]
    name: str
    source: str
    glyph_polarity: str = "auto"


@dataclass
class VisibilityAssessment:
    state: str
    mean_iou: float
    min_glyph_iou: float
    glyph_ious: list[float]
    frame_index: int
    phase: str
    t: float
    bbox_xyxy: tuple[int, int, int, int]
    frame_bgr: np.ndarray = field(repr=False)
    candidate_mask: np.ndarray = field(repr=False)
    reference_mask: np.ndarray = field(repr=False)
    matched_offset_xy: tuple[int, int]
    candidate_polarity: str = "unknown"


class RapidOcrEngine:
    """复用一个 RapidOCR 实例，避免每次识别重复初始化。"""
    def __init__(self) -> None:
        self._engine = None

    def _ensure(self):
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR
            self._engine = RapidOCR()
        return self._engine

    def __call__(self, image: np.ndarray):
        result, _elapsed = self._ensure()(np.ascontiguousarray(image))
        return result or []


def normalize_ocr_name(text: Any) -> str:
    import re
    import unicodedata
    value = unicodedata.normalize("NFKC", str(text or ""))
    return re.sub(r"\s+", "", value)


def edit_distance(a: str, b: str) -> int:
    a, b = str(a), str(b)
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _ocr_joined_text(image_bgr: np.ndarray, engine: RapidOcrEngine, *, upscale: float = 2.0) -> tuple[str, float]:
    if image_bgr is None or image_bgr.size == 0:
        return "", 0.0
    crop = image_bgr
    if upscale != 1.0:
        crop = cv2.resize(crop, None, fx=float(upscale), fy=float(upscale), interpolation=cv2.INTER_CUBIC)
    rows: list[tuple[float, str, float]] = []
    for item in engine(crop) or []:
        try:
            text = normalize_ocr_name(item[1])
            score = float(item[2])
            x = min(float(p[0]) for p in item[0])
        except Exception:
            continue
        if text:
            rows.append((x, text, score))
    rows.sort(key=lambda row: row[0])
    if not rows:
        return "", 0.0
    return normalize_ocr_name("".join(row[1] for row in rows)), min(row[2] for row in rows)


def read_hud_name(frame_bgr: np.ndarray, engine: RapidOcrEngine, cfg: CausalInitConfig | None = None) -> tuple[str | None, float]:
    cfg = cfg or CausalInitConfig()
    if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3:
        return None, 0.0
    height, width = frame_bgr.shape[:2]
    x, y, w, h = cfg.hud_roi
    if x < 0 or y < 0 or x + w > width or y + h > height:
        return None, 0.0
    name, score = _ocr_joined_text(frame_bgr[y:y + h, x:x + w].copy(), engine, upscale=cfg.hud_upscale)
    if not name or score < float(cfg.ocr_min_score):
        return None, 0.0
    return name, score


def _extract_glyph_masks(image_bgr: np.ndarray, cfg: CausalInitConfig) -> dict[str, np.ndarray]:
    """提取亮字/暗字两种字形掩膜；只看局部对比，不假设背景颜色或文字极性。

    每个 OCR 文字框单独估计低频背景，再对正、负局部对比响应分别做 Otsu。
    因此半透明底色、纯色底色及不同亮度主题不会被固定灰度阈值绑定。
    """
    if image_bgr is None or image_bgr.size == 0:
        empty = np.zeros((0, 0), np.uint8)
        return {"bright": empty, "dark": empty}
    if image_bgr.ndim == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    elif image_bgr.ndim == 2:
        gray = image_bgr
    else:
        empty = np.zeros((0, 0), np.uint8)
        return {"bright": empty, "dark": empty}

    sigma = max(0.8, float(cfg.glyph_local_sigma))
    local_background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    residual = gray.astype(np.int16) - local_background.astype(np.int16)
    output: dict[str, np.ndarray] = {}
    for polarity, key in ((1, "bright"), (-1, "dark")):
        response = np.clip(residual * polarity, 0, 255).astype(np.uint8)
        nonzero = response[response > 0]
        if nonzero.size < int(cfg.glyph_min_contrast_pixels):
            output[key] = np.zeros(gray.shape, np.uint8)
            continue
        threshold, binary = cv2.threshold(
            response, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        # Otsu 极少数退化到 0 的窗口只会把所有微小噪声纳入掩膜，视为无有效字形。
        if threshold < 1.0:
            output[key] = np.zeros(gray.shape, np.uint8)
        else:
            output[key] = (binary > 0).astype(np.uint8)
    return output


def _derive_glyph_bounds(mask: np.ndarray, name: str) -> tuple[int, ...]:
    """按参考图的水平投影低谷切分字符；不分析任何遮挡物类别。"""
    width = int(mask.shape[1])
    chars = list(normalize_ocr_name(name))
    if not chars or width < len(chars) * 3:
        raise ValueError("无遮挡参考图太窄，无法按字符建立可见性门控")
    if normalize_ocr_name(name) == _EMBEDDED_REFERENCE_NAME and mask.shape == (15, 42):
        # 对内置 42x15 参考图，低谷经人工核对为 S | U | 猪 | 猪。
        return (0, 8, 17, 29, 42)

    weights = [1.0 if ord(ch) < 128 else 1.35 for ch in chars]
    total = float(sum(weights))
    projection = (mask > 0).sum(axis=0).astype(np.float32)
    if width >= 3:
        projection = cv2.GaussianBlur(projection.reshape(1, -1), (3, 1), 0).reshape(-1)
    cuts = [0]
    consumed = 0.0
    for index in range(len(chars) - 1):
        consumed += weights[index]
        expected = int(round(width * consumed / total))
        lower = max(cuts[-1] + 3, expected - 4)
        upper = min(width - (len(chars) - index - 1) * 3, expected + 4)
        if upper < lower:
            cut = expected
        else:
            candidates = range(lower, upper + 1)
            cut = min(candidates, key=lambda x: (float(projection[x]), abs(x - expected)))
        cuts.append(int(cut))
    cuts.append(width)
    return tuple(cuts)


def _read_image_unicode(path: str | Path) -> np.ndarray | None:
    try:
        payload = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(payload, cv2.IMREAD_COLOR) if payload.size else None
    except Exception:
        return None


def load_clean_reference(true_name: str, engine: RapidOcrEngine, cfg: CausalInitConfig,
                         reference_path: str | Path | None = None) -> CleanReference:
    """加载同角色无遮挡参考图；不允许用当前待判定画面自举参考，避免把遮挡写成真值。"""
    if reference_path:
        image = _read_image_unicode(reference_path)
        if image is None:
            raise FileNotFoundError(f"无法读取无遮挡参考图：{reference_path}")
        ref_name, ref_score = _ocr_joined_text(image, engine, upscale=3.0)
        target = normalize_ocr_name(true_name).casefold()
        if not ref_name or ref_name.casefold() != target or ref_score < float(cfg.ocr_min_score):
            raise ValueError(
                f"无遮挡参考图 OCR 与HUD角色名不一致：hud={true_name!r} ref={ref_name!r} score={ref_score:.3f}"
            )
        source = str(Path(reference_path).resolve())
    else:
        if normalize_ocr_name(true_name) != _EMBEDDED_REFERENCE_NAME:
            raise FileNotFoundError(
                f"当前角色名 {true_name!r} 没有对应的无遮挡字形参考图；请用 --clean-reference 指定同角色、同分辨率的干净名字牌裁剪图。"
            )
        image = _read_image_unicode(_DEFAULT_REFERENCE_PATH)
        if image is None:
            raise FileNotFoundError(f"默认无遮挡参考图缺失或损坏：{_DEFAULT_REFERENCE_PATH}；请用 --clean-reference 指定")
        source = str(_DEFAULT_REFERENCE_PATH)

    masks = _extract_glyph_masks(image, cfg)
    minimum_per_glyph = int(cfg.visibility_min_ink_pixels_per_glyph)
    valid_masks = []
    for polarity, candidate_mask in masks.items():
        if not candidate_mask.size:
            continue
        try:
            candidate_bounds = _derive_glyph_bounds(candidate_mask, true_name)
        except ValueError:
            continue
        per_glyph_ink = [int(candidate_mask[:, left:right].sum())
                         for left, right in zip(candidate_bounds[:-1], candidate_bounds[1:])]
        if per_glyph_ink and min(per_glyph_ink) >= minimum_per_glyph:
            valid_masks.append((int(candidate_mask.sum()), polarity, candidate_mask, candidate_bounds))
    if not valid_masks:
        raise ValueError("无遮挡参考图中无法为每个字符提取足够笔画，请提供更清晰的同角色裁剪图")
    # 参考图自身是无遮挡真值，优先选择笔画稀疏、而非把反色背景纹理纳入的极性。
    _ink_count, polarity, mask, bounds = min(valid_masks, key=lambda row: row[0])
    return CleanReference(image, mask, bounds, normalize_ocr_name(true_name), source, polarity)


def _glyph_iou(reference: np.ndarray, candidate: np.ndarray) -> float:
    if reference.shape != candidate.shape:
        candidate = cv2.resize(candidate, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_NEAREST)
    a = reference > 0
    b = candidate > 0
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(a & b) / union)


def compare_visibility_patch(candidate_bgr: np.ndarray, reference: CleanReference,
                             cfg: CausalInitConfig | None = None) -> tuple[float, float, list[float], tuple[int, int], np.ndarray]:
    """以双极性局部字形掩膜匹配参考笔画；不比较背景颜色，也不分类遮挡物。"""
    cfg = cfg or CausalInitConfig()
    candidate_masks = _extract_glyph_masks(candidate_bgr, cfg)
    ref_mask = reference.glyph_mask
    rh, rw = ref_mask.shape
    if not candidate_masks or not any(mask.size for mask in candidate_masks.values()):
        empty = np.zeros((0, 0), np.uint8)
        return 0.0, 0.0, [0.0] * (len(reference.glyph_bounds) - 1), (0, 0), empty

    # OCR 框只负责给出候选文字区域。亮字和暗字都尝试，自动选与干净参考笔画最一致的一种。
    # 仅允许 ±1px 平移，不允许自由缩放，也不把周围背景补入文字掩膜。
    pad = int(cfg.visibility_search_px)
    best_key: tuple[float, float] | None = None
    best_scores: list[float] = []
    best_xy = (0, 0)
    best_mask = np.zeros((0, 0), np.uint8)
    for polarity, candidate_mask in candidate_masks.items():
        if candidate_mask.size == 0:
            continue
        canvas = cv2.copyMakeBorder(candidate_mask, pad, pad, pad, pad,
                                    cv2.BORDER_CONSTANT, value=0)
        for top in range(max(0, pad - 1), min(canvas.shape[0] - rh, pad + 1) + 1):
            for left in range(max(0, pad - 1), min(canvas.shape[1] - rw, pad + 1) + 1):
                char_scores: list[float] = []
                for char_start, char_end in zip(reference.glyph_bounds[:-1], reference.glyph_bounds[1:]):
                    ref_glyph = ref_mask[:, char_start:char_end]
                    cand_glyph = canvas[top:top + rh, left + char_start:left + char_end]
                    if cand_glyph.shape != ref_glyph.shape:
                        char_scores.append(0.0)
                    else:
                        char_scores.append(_glyph_iou(ref_glyph, cand_glyph))
                mean_score = float(np.mean(char_scores)) if char_scores else 0.0
                min_score = float(min(char_scores)) if char_scores else 0.0
                key = (min_score, mean_score)  # 最差字符优先，避免局部遮挡被其他字符掩盖。
                if best_key is None or key > best_key:
                    best_key = key
                    best_scores = char_scores
                    best_xy = (left - pad, top - pad)
                    best_mask = candidate_mask

    if not best_scores:
        best_scores = [0.0] * (len(reference.glyph_bounds) - 1)
    return float(np.mean(best_scores)), float(min(best_scores)), best_scores, best_xy, best_mask


def lk_rigid_field(baseline_bgr: np.ndarray, frames: list[ProbeFrame], cfg: CausalInitConfig | None = None) -> MotionField:
    cfg = cfg or CausalInitConfig()
    gray0 = cv2.cvtColor(baseline_bgr, cv2.COLOR_BGR2GRAY) if baseline_bgr.ndim == 3 else baseline_bgr
    points = cv2.goodFeaturesToTrack(
        gray0, maxCorners=int(cfg.max_corners), qualityLevel=float(cfg.lk_quality),
        minDistance=int(cfg.lk_min_distance), blockSize=5,
    )
    if points is None or len(points) == 0:
        empty = np.zeros((0, 2), np.float32)
        return MotionField(empty, [f.phase for f in frames], [float(f.t) for f in frames], [], np.zeros((0,), bool))
    base_points = points.reshape(-1, 2).astype(np.float32)
    current = base_points.copy()
    alive = np.ones(len(base_points), bool)
    previous_gray = gray0
    displacements: list[np.ndarray] = []
    params = dict(
        winSize=(int(cfg.lk_win_px), int(cfg.lk_win_px)), maxLevel=int(cfg.lk_max_level),
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    for frame in frames:
        gray = cv2.cvtColor(frame.frame_bgr, cv2.COLOR_BGR2GRAY) if frame.frame_bgr.ndim == 3 else frame.frame_bgr
        current_disp = np.full((len(base_points), 2), np.nan, np.float32)
        if np.any(alive):
            next_points, status, _error = cv2.calcOpticalFlowPyrLK(
                previous_gray, gray, current[alive].reshape(-1, 1, 2).copy(), None, **params
            )
            if next_points is not None and status is not None:
                ok = status.reshape(-1) == 1
                indices = np.flatnonzero(alive)
                next_xy = next_points.reshape(-1, 2)
                height, width = gray.shape[:2]
                inside = ((next_xy[:, 0] >= 0) & (next_xy[:, 0] < width)
                          & (next_xy[:, 1] >= 0) & (next_xy[:, 1] < height))
                ok &= inside
                good_indices = indices[ok]
                current[good_indices] = next_xy[ok]
                alive[indices[~ok]] = False
            else:
                alive[:] = False
        current_disp[alive] = current[alive] - base_points[alive]
        displacements.append(current_disp)
        previous_gray = gray
    return MotionField(base_points, [f.phase for f in frames], [float(f.t) for f in frames], displacements, alive)


def discover_motion_candidates(field_data: MotionField, frame_shape: tuple[int, int], cfg: CausalInitConfig | None = None,
                               primary: str = "right") -> list[MotionCandidate]:
    cfg = cfg or CausalInitConfig()
    sign = 1.0 if primary == "right" else -1.0
    primary_indices = [i for i, phase in enumerate(field_data.phases) if phase == primary]
    if not primary_indices or len(field_data.points) == 0:
        return []
    final_index = primary_indices[-1]
    displacement = field_data.disp[final_index] * np.array([sign, 1.0], np.float32)
    valid = field_data.alive & np.isfinite(displacement).all(axis=1)
    if np.count_nonzero(valid) < int(cfg.cluster_min_points):
        return []
    bg_dx, bg_dy = [float(v) for v in np.median(displacement[valid], axis=0)]
    relative = displacement - np.array([bg_dx, bg_dy], np.float32)
    eligible = valid & (displacement[:, 0] >= float(cfg.min_motion_px)) & (relative[:, 0] >= float(cfg.min_motion_px))
    indices = np.flatnonzero(eligible)
    if indices.size < int(cfg.cluster_min_points):
        return []

    clusters: list[list[int]] = []
    for index in indices:
        vector = relative[index]
        assigned = False
        for cluster in clusters:
            mean = relative[cluster[0]]
            if abs(float(vector[0] - mean[0])) <= float(cfg.cluster_tol_px) and abs(float(vector[1] - mean[1])) <= float(cfg.cluster_tol_px):
                cluster.append(int(index))
                assigned = True
                break
        if not assigned:
            clusters.append([int(index)])

    height, width = frame_shape
    output: list[MotionCandidate] = []
    for cluster in clusters:
        if len(cluster) < int(cfg.cluster_min_points):
            continue
        xy = field_data.points[cluster]
        pad = int(cfg.roi_pad_px)
        x0 = max(0, int(math.floor(float(xy[:, 0].min()))) - pad)
        y0 = max(0, int(math.floor(float(xy[:, 1].min()))) - pad)
        x1 = min(width, int(math.ceil(float(xy[:, 0].max()))) + pad + 1)
        y1 = min(height, int(math.ceil(float(xy[:, 1].max()))) + pad + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        output.append(MotionCandidate((x0, y0, x1 - x0, y1 - y0), float(np.mean(relative[cluster, 0])),
                                      float(np.mean(relative[cluster, 1])), len(cluster)))
    output.sort(key=lambda c: (-c.points, c.roi_xywh[1], c.roi_xywh[0]))
    return output


def ocr_text_bands(frame_bgr: np.ndarray, roi_xywh: tuple[int, int, int, int], engine: RapidOcrEngine,
                   cfg: CausalInitConfig | None = None) -> list[TextBand]:
    cfg = cfg or CausalInitConfig()
    height, width = frame_bgr.shape[:2]
    x, y, w, h = [int(v) for v in roi_xywh]
    x, y = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 - x <= 2 or y2 - y <= 2:
        return []
    crop = frame_bgr[y:y2, x:x2].copy()
    output: list[TextBand] = []
    for item in engine(crop) or []:
        try:
            box, text, score = item[0], normalize_ocr_name(item[1]), float(item[2])
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
        except Exception:
            continue
        if score < float(cfg.ocr_min_score) or not text:
            continue
        bx0 = max(0, int(math.floor(min(xs))))
        by0 = max(0, int(math.floor(min(ys))))
        bx1 = min(crop.shape[1], int(math.ceil(max(xs))))
        by1 = min(crop.shape[0], int(math.ceil(max(ys))))
        if bx1 - bx0 < 3 or by1 - by0 < 4:
            continue
        output.append(TextBand((x + bx0, y + by0, x + bx1, y + by1), text, score))
    output.sort(key=lambda band: (band.bbox_xyxy[1], band.bbox_xyxy[0]))
    return output


def verify_causal_band(field_data: MotionField, band: TextBand, cfg: CausalInitConfig | None = None,
                       primary: str = "right") -> VerifiedBand | None:
    """确认文字带随主动方向立即移动，并在反向探针时明显回退。"""
    cfg = cfg or CausalInitConfig()
    sign = 1.0 if primary == "right" else -1.0
    back_phase = "left" if primary == "right" else "right"
    if len(field_data.points) == 0:
        return None
    x1, y1, x2, y2 = band.bbox_xyxy
    inside = (
        (field_data.points[:, 0] >= x1 - 2) & (field_data.points[:, 0] <= x2 + 2)
        & (field_data.points[:, 1] >= y1 - 2) & (field_data.points[:, 1] <= y2 + 2)
        & field_data.alive
    )
    indices = np.flatnonzero(inside)
    if indices.size < 2:
        return None
    primary_rows = [(i, field_data.times[i]) for i, phase in enumerate(field_data.phases) if phase == primary]
    back_indices = [i for i, phase in enumerate(field_data.phases) if phase == back_phase]
    if not primary_rows or not back_indices:
        return None

    last_primary = primary_rows[-1][0]
    probe_dx = field_data.disp[last_primary][indices, 0] * sign
    finite_dx = probe_dx[np.isfinite(probe_dx)]
    if finite_dx.size < 2:
        return None
    dominant = float(np.percentile(finite_dx, 75.0))
    motion_floor = max(float(cfg.min_motion_px), 0.60 * dominant)
    moving = np.isfinite(probe_dx) & (probe_dx >= motion_floor)
    moving_indices = indices[moving]
    if moving_indices.size < 2:
        return None

    trajectory: list[tuple[str, float, float, float, float]] = []
    for index, phase in enumerate(field_data.phases):
        values = field_data.disp[index][moving_indices]
        valid_rows = np.isfinite(values).all(axis=1)
        values = values[valid_rows]
        if values.shape[0] < 2:
            continue
        dx_raw = values[:, 0] * sign
        trajectory.append((phase, field_data.times[index], float(np.median(dx_raw)),
                           float(np.median(values[:, 1])), float(np.std(dx_raw))))
    primary_values = [row for row in trajectory if row[0] == primary]
    back_values = [row for row in trajectory if row[0] == back_phase]
    if len(primary_values) < 2 or not back_values:
        return None
    peak_dx, peak_dy = max(((row[2], row[3]) for row in primary_values), key=lambda value: value[0])
    if peak_dx < float(cfg.min_motion_px) or abs(peak_dy) > max(4.0, abs(peak_dx) * 0.8):
        return None
    early = [row[2] for row in primary_values if row[1] <= float(cfg.early_window_sec)]
    early_dx = max(early) if early else max(row[2] for row in primary_values)
    if early_dx < max(float(cfg.min_motion_px), float(cfg.early_fraction) * peak_dx):
        return None
    peak_std = min(row[4] for row in primary_values if row[2] == peak_dx)
    if peak_std > float(cfg.rigidity_std_px):
        return None
    end_dx = min(row[2] for row in back_values)
    return_delta = end_dx - peak_dx
    if return_delta > -max(float(cfg.min_motion_px) * 0.7, float(cfg.return_min_fraction) * peak_dx):
        return None
    residual = abs(back_values[-1][2])
    if residual > max(float(cfg.return_residual_px), peak_dx * 1.2):
        return None
    return VerifiedBand(
        band, peak_dx, early_dx, return_delta, residual, peak_std,
        [row[2] * sign for row in trajectory], [row[3] for row in trajectory], moving_indices.astype(np.int32),
    )


def choose_name_band(true_name: str, candidates: list[VerifiedBand | NameplateTextCandidate],
                     cfg: CausalInitConfig | None = None) -> tuple[VerifiedBand | NameplateTextCandidate | None, str]:
    """只按 HUD 真名与局部 OCR 文本匹配候选；不要求通过运动往返验证。"""
    cfg = cfg or CausalInitConfig()
    if not candidates:
        return None, "no_local_ocr_band"

    target = normalize_ocr_name(true_name).casefold()
    scored: list[tuple[int, float, VerifiedBand | NameplateTextCandidate]] = []
    incomplete = False
    for item in candidates:
        text = normalize_ocr_name(item.band.text).casefold()
        if not text:
            continue
        if len(text) < len(target) and (text in target or target in text):
            incomplete = True
            continue
        distance = edit_distance(target, text)
        if distance <= int(cfg.name_edit_distance) and len(text) == len(target):
            scored.append((distance, -float(item.band.score), item))
        elif distance <= int(cfg.name_edit_distance):
            incomplete = True                                  # 少字/多字但整体接近真名：遮挡截断

    if scored:
        scored.sort(key=lambda row: (row[0], row[1]))
        return scored[0][2], "ocr_name_match"
    if incomplete:
        return None, "occluded_or_truncated_text"
    return None, "local_ocr_name_mismatch"


def _text_candidate(field_data: MotionField, band: TextBand) -> NameplateTextCandidate:
    """取得 OCR 框内的 LK 点供跨帧定位；点数不足时仍可用基线帧判定。"""
    x1, y1, x2, y2 = band.bbox_xyxy
    inside = (
        (field_data.points[:, 0] >= x1 - 2) & (field_data.points[:, 0] <= x2 + 2)
        & (field_data.points[:, 1] >= y1 - 2) & (field_data.points[:, 1] <= y2 + 2)
    )
    return NameplateTextCandidate(band, np.flatnonzero(inside).astype(np.int32))


def _crop_xyxy(frame: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 0) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(width, x2 + pad), min(height, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0, 3), np.uint8), (x1, y1, x2, y2)
    return frame[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def assess_text_visibility(baseline_bgr: np.ndarray, frames: list[ProbeFrame], field_data: MotionField,
                           candidate: VerifiedBand | NameplateTextCandidate, reference: CleanReference,
                           cfg: CausalInitConfig | None = None) -> VisibilityAssessment:
    """在基线帧和可对齐的探针帧中比较字形完整度；不要求因果往返轨迹通过。"""
    cfg = cfg or CausalInitConfig()
    bx1, by1, bx2, by2 = candidate.band.bbox_xyxy
    indices = candidate.point_indices
    samples: list[tuple[int, str, float, np.ndarray, tuple[int, int, int, int]]] = [
        (-1, "baseline", 0.0, baseline_bgr, (bx1, by1, bx2, by2))
    ]
    for frame_index, frame in enumerate(frames):
        if frame_index >= len(field_data.disp):
            continue
        values = field_data.disp[frame_index][indices] if indices.size else np.zeros((0, 2), np.float32)
        valid = np.isfinite(values).all(axis=1) if values.size else np.zeros((0,), bool)
        values = values[valid]
        if values.shape[0] < 2:
            continue
        dx, dy = np.median(values, axis=0)
        shift_x, shift_y = int(round(float(dx))), int(round(float(dy)))
        shifted_bbox = (bx1 + shift_x, by1 + shift_y, bx2 + shift_x, by2 + shift_y)
        samples.append((frame_index, frame.phase, float(frame.t), frame.frame_bgr, shifted_bbox))

    best: VisibilityAssessment | None = None
    for frame_index, phase, elapsed, image, bbox in samples:
        # 使用 OCR 框本身，不把周围背景并入候选掩膜。compare_visibility_patch
        # 会在掩膜外补零并只容忍 ±1px 平移；缺失笔画不会被背景上下文“补齐”。
        patch, _patch_origin = _crop_xyxy(image, bbox, pad=0)
        if patch.size == 0:
            continue
        mean_score, min_score, glyph_scores, offset, candidate_mask = compare_visibility_patch(patch, reference, cfg)
        # 仅用于诊断记录本帧的局部对比极性，不参与门控决策。
        candidate_masks = _extract_glyph_masks(patch, cfg)
        polarity_scores = []
        for polarity, polarity_mask in candidate_masks.items():
            if polarity_mask.shape == candidate_mask.shape and polarity_mask.size and np.array_equal(polarity_mask, candidate_mask):
                polarity_scores.append(polarity)
        candidate_polarity = polarity_scores[0] if polarity_scores else "unknown"
        state = "VISIBLE" if (
            mean_score >= float(cfg.visibility_mean_iou_min)
            and min_score >= float(cfg.visibility_min_glyph_iou)
            and len(glyph_scores) == len(reference.glyph_bounds) - 1
            and min(glyph_scores, default=0.0) >= float(cfg.visibility_min_glyph_iou)
        ) else "OCCLUDED"
        candidate = VisibilityAssessment(
            state, mean_score, min_score, glyph_scores, frame_index, phase, elapsed, bbox,
            image, candidate_mask, reference.glyph_mask, offset, candidate_polarity,
        )
        key = (candidate.min_glyph_iou, candidate.mean_iou)
        if best is None or key > (best.min_glyph_iou, best.mean_iou):
            best = candidate
    if best is not None:
        return best
    empty_mask = np.zeros((0, 0), np.uint8)
    return VisibilityAssessment("OCCLUDED", 0.0, 0.0, [0.0] * (len(reference.glyph_bounds) - 1),
                                -1, "none", 0.0, candidate.band.bbox_xyxy, baseline_bgr, empty_mask,
                                reference.glyph_mask, (0, 0), "unknown")


def verify_selected_frame_ocr(assessment: VisibilityAssessment, engine: RapidOcrEngine,
                              true_name: str, cfg: CausalInitConfig) -> tuple[bool, str, float, tuple[int, int, int, int]]:
    crop, crop_xyxy = _crop_xyxy(assessment.frame_bgr, assessment.bbox_xyxy, pad=0)
    text, score = _ocr_joined_text(crop, engine, upscale=2.0)
    target = normalize_ocr_name(true_name).casefold()
    normalized = normalize_ocr_name(text).casefold()
    ok = len(normalized) == len(target) and edit_distance(target, normalized) <= int(cfg.name_edit_distance)
    return ok, text, score, crop_xyxy


def crop_text_core_template(frame_bgr: np.ndarray, bbox_xyxy: tuple[int, int, int, int],
                            cfg: CausalInitConfig | None = None) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    cfg = cfg or CausalInitConfig()
    height, width = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    shrink = int(cfg.template_shrink_px)
    x1, y1, x2, y2 = x1 + shrink, y1 + shrink, x2 - shrink, y2 - shrink
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 - x1 < int(cfg.min_template_size) or y2 - y1 < int(cfg.min_template_size):
        raise ValueError(f"OCR文字核心框太小：{(x1, y1, x2, y2)}")
    return frame_bgr[y1:y2, x1:x2].copy(), (x1, y1, x2 - x1, y2 - y1)


def save_initialized_template(template_bgr: np.ndarray, target_path: str | Path,
                              *, backup: bool = True) -> tuple[bool, str | None, Path | None]:
    """PNG 原子写入；写入成功后再由生产 Anchor 加载验证。"""
    target = Path(target_path)
    temp_path: Path | None = None
    backup_path: Path | None = None
    try:
        if template_bgr is None or template_bgr.ndim != 3 or template_bgr.shape[2] != 3 or template_bgr.size == 0:
            return False, "invalid_template_image", None
        ok, encoded = cv2.imencode(".png", template_bgr)
        if not ok:
            return False, "png_encode_failed", None
        payload = encoded.tobytes()
        decoded = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None or decoded.shape != template_bgr.shape or float(cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY).std()) < 1e-6:
            return False, "template_roundtrip_validation_failed", None
        target.parent.mkdir(parents=True, exist_ok=True)
        if backup and target.is_file():
            backup_path = target.with_name(target.stem + ".previous" + target.suffix)
            backup_tmp = backup_path.with_name(backup_path.name + f".{os.getpid()}.tmp")
            backup_tmp.write_bytes(target.read_bytes())
            os.replace(backup_tmp, backup_path)
        with tempfile.NamedTemporaryFile("wb", dir=str(target.parent), prefix=target.name + ".", suffix=".tmp", delete=False) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            temp_path = Path(handle.name)
        os.replace(temp_path, target)
        temp_path = None
        return True, None, backup_path
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}", backup_path
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass


def _diag_plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _diag_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_diag_plain(item) for item in value]
    return value


def _write_diag_png(path: Path, image: np.ndarray) -> None:
    if image is None or image.size == 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"PNG 编码失败：{path.name}")
    encoded.tofile(str(path))


def dump_init_diagnostics(session: dict[str, Any], output_root: str | Path,
                          *, exit_code: int | None = None) -> Path:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    output = root / f"nameplate_init_{stamp}"
    serial = 2
    while output.exists():
        output = root / f"nameplate_init_{stamp}_{serial}"
        serial += 1
    output.mkdir(parents=True, exist_ok=False)

    baseline = session.get("baseline")
    if baseline is not None:
        _write_diag_png(output / "baseline.png", baseline)
        overview = baseline.copy()
        for index, row in enumerate(session.get("motion_candidates") or []):
            x, y, w, h = row["roi_xywh"]
            cv2.rectangle(overview, (x, y), (x + w - 1, y + h - 1), (0, 165, 255), 1)
            cv2.putText(overview, f"M{index}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1, cv2.LINE_AA)
        for row in session.get("verified_bands") or []:
            x1, y1, x2, y2 = row["bbox_xyxy"]
            cv2.rectangle(overview, (x1, y1), (x2 - 1, y2 - 1), (0, 220, 0) if row.get("chosen") else (255, 200, 0), 2 if row.get("chosen") else 1)
        _write_diag_png(output / "baseline_overview.png", overview)

    for index, frame in enumerate(session.get("frames") or []):
        _write_diag_png(output / f"probe_{index:02d}_{frame['phase']}_t{int(round(frame['t'] * 1000)):03d}ms.png", frame["image"])

    reference = session.get("reference")
    if reference is not None:
        _write_diag_png(output / "clean_reference.png", reference.image_bgr)
        _write_diag_png(output / "clean_reference_glyph_mask.png", reference.glyph_mask * 255)

    assessment: VisibilityAssessment | None = session.get("visibility_assessment")
    if assessment is not None:
        diagnostic_cfg = CausalInitConfig()
        _write_diag_png(output / "best_candidate_glyph_mask.png", assessment.candidate_mask * 255)
        _write_diag_png(output / "reference_glyph_mask.png", assessment.reference_mask * 255)
        if assessment.candidate_mask.size and assessment.reference_mask.size:
            # 诊断只显示笔画匹配结果，不给遮挡物贴类别标签。
            h, w = assessment.reference_mask.shape
            x, y = assessment.matched_offset_xy
            candidate = assessment.candidate_mask
            ch, cw = candidate.shape
            border = max(4, int(diagnostic_cfg.visibility_search_px) + 2)
            canvas_h = max(ch, h) + border * 2
            canvas_w = max(cw, w) + border * 2
            canvas = np.zeros((canvas_h, canvas_w), np.uint8)
            candidate_x, candidate_y = border, border
            canvas[candidate_y:candidate_y + ch, candidate_x:candidate_x + cw] = candidate
            ref_canvas = np.zeros_like(canvas)
            px, py = candidate_x + x, candidate_y + y
            if 0 <= px and 0 <= py and px + w <= canvas.shape[1] and py + h <= canvas.shape[0]:
                ref_canvas[py:py + h, px:px + w] = assessment.reference_mask
                overlay = np.zeros((canvas.shape[0], canvas.shape[1], 3), np.uint8)
                overlay[(ref_canvas > 0) & (canvas == 0)] = (0, 0, 255)     # 参考笔画缺失
                overlay[(ref_canvas == 0) & (canvas > 0)] = (255, 0, 0)     # 当前额外高对比笔画
                overlay[(ref_canvas > 0) & (canvas > 0)] = (0, 200, 0)      # 对齐笔画
                _write_diag_png(output / "visibility_overlay.png", overlay)
        selected_crop, _ = _crop_xyxy(assessment.frame_bgr, assessment.bbox_xyxy, 0)
        _write_diag_png(output / "selected_visibility_frame_crop.png", selected_crop)

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "exit_code": exit_code,
        "hud_true_name": session.get("true_name"),
        "hud_score": session.get("hud_score"),
        "reference_source": reference.source if reference else None,
        "reference_glyph_polarity": reference.glyph_polarity if reference else None,
        "attempt_history": _diag_plain(session.get("attempt_history") or []),
        "reposition_history": _diag_plain(session.get("reposition_history") or []),
        "motion_candidates": _diag_plain(session.get("motion_candidates") or []),
        "ocr_bands": _diag_plain(session.get("ocr_bands") or []),
        "verified_bands": _diag_plain(session.get("verified_bands") or []),
        "visibility": None if assessment is None else {
            "state": assessment.state,
            "mean_glyph_iou": assessment.mean_iou,
            "min_glyph_iou": assessment.min_glyph_iou,
            "glyph_ious": assessment.glyph_ious,
            "frame_index": assessment.frame_index,
            "phase": assessment.phase,
            "t": assessment.t,
            "bbox_xyxy": assessment.bbox_xyxy,
            "matched_offset_xy": assessment.matched_offset_xy,
            "candidate_polarity": assessment.candidate_polarity,
        },
        "selection_reason": session.get("selection_reason"),
        "chosen_band": _diag_plain(session.get("chosen_band")),
        "chosen_bbox_xyxy": session.get("chosen_bbox_xyxy"),
        "template_file": "selected_text_core_template.png" if session.get("template_bgr") is not None else None,
        "probe_frames": [{"phase": f["phase"], "t": f["t"], "shape": list(f["image"].shape)} for f in session.get("frames") or []],
        "stage": session.get("stage"),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if session.get("template_bgr") is not None:
        _write_diag_png(output / "selected_text_core_template.png", session["template_bgr"])
    return output


def _pause_on_exit(log) -> None:
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            input("\n" + log.format("INFO", "按回车键退出..."))
    except (EOFError, KeyboardInterrupt):
        pass


def run_init(*, force: bool = False, max_seconds: float | None = None,
             clean_reference: str | Path | None = None) -> int:
    """实机初始化流程。所有输入均受前台守卫、F12 急停和总时限约束。"""
    import random
    import config as cfg
    from progressive_anchor import ProgressiveNameplateAnchor as PlayerPixelAnchor
    from screen_capture import ScreenCapturer
    from humanlike_control import DIR_LEFT, DIR_RIGHT, HumanlikeConfig, KeyTimeline, MotionComposer
    import keyboard_executor as ke
    from logger import get_logger

    log = get_logger("nameplate")
    target_path = Path(cfg.NAMEPLATE_TEMPLATE_PATH)
    if not force:
        try:
            existing = PlayerPixelAnchor()
            if existing.available:
                log.info(f"NAMEPLATE_INIT_ALREADY_AVAILABLE asset={target_path} -> 无需重新识取；换角色/边框请加 --force")
                return 0
            existing_error = str(existing.error or "nameplate_matcher_unavailable")
        except Exception as exc:
            existing_error = f"{type(exc).__name__}: {exc}"
        log.warn(f"NAMEPLATE_INIT_START reason=missing_or_invalid_template error={existing_error} asset={target_path}")
    else:
        log.info(f"NAMEPLATE_INIT_START reason=force asset={target_path} -> 可见性验证成功前不覆盖旧模板")

    title = str(cfg.WINDOW_TITLE_KEYWORD)
    found_windows = ke.find_visible_windows_exact_title(title)
    if not found_windows:
        log.error(f"NAMEPLATE_INIT_FAILED 找不到标题严格为“{title}”的游戏窗口；请先启动并保持游戏可见。")
        return 2
    game_hwnd = int(found_windows[0])
    budget = float(cfg.NAMEPLATE_ACQUIRE_MAX_SECONDS if max_seconds is None else max_seconds)
    if not math.isfinite(budget) or budget <= 0.0:
        log.error(f"NAMEPLATE_INIT_FAILED --max-seconds 必须 >0，实际 {budget!r}")
        return 2

    ccfg = CausalInitConfig()
    session: dict[str, Any] = {"frames": [], "stage": "starting"}
    capturer = None
    executor = None
    active_cancel: list[threading.Event | None] = [None]
    exit_code = 1
    started_at = time.perf_counter()

    class _Abort(RuntimeError):
        def __init__(self, message: str, code: int) -> None:
            super().__init__(message)
            self.code = code

    log.info(
        "初始化路线：HUD OCR 角色真名 → 多位置主动移动缩小搜索区 → 局部 OCR 真名匹配 → "
        "同角色干净字形参考逐字符遮挡门控 → 选择抓取帧 → 原子保存。LK 仅辅助跨帧对齐，不作硬门槛。"
    )
    try:
        capturer = ScreenCapturer()
        capturer._hwnd = game_hwnd
        region = capturer.locate_client()
        log.info(
            f"抓帧区域 client=({region['left']},{region['top']},{region['width']}x{region['height']}) "
            f"backend={getattr(cfg, 'CAPTURE_BACKEND', 'auto')}"
        )
        backend = ke.Win32KeyboardBackend()
        executor = ke.KeyboardTimelineExecutor(backend=backend, target_hwnd=game_hwnd)
        emergency = ke._DefaultEmergencyPoll()
        composer = MotionComposer(HumanlikeConfig(), rng=random.Random())
        engine = RapidOcrEngine()

        foreground = {"generation": 0, "waiting": False}

        def abort_only() -> None:
            if time.perf_counter() - started_at > budget:
                raise _Abort(f"超过 --max-seconds={budget:g}s", 3)
            if emergency():
                raise _Abort("F12 物理急停", 130)

        def wait_for_foreground(where: str) -> None:
            abort_only()
            if ke.game_is_foreground(title, game_hwnd):
                return
            if not foreground["waiting"]:
                foreground["waiting"] = True
                log.warn(f"NAMEPLATE_INIT_WAIT_FOREGROUND where={where} -> 游戏不在前台，暂停等待（不退出；切回游戏前台后继续）")
            while not ke.game_is_foreground(title, game_hwnd):
                abort_only()
                time.sleep(0.05)
            foreground["waiting"] = False
            foreground["generation"] += 1
            log.info(f"NAMEPLATE_INIT_FOREGROUND_RETURNED where={where} -> 回到前台；丢弃暂停前的半截探针，重新取静止基线")

        def check_guard() -> None:
            abort_only()
            wait_for_foreground("guard")

        def guarded_wait(seconds: float) -> None:
            end = time.perf_counter() + max(0.0, float(seconds))
            while time.perf_counter() < end:
                check_guard()
                time.sleep(min(0.02, max(0.0, end - time.perf_counter())))

        def step(direction: str, phase: str, *, hold_sec: float | None = None) -> list[ProbeFrame]:
            duration = float(ccfg.step_hold_sec if hold_sec is None else hold_sec)
            if not math.isfinite(duration) or duration <= 0.0:
                raise ValueError(f"step hold duration must be > 0, got {duration!r}")
            generation_before = foreground["generation"]
            check_guard()
            if foreground["generation"] != generation_before or not ke.game_is_foreground(title, game_hwnd):
                return []

            timeline = KeyTimeline()
            timeline.add(composer._dir_key(direction), 0.0, duration, tag=f"init_{phase}")
            cancel = threading.Event()
            active_cancel[0] = cancel
            start = time.perf_counter()
            future = executor.play_async(timeline, cancel_event=cancel)
            collected: list[ProbeFrame] = []
            try:
                while True:
                    abort_only()
                    if not ke.game_is_foreground(title, game_hwnd):
                        cancel.set()
                        wait_until = time.perf_counter() + 0.5
                        while not future.done() and time.perf_counter() < wait_until:
                            time.sleep(0.01)
                        wait_for_foreground("probe_playing")
                        return []
                    frame = capturer.grab()
                    if frame is None:
                        raise _Abort("抓帧返回空", 1)
                    elapsed = time.perf_counter() - start
                    if elapsed <= duration + float(ccfg.capture_tail_sec):
                        collected.append(ProbeFrame(phase, float(elapsed), np.ascontiguousarray(frame[:, :, :3])))
                    if future.done() and elapsed >= duration:
                        break
                    if elapsed > duration + float(ccfg.capture_tail_sec) + 0.5:
                        cancel.set()
                        break
                future.result()
            except ke.ForegroundLostError:
                cancel.set()
                try:
                    wait_until = time.perf_counter() + 0.5
                    while not future.done() and time.perf_counter() < wait_until:
                        time.sleep(0.01)
                except Exception:
                    pass
                wait_for_foreground("playback_interrupted")
                return []
            except Exception:
                cancel.set()
                try:
                    wait_until = time.perf_counter() + 0.5
                    while not future.done() and time.perf_counter() < wait_until:
                        time.sleep(0.01)
                except Exception:
                    pass
                raise
            finally:
                active_cancel[0] = None
            return collected

        true_name: str | None = None
        hud_score = 0.0
        reference: CleanReference | None = None
        chosen: VerifiedBand | NameplateTextCandidate | None = None
        attempt_history: list[dict[str, Any]] = []
        session["attempt_history"] = attempt_history
        session["reposition_history"] = []
        session["reference"] = None
        retry_reason = "first"
        max_attempts = max(1, int(ccfg.max_attempts))
        failures = 0

        while failures < max_attempts:
            attempt_no = failures + 1
            chosen = None
            primary = DIR_RIGHT if failures % 2 == 0 else DIR_LEFT
            back_direction = DIR_LEFT if primary == DIR_RIGHT else DIR_RIGHT
            generation_before_wait = foreground["generation"]
            guarded_wait(float(ccfg.settle_before_sec if failures == 0 else ccfg.retry_wait_sec))
            if foreground["generation"] != generation_before_wait:
                continue

            baseline_frame = capturer.grab()
            if baseline_frame is None:
                raise _Abort("静止基线抓帧返回空", 1)
            baseline = np.ascontiguousarray(baseline_frame[:, :, :3])
            session["baseline"] = baseline
            session["frames"] = []
            session["attempt"] = attempt_no
            session["primary_direction"] = primary

            if true_name is None:
                session["stage"] = "hud_ocr"
                log.info(f"NAMEPLATE_INIT_HUD_OCR roi={tuple(ccfg.hud_roi)} upscale={ccfg.hud_upscale:g} -> 只读取固定HUD角色名小窗")
                started_ocr = time.perf_counter()
                true_name, hud_score = read_hud_name(baseline, engine, ccfg)
                ocr_ms = (time.perf_counter() - started_ocr) * 1000.0
                session["true_name"], session["hud_score"] = true_name, float(hud_score)
                if not true_name:
                    log.error("NAMEPLATE_INIT_HUD_OCR_FAILED HUD固定角色名ROI未读出文字；不移动、不写模板。")
                    exit_code = 3
                    return exit_code
                log.info(f"NAMEPLATE_INIT_HUD_NAME name={true_name!r} score={hud_score:.3f} ocr_ms={ocr_ms:.0f}")
                try:
                    reference = load_clean_reference(true_name, engine, ccfg, clean_reference or getattr(cfg, "NAMEPLATE_CLEAN_REFERENCE_PATH", None))
                except Exception as exc:
                    log.error(f"NAMEPLATE_INIT_REFERENCE_FAILED {type(exc).__name__}: {exc} -> 没有可信的无遮挡字形参考，不开始移动、不写模板")
                    exit_code = 3
                    return exit_code
                session["reference"] = reference
                log.info(f"NAMEPLATE_INIT_REFERENCE source={reference.source} name={reference.name!r} size={reference.glyph_mask.shape[1]}x{reference.glyph_mask.shape[0]} glyphs={len(reference.glyph_bounds)-1} polarity={reference.glyph_polarity}")

            probe_hold = min(
                float(ccfg.step_hold_sec) + failures * float(ccfg.retry_probe_step_sec),
                float(ccfg.max_probe_hold_sec),
            )
            log.info(
                f"NAMEPLATE_INIT_ATTEMPT #{attempt_no}/{max_attempts} primary={primary.upper()} "
                f"probe_hold_ms={probe_hold * 1000:.0f} reason={'first' if failures == 0 else retry_reason}"
            )

            def fail_or_retry(reason: str, *, code: int = 3, details: dict[str, Any] | None = None) -> bool:
                nonlocal failures, retry_reason, exit_code
                retry_reason = reason
                failures += 1
                history_row: dict[str, Any] = {
                    "attempt": attempt_no,
                    "failure": failures,
                    "primary": primary,
                    "reason": reason,
                    "probe_hold_sec": probe_hold,
                    "motion_candidates": session.get("motion_candidates") or [],
                    "ocr_bands": session.get("ocr_bands") or [],
                    "verified_bands": session.get("verified_bands") or [],
                }
                if details:
                    history_row.update(details)
                attempt_history.append(history_row)
                if failures < max_attempts:
                    retry_slots = max(1, max_attempts - 1)
                    right_slots = (retry_slots + 1) // 2
                    reposition_direction = DIR_RIGHT if (failures - 1) < right_slots else DIR_LEFT
                    session["stage"] = "reposition"
                    generation_before = foreground["generation"]
                    reposition_frames = step(reposition_direction, "reposition", hold_sec=float(ccfg.reposition_hold_sec))
                    if foreground["generation"] != generation_before or not reposition_frames:
                        history_row["reposition"] = {"direction": reposition_direction, "completed": False}
                        log.warn(f"NAMEPLATE_INIT_REPOSITION_INTERRUPTED after_attempt={attempt_no} dir={reposition_direction.upper()} -> 前台切换/采集中断；重新取基线")
                        return True
                    guarded_wait(float(ccfg.reposition_settle_sec))
                    reposition_row = {
                        "after_attempt": attempt_no,
                        "direction": reposition_direction,
                        "hold_sec": float(ccfg.reposition_hold_sec),
                        "frames": len(reposition_frames),
                    }
                    session["reposition_history"].append(reposition_row)
                    history_row["reposition"] = {**reposition_row, "completed": True}
                    log.warn(
                        f"NAMEPLATE_INIT_RETRY after_attempt={failures}/{max_attempts} reason={reason} "
                        f"-> extra_reposition={reposition_direction.upper()} {ccfg.reposition_hold_sec*1000:.0f}ms(no_return) "
                        "下一轮在新位置重取基线"
                    )
                    return True
                log.warn(f"NAMEPLATE_INIT_LOCK_FAILED reason={reason} attempts={max_attempts} hud_name={true_name!r} -> 完成多位置扫描仍未通过完整可见性门控，不写模板")
                exit_code = code
                return False

            session["stage"] = "primary_step"
            out_frames = step(primary, primary, hold_sec=probe_hold)
            if not out_frames:
                continue
            session["frames"].extend({"phase": f.phase, "t": f.t, "image": f.frame_bgr} for f in out_frames)
            generation_before_return = foreground["generation"]
            guarded_wait(float(ccfg.settle_between_sec))
            if foreground["generation"] != generation_before_return:
                continue
            session["stage"] = "return_step"
            back_frames = step(back_direction, back_direction, hold_sec=probe_hold)
            if not back_frames:
                continue
            session["frames"].extend({"phase": f.phase, "t": f.t, "image": f.frame_bgr} for f in back_frames)
            all_frames = out_frames + back_frames
            log.info(f"NAMEPLATE_INIT_PROBE_DONE attempt={attempt_no} primary={primary} out_frames={len(out_frames)} back_frames={len(back_frames)} hold_ms={probe_hold*1000:.0f}")
            if len(out_frames) < 2 or len(back_frames) < 2:
                if fail_or_retry("probe_frames_insufficient"):
                    continue
                return exit_code

            session["stage"] = "rigid_flow"
            field_data = lk_rigid_field(baseline, all_frames, ccfg)
            candidates = discover_motion_candidates(field_data, baseline.shape[:2], ccfg, primary=primary)
            session["motion_candidates"] = [
                {"roi_xywh": list(c.roi_xywh), "rel_dx": c.dx, "rel_dy": c.dy, "points": c.points}
                for c in candidates
            ]
            log.info(f"NAMEPLATE_INIT_MOTION_CANDIDATES attempt={attempt_no} n={len(candidates)} top={[(c.roi_xywh, round(c.dx,1), c.points) for c in candidates[:4]]}")
            if not candidates:
                if fail_or_retry("no_moving_rigid_candidate"):
                    continue
                return exit_code

            session["stage"] = "local_ocr"
            bands: list[TextBand] = []
            for candidate in candidates:
                for band in ocr_text_bands(baseline, candidate.roi_xywh, engine, ccfg):
                    duplicate_index: int | None = None
                    for index, old in enumerate(bands):
                        ax1, ay1 = max(band.bbox_xyxy[0], old.bbox_xyxy[0]), max(band.bbox_xyxy[1], old.bbox_xyxy[1])
                        ax2, ay2 = min(band.bbox_xyxy[2], old.bbox_xyxy[2]), min(band.bbox_xyxy[3], old.bbox_xyxy[3])
                        inter = max(0, ax2 - ax1) * max(0, ay2 - ay1)
                        area_new = (band.bbox_xyxy[2] - band.bbox_xyxy[0]) * (band.bbox_xyxy[3] - band.bbox_xyxy[1])
                        area_old = (old.bbox_xyxy[2] - old.bbox_xyxy[0]) * (old.bbox_xyxy[3] - old.bbox_xyxy[1])
                        iou = inter / max(1, area_new + area_old - inter)
                        nested = inter / max(1, min(area_new, area_old)) >= 0.60
                        if iou >= 0.5 or nested:
                            if area_new > area_old * 1.15 or (len(band.text) > len(old.text) and area_new >= area_old * 0.85):
                                bands[index] = band
                            duplicate_index = index
                            break
                    if duplicate_index is None:
                        bands.append(band)

            name_candidates: list[NameplateTextCandidate] = []
            ocr_rows: list[dict[str, Any]] = []
            for band in bands:
                candidate = _text_candidate(field_data, band)
                match, match_reason = choose_name_band(true_name, [candidate], ccfg)
                ocr_rows.append({
                    "bbox_xyxy": list(band.bbox_xyxy),
                    "text": band.text,
                    "score": band.score,
                    "hud_name_match": match is not None,
                    "match_reason": match_reason,
                    "alignment_points": int(candidate.point_indices.size),
                })
                if match is not None:
                    name_candidates.append(candidate)

            session["ocr_bands"] = ocr_rows
            session["selection_reason"] = "ocr_name_match" if name_candidates else (
                "occluded_or_truncated_text" if any(row["match_reason"] == "occluded_or_truncated_text" for row in ocr_rows)
                else "local_ocr_name_mismatch"
            )
            session["verified_bands"] = []
            log.info(
                f"NAMEPLATE_INIT_LOCAL_OCR attempt={attempt_no} "
                f"bands={[(b.bbox_xyxy,b.text,round(b.score,3)) for b in bands]} "
                f"name_matches={[(c.band.text, round(c.band.score,3), int(c.point_indices.size)) for c in name_candidates]}"
            )
            if not name_candidates:
                if fail_or_retry(session["selection_reason"]):
                    continue
                return exit_code

            session["stage"] = "visibility_gate"
            viable: list[tuple[tuple[float, float, float], NameplateTextCandidate, VisibilityAssessment, str, float, tuple[int, int, int, int]]] = []
            visibility_rows: list[dict[str, Any]] = []
            best_rejected: VisibilityAssessment | None = None

            for candidate in name_candidates:
                assessment = assess_text_visibility(baseline, all_frames, field_data, candidate, reference, ccfg)
                row = {
                    "bbox_xyxy": list(candidate.band.bbox_xyxy),
                    "text": candidate.band.text,
                    "ocr_score": candidate.band.score,
                    "state": assessment.state,
                    "mean_iou": assessment.mean_iou,
                    "min_glyph_iou": assessment.min_glyph_iou,
                    "glyph_ious": assessment.glyph_ious,
                    "phase": assessment.phase,
                    "t": assessment.t,
                    "alignment_points": int(candidate.point_indices.size),
                    "chosen": False,
                }
                visibility_rows.append(row)
                if best_rejected is None or (assessment.min_glyph_iou, assessment.mean_iou) > (
                    best_rejected.min_glyph_iou, best_rejected.mean_iou
                ):
                    best_rejected = assessment
                if assessment.state != "VISIBLE":
                    continue

                ocr_ok, selected_text, selected_score, selected_bbox = verify_selected_frame_ocr(
                    assessment, engine, true_name, ccfg
                )
                row["selected_frame_ocr"] = selected_text
                row["selected_frame_ocr_score"] = selected_score
                row["selected_frame_ocr_ok"] = bool(ocr_ok)
                if not ocr_ok:
                    continue
                quality = (assessment.min_glyph_iou, assessment.mean_iou, float(candidate.band.score))
                viable.append((quality, candidate, assessment, selected_text, selected_score, selected_bbox))

            if not viable:
                session["visibility_candidates"] = visibility_rows
                if best_rejected is not None:
                    session["visibility_assessment"] = best_rejected
                    session["verified_bands"] = [
                        {
                            "bbox_xyxy": row["bbox_xyxy"], "text": row["text"],
                            "state": row["state"], "chosen": False,
                        } for row in visibility_rows
                    ]
                if any(row.get("state") == "VISIBLE" and row.get("selected_frame_ocr_ok") is False for row in visibility_rows):
                    failure_reason = "selected_frame_ocr_mismatch"
                else:
                    failure_reason = "occluded_or_incomplete_text"
                best = best_rejected
                details = {} if best is None else {
                    "visibility_mean_iou": best.mean_iou,
                    "visibility_min_glyph_iou": best.min_glyph_iou,
                    "visibility_glyph_ious": best.glyph_ious,
                }
                log.info(
                    f"NAMEPLATE_INIT_VISIBILITY_REJECT reason={failure_reason} "
                    f"candidates={[(r['text'], r['state'], round(r['mean_iou'],3), [round(v,3) for v in r['glyph_ious']]) for r in visibility_rows]}"
                )
                if fail_or_retry(failure_reason, details=details):
                    continue
                return exit_code

            viable.sort(key=lambda item: item[0], reverse=True)
            _quality, chosen, assessment, selected_text, selected_score, selected_bbox = viable[0]
            for row in visibility_rows:
                row["chosen"] = (
                    row["bbox_xyxy"] == list(chosen.band.bbox_xyxy)
                    and row["phase"] == assessment.phase
                    and abs(float(row["t"]) - float(assessment.t)) < 1e-9
                )
            session["visibility_candidates"] = visibility_rows
            session["visibility_assessment"] = assessment
            session["verified_bands"] = [
                {
                    "bbox_xyxy": row["bbox_xyxy"],
                    "text": row["text"],
                    "state": row["state"],
                    "mean_iou": row["mean_iou"],
                    "min_glyph_iou": row["min_glyph_iou"],
                    "chosen": row["chosen"],
                }
                for row in visibility_rows
            ]
            log.info(
                f"NAMEPLATE_INIT_VISIBILITY state={assessment.state} "
                f"mean_iou={assessment.mean_iou:.3f} min_glyph_iou={assessment.min_glyph_iou:.3f} "
                f"glyphs={[round(v,3) for v in assessment.glyph_ious]} polarity={assessment.candidate_polarity} "
                f"source={assessment.phase}:{assessment.t*1000:.0f}ms offset={assessment.matched_offset_xy} "
                f"ocr={selected_text!r} ocr_score={selected_score:.3f}"
            )

            try:
                template, template_xywh = crop_text_core_template(assessment.frame_bgr, selected_bbox, ccfg)
            except ValueError as exc:
                if fail_or_retry("template_core_too_small", details={"error": str(exc)}):
                    continue
                return exit_code

            attempt_history.append({
                "attempt": attempt_no,
                "primary": primary,
                "reason": "visibility_gate_passed",
                "selection_reason": session.get("selection_reason"),
                "success": True,
                "chosen_band": {"bbox_xyxy": list(chosen.band.bbox_xyxy), "text": chosen.band.text, "score": chosen.band.score},
                "visibility_mean_iou": assessment.mean_iou,
                "visibility_min_glyph_iou": assessment.min_glyph_iou,
                "visibility_glyph_ious": assessment.glyph_ious,
                "selected_frame_phase": assessment.phase,
                "selected_frame_t": assessment.t,
            })
            session["chosen_band"] = {"bbox_xyxy": list(chosen.band.bbox_xyxy), "text": chosen.band.text, "score": chosen.band.score}
            session["template_bgr"] = template
            session["chosen_bbox_xyxy"] = [template_xywh[0], template_xywh[1], template_xywh[0] + template_xywh[2], template_xywh[1] + template_xywh[3]]
            ok_save, save_error, backup_path = save_initialized_template(
                template, target_path, backup=bool(getattr(cfg, "NAMEPLATE_ACQUIRE_BACKUP", True))
            )
            if not ok_save:
                log.error(f"NAMEPLATE_ACQUIRE_SAVE_FAILED error={save_error} backup={backup_path or '-'} -> 不覆盖旧模板")
                exit_code = 1
                return exit_code
            try:
                reloaded = PlayerPixelAnchor()
                if not reloaded.available:
                    raise RuntimeError(str(reloaded.error or "重加载后锚点不可用"))
            except Exception as exc:
                log.error(f"NAMEPLATE_ACQUIRE_SAVE_FAILED 已保存但重加载失败：{type(exc).__name__}: {exc}")
                exit_code = 1
                return exit_code
            log.info(
                f"NAMEPLATE_ACQUIRE_SAVED path={target_path} hud_name={true_name!r} matched_text={selected_text!r} "
                f"visibility_mean_iou={assessment.mean_iou:.3f} min_glyph_iou={assessment.min_glyph_iou:.3f} "
                f"template_bbox_xywh={template_xywh} size={template_xywh[2]}x{template_xywh[3]} backup={backup_path or '-'}"
            )
            log.info(f"NAMEPLATE_INIT_READY asset={target_path} -> HUD真名、局部OCR与逐字符可见性均通过")
            exit_code = 0
            return exit_code

        return exit_code if exit_code != 1 else 3

    except _Abort as exc:
        level = log.warn if exc.code in (130, 4) else log.error
        level(f"NAMEPLATE_INIT_STOP reason={exc} code={exc.code} -> 已取消发键，不写模板")
        exit_code = int(exc.code)
        return exit_code
    except KeyboardInterrupt:
        log.info("NAMEPLATE_INIT_STOP reason=Ctrl+C -> 已取消发键，不写模板")
        exit_code = 130
        return exit_code
    except Exception as exc:
        log.error(f"NAMEPLATE_INIT_FAILED {type(exc).__name__}: {exc}")
        exit_code = 1
        return exit_code
    finally:
        cancel = active_cancel[0]
        if cancel is not None:
            try:
                cancel.set()
            except Exception:
                pass
        if executor is not None:
            try:
                executor.close(wait=True)
            except Exception as exc:
                log.error(f"NAMEPLATE_INIT_RELEASE_ERROR {type(exc).__name__}: {exc}")
            try:
                log.info(
                    f"NAMEPLATE_INIT_EXIT code={exit_code} residual_keys={executor.held_keys} "
                    f"release_errors={executor.last_release_errors} elapsed={time.perf_counter()-started_at:.2f}s"
                )
            except Exception:
                log.info(f"NAMEPLATE_INIT_EXIT code={exit_code}")
        if capturer is not None:
            try:
                capturer.close()
            except Exception:
                pass
        try:
            diagnostic_dir = dump_init_diagnostics(session, _PROJECT_ROOT / "tmp", exit_code=exit_code)
            log.info(
                f"NAMEPLATE_INIT_DIAG_DUMP path={diagnostic_dir} "
                f"frames={len(session.get('frames') or []) + (1 if session.get('baseline') is not None else 0)} "
                f"chosen={session.get('chosen_band') and session['chosen_band'].get('text') or '-'}"
            )
        except Exception as exc:
            log.warn(f"NAMEPLATE_INIT_DIAG_DUMP_FAILED {type(exc).__name__}: {exc}")


def main(argv: list[str] | None = None) -> int:
    import argparse
    from logger import enable_console_ansi, get_logger

    args_list = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(
        description="初始化 assets/nameplate.png；基于无遮挡字形参考执行通用遮挡检测；F12/Ctrl+C 急停"
    )
    parser.add_argument("--force", action="store_true", help="即使当前模板可用也重新识取；成功前不覆盖旧模板")
    parser.add_argument("--max-seconds", type=float, default=None, help="总时限秒数（默认 config.NAMEPLATE_ACQUIRE_MAX_SECONDS）")
    parser.add_argument("--clean-reference", default=None, help="其他角色使用：同分辨率、无遮挡的名字牌文字裁剪图")
    parser.add_argument("--no-elevate", action="store_true", help="诊断用：不请求管理员权限（真实键盘后端仍可能拒绝）")
    parser.add_argument("--pause-on-exit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(args_list)

    enable_console_ansi()
    log = get_logger("nameplate")
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0.0):
        log.error(f"参数错误：--max-seconds 必须 >0，实际 {args.max_seconds!r}")
        if args.pause_on_exit:
            _pause_on_exit(log)
        return 2

    try:
        import keyboard_executor as ke
        from elevation import relaunch_elevated
    except Exception as exc:
        log.error(f"启动失败：安全执行依赖加载失败：{type(exc).__name__}: {exc}")
        return 1

    entrypoint = _SCRIPTS_DIR / "init.py"
    if not args.no_elevate and not ke.is_process_elevated():
        log.info("当前非管理员：init.py 需要与游戏同权限，即将请求 UAC 提权。")
        ok, error = relaunch_elevated(str(entrypoint), args_list)
        if not ok:
            log.error(f"提权启动失败：{error}")
            if args.pause_on_exit:
                _pause_on_exit(log)
            return 2
        log.info("已请求管理员权限并在新管理员窗口运行；请到新窗口查看 NAMEPLATE_INIT_* 日志。")
        if args.pause_on_exit:
            _pause_on_exit(log)
        return 0

    if not args.force:
        try:
            import config as cfg
            from progressive_anchor import ProgressiveNameplateAnchor as PlayerPixelAnchor
            existing = PlayerPixelAnchor()
            if existing.available:
                log.info(f"NAMEPLATE_INIT_ALREADY_AVAILABLE asset={cfg.NAMEPLATE_TEMPLATE_PATH} -> 无需重新识取；换角色/边框请加 --force")
                if args.pause_on_exit:
                    _pause_on_exit(log)
                return 0
            log.warn(f"名字牌模板不可用（{existing.error}）-> 准备识取")
        except Exception as exc:
            log.warn(f"名字牌模板不可用（{type(exc).__name__}: {exc}）-> 准备识取")

    result = run_init(force=bool(args.force), max_seconds=args.max_seconds, clean_reference=args.clean_reference)
    if args.pause_on_exit:
        _pause_on_exit(log)
    return result


__all__ = [
    "CausalInitConfig", "ProbeFrame", "MotionField", "MotionCandidate", "TextBand", "VerifiedBand", "NameplateTextCandidate",
    "CleanReference", "VisibilityAssessment", "RapidOcrEngine", "normalize_ocr_name", "edit_distance",
    "read_hud_name", "load_clean_reference", "compare_visibility_patch", "assess_text_visibility",
    "lk_rigid_field", "discover_motion_candidates", "ocr_text_bands", "verify_causal_band", "choose_name_band",
    "crop_text_core_template", "save_initialized_template", "dump_init_diagnostics", "run_init", "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
