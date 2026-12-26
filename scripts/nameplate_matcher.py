# -*- coding: utf-8 -*-
"""nameplate_matcher.py —— 玩家名字牌模板匹配（角色屏幕像素锚点；只读画面，不抓屏、不发键）。

从旧对线模块中独立出的 NameplateMatcher 及其 NameplateCandidate，供 progressive_anchor 延迟加载；
不再包含旧 rope.onnx 检测器、旧对线状态机或其可视化入口。模板默认项目根目录 assets/nameplate.png（经 config.NAMEPLATE_TEMPLATE_PATH 定位）。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

import config as cfg

# 2026-12-22 用户实机反馈：名字牌底部会被环境遮挡，整块模板相关分数会掉下去。仍用归一化相关“模糊匹配”且阈值
# 沿用 config.NAMEPLATE_MATCH_THRESHOLD=0.80；整块模板找不到时退而匹配名字牌顶部若干行（只把可见的上部当模板）。
# 覆盖比例 80%/60%/50%/40%：底部最多约60%被挡仍可用上部文字定位，返回的仍是完整名字牌框(top-left不变)。
OCCLUSION_TOLERANT_COVERAGES = (0.8, 0.6, 0.5, 0.4)
OCCLUSION_MIN_PARTIAL_ROWS = 3


def _gradient_u8(image_bgr: np.ndarray) -> np.ndarray:
    """灰度Sobel梯度幅值(uint8)：文字笔画高频边缘；对半透明底色/背景换色比原始灰度/RGB更稳。"""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=0.25)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=0.25)
    mag = cv2.magnitude(gx, gy)
    return np.clip(mag, 0.0, 255.0).astype(np.uint8)


@dataclass(frozen=True)
class NameplateCandidate:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    matched_rows: int | None = None       # 实际参与相关的模板行数（完整匹配=模板全高；遮挡容错=顶部部分行）
    coverage: float | None = None         # matched_rows / 模板总行数

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


class NameplateMatcher:
    def __init__(
        self,
        template_path: str | Path | None = None,
        *,
        threshold: float | None = None,
        search_roi: tuple[int, int, int, int] | None = None,
        track_gate_px: float | None = None,
        track_gate_y_px: float | None = None,
        max_candidates: int | None = None,
    ) -> None:
        self.template_path = Path(template_path) if template_path is not None else Path(cfg.NAMEPLATE_TEMPLATE_PATH)
        if not self.template_path.is_file():
            raise FileNotFoundError(f"找不到角色名字牌模板：{self.template_path}")
        try:
            buf = np.fromfile(str(self.template_path), dtype=np.uint8)      # 兼容中文路径
            template = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
        except Exception as exc:
            raise RuntimeError(f"读取名字牌模板失败：{self.template_path}: {exc}") from exc
        if template is None or template.ndim != 3 or template.shape[2] != 3:
            raise ValueError(f"名字牌模板不是可读的彩色 PNG/JPG：{self.template_path}（请用无损 PNG 原始像素裁剪，勿缩放）")
        if template.shape[0] < 3 or template.shape[1] < 3:
            raise ValueError(f"名字牌模板太小：{template.shape[1]}x{template.shape[0]}，至少应包含完整名字文字。")
        self.template_bgr = template
        self.template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        if float(self.template_gray.std()) < 1e-6:
            raise ValueError("名字牌模板是纯色图，无法做归一化相关匹配；请确认截图裁剪位置正确。")
        # 生产匹配特征统一为Sobel梯度幅值：模板只需保存原始彩色核心crop（方便人工查看/换皮肤重取），
        # 加载时转梯度；运行帧也在搜索ROI上转梯度，不再直接比RGB或原始灰度。
        self.match_mode = "gradient"
        self.template_features = _gradient_u8(template)
        if float(self.template_features.std()) < 1e-6:
            raise ValueError("名字牌模板没有可用边缘（梯度全零），无法做梯度模板匹配；请确认裁剪包含名字文字。")
        th = int(self.template_gray.shape[0])
        # 遮挡容错部分模板：只取顶部 rows 行，按整块相同的0.80阈值做 TM_CCOEFF_NORMED。只在整块模板无候选时才启用。
        self.partial_row_counts: list[int] = []
        for frac in OCCLUSION_TOLERANT_COVERAGES:
            rows = max(OCCLUSION_MIN_PARTIAL_ROWS, min(th, int(math.ceil(th * float(frac) - 1e-9))))
            if rows < th and rows not in self.partial_row_counts:
                self.partial_row_counts.append(rows)
        self.partial_row_counts.sort(reverse=True)       # 先试可见行更多的（更严格），再逐步容错更多遮挡
        self._partial_templates = [(rows, self.template_features[:rows, :]) for rows in self.partial_row_counts]
        self.threshold = float(cfg.NAMEPLATE_MATCH_THRESHOLD if threshold is None else threshold)
        self.search_roi = tuple(int(v) for v in (cfg.NAMEPLATE_SEARCH_ROI if search_roi is None else search_roi))
        self.track_gate_px = float(cfg.NAMEPLATE_TRACK_GATE_PX if track_gate_px is None else track_gate_px)
        self.track_gate_y_px = float(cfg.NAMEPLATE_TRACK_GATE_Y_PX if track_gate_y_px is None else track_gate_y_px)
        self.max_candidates = int(cfg.NAMEPLATE_MAX_CANDIDATES if max_candidates is None else max_candidates)
        self._last_cx: float | None = None
        self._last_cy: float | None = None
        self.last_candidates: list[NameplateCandidate] = []
        self.last_chosen: NameplateCandidate | None = None

    def reset(self) -> None:
        """清掉旧位置锁定；不会重新读模板。"""
        self._last_cx = None
        self._last_cy = None
        self.last_candidates = []
        self.last_chosen = None

    def _candidates_in_roi(self, frame_bgr: np.ndarray, roi: tuple[int, int, int, int]) -> list[NameplateCandidate]:
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("名字牌匹配需要 HxWx3 的 BGR 客户区画面。")
        frame_h, frame_w = frame_bgr.shape[:2]
        rx, ry, rw, rh = [int(v) for v in roi]
        rx, ry = max(0, rx), max(0, ry)
        sx2, sy2 = min(frame_w, rx + rw), min(frame_h, ry + rh)
        if rx >= sx2 or ry >= sy2 or rw <= 0 or rh <= 0:
            return []
        search = frame_bgr[ry:sy2, rx:sx2]
        th, tw = self.template_gray.shape[:2]
        if search.shape[0] < th or search.shape[1] < tw:
            return []
        search_features = _gradient_u8(search)

        def peaks(template_features: np.ndarray, rows: int) -> list[tuple[float, int, int, int]]:
            """返回 (score, rows, x, y) 峰值；同一模板内用峰值抑制避免一个名字占满候选。"""
            result = cv2.matchTemplate(search_features, template_features, cv2.TM_CCOEFF_NORMED).astype(np.float32)
            result[~np.isfinite(result)] = -1.0
            work = result.copy()
            out: list[tuple[float, int, int, int]] = []
            sup_x = max(1, tw // 2)
            sup_y = max(1, rows // 2)
            for _ in range(max(1, self.max_candidates)):
                _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(work)
                if not np.isfinite(max_val) or max_val < self.threshold:
                    break
                x, y = int(max_loc[0]), int(max_loc[1])
                out.append((float(max_val), int(rows), x, y))
                x0, x1 = max(0, x - sup_x), min(work.shape[1], x + sup_x + 1)
                y0, y1 = max(0, y - sup_y), min(work.shape[0], y + sup_y + 1)
                work[y0:y1, x0:x1] = -1.0
            return out

        # 1) 正常优先：整块模板按原阈值匹配；有候选就直接返回，行为/性能与旧版完全一致。
        full = peaks(self.template_features, th)
        if full:
            full.sort(key=lambda item: -item[0])
            return [NameplateCandidate(x1=rx + x, y1=ry + y, x2=rx + x + tw, y2=ry + y + th,
                                       score=score, matched_rows=rows, coverage=1.0)
                    for score, rows, x, y in full]
        # 2) 整块无候选（常见于底部被环境遮住一部分）：仅对顶部可见部分做模糊模板相关，阈值仍为0.80。
        #    返回框统一为完整名字牌大小，top-left仍是名字牌左上角；记录 matched_rows/coverage 便于审计。
        raw: list[tuple[float, int, int, int]] = []
        for rows, partial in self._partial_templates:
            raw.extend(peaks(partial, rows))
        if not raw:
            return []
        raw.sort(key=lambda item: (-item[0], -item[1], item[3], item[2]))   # 同分优先用更多可见行、更稳定位置
        found: list[NameplateCandidate] = []
        for score, rows, x, y in raw:
            # 不同部分模板可能在同一处各出一个峰：只在近似同一 top-left 保留分数最高者。
            if any(abs(x - c.x1 + rx) <= max(2, tw // 4) and abs(y - c.y1 + ry) <= max(2, th // 3) for c in found):
                continue
            found.append(NameplateCandidate(
                x1=rx + x, y1=ry + y, x2=rx + x + tw, y2=ry + y + th, score=float(score),
                matched_rows=int(rows), coverage=float(rows) / float(th),
            ))
            if len(found) >= max(1, self.max_candidates):
                break
        return found

    def find_candidates(self, frame_bgr: np.ndarray) -> list[NameplateCandidate]:
        """整幅 SEARCH_ROI 的全局候选搜索（首帧、跟丢回退、离线诊断用）。"""
        rx, ry, rw, rh = self.search_roi
        if rx < 0 or ry < 0 or rw <= 0 or rh <= 0:
            raise ValueError(f"config.NAMEPLATE_SEARCH_ROI={(rx, ry, rw, rh)} 无效。")
        found = self._candidates_in_roi(frame_bgr, self.search_roi)
        self.last_candidates = found
        return found

    def locate(self, frame_bgr: np.ndarray) -> NameplateCandidate | None:
        """首帧全局取最高分；之后默认只在上一位置附近的小窗做模板匹配（低延迟），不静默跳去别人名字牌。"""
        th, tw = self.template_gray.shape[:2]
        if self._last_cx is not None and self._last_cy is not None:
            half_w = self.track_gate_px + tw / 2.0
            half_h = self.track_gate_y_px + th / 2.0
            local_roi = (
                int(round(self._last_cx - half_w)), int(round(self._last_cy - half_h)),
                int(round(2.0 * half_w)), int(round(2.0 * half_h)),
            )
            local = self._candidates_in_roi(frame_bgr, local_roi)
            self.last_candidates = local
            near = [c for c in local
                    if abs(c.center_x - self._last_cx) <= self.track_gate_px + 1e-6
                    and abs(c.center_y - self._last_cy) <= self.track_gate_y_px + 1e-6]
            if near:
                chosen = min(near, key=lambda c: (abs(c.center_x - self._last_cx), abs(c.center_y - self._last_cy), -c.score))
                self._last_cx, self._last_cy = chosen.center_x, chosen.center_y
                self.last_chosen = chosen
                return chosen
            # 自己名字可能被特效短暂遮挡/大跳：回退整幅搜索确认它是否仍在 gate 内；不在就保持未锁定。

        candidates = self.find_candidates(frame_bgr)
        if not candidates:
            self.last_chosen = None
            return None
        if self._last_cx is None or self._last_cy is None:
            chosen = candidates[0]
        else:
            near = [c for c in candidates
                    if abs(c.center_x - self._last_cx) <= self.track_gate_px + 1e-6
                    and abs(c.center_y - self._last_cy) <= self.track_gate_y_px + 1e-6]
            if not near:
                self.last_chosen = None
                return None
            chosen = min(near, key=lambda c: (abs(c.center_x - self._last_cx), abs(c.center_y - self._last_cy), -c.score))
        self._last_cx, self._last_cy = chosen.center_x, chosen.center_y
        self.last_chosen = chosen
        return chosen
