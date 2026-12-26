# -*- coding: utf-8 -*-
"""lie_detector.py —— 谎言探测仪弹窗的只读、纯离线视觉检测（不抓屏、不发键、不依赖主神经网络）。

实机录像离线标定（客户端1366x768）：
  * 弹窗标题栏左上角位于(461,190)，取其中一整段标题栏作为紧致模板，标题栏在倒计时3秒内保持稳定。
  * 91个可见帧灰度归一化相关(TM_CCOEFF_NORMED)最低约0.984；全录像其余非事件帧在搜索窗内最高约0.433。
  * 阈值0.80位于两者之间并留有余量；单帧过阈即判定，不等待倒计时结束。

接口：
  LieDetectorConfig(template_paths, search_roi, threshold, grayscale)
  LieDetector(config).detect(frame_bgr) -> LieDetectResult(detected, score, bbox, template_index, template_path)

本模块不保存“已报警”锁存状态；锁存停机、松键与鸣笛由 main.py 的 ManualTakeoverRequired 流程负责。
模板缺失/损坏/ROI非法在启动构造时明确抛 ValueError，不静默关闭保护；运行帧过小/为空/ROI越界安全返回未命中。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class LieDetectorConfig:
    template_paths: tuple[Path, ...]
    search_roi: tuple[int, int, int, int] | None = None      # (x, y, w, h)，None=整帧
    threshold: float = 0.80
    grayscale: bool = True

    def __post_init__(self) -> None:
        paths = tuple(Path(p) for p in (self.template_paths or ()))
        if not paths:
            raise ValueError("谎言探测仪检测至少需要一个模板路径")
        object.__setattr__(self, "template_paths", paths)
        thr = float(self.threshold)
        if not math.isfinite(thr) or not (0.0 < thr <= 1.0):
            raise ValueError(f"LIE_DETECTOR_THRESHOLD 必须在 (0,1]，实际 {self.threshold!r}")
        object.__setattr__(self, "threshold", thr)
        if self.search_roi is not None:
            roi = tuple(self.search_roi)
            if len(roi) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in roi):
                raise ValueError(f"LIE_DETECTOR_SEARCH_ROI 必须是 (x,y,w,h)，实际 {self.search_roi!r}")
            x, y, w, h = (int(v) for v in roi)
            if x < 0 or y < 0 or w <= 0 or h <= 0:
                raise ValueError(f"LIE_DETECTOR_SEARCH_ROI 非法：{self.search_roi!r}")
            object.__setattr__(self, "search_roi", (x, y, w, h))


@dataclass(frozen=True)
class LieDetectResult:
    detected: bool
    score: float
    bbox: tuple[int, int, int, int] | None = None            # 命中的最高分模板在客户端帧里的 (x,y,w,h)
    template_index: int | None = None
    template_path: str | None = None
    reason: str = ""

    @property
    def match_x(self) -> int | None:
        return None if self.bbox is None else int(self.bbox[0])

    @property
    def match_y(self) -> int | None:
        return None if self.bbox is None else int(self.bbox[1])


class LieDetector:
    """加载一个或多个模板；detect() 无状态，可重复调用。"""

    def __init__(self, config: LieDetectorConfig) -> None:
        self.config = config
        self._templates: list[np.ndarray] = []
        for index, path in enumerate(config.template_paths):
            if not path.is_file():
                raise ValueError(f"谎言探测仪模板缺失：{path}")
            try:
                data = np.fromfile(str(path), dtype=np.uint8)
                raw = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE if config.grayscale else cv2.IMREAD_COLOR)
            except Exception as exc:
                raise ValueError(f"谎言探测仪模板读取失败（{type(exc).__name__}: {exc}）：{path}") from exc
            if raw is None or raw.size == 0 or raw.ndim not in (2, 3):
                raise ValueError(f"谎言探测仪模板损坏/无法解码：{path}")
            if config.grayscale and raw.ndim == 3:
                raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            if not config.grayscale and raw.ndim == 2:
                raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
            th, tw = int(raw.shape[0]), int(raw.shape[1])
            if tw < 8 or th < 8 or float(raw.std()) < 1.0:
                raise ValueError(f"谎言探测仪模板过小或为纯色，无法可靠匹配：{path} shape={raw.shape}")
            if config.search_roi is not None:
                _rx, _ry, rw, rh = config.search_roi
                if tw > rw or th > rh:
                    raise ValueError(f"谎言探测仪模板({tw}x{th})大于搜索窗({rw}x{rh})：{path}")
            self._templates.append(np.ascontiguousarray(raw))

    @property
    def template_count(self) -> int:
        return len(self._templates)

    @property
    def threshold(self) -> float:
        return self.config.threshold

    def describe(self) -> str:
        roi = "full" if self.config.search_roi is None else str(self.config.search_roi)
        names = ",".join(p.name for p in self.config.template_paths)
        mode = "gray" if self.config.grayscale else "bgr"
        return f"templates={len(self._templates)}({names}) roi={roi} threshold={self.threshold:.3f} mode={mode}"

    def detect(self, frame) -> LieDetectResult:
        if frame is None:
            return LieDetectResult(False, 0.0, reason="empty_frame")
        arr = np.asarray(frame)
        if arr.ndim not in (2, 3) or arr.size == 0:
            return LieDetectResult(False, 0.0, reason="bad_frame_shape")
        if arr.dtype != np.uint8:
            # 正常抓屏永远是uint8；其他类型安全转为uint8但不抛异常。
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        fh, fw = int(arr.shape[0]), int(arr.shape[1])
        if self.config.search_roi is None:
            x, y, w, h = 0, 0, fw, fh
        else:
            x, y, w, h = self.config.search_roi
            if x >= fw or y >= fh:
                return LieDetectResult(False, 0.0, reason="roi_outside_frame")
            w = min(w, fw - x)
            h = min(h, fh - y)
        roi = arr[y:y + h, x:x + w]
        if roi.size == 0:
            return LieDetectResult(False, 0.0, reason="empty_roi")
        if self.config.grayscale:
            if roi.ndim == 3:
                if roi.shape[2] == 1:
                    roi = roi[:, :, 0]
                elif roi.shape[2] == 4:
                    roi = cv2.cvtColor(roi, cv2.COLOR_BGRA2GRAY)
                else:
                    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            if roi.ndim == 2:
                roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
            elif roi.ndim == 3 and roi.shape[2] == 4:
                roi = cv2.cvtColor(roi, cv2.COLOR_BGRA2BGR)
        roi = np.ascontiguousarray(roi)
        best_score = -1.0
        best_idx: int | None = None
        best_loc: tuple[int, int] | None = None
        best_size: tuple[int, int] | None = None
        for idx, tpl in enumerate(self._templates):
            th, tw = int(tpl.shape[0]), int(tpl.shape[1])
            if roi.shape[0] < th or roi.shape[1] < tw:
                continue
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _minv, maxv, _minl, maxl = cv2.minMaxLoc(res)
            score = float(maxv) if math.isfinite(float(maxv)) else -1.0
            if score > best_score:
                best_score, best_idx, best_loc, best_size = score, idx, (int(maxl[0]), int(maxl[1])), (tw, th)
        if best_idx is None or best_loc is None or best_size is None:
            return LieDetectResult(False, 0.0, reason="frame_smaller_than_template")
        tw, th = best_size
        bbox = (x + best_loc[0], y + best_loc[1], tw, th)
        score = max(-1.0, min(1.0, float(best_score)))
        detected = bool(score >= self.threshold)
        return LieDetectResult(detected=detected, score=score, bbox=bbox, template_index=best_idx,
                               template_path=str(self.config.template_paths[best_idx]),
                               reason="matched" if detected else "below_threshold")


__all__ = ["LieDetectorConfig", "LieDetectResult", "LieDetector"]
