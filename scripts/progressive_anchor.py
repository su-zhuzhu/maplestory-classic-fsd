# -*- coding: utf-8 -*-
"""progressive_anchor.py —— 名字牌像素锚点：正常锁定局部跟踪；丢失后从上次位置逐帧扩大搜索范围

只读名字牌模板匹配（scripts/nameplate_matcher.py），不抓屏、不发键。行为：
  * 首次还没有任何历史位置：只能全图搜索一次取得初始锁定（之后不再无条件全图）。
  * 已锁定时：只在上一位置附近的小窗做模板匹配（与原版相同的 x/y gate），约0.2ms。
  * 匹配失败：不立刻全局搜索。保留最后真实位置，下一帧起以该位置为中心按预置半径逐帧扩大 ROI：
        base(局部) -> ×1.6 -> ×2.4 -> ×3.6 -> ×5.5 -> ×8.5 -> ×13 -> 全屏覆盖(max到屏幕边界)
    每一帧只尝试当前一级；找到就以新位置重新锁定并把半径收回最小；全部级别都没找到则停在最后一级。
  * source 仍按原语义：nameplate=本帧真实匹配；last_pixel=匹配丢失但在 stale_sec 内沿用最后锚点；
    estimate_fallback=超过 stale_sec 仍没找到，由调用方决定是否停控/微调。渐进搜索过程本身不改变 source 语义。
  * 供诊断的属性：searching / search_stage(0=局部,1..=扩展级,-1未开始) / search_attempts /
    last_search_roi / last_search_half(w,h) / last_relock_stage。
"""

from __future__ import annotations

import math

import config as cfg


class ProgressiveNameplateAnchor:
    # 相对“正常局部跟踪半径”的逐帧扩展倍率；最后一级额外保证覆盖到屏幕四角
    EXPANSION_FACTORS = (1.6, 2.4, 3.6, 5.5, 8.5, 13.0)

    def __init__(self, matcher=None, *, offset_x: float | None = None, offset_y: float | None = None,
                 stale_sec: float | None = None, enabled: bool = True) -> None:
        self.offset_x = float(getattr(cfg, "ATK_RANGE_ANCHOR_OFFSET_X_PX", 0.0) if offset_x is None else offset_x)
        self.offset_y = float(getattr(cfg, "ATK_RANGE_ANCHOR_OFFSET_Y_PX", -28.0) if offset_y is None else offset_y)
        self.stale_sec = float(getattr(cfg, "ATK_RANGE_ANCHOR_STALE_SEC", 0.75) if stale_sec is None else stale_sec)
        self.available = False
        self.error: str | None = None
        self._matcher = matcher
        if enabled and self._matcher is None and bool(getattr(cfg, "ATK_RANGE_USE_NAMEPLATE_ANCHOR", True)):
            try:
                from nameplate_matcher import NameplateMatcher
                self._matcher = NameplateMatcher()
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
        if self._matcher is not None:
            self.available = True
        self._last_cx: float | None = None
        self._last_cy: float | None = None
        self._last_pos: tuple[float, float] | None = None
        self._last_at: float | None = None
        self.source = "unavailable"
        self.last_name_box: tuple[int, int, int, int] | None = None
        # 渐进搜索状态
        self.searching = False
        self.search_stage = -1
        self.search_attempts = 0
        self.last_search_roi: tuple[int, int, int, int] | None = None
        self.last_search_half: tuple[float, float] | None = None
        self.last_relock_stage: int | None = None

    def reset(self) -> None:
        reset = getattr(self._matcher, "reset", None)
        if callable(reset):
            reset()
        self._last_cx = None
        self._last_cy = None
        self._last_pos = None
        self._last_at = None
        self.last_name_box = None
        self.searching = False
        self.search_stage = -1
        self.search_attempts = 0
        self.last_search_roi = None
        self.last_search_half = None
        self.last_relock_stage = None
        self.source = "unavailable" if not self.available else "reset"

    def _base_half(self) -> tuple[float, float]:
        th, tw = self._matcher.template_gray.shape[:2]
        gate_x = float(getattr(self._matcher, "track_gate_px", cfg.NAMEPLATE_TRACK_GATE_PX))
        gate_y = float(getattr(self._matcher, "track_gate_y_px", cfg.NAMEPLATE_TRACK_GATE_Y_PX))
        return gate_x + tw / 2.0, gate_y + th / 2.0

    def _in_half(self, frame, half_w: float, half_h: float, *, tight: bool):
        """在以上次中心为中心的 (cx±half_w, cy±half_h) 裁剪 ROI 内做模板匹配。返回 (chosen,roi)。"""
        h, w = frame.shape[:2]
        cx, cy = float(self._last_cx), float(self._last_cy)
        left = max(0, int(math.floor(cx - half_w)))
        top = max(0, int(math.floor(cy - half_h)))
        right = min(w, int(math.ceil(cx + half_w)))
        bottom = min(h, int(math.ceil(cy + half_h)))
        if right - left < 3 or bottom - top < 3:
            return None, (left, top, max(0, right - left), max(0, bottom - top))
        roi = (left, top, right - left, bottom - top)
        cands = self._matcher._candidates_in_roi(frame, roi)
        if not cands:
            return None, roi
        if tight:
            gate_x = float(getattr(self._matcher, "track_gate_px", cfg.NAMEPLATE_TRACK_GATE_PX))
            gate_y = float(getattr(self._matcher, "track_gate_y_px", cfg.NAMEPLATE_TRACK_GATE_Y_PX))
            cands = [c for c in cands
                     if abs(c.center_x - cx) <= gate_x + 1e-6 and abs(c.center_y - cy) <= gate_y + 1e-6]
            if not cands:
                return None, roi
            chosen = min(cands, key=lambda c: (abs(c.center_x - cx) + abs(c.center_y - cy), -c.score))
            return chosen, roi
        # 扩大范围重定位：优先离上次位置近的匹配峰，其次置信度更高
        chosen = min(cands, key=lambda c: (abs(c.center_x - cx) + abs(c.center_y - cy), -c.score))
        return chosen, roi

    def _accept(self, cand, now: float, *, relock_stage: int | None = None) -> tuple[float, float, str]:
        self._last_cx, self._last_cy = float(cand.center_x), float(cand.center_y)
        pos = (self._last_cx + self.offset_x, float(cand.y1) + self.offset_y)
        self._last_pos, self._last_at = pos, float(now)
        self.source = "nameplate"
        self.last_name_box = (int(cand.x1), int(cand.y1), int(cand.x2), int(cand.y2))
        self.searching = False
        self.search_stage = -1
        self.last_relock_stage = relock_stage
        # 同步 matcher 的诊断字段（不依赖它的 locate() 状态机）
        try:
            self._matcher._last_cx, self._matcher._last_cy = self._last_cx, self._last_cy
            self._matcher.last_chosen = cand
        except Exception:
            pass
        return pos[0], pos[1], self.source

    def _stale_or_fallback(self, now: float, fallback) -> tuple[float, float, str]:
        if self._last_pos is not None and self._last_at is not None and float(now) - self._last_at <= self.stale_sec:
            self.source = "last_pixel"
            return self._last_pos[0], self._last_pos[1], self.source
        self.source = "estimate_fallback"
        return float(fallback[0]), float(fallback[1]), self.source

    def locate(self, frame, now: float, fallback: tuple[float, float]) -> tuple[float, float, str]:
        if not self.available or self._matcher is None:
            self.source = "estimate_fallback" if self._last_pos is None or self._last_at is None or float(now) - self._last_at > self.stale_sec else "last_pixel"
            if self.source == "last_pixel" and self._last_pos is not None:
                return self._last_pos[0], self._last_pos[1], self.source
            return float(fallback[0]), float(fallback[1]), self.source
        try:
            # ---- 1) 首次获取：没有任何历史位置，只能全局搜索一次 ----
            if self._last_cx is None or self._last_cy is None:
                cands = self._matcher.find_candidates(frame)
                self.last_search_roi = (0, 0, int(frame.shape[1]), int(frame.shape[0]))
                h, w = frame.shape[:2]
                self.last_search_half = (w / 2.0, h / 2.0)
                self.searching = True
                self.search_stage = -1
                if cands:
                    return self._accept(cands[0], now, relock_stage=-1)
                self.searching = False
                self.source = "estimate_fallback"
                return float(fallback[0]), float(fallback[1]), self.source

            base_w, base_h = self._base_half()
            # ---- 2) 正常锁定态：只做原版同款局部小窗跟踪 ----
            if not self.searching:
                cand, roi = self._in_half(frame, base_w, base_h, tight=True)
                self.last_search_roi = roi
                self.last_search_half = (base_w, base_h)
                self.search_attempts += 1
                if cand is not None:
                    return self._accept(cand, now, relock_stage=None)
                # 局部失败：进入渐进扩大状态；本帧按原语义沿用 last_pixel/fallback，不立刻全局
                self.searching = True
                self.search_stage = 0
                return self._stale_or_fallback(now, fallback)

            # ---- 3) 丢失后渐进扩大：每一帧只尝试下一级 ROI ----
            stages = []  # (stage_no, half_w, half_h)
            for i, fac in enumerate(self.EXPANSION_FACTORS, start=1):
                stages.append((i, base_w * fac, base_h * fac))
            h, w = frame.shape[:2]
            prev_hw, prev_hh = stages[-1][1], stages[-1][2]
            # 最终级覆盖四角；half半径保留单调不减（某方向上一级已超出屏幕时不再缩小该方向数值）
            full_hw = max(prev_hw, float(self._last_cx), float(w - self._last_cx)) + 1.0
            full_hh = max(prev_hh, float(self._last_cy), float(h - self._last_cy)) + 1.0
            stages.append((len(stages) + 1, full_hw, full_hh))
            # 过滤掉被全屏级完全包含的中间级（屏幕窄/上次位置居中时可能提前覆盖）
            next_stage = min(max(1, self.search_stage + 1), stages[-1][0])
            st_no, hw, hh = stages[next_stage - 1]
            # 若该级已经足以覆盖全屏，后面直接归为最后一级
            if hw >= full_hw and hh >= full_hh:
                st_no, hw, hh = stages[-1]
            cand, roi = self._in_half(frame, hw, hh, tight=False)
            self.search_stage = int(st_no)
            self.last_search_roi = roi
            self.last_search_half = (float(hw), float(hh))
            self.search_attempts += 1
            if cand is not None:
                return self._accept(cand, now, relock_stage=int(st_no))
            return self._stale_or_fallback(now, fallback)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.available = False
            return self._stale_or_fallback(now, fallback)
