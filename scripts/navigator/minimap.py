# -*- coding: utf-8 -*-
"""小地图视觉位置提供器：白边内框定位、黄色玩家点质量评分/连续性择优、世界坐标换算与短时保持。"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .constants import _EPS
from .world import WorldPos, WorldPositionProvider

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
