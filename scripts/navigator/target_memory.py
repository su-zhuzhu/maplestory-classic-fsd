# -*- coding: utf-8 -*-
"""target_memory.py —— 怪物遮挡短时目标记忆 + 只读诊断累加（纯逻辑；不抓屏、不发键、不写盘）。

定位：不是 ByteTrack，不改视觉阈值。只对当前帧已经通过 >=0.5 门槛的确认怪框做轻量关联，给本次运行内
的轨道一个临时 id；怪物从确认框消失后最多保留 target_memory_ttl_sec，并把 occluded 快照交给决策层做
“无可见怪时先别放弃旧承诺”。occluded 轨永远不是可见 Detection：不参与正常打分/ATTACK 资格/出招方向
复核/血条 ROI/命中采样，所以不会对看不见的怪盲打。

诊断：可选 raw_candidates 是视觉层在阈值/NMS 之前留下的原始 monster 候选（只读，不参与关联/恢复）。
每个遮挡段输出 START/END 与近预测框原始分数序列/置信带帧数，供判断以后是否值得做低分二阶段关联；
全部跨帧状态只在内存，reset/锚点丢失/平台重绑清空。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import random
from typing import Any

from .config import NavigatorConfig


# 诊断只用：近预测框最高原始分所属置信带。>=0.5 是当前确认门槛；0.3/0.1 便于观察降阈值/ByteTrack 是否有料。
_BAND_KEYS = ("ge_conf", "conf_030_050", "conf_010_030", "trace", "none")
_MAX_NEAR_SCORES = 120
_DIAG_NEAR_IOU = 0.10


@dataclass(frozen=True)
class OccludedTarget:
    """交给决策层的只读隐身轨道快照（不得进入正常怪候选/攻击/采样）。"""
    track_id: int
    platform_id: str
    last_seen_at: float
    occluded_since: float
    missed_frames: int
    last_conf: float
    last_box: tuple[float, float, float, float]
    predicted_box: tuple[float, float, float, float]


@dataclass
class _OcclusionDiag:
    last_seen_at: float
    started_at: float
    frames: int = 0
    bands: dict[str, int] = field(default_factory=lambda: {k: 0 for k in _BAND_KEYS})
    near_scores: list[float] = field(default_factory=list)
    near_scores_dropped: int = 0
    near_conf_max: float = 0.0
    hold_decisions: int = 0
    hold_logged: bool = False
    raw_sources: set[str] = field(default_factory=set)


@dataclass
class _Track:
    track_id: int
    platform_id: str
    rel_cx: float
    rel_feet: float
    vx: float
    vy: float
    w: float
    h: float
    box: tuple[float, float, float, float]
    last_conf: float
    last_seen_at: float
    hits: int = 1
    has_velocity: bool = False
    occluded: bool = False
    occluded_since: float | None = None
    missed_frames: int = 0
    occ: _OcclusionDiag | None = None


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9)


def _raw_fields(raw) -> tuple[tuple[float, float, float, float], float, str] | None:
    try:
        x1, y1, x2, y2 = float(raw.x1), float(raw.y1), float(raw.x2), float(raw.y2)
        score = float(raw.score)
    except (AttributeError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2, score)) or x2 <= x1 or y2 <= y1 or score <= 0.0:
        return None
    return (x1, y1, x2, y2), score, str(getattr(raw, "source", "") or "unknown")


def _band_for_score(score: float, confirm_threshold: float) -> str:
    if score <= 0.0:
        return "none"
    if score + 1e-9 >= confirm_threshold:
        return "ge_conf"
    if score >= 0.30 - 1e-9:
        return "conf_030_050"
    if score >= 0.10 - 1e-9:
        return "conf_010_030"
    return "trace"


class TargetMemory:
    """仅确认检测的短时目标记忆。track_id 是本次运行内瞬态值，不持久化、不进入命中学习。"""

    def __init__(self, cfg: NavigatorConfig | None = None, rng: random.Random | None = None) -> None:
        self.cfg = cfg or NavigatorConfig()
        self.rng = rng
        self._tracks: dict[int, _Track] = {}
        self._next_id = 0
        self._visible_ids: dict[int, int] = {}
        self._occluded: tuple[OccludedTarget, ...] = ()
        self._logs: deque[tuple[str, str]] = deque()
        self._last_now: float | None = None
        self.stats: dict[str, int] = {
            "episodes": 0, "reacquired": 0, "expired": 0, "aborted": 0, "occluded_frames": 0,
            "hold_decisions": 0, "gap_ms_total": 0, "gap_ms_max": 0,
            **{f"frames_{k}": 0 for k in _BAND_KEYS},
        }

    # ------------------------------------------------------------------ 只读结果
    @property
    def visible_track_ids(self) -> dict[int, int]:
        return self._visible_ids

    @property
    def occluded(self) -> tuple[OccludedTarget, ...]:
        return self._occluded

    @property
    def tracks(self) -> tuple[dict[str, Any], ...]:
        """只读诊断快照（测试/debug）：不暴露可变内部对象。"""
        out = []
        for tid in sorted(self._tracks):
            tr = self._tracks[tid]
            out.append({"track_id": tid, "platform_id": tr.platform_id, "occluded": tr.occluded,
                        "last_conf": tr.last_conf, "missed_frames": tr.missed_frames, "hits": tr.hits})
        return tuple(out)

    def drain_logs(self) -> list[tuple[str, str]]:
        """取走尚未输出的诊断 (level, message)；level ∈ INFO/WARN。"""
        out = list(self._logs)
        self._logs.clear()
        return out

    def summary(self) -> str:
        s = self.stats
        avg_gap = 0.0 if not s["episodes"] else float(s["gap_ms_total"]) / float(s["episodes"])
        return (
            f"episodes={s['episodes']} reacquired={s['reacquired']} expired={s['expired']} aborted={s['aborted']} "
            f"occluded_frames={s['occluded_frames']} hold_decisions={s['hold_decisions']} "
            f"avg_gap_ms={avg_gap:.1f} max_gap_ms={s['gap_ms_max']} "
            f"near_raw_ge_050_frames={s['frames_ge_conf']} near_raw_030_050_frames={s['frames_conf_030_050']} "
            f"near_raw_010_030_frames={s['frames_conf_010_030']} near_raw_trace_frames={s['frames_trace']} "
            f"near_raw_none_frames={s['frames_none']}"
        )

    # ------------------------------------------------------------------ 几何/状态辅助
    def _feet_y(self, anchor: tuple[float, float]) -> float:
        return float(anchor[1]) + float(self.cfg.feet_offset_y_px)

    def _predicted_rel(self, tr: _Track, now: float) -> tuple[float, float]:
        dt = max(0.0, float(now) - float(tr.last_seen_at))
        return float(tr.rel_cx) + float(tr.vx) * dt, float(tr.rel_feet) + float(tr.vy) * dt

    def _predicted_box(self, tr: _Track, now: float, anchor: tuple[float, float]) -> tuple[float, float, float, float]:
        rel_cx, rel_feet = self._predicted_rel(tr, now)
        ax = float(anchor[0])
        cx = ax + rel_cx
        bottom = self._feet_y(anchor) + rel_feet
        return (cx - tr.w / 2.0, bottom - tr.h, cx + tr.w / 2.0, bottom)

    def _note(self, level: str, message: str) -> None:
        self._logs.append((str(level), str(message)))

    def _band(self, score: float) -> str:
        return _band_for_score(float(score), float(self.cfg.target_memory_diag_confirm_conf))

    @staticmethod
    def _fmt_box(box) -> str:
        return "(" + ",".join(f"{float(v):.1f}" for v in box) + ")"

    # ------------------------------------------------------------------ 诊断生命周期
    def _start_occlusion(self, tr: _Track, now: float, anchor: tuple[float, float]) -> None:
        tr.occluded = True
        tr.occluded_since = float(now)
        tr.missed_frames = 1
        tr.occ = _OcclusionDiag(last_seen_at=float(tr.last_seen_at), started_at=float(now))
        pred = self._predicted_box(tr, now, anchor)
        self._note(
            "INFO",
            f"TARGET_OCCLUSION_START track={tr.track_id} platform={tr.platform_id} last_conf={tr.last_conf:.3f} "
            f"last_box={self._fmt_box(tr.box)} pred_box={self._fmt_box(pred)} age_ms={(float(now) - float(tr.last_seen_at)) * 1000.0:.1f}",
        )

    def _end_occlusion(self, tr: _Track, outcome: str, now: float, anchor: tuple[float, float] | None, *,
                       reacquire_conf: float | None = None, reacquire_err_px: float | None = None) -> None:
        occ = tr.occ
        if occ is None:
            tr.occluded = False
            tr.occluded_since = None
            tr.occ = None
            return
        gap_ms = max(0.0, (float(now) - float(occ.last_seen_at)) * 1000.0)
        s = self.stats
        s["episodes"] += 1
        s["occluded_frames"] += occ.frames
        for k in _BAND_KEYS:
            s[f"frames_{k}"] += int(occ.bands[k])
        s["gap_ms_total"] += int(round(gap_ms))
        s["gap_ms_max"] = max(int(s["gap_ms_max"]), int(round(gap_ms)))
        if outcome == "reacquired":
            s["reacquired"] += 1
        elif outcome == "expired":
            s["expired"] += 1
        else:
            s["aborted"] += 1
        series = ",".join(f"{v:.3f}" for v in occ.near_scores)
        raw_sources = "+".join(sorted(occ.raw_sources)) if occ.raw_sources else "none"
        tail = f" series_dropped={occ.near_scores_dropped}" if occ.near_scores_dropped else ""
        req = ""
        if reacquire_conf is not None:
            req = f" reacquire_conf={float(reacquire_conf):.3f}"
        if reacquire_err_px is not None:
            req += f" reacquire_err_px={float(reacquire_err_px):.1f}"
        self._note(
            "INFO",
            f"TARGET_OCCLUSION_END track={tr.track_id} platform={tr.platform_id} outcome={outcome} gap_ms={gap_ms:.1f} "
            f"frames={occ.frames} hold_decisions={occ.hold_decisions} last_conf={tr.last_conf:.3f}{req} "
            f"raw_sources={raw_sources} near_conf_max={occ.near_conf_max:.3f} near_scores=[{series}]{tail} "
            f"bands ge_conf={occ.bands['ge_conf']} conf_030_050={occ.bands['conf_030_050']} "
            f"conf_010_030={occ.bands['conf_010_030']} trace={occ.bands['trace']} none={occ.bands['none']}",
        )
        tr.occluded = False
        tr.occluded_since = None
        tr.occ = None

    def _collect_occlusion_diag(self, tr: _Track, now: float, anchor: tuple[float, float], raw_candidates) -> None:
        occ = tr.occ
        if occ is None:
            return
        pred = self._predicted_box(tr, now, anchor)
        best = 0.0
        pw, ph = max(1.0, pred[2] - pred[0]), max(1.0, pred[3] - pred[1])
        pcx, pcy = (pred[0] + pred[2]) / 2.0, (pred[1] + pred[3]) / 2.0
        for raw in raw_candidates or ():
            parsed = _raw_fields(raw)
            if parsed is None:
                continue
            box, score, source = parsed
            occ.raw_sources.add(source)
            if score <= best:
                continue
            rcx, rcy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            near = _box_iou(pred, box) >= _DIAG_NEAR_IOU or (
                abs(rcx - pcx) <= pw * 0.625 and abs(rcy - pcy) <= ph * 0.625
            )
            if near:
                best = score
        band = self._band(best)
        occ.frames += 1
        occ.bands[band] += 1
        if best > occ.near_conf_max:
            occ.near_conf_max = best
        if len(occ.near_scores) < _MAX_NEAR_SCORES:
            occ.near_scores.append(round(best, 3))
        else:
            occ.near_scores_dropped += 1

    def note_hold(self, track_id: int | None, *, intent: str | None = None, direction: str | None = None,
                  raw_winner: str | None = None) -> None:
        """决策层每拍保持一次记忆承诺时调用：累计诊断计数，并在本遮挡段首次保持时记一条日志。"""
        if track_id is None:
            return
        self.stats["hold_decisions"] += 1
        tr = self._tracks.get(int(track_id))
        if tr is not None and tr.occluded and tr.occ is not None:
            occ = tr.occ
            occ.hold_decisions += 1
            if not occ.hold_logged:
                occ.hold_logged = True
                now = float(self._last_now if self._last_now is not None else tr.last_seen_at)
                self._note(
                    "INFO",
                    f"TARGET_MEMORY_HOLD track={tr.track_id} platform={tr.platform_id} intent={intent or '-'} "
                    f"direction={direction or '-'} raw_winner={raw_winner or '-'} "
                    f"occluded_for_ms={(now - float(tr.last_seen_at)) * 1000.0:.1f} -> 保留原承诺，无可见检测不出招",
                )

    # ------------------------------------------------------------------ 主更新
    def reset(self, reason: str = "reset", now: float | None = None) -> None:
        """清空全部短时轨道；未闭合的遮挡诊断段按 aborted 收尾。"""
        end_now = float(self._last_now if now is None else now) if (self._last_now is not None or now is not None) else 0.0
        for tid in sorted(self._tracks):
            tr = self._tracks[tid]
            if tr.occluded:
                self._end_occlusion(tr, f"reset:{reason}", end_now, None)
        self._tracks.clear()
        self._visible_ids = {}
        self._occluded = ()
        self._next_id = 0

    def update(self, now: float, anchor: tuple[float, float] | None, classified_visible,
               raw_candidates=()) -> None:
        """每帧调用：关联当前帧确认怪框到瞬态轨道，再结算遮挡/恢复/到期并累计诊断。"""
        self._visible_ids = {}
        self._occluded = ()
        if not bool(self.cfg.target_memory_enabled):
            return
        if anchor is None:
            self.reset("anchor_missing", now)
            return
        now = float(now)
        self._last_now = now
        ax, ay = float(anchor[0]), float(anchor[1])
        if not (math.isfinite(ax) and math.isfinite(ay)):
            self.reset("anchor_invalid", now)
            return
        feet_y = self._feet_y(anchor)
        ttl = float(self.cfg.target_memory_ttl_sec)
        eps = 1e-9

        # 1) 到期：超过 TTL 的 occluded 轨不再参加匹配，记 expired 并移除。
        for tid in sorted(list(self._tracks)):
            tr = self._tracks[tid]
            if tr.occluded and now - float(tr.last_seen_at) + eps > ttl:
                self._end_occlusion(tr, "expired", now, anchor)
                del self._tracks[tid]

        # 2) 收集本帧可关联的确认框（只来自 >=0.5 的正式 Detection）。
        dets: list[dict[str, Any]] = []
        for c in classified_visible or ():
            box = getattr(c, "box", None)
            try:
                x1, y1, x2, y2 = float(box.x1), float(box.y1), float(box.x2), float(box.y2)
            except (AttributeError, TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                continue
            dets.append({
                "candidate": c, "box": (x1, y1, x2, y2), "obj": box,
                "rel_cx": (x1 + x2) / 2.0 - ax, "rel_feet": y2 - feet_y,
                "w": x2 - x1, "h": y2 - y1, "conf": float(getattr(box, "conf", 0.0) or 0.0),
                "platform": str(getattr(c, "platform_id", "")),
            })

        # 3) 一对一贪心关联：同平台 + (预测框IoU 达门限 或 脚底中心距达门限)；IoU 高优先，其次距离近。
        pairs: list[tuple[float, float, int, int]] = []
        for tid in sorted(self._tracks):
            tr = self._tracks[tid]
            pred_box = self._predicted_box(tr, now, anchor)
            pred_rel_cx, pred_rel_feet = self._predicted_rel(tr, now)
            for di, d in enumerate(dets):
                if d["platform"] != tr.platform_id:
                    continue
                iou = _box_iou(pred_box, d["box"])
                dist = math.hypot(pred_rel_cx - d["rel_cx"], pred_rel_feet - d["rel_feet"])
                if iou + eps >= float(self.cfg.target_memory_min_iou) or dist <= float(self.cfg.target_memory_max_center_dist_px) + eps:
                    pairs.append((-iou, dist, tid, di))
        pairs.sort(key=lambda p: (p[0], p[1], p[2], p[3]))
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        matches: dict[int, int] = {}       # track_id -> det index
        for _neg_iou, _dist, tid, di in pairs:
            if tid in used_tracks or di in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(di)
            matches[tid] = di

        # 4) 已匹配轨道更新运动状态；occluded 命中即 reacquired 续用原 id。
        for tid in sorted(matches):
            tr = self._tracks[tid]
            d = dets[matches[tid]]
            was_occluded = tr.occluded
            pred_rel_cx, pred_rel_feet = self._predicted_rel(tr, now)   # 先记预测误差，再用本次确认更新速度
            err = math.hypot(pred_rel_cx - d["rel_cx"], pred_rel_feet - d["rel_feet"]) if was_occluded else None
            dt = now - float(tr.last_seen_at)
            if dt > 1e-6:
                inst_vx = (d["rel_cx"] - tr.rel_cx) / dt
                inst_vy = (d["rel_feet"] - tr.rel_feet) / dt
                alpha = float(self.cfg.target_memory_velocity_alpha)
                if tr.has_velocity:
                    tr.vx = alpha * inst_vx + (1.0 - alpha) * tr.vx
                    tr.vy = alpha * inst_vy + (1.0 - alpha) * tr.vy
                else:
                    tr.vx, tr.vy = alpha * inst_vx, alpha * inst_vy
                    tr.has_velocity = True
            if was_occluded:
                self._end_occlusion(tr, "reacquired", now, anchor, reacquire_conf=d["conf"], reacquire_err_px=err)
            tr.platform_id = d["platform"]
            tr.rel_cx, tr.rel_feet = d["rel_cx"], d["rel_feet"]
            tr.w, tr.h, tr.box = d["w"], d["h"], d["box"]
            tr.last_conf = d["conf"]
            tr.last_seen_at = now
            tr.hits += 1
            tr.missed_frames = 0
            tr.occluded = False
            tr.occluded_since = None
            tr.occ = None
            self._visible_ids[id(d["obj"])] = tid

        # 5) 未匹配确认框新建轨道。
        created: set[int] = set()
        for di, d in enumerate(dets):
            if di in used_dets:
                continue
            self._next_id += 1
            tid = self._next_id
            tr = _Track(tid, d["platform"], d["rel_cx"], d["rel_feet"], 0.0, 0.0, d["w"], d["h"],
                        d["box"], d["conf"], now)
            self._tracks[tid] = tr
            created.add(tid)
            self._visible_ids[id(d["obj"])] = tid

        # 6) 未匹配旧轨道：visible -> occluded 开新诊断段；已 occluded 累加 missed 与近框原始分数。
        for tid in sorted(list(self._tracks)):
            if tid in matches or tid in created:
                continue
            tr = self._tracks[tid]
            if not tr.occluded:
                self._start_occlusion(tr, now, anchor)
            else:
                tr.missed_frames += 1
            self._collect_occlusion_diag(tr, now, anchor, raw_candidates)

        # 7) 生成只读 occluded 快照。
        occluded: list[OccludedTarget] = []
        for tid in sorted(self._tracks):
            tr = self._tracks[tid]
            if not tr.occluded:
                continue
            occluded.append(OccludedTarget(
                track_id=tid, platform_id=tr.platform_id, last_seen_at=tr.last_seen_at,
                occluded_since=float(tr.occluded_since if tr.occluded_since is not None else now),
                missed_frames=tr.missed_frames, last_conf=tr.last_conf, last_box=tr.box,
                predicted_box=self._predicted_box(tr, now, anchor),
            ))
        self._occluded = tuple(occluded)


__all__ = ["OccludedTarget", "TargetMemory"]
