# -*- coding: utf-8 -*-
"""rope_learning.py —— 爬绳学习记忆的独立 JSON 档案（纯离线存储/校验，不抓屏、不发键、不包含 Windows 依赖）。

为什么单独文件而不是写进 data/maps/<地图名>.json：
  * 地图 JSON 是可重建/可版本化的静态几何资产；学习统计是运行期演化、可损坏可重置的机器相关数据。
  * 每个地图一个 data/rope_learning/<地图名>.json，和 data/skills/<技能名>.json 的“一类学习一份档案”一致。

持久化内容（只存长期学习结果）：
  * launch.arms：抓绳臂 (rope_id, side, gap_mm, hold_bucket) -> success/fail 整数计数；
  * launch.mirror_proven：镜像侧曾成功过的 rope_id；
  * pulse.gains_mm_s / updates：左右脉冲增益及有效更新次数（按地图共享）；
  * calibration.bias_mm：通过保守门限的绳心偏差。
不持久化本次的 _last_failed / streak / primary_side / 对准中间量。

可靠性：读取任何异常只回退默认值并给 warning，不抛异常阻断 main；写入使用同目录临时文件 + fsync + 原子替换。
多进程同时写同一地图是最后写入者胜（不半写文件）；不做跨进程计数合并。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable

from .config import NavigatorConfig
from .rope_launch import ROPE_HOLD_BUCKETS, RopeLaunchLearner, RopePulsePlanner, normalize_launch_state
from .rope_report import render_rope_report, write_rope_report


ROPE_LEARNING_VERSION = 1
ROPE_LEARNING_KIND = "rope_learning"
_BAD_FILENAME_CHARS = frozenset('/\\:*?"<>|\0')
_WINDOWS_RESERVED = frozenset({
    "CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10)),
})


def _default_pulse_state() -> dict:
    return {"gains_mm_s": {"-1": 6.5, "1": 6.5}, "updates": {"-1": 0, "1": 0}}


def rope_profile_path(map_name: str, base_dir: str | Path | None = None) -> Path:
    """返回每地图独立档案路径 data/rope_learning/<地图名>.json（不创建文件/目录）。"""
    if not isinstance(map_name, str) or not map_name or map_name != map_name.strip():
        raise ValueError(f"地图名必须是无首尾空白的非空字符串：{map_name!r}")
    name = map_name
    if name in (".", "..") or name.endswith((".", " ")) or any(ch in _BAD_FILENAME_CHARS or ord(ch) < 32 for ch in name):
        raise ValueError(f"地图名含非法路径字符：{map_name!r}")
    if name.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
        raise ValueError(f"地图名不得使用 Windows 保留设备名：{map_name!r}")
    if base_dir is None:
        import config as root_cfg
        base_dir = root_cfg.ROPE_LEARNING_DIR
    return Path(base_dir) / f"{name}.json"


def _rope_geometry(rope) -> dict:
    def opt(value):
        return None if value is None else (str(value) if isinstance(value, str) else round(float(value), 6))
    return {
        "id": str(rope.id),
        "x": round(float(rope.x), 6),
        "top_y": round(float(rope.top_y), 6),
        "bottom_y": round(float(rope.bottom_y), 6),
        "attach_top_y": opt(rope.attach_top_y),
        "attach_bottom_y": opt(rope.attach_bottom_y),
        "low_platform_id": opt(rope.low_platform_id),
        "high_platform_id": opt(rope.high_platform_id),
    }


def map_rope_fingerprint(ropes) -> str:
    """只覆盖绳索 id/几何/附着锚点的稳定 sha256；平台/连通图等无关重建不会使档案失效。"""
    items = sorted((_rope_geometry(r) for r in tuple(ropes)), key=lambda d: d["id"])
    payload = json.dumps(items, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class RopeLearningData:
    launch: dict = field(default_factory=lambda: {"arms": [], "mirror_proven": []})
    pulse: dict = field(default_factory=_default_pulse_state)
    bias_mm: dict[str, float] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        pulse = self.pulse or {}
        updates = pulse.get("updates", {}) if isinstance(pulse, Mapping) else {}
        total_updates = sum(int(v) for v in updates.values()) if isinstance(updates, Mapping) else 0
        arms = (self.launch or {}).get("arms", []) if isinstance(self.launch, Mapping) else []
        mirror = (self.launch or {}).get("mirror_proven", []) if isinstance(self.launch, Mapping) else []
        return not arms and not mirror and total_updates == 0 and not self.bias_mm

    def summary(self) -> str:
        launch = self.launch if isinstance(self.launch, Mapping) else {}
        pulse = self.pulse if isinstance(self.pulse, Mapping) else {}
        arms = launch.get("arms", [])
        mirror = launch.get("mirror_proven", [])
        updates = pulse.get("updates", {})
        left = int(updates.get("-1", updates.get(-1, 0))) if isinstance(updates, Mapping) else 0
        right = int(updates.get("1", updates.get(1, 0))) if isinstance(updates, Mapping) else 0
        gains = pulse.get("gains_mm_s", {}) if isinstance(pulse, Mapping) else {}
        gl = float(gains.get("-1", gains.get(-1, 6.5))) if isinstance(gains, Mapping) else 6.5
        gr = float(gains.get("1", gains.get(1, 6.5))) if isinstance(gains, Mapping) else 6.5
        return (f"arms={len(arms)} mirror_proven={len(mirror)} pulse_updates_left={left} pulse_updates_right={right} "
                f"gain_left={gl:.3f}mm/s gain_right={gr:.3f}mm/s bias={len(self.bias_mm)}")


def _empty_with_warning(warning: str) -> tuple[RopeLearningData, list[str]]:
    return RopeLearningData(), [warning]


def load_document(path: str | Path, map_name: str, ropes, cfg: NavigatorConfig | None = None) -> tuple[RopeLearningData, list[str]]:
    """读取并校验档案；任何异常/不兼容都返回空数据 + 可读 warning，不抛。"""
    path = Path(path)
    cfg = cfg or NavigatorConfig()
    if not path.exists():
        return RopeLearningData(), []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return _empty_with_warning(f"读取爬绳学习档案失败（{type(exc).__name__}: {exc}）：{path}")
    if not isinstance(raw, dict):
        return _empty_with_warning(f"爬绳学习档案顶层不是对象，已忽略：{path}")
    version = raw.get("version")
    if isinstance(version, bool) or version != ROPE_LEARNING_VERSION:
        return _empty_with_warning(f"爬绳学习档案 version={version!r} 不兼容（需要 {ROPE_LEARNING_VERSION}），已忽略：{path}")
    if raw.get("kind") != ROPE_LEARNING_KIND:
        return _empty_with_warning(f"爬绳学习档案 kind={raw.get('kind')!r} 不符，已忽略：{path}")
    if raw.get("map_name") != str(map_name):
        return _empty_with_warning(f"爬绳学习档案归属不符（文件 map_name={raw.get('map_name')!r}，期望 {map_name!r}），已忽略：{path}")
    expected_fp = map_rope_fingerprint(ropes)
    if raw.get("map_fingerprint") != expected_fp:
        return _empty_with_warning(f"爬绳学习档案地图绳几何指纹不符（地图已重建/绳索改动），忽略旧学习：{path}")
    warnings: list[str] = []
    rope_ids = {str(r.id) for r in tuple(ropes)}
    launch, w_launch = normalize_launch_state(
        raw.get("launch"), allowed_rope_ids=rope_ids,
        allowed_gaps_mm=tuple(cfg.rope_sweep_gap_candidates_mm), bucket_count=ROPE_HOLD_BUCKETS,
    )
    warnings.extend(w_launch)
    pulse_probe = RopePulsePlanner()
    w_pulse = pulse_probe.restore_state(raw.get("pulse"))
    warnings.extend(w_pulse)
    pulse = pulse_probe.export_state()

    bias: dict[str, float] = {}
    calibration = raw.get("calibration", {})
    if calibration is None:
        calibration = {}
    if not isinstance(calibration, Mapping):
        warnings.append("calibration 不是对象，已忽略绳心偏差")
        calibration = {}
    raw_bias = calibration.get("bias_mm", {})
    if raw_bias is None:
        raw_bias = {}
    if not isinstance(raw_bias, Mapping):
        warnings.append("calibration.bias_mm 不是对象，已忽略绳心偏差")
        raw_bias = {}
    max_abs = float(cfg.rope_calib_max_abs_mm)
    for rid, value in raw_bias.items():
        if rid not in rope_ids:
            warnings.append(f"calibration.bias_mm 的绳索 {rid!r} 不属于当前地图，已忽略")
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            warnings.append(f"calibration.bias_mm[{rid!r}] 非数值，已忽略")
            continue
        bias_f = float(value)
        if not math.isfinite(bias_f) or abs(bias_f) > max_abs + 1e-9:
            warnings.append(f"calibration.bias_mm[{rid!r}]={value!r} 超出±{max_abs:g}mm 或非有限，已忽略")
            continue
        bias[rid] = bias_f
    prefix = f"{path.name}: "
    return RopeLearningData(launch=launch, pulse=pulse, bias_mm=dict(sorted(bias.items()))), [prefix + w for w in warnings]


def _to_document(data: RopeLearningData, map_name: str, ropes, updated_at: str) -> dict:
    return {
        "version": ROPE_LEARNING_VERSION,
        "kind": ROPE_LEARNING_KIND,
        "map_name": str(map_name),
        "updated_at": str(updated_at),
        "map_fingerprint": map_rope_fingerprint(ropes),
        "launch": data.launch,
        "pulse": data.pulse,
        "calibration": {"bias_mm": dict(sorted(data.bias_mm.items()))},
    }


def save_document(path: str | Path, data: RopeLearningData, *, map_name: str, ropes,
                  now_fn: Callable[[], datetime] | None = None) -> str | None:
    """原子写档案；成功返回 None，失败返回可读错误字符串（不抛、不留下半写目标/临时文件）。"""
    path = Path(path)
    tmp: Path | None = None
    try:
        now = now_fn() if now_fn is not None else datetime.now().astimezone()
        if now.tzinfo is None:
            now = now.astimezone()
        rope_list = tuple(ropes)
        doc = _to_document(data, map_name, rope_list, now.isoformat(timespec="seconds"))
        payload = json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        # 报告与 JSON 使用同一份即将落盘的文档；先在内存渲染，失败时不写任何文件。
        report_html = render_rope_report(doc, [str(r.id) for r in rope_list])
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False,
                                         prefix=path.name + ".", suffix=".tmp", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
            tmp = Path(fh.name)
        tmp.replace(path)
        tmp = None
        # JSON 是源数据；HTML 是同一文档的派生只读报告，与 JSON 同目录同名 .html，原子替换。
        write_rope_report(path, doc, html=report_html)
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass


class RopeLearningStore:
    """绑定一个地图档案路径与内存活对象：启动恢复，学习变化时捕获并原子保存。"""

    def __init__(self, path: str | Path, map_name: str, ropes, cfg: NavigatorConfig | None = None, *,
                 now_fn: Callable[[], datetime] | None = None) -> None:
        self.path = Path(path)
        self.map_name = str(map_name)
        self.ropes = tuple(ropes)
        self.cfg = cfg or NavigatorConfig()
        self._now_fn = now_fn
        self.rope_ids = {str(r.id) for r in self.ropes}
        self.data, self.warnings = load_document(self.path, self.map_name, self.ropes, self.cfg)
        self.last_save_error: str | None = None
        self.save_attempts = 0
        self.save_successes = 0

    def restore_into(self, learner: RopeLaunchLearner, pulse: RopePulsePlanner, calib_bias: dict[str, float]) -> RopeLearningData:
        """把已校验档案写入活学习器；只恢复长期状态，瞬态由 learner 清空。"""
        warnings = learner.restore_state(self.data.launch, allowed_rope_ids=self.rope_ids,
                                         allowed_gaps_mm=tuple(self.cfg.rope_sweep_gap_candidates_mm),
                                         bucket_count=ROPE_HOLD_BUCKETS)
        warnings += pulse.restore_state(self.data.pulse)
        self.warnings.extend(w for w in warnings if w not in self.warnings)
        calib_bias.clear()
        calib_bias.update({rid: float(v) for rid, v in self.data.bias_mm.items() if rid in self.rope_ids})
        return self.data

    def capture(self, learner: RopeLaunchLearner, pulse: RopePulsePlanner, calib_bias: Mapping[str, float]) -> RopeLearningData:
        launch, _w = normalize_launch_state(learner.export_state(), allowed_rope_ids=self.rope_ids,
                                            allowed_gaps_mm=tuple(self.cfg.rope_sweep_gap_candidates_mm),
                                            bucket_count=ROPE_HOLD_BUCKETS)
        pulse_state = pulse.export_state()
        max_abs = float(self.cfg.rope_calib_max_abs_mm)
        bias = {}
        for rid, value in calib_bias.items():
            if rid in self.rope_ids and isinstance(value, (int, float)) and not isinstance(value, bool):
                val = float(value)
                if math.isfinite(val) and abs(val) <= max_abs + 1e-9:
                    bias[str(rid)] = val
        return RopeLearningData(launch=launch, pulse=pulse_state, bias_mm=dict(sorted(bias.items())))

    def save(self, learner: RopeLaunchLearner, pulse: RopePulsePlanner, calib_bias: Mapping[str, float]) -> bool:
        """捕获当前学习并原子落盘；失败只更新 last_save_error 并返回 False，不影响内存状态。"""
        data = self.capture(learner, pulse, calib_bias)
        self.save_attempts += 1
        error = save_document(self.path, data, map_name=self.map_name, ropes=self.ropes, now_fn=self._now_fn)
        self.last_save_error = error
        if error is None:
            self.data = data
            self.save_successes += 1
            return True
        return False


__all__ = [
    "ROPE_LEARNING_VERSION", "ROPE_LEARNING_KIND", "RopeLearningData", "RopeLearningStore",
    "map_rope_fingerprint", "rope_profile_path", "load_document", "save_document",
]
