# -*- coding: utf-8 -*-
"""jump_learning.py —— 运行时跳跃（实测上跳边）起跳位置学习 + 独立 JSON 档案。

纯离线存储/策略模块：不抓屏、不发键、不包含 Windows 依赖，也不改写 data/maps 地图 JSON。
学什么：每条 evidence=observed_jump 的 JUMP_UP 有向边，每个实测 takeoff_range 取一个中点作为
候选起跳臂；按自动执行的真实落地结果累计 success/fail，平滑成功率高的优先，落回源/落错平台
后在有其它候选时先换一个。只学起跳位置，不学按键时长；inferred 边与 down+jump 不产生候选臂。

持久化：每张地图一个 data/jump_learning/<地图名>.json，只存长期计数与地图跳跃指纹。
本次的 last_failed 与执行器待定尝试不落盘；读取异常/不兼容只回退空数据并给 warning，不阻断 main。
写入使用同目录临时文件 + fsync + 原子替换；多进程最后写入者胜（不半写、不合并计数）。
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
import random
import tempfile
from typing import Any, Callable

from humanlike_control import DIR_LEFT, DIR_RIGHT

from .constants import JUMP_UP
from .jump_report import render_jump_report, write_jump_report


JUMP_LEARNING_VERSION = 1
JUMP_LEARNING_KIND = "jump_learning"
_BAD_FILENAME_CHARS = frozenset('/\\:*?"<>|\0')
_WINDOWS_RESERVED = frozenset({
    "CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10)),
})
_AUTO_SUCCESS_PRIOR = 1.0
_AUTO_FAIL_PRIOR = 1.0


@dataclass(frozen=True)
class JumpArm:
    """一条实测上跳边的一个候选起跳位置（世界 x，mm）。"""
    src_id: str
    dst_id: str
    kind: str
    direction: str
    x_mm: float

    def __post_init__(self) -> None:
        if not all(isinstance(v, str) and v for v in (self.src_id, self.dst_id, self.kind, self.direction)):
            raise ValueError("JumpArm 的 src_id/dst_id/kind/direction 必须是非空字符串")
        if self.src_id == self.dst_id:
            raise ValueError("JumpArm 源/目标平台不得相同")
        if self.kind != JUMP_UP or self.direction not in (DIR_LEFT, DIR_RIGHT):
            raise ValueError(f"JumpArm 只支持带方向的 {JUMP_UP}：kind={self.kind!r} direction={self.direction!r}")
        if isinstance(self.x_mm, bool):
            raise ValueError(f"JumpArm.x_mm 必须是有限数：{self.x_mm!r}")
        try:
            value = float(self.x_mm)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"JumpArm.x_mm 必须是有限数：{self.x_mm!r}") from None
        if not math.isfinite(value):
            raise ValueError(f"JumpArm.x_mm 必须是有限数：{self.x_mm!r}")
        object.__setattr__(self, "x_mm", round(value, 4))

    @property
    def edge_key(self) -> tuple[str, str, str, str]:
        return self.src_id, self.dst_id, self.kind, self.direction

    @property
    def label(self) -> str:
        return f"{self.src_id}->{self.dst_id} {self.kind} dir={self.direction.upper()} x={self.x_mm:.4f}mm"


def jump_arm_candidates(edges: Mapping[Any, Any] | None) -> tuple[JumpArm, ...]:
    """从 TravelPlanner 已过滤的 edges 生成候选臂：只收 observed_jump 的 JUMP_UP，每段实测区间取中点。"""
    arms: set[JumpArm] = set()
    if not isinstance(edges, Mapping):
        return ()
    for key, options in edges.items():
        try:
            src, dst = key
        except (TypeError, ValueError):
            continue
        src_id, dst_id = str(src), str(dst)
        if not src_id or not dst_id or src_id == dst_id:
            continue
        for edge in tuple(options or ()):
            if not isinstance(edge, Mapping):
                continue
            if str(edge.get("kind", "")) != JUMP_UP or str(edge.get("evidence", "")) != "observed_jump":
                continue
            direction = str(edge.get("direction", ""))
            if direction not in (DIR_LEFT, DIR_RIGHT):
                continue
            for item in edge.get("takeoff_ranges") or ():
                try:
                    lo, hi = float(item[0]), float(item[1])
                except (TypeError, ValueError, IndexError, KeyError):
                    continue
                if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
                    continue
                try:
                    arms.add(JumpArm(src_id, dst_id, JUMP_UP, direction, round((lo + hi) / 2.0, 4)))
                except ValueError:
                    continue
    return tuple(sorted(arms, key=lambda a: (a.src_id, a.dst_id, a.kind, a.direction, a.x_mm)))


def _platform_geometry(platform) -> dict:
    points = getattr(platform, "points", None)
    return {
        "id": str(platform.id),
        "x1": round(float(platform.x1), 6),
        "x2": round(float(platform.x2), 6),
        "y": round(float(platform.y), 6),
        "points": None if not points else [[round(float(px), 6), round(float(py), 6)] for px, py in points],
    }


def _measured_up_edges(edges: Mapping[Any, Any] | None) -> list[dict]:
    """指纹用：合格实测上跳边的方向与区间（与候选臂同源）。"""
    out: list[dict] = []
    if not isinstance(edges, Mapping):
        return out
    for key, options in edges.items():
        try:
            src, dst = key
        except (TypeError, ValueError):
            continue
        for edge in tuple(options or ()):
            if not isinstance(edge, Mapping):
                continue
            if str(edge.get("kind", "")) != JUMP_UP or str(edge.get("evidence", "")) != "observed_jump":
                continue
            direction = str(edge.get("direction", ""))
            if direction not in (DIR_LEFT, DIR_RIGHT):
                continue
            ranges = []
            for item in edge.get("takeoff_ranges") or ():
                try:
                    lo, hi = float(item[0]), float(item[1])
                except (TypeError, ValueError, IndexError, KeyError):
                    continue
                if math.isfinite(lo) and math.isfinite(hi) and hi >= lo:
                    ranges.append([round(lo, 6), round(hi, 6)])
            if ranges:
                out.append({"from": str(src), "to": str(dst), "kind": JUMP_UP, "direction": direction,
                            "takeoff_ranges": sorted(ranges)})
    return sorted(out, key=lambda d: json.dumps(d, ensure_ascii=False, sort_keys=True))


def map_jump_fingerprint(platforms, edges: Mapping[Any, Any] | None) -> str:
    """只覆盖跳跃相关平台几何 + 合格实测上跳边区间；无关平台/绳索重建不会使旧学习失效。"""
    measured = _measured_up_edges(edges)
    involved = {d["from"] for d in measured} | {d["to"] for d in measured}
    plats = sorted((_platform_geometry(p) for p in tuple(platforms) if str(p.id) in involved), key=lambda d: d["id"])
    payload = json.dumps({"platforms": plats, "observed_up_edges": measured},
                         ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def jump_profile_path(map_name: str, base_dir: str | Path | None = None) -> Path:
    """返回每地图独立档案路径 data/jump_learning/<地图名>.json（不创建文件/目录）。"""
    if not isinstance(map_name, str) or not map_name or map_name != map_name.strip():
        raise ValueError(f"地图名必须是无首尾空白的非空字符串：{map_name!r}")
    name = map_name
    if name in (".", "..") or name.endswith((".", " ")) or any(ch in _BAD_FILENAME_CHARS or ord(ch) < 32 for ch in name):
        raise ValueError(f"地图名含非法路径字符：{map_name!r}")
    if name.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
        raise ValueError(f"地图名不得使用 Windows 保留设备名：{map_name!r}")
    if base_dir is None:
        import config as root_cfg
        base_dir = root_cfg.JUMP_LEARNING_DIR
    return Path(base_dir) / f"{name}.json"


@dataclass
class JumpLearningData:
    counts: dict[JumpArm, tuple[int, int]] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.counts

    def summary(self) -> str:
        successes = sum(int(v[0]) for v in self.counts.values())
        fails = sum(int(v[1]) for v in self.counts.values())
        proven = sum(1 for s, _f in self.counts.values() if int(s) > 0)
        return f"arms_tried={len(self.counts)} arms_proven={proven} successes={successes} fails={fails}"

    def export_state(self) -> dict:
        arms = []
        for arm in sorted(self.counts, key=lambda a: (a.src_id, a.dst_id, a.kind, a.direction, a.x_mm)):
            s, f = self.counts[arm]
            arms.append(_arm_record(arm, int(s), int(f)))
        return {"arms": arms}


def _arm_record(arm: JumpArm, success: int, fail: int) -> dict:
    return {"from": arm.src_id, "to": arm.dst_id, "kind": arm.kind, "direction": arm.direction,
            "x_mm": arm.x_mm, "success": int(success), "fail": int(fail)}


def _valid_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def normalize_jump_state(state, *, allowed_arms=None) -> tuple[dict[JumpArm, tuple[int, int]], list[str]]:
    """校验导出/JSON 臂状态；非法项逐条忽略并给 warning，不抛异常。"""
    warnings: list[str] = []
    clean: dict[JumpArm, tuple[int, int]] = {}
    if state is None:
        return clean, warnings
    if not isinstance(state, Mapping):
        return clean, ["arms 状态不是对象，已忽略全部跳跃学习计数"]
    raw_arms = state.get("arms", [])
    if raw_arms is None:
        raw_arms = []
    if not isinstance(raw_arms, (list, tuple)):
        return clean, ["arms 不是列表，已忽略全部跳跃学习计数"]
    allowed = None if allowed_arms is None else set(allowed_arms)
    for i, item in enumerate(raw_arms):
        where = f"arms[{i}]"
        if not isinstance(item, Mapping):
            warnings.append(f"{where} 不是对象，已忽略")
            continue
        src, dst = item.get("from"), item.get("to")
        kind, direction = item.get("kind"), item.get("direction")
        if not all(isinstance(v, str) and v for v in (src, dst, kind, direction)):
            warnings.append(f"{where} 的 from/to/kind/direction 缺失或非字符串，已忽略")
            continue
        if kind != JUMP_UP or direction not in (DIR_LEFT, DIR_RIGHT):
            warnings.append(f"{where} 不是带方向的 {JUMP_UP} 臂，已忽略")
            continue
        x_mm = item.get("x_mm")
        if isinstance(x_mm, bool) or not isinstance(x_mm, (int, float)) or not math.isfinite(float(x_mm)):
            warnings.append(f"{where}.x_mm 非有限数，已忽略")
            continue
        try:
            arm = JumpArm(src, dst, kind, direction, float(x_mm))
        except ValueError as exc:
            warnings.append(f"{where} 无效（{exc}），已忽略")
            continue
        if allowed is not None and arm not in allowed:
            warnings.append(f"跳跃臂 {arm.label} 不属于当前地图实测上跳候选，已忽略")
            continue
        success, fail = item.get("success"), item.get("fail")
        if not (_valid_count(success) and _valid_count(fail)):
            warnings.append(f"跳跃臂 {arm.label} 的 success/fail 必须是非负整数，已忽略")
            continue
        if arm in clean:
            warnings.append(f"跳跃臂 {arm.label} 重复出现，保留首条并忽略后续")
            continue
        if success + fail == 0:
            continue
        clean[arm] = (int(success), int(fail))
    return clean, warnings


def _ordered_counts(counts: Mapping[JumpArm, tuple[int, int]]) -> dict[JumpArm, tuple[int, int]]:
    return {arm: counts[arm] for arm in sorted(counts, key=lambda a: (a.src_id, a.dst_id, a.kind, a.direction, a.x_mm))}


class JumpArmLearner:
    """每条实测上跳边内选择候选起跳位置：平滑成功率 + 刚失败避让 + 小概率探索（仅内存/可导入导出）。"""

    def __init__(self, rng: random.Random | None = None) -> None:
        self.rng = rng if rng is not None else random.Random()
        self._counts: dict[JumpArm, list[int]] = {}   # arm -> [success, fail]
        self._last_failed: JumpArm | None = None

    def export_state(self) -> dict:
        """只导出长期计数；不含 last_failed。"""
        arms = [_arm_record(arm, int(st[0]), int(st[1])) for arm, st in self._counts.items() if st[0] + st[1] > 0]
        arms.sort(key=lambda d: (d["from"], d["to"], d["kind"], d["direction"], d["x_mm"]))
        return {"arms": arms}

    def restore_state(self, state, *, allowed_arms=None) -> list[str]:
        """恢复长期计数并清空本次瞬态；返回忽略警告。"""
        clean, warnings = normalize_jump_state(state, allowed_arms=allowed_arms)
        self._counts = {arm: [int(s), int(f)] for arm, (s, f) in clean.items()}
        self._last_failed = None
        return warnings

    def stats(self, arm: JumpArm | None) -> tuple[int, int]:
        if arm is None:
            return 0, 0
        st = self._counts.get(arm)
        return (0, 0) if st is None else (int(st[0]), int(st[1]))

    @property
    def last_failed(self) -> JumpArm | None:
        return self._last_failed

    def record_success(self, arm: JumpArm | None) -> None:
        if arm is None:
            return
        st = self._counts.setdefault(arm, [0, 0])
        st[0] += 1
        self._last_failed = None

    def record_fail(self, arm: JumpArm | None) -> None:
        if arm is None:
            return
        st = self._counts.setdefault(arm, [0, 0])
        st[1] += 1
        self._last_failed = arm

    def score(self, arm: JumpArm) -> float:
        success, fail = self.stats(arm)
        return (_AUTO_SUCCESS_PRIOR + success) / (_AUTO_SUCCESS_PRIOR + _AUTO_FAIL_PRIOR + success + fail)

    def choose(self, arms, *, epsilon: float = 0.15) -> tuple[JumpArm | None, str]:
        """返回 (arm, source)；source ∈ prior/exploit/explore/none。epsilon=0 纯利用，1 纯探索。"""
        options = tuple(dict.fromkeys(arms or ()))
        if not options:
            return None, "none"
        # 刚失败的候选还有其它选择时不再首选；只有它一个时仍允许重用（例如每边仅一段实测区间）。
        pool = tuple(a for a in options if a != self._last_failed) or options
        if self.rng.random() < float(epsilon):
            return self.rng.choice(pool), "explore"
        scored: list[tuple[float, float, JumpArm]] = []
        for arm in pool:
            scored.append((self.score(arm), self.rng.random(), arm))
        _mean, _tie, arm = max(scored, key=lambda item: (item[0], item[1]))
        success, fail = self.stats(arm)
        if success + fail == 0:
            source = "prior"
        elif success > 0:
            source = "exploit"
        else:
            source = "explore"
        return arm, source


def _to_document(data: JumpLearningData, *, map_name: str, platforms, edges, updated_at: str) -> dict:
    return {
        "version": JUMP_LEARNING_VERSION,
        "kind": JUMP_LEARNING_KIND,
        "map_name": str(map_name),
        "updated_at": str(updated_at),
        "map_fingerprint": map_jump_fingerprint(platforms, edges),
        "arms": data.export_state()["arms"],
    }


def load_document(path: str | Path, map_name: str, platforms, edges,
                  allowed_arms=None) -> tuple[JumpLearningData, list[str]]:
    """读取并校验档案；任何异常/不兼容都返回空数据 + 可读 warning，不抛。"""
    path = Path(path)
    if not path.exists():
        return JumpLearningData(), []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return JumpLearningData(), [f"读取跳跃学习档案失败（{type(exc).__name__}: {exc}）：{path}"]
    if not isinstance(raw, dict):
        return JumpLearningData(), [f"跳跃学习档案顶层不是对象，已忽略：{path}"]
    version = raw.get("version")
    if isinstance(version, bool) or version != JUMP_LEARNING_VERSION:
        return JumpLearningData(), [f"跳跃学习档案 version={version!r} 不兼容（需要 {JUMP_LEARNING_VERSION}），已忽略：{path}"]
    if raw.get("kind") != JUMP_LEARNING_KIND:
        return JumpLearningData(), [f"跳跃学习档案 kind={raw.get('kind')!r} 不符，已忽略：{path}"]
    if raw.get("map_name") != str(map_name):
        return JumpLearningData(), [f"跳跃学习档案归属不符（文件 map_name={raw.get('map_name')!r}，期望 {map_name!r}），已忽略：{path}"]
    expected_fp = map_jump_fingerprint(platforms, edges)
    if raw.get("map_fingerprint") != expected_fp:
        return JumpLearningData(), [f"跳跃学习档案地图平台/实测上跳区间指纹不符（地图已重建/区间改动），忽略旧学习：{path}"]
    if allowed_arms is None:
        allowed_arms = jump_arm_candidates(edges)
    counts, warnings = normalize_jump_state({"arms": raw.get("arms")}, allowed_arms=allowed_arms)
    prefix = f"{path.name}: "
    return JumpLearningData(counts=_ordered_counts(counts)), [prefix + w for w in warnings]


def save_document(path: str | Path, data: JumpLearningData, *, map_name: str, platforms, edges,
                  now_fn: Callable[[], datetime] | None = None) -> str | None:
    """原子写档案；成功返回 None，失败返回可读错误字符串（不抛、不留下半写目标/临时文件）。"""
    path = Path(path)
    tmp: Path | None = None
    try:
        now = now_fn() if now_fn is not None else datetime.now().astimezone()
        if now.tzinfo is None:
            now = now.astimezone()
        doc = _to_document(data, map_name=map_name, platforms=platforms, edges=edges,
                           updated_at=now.isoformat(timespec="seconds"))
        payload = json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        # 与 JSON 同源渲染单文件报告；生成失败时不落 JSON，避免两者不一致。
        report_html = render_jump_report(doc)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False,
                                         prefix=path.name + ".", suffix=".tmp", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
            tmp = Path(fh.name)
        tmp.replace(path)
        tmp = None
        write_jump_report(path, doc, html=report_html)
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass


class JumpLearningStore:
    """绑定一个地图档案路径与内存学习器：启动恢复，学习变化时捕获并原子保存。"""

    def __init__(self, path: str | Path, map_name: str, platforms, edges, *,
                 now_fn: Callable[[], datetime] | None = None) -> None:
        self.path = Path(path)
        self.map_name = str(map_name)
        self.platforms = tuple(platforms)
        self.edges = edges if isinstance(edges, Mapping) else {}
        self._now_fn = now_fn
        self.arms = jump_arm_candidates(self.edges)
        self.arm_set = frozenset(self.arms)
        self.data, self.warnings = load_document(self.path, self.map_name, self.platforms, self.edges,
                                                 allowed_arms=self.arms)
        self.last_save_error: str | None = None
        self.save_attempts = 0
        self.save_successes = 0

    def restore_into(self, learner: JumpArmLearner) -> JumpLearningData:
        """把已校验档案写入活学习器；只恢复长期计数，瞬态由 learner 清空。"""
        warnings = learner.restore_state(self.data.export_state(), allowed_arms=self.arms)
        self.warnings.extend(w for w in warnings if w not in self.warnings)
        return self.data

    def capture(self, learner: JumpArmLearner) -> JumpLearningData:
        counts, _w = normalize_jump_state(learner.export_state(), allowed_arms=self.arms)
        return JumpLearningData(counts=_ordered_counts(counts))

    def save(self, learner: JumpArmLearner) -> bool:
        """捕获当前学习并原子落盘；失败只更新 last_save_error 并返回 False，不影响内存状态。"""
        data = self.capture(learner)
        self.save_attempts += 1
        error = save_document(self.path, data, map_name=self.map_name, platforms=self.platforms,
                              edges=self.edges, now_fn=self._now_fn)
        self.last_save_error = error
        if error is None:
            self.data = data
            self.save_successes += 1
            return True
        return False


__all__ = [
    "JUMP_LEARNING_VERSION", "JUMP_LEARNING_KIND", "JumpArm", "JumpArmLearner", "JumpLearningData",
    "JumpLearningStore", "jump_arm_candidates", "map_jump_fingerprint", "jump_profile_path",
    "normalize_jump_state", "load_document", "save_document",
]
