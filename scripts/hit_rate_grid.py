# -*- coding: utf-8 -*-
"""hit_rate_grid.py —— 无 ID 的二维分桶技能命中率学习器（纯逻辑 + 每技能独立 JSON/JPG/HTML 档案）。

口径（用户 2026-12-24 确认，2026-12-25 解耦为每技能档案）：
  * 每个 HitRateGrid 实例只代表一个技能的一份档案，数据由 skill_bindings 定位到 data/skills/<技能名>.json；
    同目录同名 <技能名>.jpg 是该技能范围预览。模块不再拥有全局 data/hit_rate_grid.json 路径。
  * 以玩家脚底为原点，dx = 目标脚底 x - 玩家脚底 x（水平对称取 |dx|），dy = 目标脚底 y - 玩家脚底 y（上下不共享）。
  * 只记录每次当前技能键真实按下的一个样本：被选目标所在格子 attempts += 1；按后目标附近出现新血条，或按前已有清晰血条
    而其可见绿色填充长度缩短（>= SamplingConfig.bar_shrink_min_px）时 hits += 1。不存 MISS 字段，失败数 = attempts - hits。
  * save() 先原子写该技能的 .json，JSON 成功后立即把同一份快照渲染为同目录同名 .jpg 技能范围预览与 .html 中文热力图报告（都原子替换，两者互不阻断）。
  * 每格命中率先验为 Beta(alpha0, beta0)（默认均匀 Beta(1,1)），后验 Beta(alpha0+hits, beta0+attempts-hits)。
  * 打分用「后验均值 + 不确定性奖励（UCB 近似）」：mean + kappa * sqrt(mean*(1-mean)/(alpha0+beta0+n+1))。
    n 越大奖励越小；没有样本时仍有乐观探索值，因此不需要单独的 probe/explore 动作。
  * attempts >= reliable_min_attempts（未标定起点默认 8，可在配置里调 5~10）标记为可靠格；
    可靠且后验均值低于攻击门槛的格子才视为“可靠坏格”并停止尝试，达到可靠门槛前继续学习。
  * has_reliable_positive：任一格达到可靠样本数且均值不低于攻击门槛，即确认技能已有“可靠好格”；
    此时技能不再按新技能把未知格探索限制在冷启动240px，而允许在完整二维攻击包络内继续试探。

本模块不抓屏、不加载模型、不发键、不包含任何 track_id 或逐目标归因。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile
from typing import Any

GRID_VERSION = 1


@dataclass(frozen=True)
class HitRateConfig:
    """二维分桶参数。除特别说明外均为未标定起步默认值，可按实机日志只调这里。"""
    cell_width_px: float = 20.0
    cell_height_px: float = 20.0
    alpha0: float = 1.0
    beta0: float = 1.0
    ucb_weight: float = 0.5
    reliable_min_attempts: int = 8              # 用户口径 5~10 次有效测试，先取中值 8
    persist_path: Path | None = None            # None=纯内存；生产由 skill_bindings.skill_paths() 显式给每技能路径

    def __post_init__(self) -> None:
        for name in ("cell_width_px", "cell_height_px", "alpha0", "beta0"):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"HitRateConfig.{name} 必须是正有限数，实际 {v!r}")
        w = float(self.ucb_weight)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError("HitRateConfig.ucb_weight 必须是非负有限数")
        if isinstance(self.reliable_min_attempts, bool) or not isinstance(self.reliable_min_attempts, int) or self.reliable_min_attempts < 1:
            raise ValueError("HitRateConfig.reliable_min_attempts 必须是 >=1 的整数")
        if self.persist_path is not None:
            object.__setattr__(self, "persist_path", Path(self.persist_path))


@dataclass(frozen=True)
class GridCell:
    ix: int
    iy: int
    hits: int = 0
    attempts: int = 0

    @property
    def failures(self) -> int:
        return int(self.attempts) - int(self.hits)


@dataclass(frozen=True)
class CellEstimate:
    ix: int
    iy: int
    hits: int
    attempts: int
    failures: int
    mean: float            # Beta 后验均值
    ucb: float             # 后验均值 + 不确定性奖励
    reliable: bool         # attempts >= reliable_min_attempts


def bucket_of(dx_px: float, dy_px: float, cfg: HitRateConfig | None = None) -> tuple[int, int]:
    """相对脚底坐标 -> (ix, iy)。横向 |dx| 左右共享；纵向有符号 dy 上下不共享。"""
    c = cfg or HitRateConfig()
    dx, dy = float(dx_px), float(dy_px)
    if not (math.isfinite(dx) and math.isfinite(dy)):
        raise ValueError("分桶坐标必须是有限数")
    ix = int(math.floor(abs(dx) / float(c.cell_width_px) + 1e-9))
    iy = int(math.floor(dy / float(c.cell_height_px) + 1e-9))
    return ix, iy


def _paired_preview_path(json_path: Path) -> Path:
    """同名预览路径；按文件名后缀整体替换，避免技能名内带点时 with_suffix 截断错名。"""
    path = Path(json_path)
    name = path.name
    stem = name[:-5] if name.lower().endswith(".json") else path.stem
    return path.with_name(stem + ".jpg")


def _paired_report_path(json_path: Path) -> Path:
    """同名单文件 HTML 报告路径；规则与预览一致，保留技能名中的点。"""
    path = Path(json_path)
    name = path.name
    stem = name[:-5] if name.lower().endswith(".json") else path.stem
    return path.with_name(stem + ".html")


class HitRateGrid:
    """每格只存 (hits, attempts) 的 Beta-Binomial 统计表。"""

    def __init__(self, cfg: HitRateConfig | None = None, *, load: bool = True, skill_name: str | None = None) -> None:
        self.cfg = cfg or HitRateConfig()
        if skill_name is not None and (not isinstance(skill_name, str) or not skill_name.strip()):
            raise ValueError("skill_name 必须是非空字符串或 None")
        self.skill_name = skill_name
        self._cells: dict[tuple[int, int], list[int]] = {}
        self.last_save_error: str | None = None
        self.load_warnings: list[str] = []
        if load and self.cfg.persist_path is not None:
            self._load(self.cfg.persist_path)

    # ------------------------------------------------------------------ 统计更新
    def record(self, dx_px: float, dy_px: float, *, hit: bool) -> CellEstimate:
        ix, iy = bucket_of(dx_px, dy_px, self.cfg)
        return self.record_cell(ix, iy, hit=hit)

    def record_cell(self, ix: int, iy: int, *, hit: bool) -> CellEstimate:
        key = (int(ix), int(iy))
        cell = self._cells.setdefault(key, [0, 0])
        cell[1] += 1
        if hit:
            cell[0] += 1
        return self.estimate_cell(key[0], key[1])

    # ------------------------------------------------------------------ 查询
    def estimate_cell(self, ix: int, iy: int) -> CellEstimate:
        c = self.cfg
        key = (int(ix), int(iy))
        hits, attempts = self._cells.get(key, (0, 0))
        a = float(c.alpha0) + float(hits)
        b = float(c.beta0) + float(attempts - hits)
        mean = a / (a + b)
        uncertainty = math.sqrt(max(0.0, mean * (1.0 - mean)) / (a + b + 1.0))
        ucb = mean + float(c.ucb_weight) * uncertainty
        return CellEstimate(key[0], key[1], int(hits), int(attempts), int(attempts - hits),
                            mean, ucb, bool(int(attempts) >= int(c.reliable_min_attempts)))

    def estimate(self, dx_px: float, dy_px: float) -> CellEstimate:
        ix, iy = bucket_of(dx_px, dy_px, self.cfg)
        return self.estimate_cell(ix, iy)

    def has_reliable_positive(self, min_mean: float = 0.5) -> bool:
        """技能是否已有“可靠好格”：任一个格 attempts>=reliable_min_attempts 且后验均值>=min_mean。

        仅用于决定是否仍是新技能：新技能未知格只在冷启动半径内试探；一旦有可靠命中证据，
        未知格可按完整二维攻击包络做有界探索，从而有机会学到更远/更高的有效范围。
        """
        threshold = float(min_mean)
        if not math.isfinite(threshold):
            return False
        for hits, attempts in self._cells.values():
            if int(attempts) < int(self.cfg.reliable_min_attempts):
                continue
            a = float(self.cfg.alpha0) + float(hits)
            b = float(self.cfg.beta0) + float(int(attempts) - int(hits))
            if a / (a + b) + 1e-9 >= threshold:
                return True
        return False

    def cell(self, ix: int, iy: int) -> GridCell:
        key = (int(ix), int(iy))
        hits, attempts = self._cells.get(key, (0, 0))
        return GridCell(key[0], key[1], int(hits), int(attempts))

    def cells(self) -> tuple[GridCell, ...]:
        return tuple(self.cell(ix, iy) for ix, iy in sorted(self._cells))

    @property
    def total_attempts(self) -> int:
        return sum(int(v[1]) for v in self._cells.values())

    @property
    def total_hits(self) -> int:
        return sum(int(v[0]) for v in self._cells.values())

    # ------------------------------------------------------------------ 持久化
    def to_document(self) -> dict[str, Any]:
        c = self.cfg
        doc = {
            "version": GRID_VERSION,
            "params": {"cell_width_px": float(c.cell_width_px), "cell_height_px": float(c.cell_height_px),
                       "alpha0": float(c.alpha0), "beta0": float(c.beta0), "ucb_weight": float(c.ucb_weight),
                       "reliable_min_attempts": int(c.reliable_min_attempts)},
            "cells": [{"ix": ix, "iy": iy, "hits": int(v[0]), "attempts": int(v[1])}
                      for (ix, iy), v in sorted(self._cells.items())],
        }
        if self.skill_name is not None:
            doc["skill"] = self.skill_name
        return doc

    def _load(self, path: Path) -> None:
        try:
            if not path.is_file():
                return
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("version") != GRID_VERSION:
                self.load_warnings.append(f"忽略不兼容的命中率网格文件：{path}")
                return
            owner = raw.get("skill")
            if self.skill_name is not None and owner is not None and str(owner) != self.skill_name:
                self.load_warnings.append(f"技能档案归属不符（文件 skill={owner!r}，期望 {self.skill_name!r}），忽略旧表：{path}")
                return
            params = raw.get("params", {})
            # 格子尺寸是分桶语义的一部分：与当前配置不一致的旧表无法直接合并，忽略并提示重新积累。
            if (abs(float(params.get("cell_width_px", -1)) - float(self.cfg.cell_width_px)) > 1e-9
                    or abs(float(params.get("cell_height_px", -1)) - float(self.cfg.cell_height_px)) > 1e-9):
                self.load_warnings.append(f"命中率网格格子尺寸与当前配置不一致，忽略旧表：{path}")
                return
            for item in raw.get("cells", ()):
                ix, iy = int(item["ix"]), int(item["iy"])
                hits, attempts = int(item["hits"]), int(item["attempts"])
                if ix < 0 or hits < 0 or attempts < hits:
                    continue
                self._cells[(ix, iy)] = [hits, attempts]
        except Exception as exc:  # 损坏文件不影响启动，只保留警告
            self.load_warnings.append(f"读取命中率网格失败（{type(exc).__name__}: {exc}）：{path}")

    @property
    def preview_path(self) -> Path | None:
        """与持久化 JSON 同目录同名的技能范围预览 JPG 路径；不落盘。"""
        return None if self.cfg.persist_path is None else _paired_preview_path(self.cfg.persist_path)

    @property
    def report_path(self) -> Path | None:
        """与持久化 JSON 同目录同名的中文热力图 HTML 报告路径；不落盘。"""
        return None if self.cfg.persist_path is None else _paired_report_path(self.cfg.persist_path)

    def save(self) -> bool:
        """原子写本技能的 .json；成功后用同一份快照刷新同名 .jpg 预览和 .html 中文热力图报告。

        返回 True 表示 JSON、JPG、HTML 都成功。JSON 写成功后即使 JPG 或 HTML 生成失败也保留新 JSON，
        另一份派生文件仍独立尝试生成；last_save_error 记录失败项并返回 False。
        仅内存模式 persist_path=None 不写任何文件，直接返回 True。
        """
        path = self.cfg.persist_path
        if path is None:
            return True
        doc = self.to_document()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True)
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False,
                                             prefix=path.name + ".", suffix=".tmp") as fh:
                fh.write(payload)
                fh.flush()
                tmp = Path(fh.name)
            tmp.replace(path)
        except Exception as exc:
            self.last_save_error = f"JSON: {type(exc).__name__}: {exc}"
            return False
        # 预览/报告与 JSON 同源（同一份 to_document 快照），JSON 每次成功落盘后都刷新；两者各自原子替换、互不阻断。
        errors: list[str] = []
        preview = _paired_preview_path(path)
        try:
            from hit_rate_preview import render_hit_rate_preview
            render_hit_rate_preview(doc, preview)
        except Exception as exc:
            errors.append(f"JPG 预览生成失败（{type(exc).__name__}: {exc}）：{preview}")
        report = _paired_report_path(path)
        try:
            from hit_rate_report import render_hit_report_html, write_hit_report
            report_html = render_hit_report_html(doc)
            write_hit_report(path, doc, html=report_html)
        except Exception as exc:
            errors.append(f"HTML 热力图报告生成失败（{type(exc).__name__}: {exc}）：{report}")
        if errors:
            self.last_save_error = "；".join(errors)
            return False
        self.last_save_error = None
        return True
