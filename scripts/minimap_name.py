# -*- coding: utf-8 -*-
"""小地图地图名 OCR（只读画面左上角小地图标题区）；record_map / main 共用同一识别与文件名规范化。

RapidOCR 使用已安装的 onnxruntime（DirectML 构建自带的 CPUExecutionProvider），不引入/覆盖 onnxruntime。
在小地图面板(x<170,y<74)里：顶部“小地图/大地图”按钮被 y>=24 排除；剩下“地区名”和“地图名”两行，
取最下面一行（多框同行按 x 拼接、去空白），即 <map_name>。例如 assets/full.png -> 彩虹村东郊平原。
"""

from __future__ import annotations

import re
import unicodedata

_BAD_FILENAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def sanitize_map_name(name: str | None) -> str | None:
    if not name:
        return None
    s = unicodedata.normalize("NFKC", str(name))
    s = re.sub(r"\s+", "", s)                  # OCR 常在中文/数字间插空格
    # 游戏像素字体常把地图名末尾数字 1 识别成 !；统一纠正后 射手训练场! -> 射手训练场1
    s = re.sub(r"[!！]+$", "1", s)
    s = _BAD_FILENAME.sub("", s).strip("._")
    return s or None


class MinimapNameReader:
    def __init__(self, *, min_score: float = 0.45) -> None:
        self.min_score = float(min_score)
        self._engine = None
        self.error: str | None = None
        self.last_error: str | None = None

    def _ensure_engine(self) -> bool:
        if self._engine is not None:
            return True
        if self.error is not None:
            return False
        try:
            from rapidocr_onnxruntime import RapidOCR
            self._engine = RapidOCR()
            return True
        except Exception as exc:  # pragma: no cover - 依赖缺失时
            self.error = f"{type(exc).__name__}: {exc}"
            return False

    def read(self, frame_bgr) -> str | None:
        """返回规范化地图名；本帧 OCR 失败/无有效文字返回 None（由调用方决定重试）。"""
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) < 2 or not self._ensure_engine():
            return None
        try:
            h, w = frame_bgr.shape[:2]
            crop = frame_bgr[0:min(74, h), 0:min(170, w)]
            if hasattr(crop, "copy"):
                crop = crop.copy()
            # 清空按钮栏（y<24）避免“小地图/大地图”干扰；保留地区名+地图名两行
            crop[0:min(24, crop.shape[0]), :] = 0
            result, _elapse = self._engine(crop)
            rows: list[dict] = []
            for item in result or []:
                try:
                    box, text, score = item[0], str(item[1]), float(item[2])
                    xs = [float(p[0]) for p in box]
                    ys = [float(p[1]) for p in box]
                except Exception:
                    continue
                if score < self.min_score:
                    continue
                clean = sanitize_map_name(text)
                if not clean:
                    continue
                top, bottom, left, right = min(ys), max(ys), min(xs), max(xs)
                if bottom <= 24 or top >= 70 or bottom - top < 3:
                    continue
                cy = (top + bottom) / 2.0
                placed = False
                for row in rows:
                    if abs(cy - row["cy"]) <= max(5.0, 0.55 * max(bottom - top, row["h"])):
                        row["items"].append((left, clean))
                        row["cy"] = (row["cy"] * row["n"] + cy) / (row["n"] + 1)
                        row["n"] += 1
                        row["h"] = max(row["h"], bottom - top)
                        placed = True
                        break
                if not placed:
                    rows.append({"cy": cy, "h": bottom - top, "n": 1, "items": [(left, clean)]})
            if not rows:
                return None
            bottom_row = max(rows, key=lambda r: r["cy"])
            text = "".join(t for _x, t in sorted(bottom_row["items"], key=lambda it: it[0]))
            self.last_error = None
            return sanitize_map_name(text)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None


def resolve_existing_map(maps_dir, name: str):
    """按OCR地图名找 data/maps/<name>.json；若OCR漏了尾数字等，且仅有一个前缀匹配文件则使用它。"""
    from pathlib import Path
    d = Path(maps_dir)
    clean = sanitize_map_name(name)
    if not clean:
        return None, None
    exact = d / f"{clean}.json"
    if exact.is_file():
        return clean, exact
    cands = []
    for p in d.glob("*.json"):
        stem = p.stem
        if stem.startswith(clean) or clean.startswith(stem):
            cands.append((abs(len(stem) - len(clean)), stem, p))
    if len(cands) == 1:
        _diff, stem, path = cands[0]
        return stem, path
    return clean, exact
