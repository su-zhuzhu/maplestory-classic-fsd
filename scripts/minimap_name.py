# -*- coding: utf-8 -*-
"""小地图地图名 OCR（只读画面左上角小地图标题区）；record_map / main 共用同一识别与文件名规范化。

RapidOCR 使用已安装的 onnxruntime（DirectML 构建自带的 CPUExecutionProvider），不引入/覆盖 onnxruntime。
在小地图面板(x<220,y<74)里：顶部“小地图/大地图”按钮被 y>=24 排除；剩下“地区名”和“地图名”两行，
取最下面一行（多框同行按 x 拼接、去空白），即 <map_name>。例如 assets/full.png -> 彩虹村东郊平原。

罗马数字后缀（2026-12-27 修复）：
  * OCR 识别模型经常把末尾的 Ⅰ/Ⅱ/Ⅲ 漏掉或认成 I/1/川（如 `东部岩山 Ⅱ` 只返回 `东部岩山`）；
  * 统一规范化末尾罗马数字为 Unicode Ⅰ..Ⅻ：`东部岩山 Ⅱ` / `东部岩山II` / `东部岩山II` -> `东部岩山Ⅱ`；
  * RapidOCR 用 return_word_box=True 返回逐字符框，若检测行右边界超出最后一个已识别字符（尾部有未识别字形残留），
    才对标题行多尺度/灰度/Otsu/锐化 rec-only 集成投票恢复罗马数字；普通无后缀地图不增加额外识别开销。
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

_BAD_FILENAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_TITLE_CROP_W = 220
_ROMAN_UNICODE = {1: "Ⅰ", 2: "Ⅱ", 3: "Ⅲ", 4: "Ⅳ", 5: "Ⅴ", 6: "Ⅵ", 7: "Ⅶ", 8: "Ⅷ", 9: "Ⅸ", 10: "Ⅹ", 11: "Ⅺ", 12: "Ⅻ"}
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10}


def _roman_to_int(s: str) -> int | None:
    if not s or any(ch not in _ROMAN_VALUES for ch in s):
        return None
    total = 0
    prev = 0
    for ch in reversed(s):
        v = _ROMAN_VALUES[ch]
        total += -v if v < prev else v
        prev = max(prev, v)
    return total if total > 0 else None


def _int_to_roman(n: int) -> str:
    vals = ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"))
    out = []
    for v, sym in vals:
        while n >= v:
            out.append(sym)
            n -= v
    return "".join(out)


def _format_roman(n: int) -> str:
    return _ROMAN_UNICODE.get(n, _int_to_roman(n))


def strip_roman_suffix(name: str | None) -> str | None:
    """去掉标题末尾合法罗马数字（1..XII），返回基础地名规范形式。"""
    if not name:
        return None
    s = unicodedata.normalize("NFKC", str(name))
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[!！]+$", "1", s)
    s = _BAD_FILENAME.sub("", s).strip("._")
    m = re.match(r"^(.*?)([IVXivx]+)$", s)
    if m and m.group(1):
        val = _roman_to_int(m.group(2).upper())
        if val is not None and 1 <= val <= 12 and _int_to_roman(val) == m.group(2).upper():
            return m.group(1)
    return s or None


def sanitize_map_name(name: str | None) -> str | None:
    if not name:
        return None
    s = unicodedata.normalize("NFKC", str(name))
    s = re.sub(r"\s+", "", s)                  # OCR 常在中文/数字间插空格
    # 游戏像素字体常把地图名末尾数字 1 识别成 !；统一纠正后 射手训练场! -> 射手训练场1
    s = re.sub(r"[!！]+$", "1", s)
    s = _BAD_FILENAME.sub("", s).strip("._")
    if not s:
        return None
    # 罗马数字：NFKC 会把 Ⅱ 变成 II；统一回规范 Unicode 罗马数字符号（Ⅰ..Ⅻ）
    m = re.match(r"^(.*?)([IVXivx]+)$", s)
    if m and m.group(1):
        val = _roman_to_int(m.group(2).upper())
        if val is not None and 1 <= val <= 12 and _int_to_roman(val) == m.group(2).upper():
            return m.group(1) + _format_roman(val)
    return s


def _norm_ocr_text(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text)))


def _suffix_from_candidate(text: str, base_plain: str) -> str | None:
    """从 OCR 候选文本中提取 base 之后的罗马数字后缀（兼容 I/l/1/|/丨/川 等识别混淆）。"""
    t = _norm_ocr_text(text)
    b = _norm_ocr_text(base_plain)
    if not b or not t.startswith(b):
        return None
    rem = t[len(b):].strip()
    if not rem:
        return None
    if rem == "川":
        rem = "III"
    rem = rem.upper()
    rem = rem.translate(str.maketrans({"丨": "I", "│": "I", "|": "I", "L": "I", "1": "I", "！": "I", "!": "I"}))
    m = re.match(r"^[IVX]+", rem)
    if not m:
        return None
    token = m.group(0)
    val = _roman_to_int(token)
    if val is None or not (1 <= val <= 12):
        return None
    return _format_roman(val)


class MinimapNameReader:
    def __init__(self, *, min_score: float = 0.45, crop_width: int = _TITLE_CROP_W) -> None:
        self.min_score = float(min_score)
        self.crop_width = int(crop_width)
        self._engine = None
        self.error: str | None = None
        self.last_error: str | None = None
        self.last_diagnostics: dict[str, Any] = {}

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

    def _recover_roman_suffix(self, crop, *, base_candidates: list[str], y0: int, y1: int, x0: int, x1: int) -> tuple[str | None, str | None, dict[str, Any]]:
        """对标题行做多预处理 rec-only 集成投票，恢复尾部被漏识别的罗马数字。返回 (base, suffix, diag)。"""
        import cv2
        diag: dict[str, Any] = {"attempts": []}
        h, w = crop.shape[:2]
        x0, x1 = max(0, int(x0)), min(w, int(x1))
        y0, y1 = max(0, int(y0)), min(h, int(y1))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None, None, diag
        line = crop[y0:y1, x0:x1]
        if line.size == 0:
            return None, None, diag
        variants: list[tuple[str, Any]] = []
        try:
            gray = cv2.cvtColor(line, cv2.COLOR_BGR2GRAY)
            _thr, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            bw3 = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
            inv3 = cv2.cvtColor(255 - bw, cv2.COLOR_GRAY2BGR)
            sharp = cv2.addWeighted(line, 2.0, cv2.GaussianBlur(line, (0, 0), 1.0), -1.0, 0)
            for scale in (1, 2, 3):
                variants.append((f"color_x{scale}", line if scale == 1 else cv2.resize(line, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)))
            for name, src in (("gray", gray3), ("otsu", bw3), ("otsu_inv", inv3), ("sharp", sharp)):
                for scale in (1, 2, 3):
                    im = src if scale == 1 else cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    variants.append((f"{name}_x{scale}", im))
        except Exception as exc:
            diag["preprocess_error"] = f"{type(exc).__name__}: {exc}"
            return None, None, diag
        votes: dict[tuple[str, str], float] = {}
        for name, im in variants:
            try:
                res, _ = self._engine(im, use_det=False, use_cls=False, use_rec=True)
            except Exception as exc:
                diag["attempts"].append({"variant": name, "error": f"{type(exc).__name__}: {exc}"})
                continue
            text = ""
            score = 0.0
            try:
                if res:
                    first = res[0]
                    text, score = str(first[0]), float(first[1])
            except Exception:
                continue
            hit: tuple[str, str] | None = None
            for base in sorted(set(base_candidates), key=len):       # 先尝试去掉混淆尾字形的短基础名
                suf = _suffix_from_candidate(text, base)
                if suf is not None:
                    hit = (base, suf)
                    break
            diag["attempts"].append({"variant": name, "text": text, "score": round(score, 4), "hit": hit})
            if hit is not None and score >= max(0.5, self.min_score):
                votes[hit] = votes.get(hit, 0.0) + score
        diag["votes"] = {f"{b}+{s}": round(v, 4) for (b, s), v in votes.items()}
        if not votes:
            return None, None, diag
        ordered = sorted(votes.items(), key=lambda kv: (-kv[1], -len(kv[0][1])))
        (base, suf), top_weight = ordered[0]
        # OCR 识别模型容易漏竖笔（把 Ⅱ 读成 Ⅰ）：若更长后缀票重达到最高票的一定比例，优先更长者
        for (b2, s2), w2 in ordered[1:]:
            if b2 == base and len(s2) > len(suf) and w2 >= 0.40 * top_weight:
                base, suf, top_weight = b2, s2, w2
                break
        diag["chosen"] = {"base": base, "suffix": suf}
        return base, suf, diag

    def read(self, frame_bgr) -> str | None:
        """返回规范化地图名；本帧 OCR 失败/无有效文字返回 None（由调用方决定重试）。"""
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) < 2 or not self._ensure_engine():
            return None
        self.last_diagnostics = {}
        try:
            h, w = frame_bgr.shape[:2]
            crop = frame_bgr[0:min(74, h), 0:min(self.crop_width, w)]
            if hasattr(crop, "copy"):
                crop = crop.copy()
            # 清空按钮栏（y<24）避免“小地图/大地图”干扰；保留地区名+地图名两行
            crop[0:min(24, crop.shape[0]), :] = 0
            try:
                result, _elapse = self._engine(crop, return_word_box=True)
            except TypeError:
                result, _elapse = self._engine(crop)
            rows: list[dict] = []
            for item in result or []:
                try:
                    box, text, score = item[0], str(item[1]), float(item[2])
                    char_boxes = item[3] if len(item) > 3 and isinstance(item[3], (list, tuple)) else None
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
                last_char_right = None
                if char_boxes:
                    try:
                        last_char_right = max(max(float(p[0]) for p in cb) for cb in char_boxes)
                    except Exception:
                        last_char_right = None
                it = {"left": left, "right": right, "top": top, "bottom": bottom, "text": text,
                      "clean": clean, "score": score, "last_char_right": last_char_right}
                cy = (top + bottom) / 2.0
                placed = False
                for row in rows:
                    if abs(cy - row["cy"]) <= max(5.0, 0.55 * max(bottom - top, row["h"])):
                        row["items"].append(it)
                        row["cy"] = (row["cy"] * row["n"] + cy) / (row["n"] + 1)
                        row["n"] += 1
                        row["h"] = max(row["h"], bottom - top)
                        placed = True
                        break
                if not placed:
                    rows.append({"cy": cy, "h": bottom - top, "n": 1, "items": [it]})
            if not rows:
                self.last_error = None
                return None
            bottom_row = max(rows, key=lambda r: r["cy"])
            items = sorted(bottom_row["items"], key=lambda it: it["left"])
            primary_raw = "".join(it["text"] for it in items)
            primary = sanitize_map_name(primary_raw)
            line_right = max(it["right"] for it in items)
            last_chars = [it["last_char_right"] for it in items if it["last_char_right"] is not None]
            last_char_end = max(last_chars) if last_chars else None
            trailing = None if last_char_end is None else float(line_right - last_char_end)
            diag: dict[str, Any] = {"primary_raw": primary_raw, "primary": primary, "line_right": round(line_right, 2),
                                    "last_char_end": None if last_char_end is None else round(last_char_end, 2),
                                    "trailing_px": None if trailing is None else round(trailing, 2)}
            final = primary
            primary_has_suffix = bool(primary) and strip_roman_suffix(primary) != primary
            # 尾部有残留字形（检测框右边界超出最后识别的字符），或 OCR 把罗马数字误并成“川”
            suspect_tail = bool(primary) and primary.endswith(("川", "丨", "│"))
            if primary and (not primary_has_suffix) and trailing is not None and (trailing >= 1.0 or suspect_tail):
                base_candidates: list[str] = []
                plain = strip_roman_suffix(primary)
                if plain and plain != primary:
                    base_candidates.append(plain)                # primary 已认出一部分罗马字符：去掉后再验
                for bad_tail in ("川", "丨", "│", "|"):
                    if primary.endswith(bad_tail) and len(primary) > len(bad_tail):
                        base_candidates.append(primary[:-len(bad_tail)])
                base_candidates.append(primary)
                base_candidates = [b for i, b in enumerate(dict.fromkeys(base_candidates)) if b]
                # 恢复时右侧多留 50px：OCR 检测框有时只框住已识别汉字，漏掉的罗马字形在其右侧外面
                y0 = int(min(it["top"] for it in items)) - 3
                y1 = int(max(it["bottom"] for it in items)) + 3
                x0 = int(min(it["left"] for it in items)) - 4
                x1 = min(int(crop.shape[1]), int(max(line_right, last_char_end or line_right)) + 50)
                base, suf, rdiag = self._recover_roman_suffix(crop, base_candidates=base_candidates, y0=y0, y1=y1, x0=x0, x1=x1)
                # 宽裁剪无票时再试仅检测框内的紧裁剪（个别字体/预处理下紧裁剪识别更稳）
                if suf is None:
                    tight_x1 = min(int(crop.shape[1]), int(max(line_right, last_char_end or line_right)) + 3)
                    b2, s2, r2 = self._recover_roman_suffix(crop, base_candidates=base_candidates, y0=y0, y1=y1, x0=int(min(it["left"] for it in items)) - 2, x1=tight_x1)
                    if s2 is not None:
                        base, suf, rdiag = b2, s2, r2
                        rdiag["fallback_tight_crop"] = True
                diag["base_candidates"] = base_candidates
                diag["roman_recovery"] = rdiag
                if base is not None and suf is not None:
                    final = base + suf
                diag["final"] = final
            self.last_diagnostics = diag
            self.last_error = None
            return sanitize_map_name(final)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None


def _roman_suffixed_map_candidates(maps_dir, base: str) -> list[tuple[str, Any]]:
    """地图库中与 base 同基础地名、且文件名带合法罗马数字后缀的已有地图。"""
    out: list[tuple[str, Any]] = []
    for p in sorted(maps_dir.glob("*.json"), key=lambda item: item.name):
        if not p.is_file():
            continue
        canonical = sanitize_map_name(p.stem)
        if not canonical:
            continue
        stem_base = strip_roman_suffix(canonical)
        if stem_base is not None and stem_base == base and stem_base != canonical:
            out.append((p.stem, p))
    return out


def resolve_existing_map(maps_dir, name: str):
    """按 OCR 地图名解析已有地图库，返回 ``(规范地图名, JSON路径)``。

    解析顺序：
      1. 无罗马后缀（普通地图/数字后缀）且精确命中：直接用原文件。
      2. 罗马后缀明确的 OCR 名（Ⅱ/Ⅲ/Ⅳ…）：库中有精确同名文件才用；不拿它去改配另一个后缀的
         已有地图，否则会把尚未录制的新地图误认成已有地图。
      3. 罗马后缀不可靠的 OCR 名——完全没有后缀，或只有单竖笔 Ⅰ（Ⅱ/Ⅲ 最易被识别成它）：
         以基础地名查地图库中所有**同基础地名且带罗马后缀**的已有地图。若恰好只有一个，使用该
         地图库的规范文件名，返回 ``(库中stem, 库中路径)``。
      4. 第3步若有多个同基础罗马后缀候选，保持不确定：返回 ``(sanitize后的OCR名, None)``，不猜测、
         不加载。特别地，单竖笔 Ⅰ 即使恰好有个同名文件，也不能压过其它罗马候选。
      5. 没有罗马候选时，保留原有的数字尾缀等唯一前缀匹配规则；无匹配返回原名对应的预期路径
         （该路径可能不存在，供调用方走“尚无地图 JSON”的临时平台退化）。
    """
    from pathlib import Path
    d = Path(maps_dir)
    clean = sanitize_map_name(name)
    if not clean:
        return None, None
    exact = d / f"{clean}.json"
    base = strip_roman_suffix(clean)
    has_roman = base is not None and base != clean
    if not has_roman:
        if exact.is_file():
            return clean, exact
        roman_cands = _roman_suffixed_map_candidates(d, clean)
        if len(roman_cands) == 1:
            return roman_cands[0]
        if len(roman_cands) > 1:
            # 只读出了基础地名，而库里有多个罗马后缀变体：不确定是哪一个，绝不任选。
            return clean, None
    else:
        suffix = clean[len(base):]
        if suffix != "Ⅰ":
            # 明确读到非单竖笔后缀：只接受精确同名；没有就按缺少该地图处理，不错误改配。
            return clean, exact
        roman_cands = _roman_suffixed_map_candidates(d, base)
        if len(roman_cands) == 1:
            return roman_cands[0]
        if len(roman_cands) > 1:
            # Ⅰ 可能是 Ⅱ/Ⅲ 的误读；多个候选（哪怕其中恰好有Ⅰ.json）都不能猜。
            return clean, None
        # 没有可用罗马候选时继续走下面的通用兜底。
    cands = []
    for p in d.glob("*.json"):
        stem = p.stem
        if stem.startswith(clean) or clean.startswith(stem):
            cands.append((abs(len(stem) - len(clean)), stem, p))
    if len(cands) == 1:
        _diff, stem, path = cands[0]
        return stem, path
    return clean, exact
