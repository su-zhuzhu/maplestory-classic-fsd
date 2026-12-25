# -*- coding: utf-8 -*-
"""hit_rate_preview.py —— 把一个技能的命中率档案 JSON 画成离线技能范围热力图（同名 JPG）。

纯只读渲染：不抓屏、不改网格、不发键。由 HitRateGrid.save() 在 JSON 原子写盘成功后调用，也可对 data/skills/<技能名>.json 重画。
图表口径：
  * 横轴 ix = floor(|dx| / cell_width)，左右对称共享；显示每格中心对应的 |dx| 像素；
  * 纵轴 iy = floor(dy / cell_height)，上下独立；dy 负 = 目标脚底在玩家脚底上方，按屏幕坐标方向排布；
  * 颜色 = Beta 后验命中率均值 (alpha0+hits)/(alpha0+beta0+attempts)，0%=低命中(红) ↔ 50%(中性灰) ↔ 100%(高命中蓝)；
  * 格内文字 = 原始 hits/attempts（有效测试次数）；无样本格留空，不把未知先验 0.5 当作实测 50%；
  * 达到 reliable_min_attempts 的格加粗深色内框，提示该格统计已可靠。
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile

# 浅色静态图（参考 dataviz light 表面/墨色/蓝红发散对；中性灰为 0.5，非分类色板）。
PAGE = "#f9f9f9"
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
COLOR_LOW = "#ec4647"      # 低命中端：红
COLOR_MID = "#efefef"      # 50% 中性灰
COLOR_HIGH = "#257de0"     # 高命中端：蓝
DPI = 140
JPEG_QUALITY = 92


def _font_family():
    """优先使用系统微软雅黑/等线/黑体，避免中文标题与刻度出现缺字方框；无中文字体时退回 DejaVu Sans。"""
    from matplotlib import font_manager
    candidates = [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "msyh.ttc",
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "Deng.ttf",
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "simhei.ttf",
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    ]
    for path in candidates:
        try:
            if path.is_file():
                font_manager.fontManager.addfont(str(path))
                return font_manager.FontProperties(fname=str(path)).get_name()
        except Exception:
            continue
    return "DejaVu Sans"


def _fmt_px(value: float) -> str:
    value = float(value)
    return f"{int(round(value))}" if abs(value - round(value)) < 1e-6 else f"{value:g}"


def _text_color(rgba) -> str:
    """按填充实际亮度选深/浅文字，保证每个格子的 hits/attempts 可读。"""
    r, g, b = (float(v) for v in rgba[:3])

    def linear(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    lum = 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
    return INK if lum > 0.36 else "#ffffff"


def render_hit_rate_preview(document: dict, out_path: str | Path, *, dpi: int = DPI) -> Path:
    """把 to_document() 的网格文档渲染为 JPG（原子替换）；返回输出路径。纯函数，不改 document/网格对象。"""
    import numpy as np
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    raw = document if isinstance(document, dict) else {}
    params = raw.get("params") or {}
    cw = float(params.get("cell_width_px", 20.0))
    ch = float(params.get("cell_height_px", 20.0))
    alpha0 = float(params.get("alpha0", 1.0))
    beta0 = float(params.get("beta0", 1.0))
    reliable_min = int(params.get("reliable_min_attempts", 8))
    if not all(math.isfinite(v) and v > 0.0 for v in (cw, ch, alpha0, beta0)):
        raise ValueError("hit_rate 网格参数非正/非有限，无法绘图")
    cells = []
    for item in raw.get("cells") or ():
        try:
            ix, iy, hits, attempts = int(item["ix"]), int(item["iy"]), int(item["hits"]), int(item["attempts"])
        except (KeyError, TypeError, ValueError):
            continue
        if ix < 0 or attempts <= 0 or hits < 0 or hits > attempts:
            continue
        cells.append((ix, iy, hits, attempts))

    skill_name = raw.get("skill")
    skill_label = str(skill_name).strip() if isinstance(skill_name, str) and skill_name.strip() else ""
    obs = [(ix, iy, hits, attempts) for ix, iy, hits, attempts in cells if attempts > 0]
    max_ix_obs = max((c[0] for c in obs), default=3)
    min_iy_obs = min((c[1] for c in obs), default=-1)
    max_iy_obs = max((c[1] for c in obs), default=1)
    # 永远显示 ix=0 列和 dy≈0 的上下两侧，并在已观测范围外留一格空白边距。
    ncols = max(3, int(max_ix_obs)) + 1 + 1
    iy_min = int(min(min_iy_obs, -1)) - 1
    iy_max = int(max(max_iy_obs, 0)) + 1
    nrows = iy_max - iy_min + 1

    values = np.full((nrows, ncols), np.nan, dtype=np.float32)
    meta = {}
    total_hits = sum(c[2] for c in obs)
    total_attempts = sum(c[3] for c in obs)
    reliable_count = 0
    for ix, iy, hits, attempts in obs:
        mean = (alpha0 + hits) / (alpha0 + beta0 + attempts)
        values[iy - iy_min, ix] = mean
        meta[(ix, iy)] = (hits, attempts, mean)
        if attempts >= reliable_min:
            reliable_count += 1

    cmap = LinearSegmentedColormap.from_list("hit_rate_diverging", [COLOR_LOW, COLOR_MID, COLOR_HIGH]).with_extremes(
        bad=SURFACE, under=COLOR_LOW, over=COLOR_HIGH)
    norm = TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0)
    masked = np.ma.masked_invalid(values)

    fig_w = max(10.8, 5.1 + ncols * 0.56)
    fig_h = max(6.5, 3.65 + nrows * 0.36)
    family = _font_family()
    with matplotlib.rc_context({
        "font.family": "sans-serif", "font.sans-serif": [family, "DejaVu Sans"],
        "axes.unicode_minus": False, "text.color": INK, "axes.labelcolor": INK_SECONDARY,
        "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
    }):
        fig = Figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=PAGE)
        FigureCanvasAgg(fig)
        ax_left, ax_bottom = 0.085, 0.175
        ax_w, ax_h = 0.755, 0.645
        ax = fig.add_axes([ax_left, ax_bottom, ax_w, ax_h])
        ax.set_facecolor(SURFACE)
        cax = fig.add_axes([0.865, ax_bottom + ax_h * 0.07, 0.024, ax_h * 0.86])

        im = ax.imshow(masked, cmap=cmap, norm=norm, interpolation="nearest", aspect="auto", origin="upper", zorder=1)
        ax.set_xlim(-0.5, ncols - 0.5)
        ax.set_ylim(nrows - 0.5, -0.5)

        # 细网格：每个桶一格；观测格按后验均值填色，空格保持白底且无数字。
        ax.set_xticks(np.arange(-0.5, ncols, 1.0), minor=True)
        ax.set_yticks(np.arange(-0.5, nrows, 1.0), minor=True)
        ax.grid(which="minor", color=GRID, linewidth=1.0, zorder=2)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(which="major", length=0, pad=7, labelsize=10.5)
        for spine in ax.spines.values():
            spine.set_color(AXIS)
            spine.set_linewidth(1.0)

        # dy=0 分界线：上方 dy<0，下方 dy≥0；用细墨线而非颜色，避免与命中率配色混淆。
        zero_boundary_y = (0 - iy_min) - 0.5
        if -0.5 <= zero_boundary_y <= nrows - 0.5:
            ax.axhline(zero_boundary_y, color=INK, linewidth=1.2, alpha=0.48, zorder=3)

        # 物理偏移刻度：显示格子代表的中心偏移（ix 区间 [ix*w,(ix+1)*w)，iy 同理）。
        ax.set_xticks(np.arange(ncols))
        ax.set_xticklabels([_fmt_px((ix + 0.5) * cw) for ix in range(ncols)], fontsize=10.5)
        ax.set_yticks(np.arange(nrows))
        ax.set_yticklabels([_fmt_px((iy_min + r + 0.5) * ch) for r in range(nrows)], fontsize=10.5)
        ax.set_xlabel(f"水平距离 |dx|（px，格宽 {_fmt_px(cw)}px；左右对称共用）", fontsize=11.5, labelpad=9)
        ax.set_ylabel(f"垂直偏移 dy（px，格高 {_fmt_px(ch)}px）\n负 = 目标在玩家上方 ↑　↓ 正 = 在下方", fontsize=11.5, labelpad=9, linespacing=1.55)

        # 格内标注原始 hits/attempts；文字用墨色/白色，不随系列色着色。
        for (ix, iy), (hits, attempts, mean) in sorted(meta.items()):
            row = iy - iy_min
            rgba = cmap(norm(mean))
            ax.text(ix, row, f"{hits}/{attempts}", ha="center", va="center", fontsize=11.5,
                    fontweight="bold", color=_text_color(rgba), zorder=5)
            if attempts >= reliable_min:
                ax.add_patch(Rectangle((ix - 0.47, row - 0.45), 0.94, 0.90, fill=False, edgecolor=INK,
                                       linewidth=2.4, zorder=6))

        cbar = fig.colorbar(im, cax=cax, orientation="vertical")
        cbar.outline.set_edgecolor(AXIS)
        cbar.outline.set_linewidth(0.8)
        cbar.ax.tick_params(length=0, labelsize=10, colors=INK_SECONDARY, pad=6)
        cbar.ax.yaxis.set_major_locator(MultipleLocator(0.25))
        cbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        cbar.set_label("后验命中率均值（低 红 ← 灰 → 蓝 高）", color=INK_SECONDARY, fontsize=11, labelpad=12)

        # 标题与结论性统计放左上；注释放底部，静态图用直接标注代替悬停。
        title = f"{skill_label} · 技能命中率范围预览" if skill_label else "技能命中率范围预览"
        fig.text(0.05, 0.952, title, color=INK, fontsize=22, fontweight="bold", ha="left", va="center")
        reliable_txt = f"{reliable_count} 格可靠（尝试 ≥ {reliable_min}）" if obs else f"暂无样本（有效尝试 ≥ {reliable_min} 记为可靠）"
        fig.text(0.05, 0.91,
                 f"已观测 {len(obs)} 格　·　有效尝试 {total_attempts}　·　命中 {total_hits} / 未命中 {total_attempts - total_hits}　·　{reliable_txt}",
                 color=INK_SECONDARY, fontsize=11.5, ha="left", va="center")
        fig.text(0.05, 0.078,
                 "格内数字 = hits / attempts（原始命中次数 / 有效测试次数），空白格 = 尚无样本；底色 = Beta 后验命中率均值（不是原始命中率）。",
                 color=INK_SECONDARY, fontsize=10.5, ha="left", va="center")
        footer2 = (f"横轴 ix = floor(|dx| / {_fmt_px(cw)}px)，左右两侧共用同一列；纵轴 iy = floor(dy / {_fmt_px(ch)}px)，上下独立。"
                   + (f"　粗深框 = 统计可靠格（attempts ≥ {reliable_min}）。" if obs else ""))
        fig.text(0.05, 0.043, footer2, color=INK_SECONDARY, fontsize=10.5, ha="left", va="center")

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile("wb", dir=str(out.parent), delete=False,
                                             prefix=out.name + ".", suffix=".tmp.jpg") as fh:
                tmp_path = Path(fh.name)
            fig.savefig(tmp_path, format="jpg", dpi=dpi, facecolor=fig.get_facecolor(),
                        pil_kwargs={"quality": int(JPEG_QUALITY), "optimize": True})
            os.replace(tmp_path, out)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return out


def _sibling_jpg(src: Path) -> Path:
    stem = src.name[:-5] if src.name.lower().endswith(".json") else src.stem
    return src.with_name(stem + ".jpg")


def render_hit_rate_preview_file(json_path: str | Path, jpg_path: str | Path | None = None) -> Path:
    """离线对一个技能的已有档案 JSON 重画 JPG（默认同目录同名 .jpg），不修改/不创建 JSON。"""
    src = Path(json_path)
    doc = json.loads(src.read_text(encoding="utf-8"))
    out = Path(jpg_path) if jpg_path is not None else _sibling_jpg(src)
    return render_hit_rate_preview(doc, out)


def _resolve_cli_target(target: str | None) -> Path:
    root = Path(__file__).resolve().parent.parent
    scripts = root / "scripts"
    for p in (root, scripts):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import config as root_cfg
    from skill_bindings import active_skill_binding, load_skill_bindings, skill_paths
    if target is None:
        skill = active_skill_binding(load_skill_bindings()).skill
        return skill_paths(skill, root_cfg.SKILLS_DIR, preview=False)
    path = Path(target)
    if target.lower().endswith(".json") or path.is_file():
        return path
    return skill_paths(target, root_cfg.SKILLS_DIR, preview=False)


if __name__ == "__main__":  # pragma: no cover - 手工离线重画入口
    import argparse
    parser = argparse.ArgumentParser(description="把某技能的 data/skills/<技能名>.json 重画为同名 JPG 预览（只读 JSON）")
    parser.add_argument("target", nargs="?", default=None, help="技能名或显式 JSON 路径；省略=当前生效绑定技能")
    parser.add_argument("--out", default=None, help="JPG 输出路径（默认与 JSON 同目录同名 .jpg）")
    ns = parser.parse_args()
    print(render_hit_rate_preview_file(_resolve_cli_target(ns.target), ns.out))
