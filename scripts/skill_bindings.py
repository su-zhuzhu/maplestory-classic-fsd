# -*- coding: utf-8 -*-
"""skill_bindings.py —— 技能键盘绑定与每技能档案路径的纯逻辑层（不抓屏/不发键/不写文件）。

口径：
  * 根 config.SKILL_KEY_BINDINGS = [{"key": "a", "skill": "普通攻击", "ratio": 100}, ...]
  * ratio 为 0..100 整数使用比例，全部绑定之和必须为100；0=禁用，但条目仍须格式合法。
  * 键名/技能名各自唯一；技能与按键解耦：同一技能档案只由技能名决定，改键不改档案。
  * 当前单技能阶段 active_skill_binding() 取列表第一个 ratio>0 的绑定。
  * 每技能独立文件：data/skills/<技能名>.json，预览 data/skills/<技能名>.jpg。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import config as root_cfg


REQUIRED_FIELDS = frozenset({"key", "skill", "ratio"})
# 导航动作独占的键，技能绑定复用会让方向/上/下/跳跃键同时触发出招，故不允许。
RESERVED_BINDING_KEYS = frozenset({"left", "right", "up", "down", "space", "jump", "up arrow", "down arrow", "left arrow", "right arrow"})
_INVALID_FILENAME_CHARS = frozenset('/\\:*?"<>|')
_WINDOWS_RESERVED = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


@dataclass(frozen=True)
class SkillBinding:
    key: str
    skill: str
    ratio: int

    @property
    def enabled(self) -> bool:
        return int(self.ratio) > 0


def validate_skill_name(skill: object) -> str:
    """技能名同时是 data/skills 下的 Windows/UTF-8 文件名；返回原字符串或抛 ValueError。"""
    if not isinstance(skill, str) or not skill:
        raise ValueError("技能名必须是非空字符串")
    if skill != skill.strip() or skill.endswith((".", " ")):
        raise ValueError(f"技能名不得带首尾空白或以点/空格结尾：{skill!r}")
    if skill in (".", "..") or any(ch in _INVALID_FILENAME_CHARS or ord(ch) < 32 for ch in skill):
        raise ValueError(f"技能名含路径分隔符/非法文件名字符/控制字符：{skill!r}")
    if skill.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
        raise ValueError(f"技能名不得使用 Windows 保留设备名：{skill!r}")
    return skill


def load_skill_bindings(raw: object = None) -> tuple[SkillBinding, ...]:
    """校验根配置（或测试注入值）并返回不可变绑定序列；不写文件、不加载模型。"""
    if raw is None:
        raw = getattr(root_cfg, "SKILL_KEY_BINDINGS", None)
    if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Sequence) or not raw:
        raise ValueError("SKILL_KEY_BINDINGS 必须是非空绑定列表")
    out: list[SkillBinding] = []
    seen_keys: dict[str, int] = {}
    seen_skills: dict[str, int] = {}
    for index, item in enumerate(raw):
        where = f"SKILL_KEY_BINDINGS[{index}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"{where} 必须是对象，含 key/skill/ratio")
        fields = set(item.keys())
        if fields != REQUIRED_FIELDS:
            raise ValueError(f"{where} 字段必须恰为 key/skill/ratio，实际 {sorted(map(str, fields))}")
        key, skill, ratio = item["key"], item["skill"], item["ratio"]
        if not isinstance(key, str) or not key or key != key.strip() or any(ch.isspace() or ord(ch) < 32 for ch in key):
            raise ValueError(f"{where}.key 必须是无空白/控制字符的非空按键名")
        key_norm = key.casefold()
        if key_norm in RESERVED_BINDING_KEYS:
            raise ValueError(f"{where}.key={key!r} 是导航保留键，不可绑定技能")
        if key_norm in seen_keys:
            raise ValueError(f"{where}.key={key!r} 与 SKILL_KEY_BINDINGS[{seen_keys[key_norm]}] 重复")
        validate_skill_name(skill)
        skill_norm = skill.casefold()
        if skill_norm in seen_skills:
            raise ValueError(f"{where}.skill={skill!r} 与 SKILL_KEY_BINDINGS[{seen_skills[skill_norm]}] 重复")
        if isinstance(ratio, bool) or not isinstance(ratio, int) or not (0 <= ratio <= 100):
            raise ValueError(f"{where}.ratio 必须是 0..100 整数，实际 {ratio!r}")
        seen_keys[key_norm] = index
        seen_skills[skill_norm] = index
        out.append(SkillBinding(key=key, skill=skill, ratio=ratio))
    total = sum(b.ratio for b in out)
    if total != 100:
        raise ValueError(f"SKILL_KEY_BINDINGS 的 ratio 总和必须等于100，实际 {total}")
    if not any(b.ratio > 0 for b in out):
        raise ValueError("SKILL_KEY_BINDINGS 至少需要一个 ratio>0 的生效绑定")
    return tuple(out)


def active_skill_binding(bindings: Sequence[SkillBinding]) -> SkillBinding:
    """本期单技能口径：按绑定顺序选择第一个 ratio>0 项（不按比例混合）。"""
    for binding in bindings:
        if isinstance(binding, SkillBinding) and binding.ratio > 0:
            return binding
    raise ValueError("没有 ratio>0 的生效技能绑定")


def skill_paths(skill: str, skills_dir: str | Path | None = None, *, preview: bool = True) -> Path | tuple[Path, Path]:
    """返回技能独立的 (JSON, JPG) 路径；preview=False 只返回 JSON 路径。"""
    validate_skill_name(skill)
    base = Path(root_cfg.SKILLS_DIR if skills_dir is None else skills_dir)
    json_path = base / f"{skill}.json"
    jpg_path = base / f"{skill}.jpg"
    return (json_path, jpg_path) if preview else json_path


def format_binding(binding: SkillBinding) -> str:
    return f"key={binding.key!r} skill={binding.skill!r} ratio={binding.ratio}"


def format_bindings(bindings: Sequence[SkillBinding]) -> str:
    return "; ".join(f"{format_binding(b)}{'(禁用)' if not b.enabled else ''}" for b in bindings)
