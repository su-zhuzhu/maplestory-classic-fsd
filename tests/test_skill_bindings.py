# -*- coding: utf-8 -*-
"""技能键盘绑定/每技能独立档案/显式攻击键的离线验证（不实机、不写真实 data/skills）。"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import config as root_cfg  # noqa: E402
from hit_rate_grid import HitRateConfig, HitRateGrid  # noqa: E402
from humanlike_control import HumanlikeConfig, MotionComposer  # noqa: E402
from skill_bindings import (  # noqa: E402
    SkillBinding, active_skill_binding, format_binding, format_bindings, load_skill_bindings, skill_paths,
)


class SkillBindingValidationTests(unittest.TestCase):
    def test_default_config_is_single_a_normal_attack_100(self):
        self.assertEqual(root_cfg.SKILL_KEY_BINDINGS, [{"key": "a", "skill": "普通攻击", "ratio": 100}])
        bindings = load_skill_bindings()
        self.assertEqual(bindings, (SkillBinding(key="a", skill="普通攻击", ratio=100),))
        self.assertEqual(active_skill_binding(bindings), SkillBinding("a", "普通攻击", 100))
        json_path, jpg_path = skill_paths("普通攻击")
        self.assertEqual(json_path, root_cfg.DATA_DIR / "skills" / "普通攻击.json")
        self.assertEqual(jpg_path, root_cfg.DATA_DIR / "skills" / "普通攻击.jpg")
        self.assertFalse(json_path.exists(), "默认空档案不预写，首次有效保存才由运行期创建")

    def test_multiple_bindings_validate_sum100_and_single_phase_takes_first_positive(self):
        mixed = load_skill_bindings([
            {"key": "a", "skill": "普通攻击", "ratio": 30},
            {"key": "d", "skill": "魔法双击", "ratio": 70},
        ])
        self.assertEqual([(b.key, b.skill, b.ratio) for b in mixed],
                         [("a", "普通攻击", 30), ("d", "魔法双击", 70)])
        self.assertEqual(active_skill_binding(mixed).key, "a", "本期不按70%随机，只用列表首个正比例项")
        skipped = load_skill_bindings([
            {"key": "d", "skill": "魔法双击", "ratio": 0},
            {"key": "a", "skill": "普通攻击", "ratio": 100},
        ])
        self.assertEqual(active_skill_binding(skipped), SkillBinding("a", "普通攻击", 100))
        only_d = load_skill_bindings([
            {"key": "a", "skill": "普通攻击", "ratio": 0},
            {"key": "d", "skill": "魔法双击", "ratio": 100},
        ])
        self.assertEqual(active_skill_binding(only_d).key, "d")
        self.assertIn("禁用", format_bindings(skipped))
        self.assertEqual(format_binding(mixed[0]), "key='a' skill='普通攻击' ratio=30")

    def test_invalid_binding_shapes_types_duplicates_and_sum_rejected(self):
        good_a = {"key": "a", "skill": "普通攻击", "ratio": 100}
        cases = [
            [], (), "abc", {"key": "a", "skill": "普通攻击", "ratio": 100}, [123],
            [{"key": "a", "skill": "普通攻击"}],
            [{"key": "a", "skill": "普通攻击", "ratio": 100, "extra": 1}],
            [{"key": 1, "skill": "普通攻击", "ratio": 100}],
            [{"key": "", "skill": "普通攻击", "ratio": 100}],
            [{"key": " a", "skill": "普通攻击", "ratio": 100}],
            [{"key": "a b", "skill": "普通攻击", "ratio": 100}],
            [{"key": "a\n", "skill": "普通攻击", "ratio": 100}],
            [{"key": "left", "skill": "普通攻击", "ratio": 100}],
            [{"key": "RIGHT", "skill": "普通攻击", "ratio": 100}],
            [{"key": "space", "skill": "普通攻击", "ratio": 100}],
            [{"key": "up", "skill": "普通攻击", "ratio": 100}],
            [{"key": "down", "skill": "普通攻击", "ratio": 100}],
            [{"key": "a", "skill": "普通攻击", "ratio": True}],
            [{"key": "a", "skill": "普通攻击", "ratio": 100.0}],
            [{"key": "a", "skill": "普通攻击", "ratio": "100"}],
            [{"key": "a", "skill": "普通攻击", "ratio": -1}, {"key": "d", "skill": "魔法双击", "ratio": 101}],
            [{"key": "a", "skill": "普通攻击", "ratio": 101}],
            [{"key": "a", "skill": "普通攻击", "ratio": 90}],
            [{"key": "a", "skill": "普通攻击", "ratio": 60}, {"key": "d", "skill": "魔法双击", "ratio": 50}],
            [{"key": "a", "skill": "普通攻击", "ratio": 50}, {"key": "A", "skill": "魔法双击", "ratio": 50}],
            [{"key": "a", "skill": "普通攻击", "ratio": 50}, {"key": "d", "skill": "普通攻击", "ratio": 50}],
            [{"key": "d", "skill": "魔法双击", "ratio": 100}, {"key": "a", "skill": "普通攻击", "ratio": 0}],
        ]
        # 最后一个其实合法；移到独立断言，不混入非法表。
        legal_disabled = cases.pop()
        self.assertEqual((active_skill_binding(load_skill_bindings(legal_disabled)).key,
                          sum(b.ratio for b in load_skill_bindings(legal_disabled))), ("d", 100))
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                load_skill_bindings(raw)
        with self.assertRaises(ValueError):
            active_skill_binding((SkillBinding("a", "普通攻击", 0),))

    def test_skill_names_become_safe_sibling_filenames_and_bad_names_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            for skill in ("普通攻击", "魔法双击", "冰雷.连击", "技能-2"):
                jp, pp = skill_paths(skill, td)
                self.assertEqual(jp, Path(td) / f"{skill}.json")
                self.assertEqual(pp, Path(td) / f"{skill}.jpg")
                self.assertEqual(skill_paths(skill, td, preview=False), jp)
        bad_skills = [
            "", " ", " 普通攻击", "普通攻击 ", "普通攻击.", "普通攻击...", ".", "..",
            "../普通攻击", "..\\普通攻击", "a/b", "a\\b", "a:b", "a*b", "a?b", "a\"b", "a<b", "a>b", "a|b",
            "a\nb", "a\tb", "CON", "con.txt", "NUL", "COM1", "LPT9.log",
        ]
        for skill in bad_skills:
            raw = [{"key": "a", "skill": skill, "ratio": 100}]
            with self.subTest(skill=skill), self.assertRaises(ValueError):
                load_skill_bindings(raw)
            with self.subTest(path_skill=skill), self.assertRaises(ValueError):
                skill_paths(skill)


class PerSkillProfileTests(unittest.TestCase):
    def test_each_skill_has_isolated_json_cells_and_paired_jpg_with_identity(self):
        import json
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            skills = Path(td) / "skills"
            j1, p1 = skill_paths("普通攻击", skills)
            j2, p2 = skill_paths("魔法双击", skills)
            g1 = HitRateGrid(HitRateConfig(persist_path=j1), skill_name="普通攻击", load=False)
            g2 = HitRateGrid(HitRateConfig(persist_path=j2), skill_name="魔法双击", load=False)
            g1.record(60.0, 0.0, hit=True)
            g2.record(120.0, -40.0, hit=False)
            g2.record(120.0, -40.0, hit=True)
            self.assertEqual((g1.preview_path, g2.preview_path), (p1, p2))
            self.assertTrue(g1.save(), g1.last_save_error)
            self.assertTrue(g2.save(), g2.last_save_error)
            self.assertEqual(sorted(p.name for p in skills.iterdir()),
                             ["普通攻击.html", "普通攻击.jpg", "普通攻击.json", "魔法双击.html", "魔法双击.jpg", "魔法双击.json"])
            d1 = json.loads(j1.read_text(encoding="utf-8"))
            d2 = json.loads(j2.read_text(encoding="utf-8"))
            self.assertEqual((d1["skill"], d2["skill"]), ("普通攻击", "魔法双击"))
            self.assertEqual([(c["ix"], c["iy"], c["hits"], c["attempts"]) for c in d1["cells"]], [(3, 0, 1, 1)])
            self.assertEqual([(c["ix"], c["iy"], c["hits"], c["attempts"]) for c in d2["cells"]], [(6, -2, 1, 2)])
            for jpg in (p1, p2):
                self.assertTrue(jpg.read_bytes().startswith(b"\xff\xd8\xff"))
                with Image.open(jpg) as im:
                    im.verify()
            # 重载各写各的：互不串统计；文件名/JSON skill 不一致的档案拒绝混入。
            h1 = HitRateGrid(HitRateConfig(persist_path=j1), skill_name="普通攻击")
            self.assertEqual([(c.ix, c.iy, c.hits, c.attempts) for c in h1.cells()], [(3, 0, 1, 1)])
            self.assertEqual(h1.load_warnings, [])
            wrong = HitRateGrid(HitRateConfig(persist_path=j1), skill_name="魔法双击")
            self.assertEqual(wrong.cells(), ())
            self.assertTrue(any("归属不符" in w and "普通攻击" in w for w in wrong.load_warnings), wrong.load_warnings)

    def test_dotted_skill_name_preview_and_memory_default_never_write_old_or_real_files(self):
        with tempfile.TemporaryDirectory() as td:
            jp, pp = skill_paths("火.球", td)
            g = HitRateGrid(HitRateConfig(persist_path=jp), skill_name="火.球", load=False)
            g.record(60.0, 0.0, hit=True)
            self.assertEqual(g.preview_path, pp)
            self.assertEqual(pp.name, "火.球.jpg")
            self.assertTrue(g.save(), g.last_save_error)
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["火.球.html", "火.球.jpg", "火.球.json"])
            self.assertEqual(g.report_path, Path(td) / "火.球.html")
            self.assertIn("火.球 · 技能命中范围报告", g.report_path.read_text(encoding="utf-8"))
            # 默认配置是内存模式，不再有隐式 data/hit_rate_grid.json。
            default = HitRateConfig()
            self.assertIsNone(default.persist_path)
            mem = HitRateGrid(default, load=False)
            self.assertIsNone(mem.preview_path)
            self.assertTrue(mem.save())
            self.assertNotIn("skill", mem.to_document())


class GenericAttackTimingTests(unittest.TestCase):
    def test_humanlike_has_no_fixed_skill_key_and_generic_timings_keep_old_values(self):
        h = HumanlikeConfig()
        for old in ("key_skill_d", "skill_d_turn_lead_sec", "skill_d_pulse_sec", "skill_d_interval_sec", "skill_d_follow_sec", "key_attack"):
            self.assertFalse(hasattr(h, old), old)
        self.assertEqual((h.attack_turn_lead_sec, h.attack_pulse_sec, h.attack_interval_sec, h.attack_follow_sec),
                         (0.07, 0.06, 0.42, 0.10))
        composer = MotionComposer(HumanlikeConfig(jitter_fraction=0.0))
        plan = composer.plan_attack_burst(1.0, count=2, attack_key="d")
        self.assertEqual({hold.key for hold in plan.holds}, {"d"})
        self.assertEqual(len(plan.spans("d")), 2)
        self.assertTrue(any(hold.key == "a" for hold in composer.plan_attack_burst(0.0, count=1, attack_key="a").holds))
        for key in (None, "", 123):
            with self.subTest(key=key), self.assertRaises(ValueError):
                composer.plan_attack_burst(0.0, count=1, attack_key=key)
            with self.subTest(air_key=key), self.assertRaises(ValueError):
                composer.plan_run_jump(0.0, "right", air_attacks=1, attack_key=key)
        with self.assertRaises(TypeError):
            composer.plan_attack_burst(0.0, count=1)  # 不再自带默认攻击键


if __name__ == "__main__":
    unittest.main(verbosity=2)
