# -*- coding: utf-8 -*-
"""debug.py 顶部 HUD 全局固定列：跨状态/跨参数变化时列、分隔符、面板尺寸都不抖动（离线，不抓屏不发键）。"""

from __future__ import annotations

from pathlib import Path
import sys
import types
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import debug  # noqa: E402


class _Cmd:
    def __init__(self, kind: str, keys: tuple[str, ...]):
        self.kind = kind
        self.keys = keys


class _Nav:
    def __init__(self, facing="left", plat="p3", target_id=None, level=0,
                 scales=(1.0,), radii=(float("inf"), float("inf"))):
        self.facing = facing
        self.current_platform = types.SimpleNamespace(id=plat)
        self.target_id = target_id
        self.bubble_level = level
        self.cfg = types.SimpleNamespace(bubble_scales=scales)
        self._radii = radii

    def bubble_radii(self):
        return self._radii


def _step(state, *, fight=None, phase="ENTER", command=None, events=(),
          transition_kind=None, target_platform_id=None):
    return types.SimpleNamespace(state=state, fight=fight, phase=phase, command=command, events=events,
                                 transition_kind=transition_kind, target_platform_id=target_platform_id)


def _fight(**overrides):
    data = dict(target_id=1, action="attack", direction="left", probe=False, exploratory=False,
                attack_reason="normal", abs_dx=123.4, dy=12.3)
    data.update(overrides)
    return types.SimpleNamespace(**data)


def _rows(step, nav=None, hit_count=3):
    return debug._build_navigator_hud_rows(step, nav or _Nav(), hit_count)


def _xs(row, text):
    return [x for x, t in row if t == text]


def _x_prefix(row, prefix):
    matches = [x for x, t in row if t.startswith(prefix)]
    assert len(matches) == 1, (prefix, row)
    return matches[0]


def _all_states():
    return [
        ("WAIT", None, _Nav()),
        ("FIGHT none", _step("FIGHT_ON_PLATFORM", phase="FIGHT"), _Nav()),
        ("FIGHT attack", _step("FIGHT_ON_PLATFORM", phase="FIGHT", fight=_fight()), _Nav()),
        ("FIGHT approach", _step("FIGHT_ON_PLATFORM", phase="FIGHT",
                                 fight=_fight(action="approach", direction="right", attack_reason="collect")), _Nav()),
        ("PATROL MOVE", _step("PATROL", phase="SCAN", command=_Cmd("MOVE", ("right",))), _Nav()),
        ("PATROL IDLE", _step("PATROL", phase="IDLE"), _Nav(facing="right", plat="p123")),
        ("PATROL event", _step("PATROL", phase="ENTER", events=("[nav] STATE PATROL -> SCAN reason=target_lost",)), _Nav()),
        ("TRANSITION climb", _step("TRANSITION", phase="CLIMB_DISMOUNT", transition_kind="CLIMB_DOWN",
                                   target_platform_id=12, command=_Cmd("CLIMB_DISMOUNT", ("left", "space"))), _Nav()),
        ("TRANSITION drop", _step("TRANSITION", phase="DROP_WAIT_RELEASE", transition_kind="DROP_DOWN",
                                  target_platform_id=3, command=_Cmd("DROP_DOWN", ("down", "space"))), _Nav()),
    ]


class DebugHudGridTests(unittest.TestCase):
    def test_every_state_starts_each_global_column_at_the_same_x(self):
        col_x = debug._HUD_COL_X
        widths = [("state", debug._HUD_MAIN_STATE_W), ("primary", debug._HUD_MAIN_PRIMARY_W),
                  ("direction", debug._HUD_MAIN_DIR_W), ("detail", debug._HUD_MAIN_DETAIL_W),
                  ("hit", debug._HUD_MAIN_HIT_W)]
        expected_seps = [col_x[name] - debug._HUD_SEP_W for name in ("primary", "direction", "detail", "hit")]
        for label, step, nav in _all_states():
            with self.subTest(state=label):
                rows = _rows(step, nav)
                self.assertEqual(len(rows), debug._HUD_ROW_COUNT)
                main = rows[0]
                for name, width in widths:
                    inside = [(x, t) for x, t in main if col_x[name] <= x < col_x[name] + width]
                    self.assertTrue(inside, f"{label}: 列 {name} 没有内容")
                    self.assertEqual(min(x for x, _t in inside), col_x[name], f"{label}: 列 {name} 起点漂移")
                self.assertEqual([x for x, t in main if t == " | "][:4], expected_seps)
                hit_x = _x_prefix(main, "hit ")
                self.assertEqual(hit_x, col_x["hit"])
                # why 行前缀与正文起点在所有状态一致。
                why = rows[1]
                self.assertEqual(_xs(why, "why: "), [0])
                self.assertEqual(min(x for x, _t in why if x > 0), debug._HUD_WHY_BODY_X)
                # 所有文字都落在固定面板内容区内。
                for row in rows:
                    for x, text in row:
                        self.assertGreaterEqual(x, 0)
                        self.assertLessEqual(x + debug._hud_text_width(text), debug._HUD_CONTENT_W, (label, text))
                # preview 两列只在有命令时出现，且始终落在全局固定列。
                cmd_seps = [col_x["hit"] + debug._HUD_MAIN_HIT_W, debug._HUD_CMD_KIND_X + debug._HUD_CMD_KIND_W]
                tail = [x for x, t in main if t == " | "][4:]
                if step is not None and getattr(step, "command", None) is not None:
                    self.assertEqual(tail, cmd_seps)
                    kind_in = [x for x, t in main if debug._HUD_CMD_KIND_X <= x < debug._HUD_CMD_KEYS_X - debug._HUD_SEP_W]
                    keys_in = [x for x, t in main if x >= debug._HUD_CMD_KEYS_X]
                    self.assertEqual(kind_in, [debug._HUD_CMD_KIND_X])
                    self.assertEqual(keys_in, [debug._HUD_CMD_KEYS_X])
                else:
                    self.assertEqual(tail, [])
                    self.assertFalse([x for x, _t in main if x >= debug._HUD_CMD_KIND_X - debug._HUD_SEP_W])

    def test_fight_values_change_inside_their_own_slots_only(self):
        a = _rows(_step("FIGHT_ON_PLATFORM", phase="FIGHT", fight=_fight()))
        b = _rows(_step("FIGHT_ON_PLATFORM", phase="FIGHT", fight=_fight(
            target_id=1234, direction="right", exploratory=True, attack_reason="approach_for_collect",
            abs_dx=5.6, dy=-105.2)))
        la, lb = a[0], b[0]
        self.assertEqual(_x_prefix(la, "ATTACK(D)"), _x_prefix(lb, "ATTACK(D)"))
        self.assertEqual(_x_prefix(la, "LEFT"), _x_prefix(lb, "RIGHT"))
        self.assertEqual(_x_prefix(la, "NORMAL"), _x_prefix(lb, "EXPLORE"))
        self.assertEqual(_x_prefix(la, "hit "), _x_prefix(lb, "hit "))
        self.assertEqual([x for x, t in la if t == " | "], [x for x, t in lb if t == " | "])
        wa, wb = a[1], b[1]
        self.assertEqual(_x_prefix(wa, "abs_dx="), _x_prefix(wb, "abs_dx="))
        self.assertEqual(_x_prefix(wa, "dy="), _x_prefix(wb, "dy="))
        self.assertEqual(_x_prefix(wa, "reason="), _x_prefix(wb, "reason="))
        self.assertEqual(_x_prefix(wa, " (preview only"), _x_prefix(wb, " (preview only"))

    def test_approach_shares_columns_with_attack(self):
        attack = _rows(_step("FIGHT_ON_PLATFORM", phase="FIGHT", fight=_fight()))[0]
        approach = _rows(_step("FIGHT_ON_PLATFORM", phase="FIGHT", fight=_fight(
            action="approach", target_id=77, direction="right", attack_reason="collect",
            abs_dx=999.9, dy=-3.0)))[0]
        self.assertEqual(_x_prefix(attack, "ATTACK(D)"), _x_prefix(approach, "APPROACH"))
        self.assertEqual(_x_prefix(attack, "LEFT"), _x_prefix(approach, "RIGHT"))
        self.assertEqual(_x_prefix(attack, "NORMAL"), _x_prefix(approach, "COLLECT"))
        self.assertEqual(_x_prefix(attack, "hit "), _x_prefix(approach, "hit "))
        self.assertEqual([x for x, t in attack if t == " | "], [x for x, t in approach if t == " | "])

    def test_patrol_phase_dir_platform_and_cmd_changes_keep_columns(self):
        a = _rows(_step("PATROL", phase="ENTER", command=_Cmd("MOVE", ("right",))), _Nav(facing="left", plat="p3"))
        b = _rows(_step("PATROL", phase="SCAN", command=_Cmd("MOVE", ("left",))), _Nav(facing="right", plat="p1234"))
        la, lb = a[0], b[0]
        for prefix_a, prefix_b in (("phase=", "phase="), ("dir=", "dir="), ("platform=", "platform="),
                                   ("hit ", "hit "), ("MOVE", "MOVE"), ("right", "left")):
            self.assertEqual(_x_prefix(la, prefix_a), _x_prefix(lb, prefix_b), (prefix_a, prefix_b))
        self.assertEqual([x for x, t in la if t == " | "], [x for x, t in lb if t == " | "])

    def test_transition_kind_target_phase_cmd_changes_keep_columns(self):
        a = _rows(_step("TRANSITION", phase="CLIMB_DISMOUNT", transition_kind="CLIMB_DOWN",
                        target_platform_id=12, command=_Cmd("CLIMB_DISMOUNT", ("left", "space"))))
        b = _rows(_step("TRANSITION", phase="DROP_WAIT_RELEASE", transition_kind="DROP_DOWN",
                        target_platform_id=3, command=_Cmd("DROP_DOWN", ("down", "space"))))
        la, lb = a[0], b[0]
        self.assertEqual(_xs(la, "[CLIMB_DOWN]"), _xs(lb, "[DROP_DOWN]"))
        self.assertEqual(_xs(la, " -> "), _xs(lb, " -> "))
        self.assertEqual(_x_prefix(la, "12"), _x_prefix(lb, "3"))
        self.assertEqual(_x_prefix(la, "phase="), _x_prefix(lb, "phase="))
        self.assertEqual(_x_prefix(la, "hit "), _x_prefix(lb, "hit "))
        self.assertEqual(_xs(la, "CLIMB_DISMOUNT")[-1], _xs(lb, "DROP_DOWN")[-1])
        self.assertEqual(_xs(la, "left+space"), _xs(lb, "down+space"))
        self.assertEqual([x for x, t in la if t == " | "], [x for x, t in lb if t == " | "])

    def test_panel_geometry_is_identical_for_every_state(self):
        boxes = set()
        for label, step, nav in _all_states():
            with self.subTest(state=label):
                layer = debug.render_overlay_layer(1366, 768, [], nav_step=step, nav=nav)
                ys, xs = np.nonzero(layer[:, :, 3])
                self.assertGreater(len(xs), 0)
                box = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
                boxes.add(box)
        self.assertEqual(boxes, {(debug.HUD_X, debug.HUD_Y, debug._HUD_PANEL_W, debug._HUD_PANEL_H)})
        self.assertLessEqual(debug.HUD_X + debug._HUD_PANEL_W, 1366)


if __name__ == "__main__":
    unittest.main()
