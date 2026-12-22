# -*- coding: utf-8 -*-
"""双类模型(monster/rope)离线回归：不抓屏、不读键、不发键；只验证类别契约、解码与清理结果。"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import config as cfg  # noqa: E402
import vision_core as vc  # noqa: E402


def _bare_model(*, names=None, thresholds=None, max_detections=None, nms_iou=0.30) -> vc.YoloOnnxModel:
    """绕过 DirectML 会话，只取出 _decode 纯后处理做离线验证。"""
    model = object.__new__(vc.YoloOnnxModel)
    model.display_name = "unit"
    model.names = dict(names or {0: "monster", 1: "rope"})
    model.conf_thresholds = dict(thresholds or {"monster": 0.40, "rope": 0.35})
    model.max_detections = dict(max_detections or {"monster": 30, "rope": 10})
    model.nms_iou = float(nms_iou)
    return model


class TwoClassSchemaTests(unittest.TestCase):
    def test_vision_core_only_knows_monster_and_rope(self):
        self.assertEqual(vc.OUTPUT_CLASS_NAMES, ("monster", "rope"))
        self.assertEqual(set(vc.MAX_DETECTIONS), {"monster", "rope"})
        self.assertEqual(set(vc.MAX_DETECTIONS), set(vc.OUTPUT_CLASS_NAMES))
        self.assertEqual(vc.MAX_DETECTIONS["monster"], int(cfg.YOLO_MAX_DETECTIONS))
        self.assertEqual(vc.MAX_DETECTIONS["rope"], int(cfg.ROPE_MAX_DETECTIONS))
        self.assertAlmostEqual(vc.MONSTER_CONF_THRESHOLD, float(cfg.YOLO_CONF_THRESHOLD))
        self.assertAlmostEqual(vc.ROPE_CONF_THRESHOLD, float(cfg.ROPE_CONF_THRESHOLD))
        self.assertFalse(hasattr(vc, "LEDGE_EDGE_CONF_THRESHOLD"))
        self.assertNotIn("ledge_edge", vc.OUTPUT_CLASS_NAMES)

    def test_forced_class_parameter_and_branches_removed(self):
        params = inspect.signature(vc.YoloOnnxModel.__init__).parameters
        self.assertEqual(list(params), ["self", "model_path", "display_name", "conf_thresholds", "max_detections", "nms_iou"])
        # 不再保留旧单类模型的属性/解码分支
        src = inspect.getsource(vc.YoloOnnxModel.__init__) + inspect.getsource(vc.YoloOnnxModel._decode)
        self.assertNotIn("forced_class", src)
        self.assertNotIn("ledge_edge", src)
        model = _bare_model()
        self.assertFalse(hasattr(model, "forced_class"))


class TwoClassDecodeTests(unittest.TestCase):
    def test_ordinary_export_decodes_only_monster_and_rope(self):
        # 普通导出 [1, 4+类别数, N]：4 坐标 + monster/rope 两类分数，模型输入坐标=ROI坐标(scale=1)
        n = 12
        raw = np.zeros((1, 6, n), dtype=np.float32)
        # 每列 [cx, cy, w, h, score_monster, score_rope]
        raw[0, :, 0] = [100.0, 100.0, 20.0, 20.0, 0.90, 0.05]   # monster(0.90)
        raw[0, :, 1] = [200.0, 150.0, 10.0, 40.0, 0.10, 0.80]   # rope(0.80)
        raw[0, :, 2] = [300.0, 300.0, 20.0, 20.0, 0.39, 0.34]   # 两类都低于门槛 -> 丢弃
        raw[0, :, 3] = [120.0, 120.0, 30.0, 30.0, 0.60, 0.02]   # 与 col0 同类重叠，但 IoU 低于0.30 -> 保留
        raw[0, :, 4] = [400.0, 400.0, 1.0, 1.0, 0.95, 0.00]     # 原始框可过阈值，但反算框宽<=1px -> valid过滤
        model = _bare_model()
        dets = model._decode(raw, roi_w=640, roi_h=480, scale=1.0, pad_left=0.0, pad_top=0.0, roi_x=0, roi_y=0)
        # NMS 保留后按置信度全局降序输出
        self.assertEqual([(d.cls_name, round(d.conf, 2)) for d in dets], [("monster", 0.90), ("rope", 0.80), ("monster", 0.60)])
        self.assertTrue(all(d.cls_name in ("monster", "rope") for d in dets))
        rope = next(d for d in dets if d.cls_name == "rope")
        self.assertEqual((rope.x1, rope.y1, rope.x2, rope.y2), (195.0, 130.0, 205.0, 170.0))

    def test_ordinary_export_ignores_unknown_extra_column_and_respects_per_class_caps(self):
        # 即使某个导出文件多带一列未知类别，核心也不会为它生成 Detection 或分配阈值。
        # 前5列未知类别分数为0，只有最后一列是未知类别胜出；YOLO 普通导出每候选只取 argmax 类。
        n = 16
        raw = np.zeros((1, 7, n), dtype=np.float32)
        raw[0, :, 0] = [50.0, 50.0, 20.0, 20.0, 0.95, 0.01, 0.00]   # monster
        raw[0, :, 1] = [60.0, 50.0, 20.0, 20.0, 0.70, 0.01, 0.00]   # monster（同cy，与col0 IoU=0.333>0.30 被同类NMS抑制）
        raw[0, :, 2] = [200.0, 50.0, 10.0, 40.0, 0.01, 0.90, 0.00]  # rope
        raw[0, :, 3] = [300.0, 50.0, 10.0, 40.0, 0.01, 0.88, 0.00]  # rope
        raw[0, :, 4] = [400.0, 50.0, 10.0, 40.0, 0.01, 0.86, 0.00]  # rope（超过 rope 上限2 -> 丢弃）
        raw[0, :, 5] = [500.0, 50.0, 20.0, 20.0, 0.01, 0.01, 0.99]  # 仅未知第三列高分 -> 永不通过
        model = _bare_model(names={0: "monster", 1: "rope", 2: "retired_cls"},
                            max_detections={"monster": 30, "rope": 2})
        dets = model._decode(raw, roi_w=640, roi_h=480, scale=1.0, pad_left=0.0, pad_top=0.0, roi_x=0, roi_y=0)
        self.assertEqual([(d.cls_name, round(d.conf, 2)) for d in dets], [("monster", 0.95), ("rope", 0.90), ("rope", 0.88)])
        self.assertTrue(all(d.cls_name in ("monster", "rope") for d in dets))

    def test_end2end_export_decodes_two_classes_and_drops_unknown_ids(self):
        # 端到端 [1, M, 6]：[x1, y1, x2, y2, conf, cls]
        raw = np.array([[
            [10.0, 20.0, 50.0, 80.0, 0.92, 0.0],     # monster
            [100.0, 20.0, 108.0, 90.0, 0.80, 1.0],   # rope
            [200.0, 20.0, 220.0, 40.0, 0.36, 1.0],   # rope 0.36 略高于门槛0.35 -> 保留
            [300.0, 20.0, 320.0, 40.0, 0.34, 1.0],   # rope 低于0.35 -> 丢弃
            [400.0, 20.0, 420.0, 40.0, 0.99, 2.0],   # 未知类别 -> inf阈值丢弃
        ]], dtype=np.float32)
        model = _bare_model()
        dets = model._decode(raw, roi_w=640, roi_h=480, scale=1.0, pad_left=0.0, pad_top=0.0, roi_x=0, roi_y=0)
        self.assertEqual([(d.cls_name, round(d.conf, 2)) for d in dets], [("monster", 0.92), ("rope", 0.80), ("rope", 0.36)])


class CleanupResidueTests(unittest.TestCase):
    def test_obsolete_patrol_module_removed(self):
        self.assertFalse((SCRIPTS / "visual_patrol.py").exists())
        sys.modules.pop("visual_patrol", None)
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("visual_patrol")

    def test_orphan_patrol_config_removed_but_feet_offset_kept(self):
        removed = (
            "PATROL_SEGMENT_MIN_SEC", "PATROL_SEGMENT_MAX_SEC",
            "PATROL_PAUSE_PROBABILITY", "PATROL_PAUSE_MIN_SEC", "PATROL_PAUSE_MAX_SEC",
            "PATROL_CLIFF_DROP_PROBABILITY",
            "PATROL_ROPE_GRAB_PROBABILITY", "PATROL_ROPE_COOLDOWN_MIN_SEC", "PATROL_ROPE_COOLDOWN_MAX_SEC",
            "PURSUE_HORIZONTAL_DEADZONE_PX", "PURSUE_DIRECTION_HOLD_SEC",
        )
        for name in removed:
            self.assertFalse(hasattr(cfg, name), name)
        self.assertTrue(hasattr(cfg, "PLAYER_FEET_OFFSET_Y_PX"))
        self.assertEqual(float(cfg.PLAYER_FEET_OFFSET_Y_PX), 22.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
