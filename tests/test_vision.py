# -*- coding: utf-8 -*-
"""单输出 monster 视觉离线回归：不抓屏、不读键、不发键；新版单类模型可用，旧两类模型的 rope 必须被忽略。"""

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
import vision as vc  # noqa: E402


def _bare_model(*, names=None, thresholds=None, max_detections=None, nms_iou=0.30) -> vc.YoloOnnxModel:
    """绕过 DirectML 会话，只取出 _decode 纯后处理做离线验证。"""
    model = object.__new__(vc.YoloOnnxModel)
    model.display_name = "unit"
    model.names = dict(names or {0: "monster"})
    model.conf_thresholds = dict(thresholds or {"monster": 0.40})
    model.max_detections = dict(max_detections or {"monster": 30})
    model.nms_iou = float(nms_iou)
    return model


class MonsterOnlySchemaTests(unittest.TestCase):
    def test_vision_only_knows_monster(self):
        self.assertEqual(vc.OUTPUT_CLASS_NAMES, ("monster",))
        self.assertEqual(set(vc.MAX_DETECTIONS), {"monster"})
        self.assertEqual(vc.MAX_DETECTIONS["monster"], int(cfg.YOLO_MAX_DETECTIONS))
        self.assertAlmostEqual(vc.MONSTER_CONF_THRESHOLD, float(cfg.YOLO_CONF_THRESHOLD))
        self.assertFalse(hasattr(vc, "ROPE_CONF_THRESHOLD"))
        self.assertFalse(hasattr(cfg, "ROPE_CONF_THRESHOLD"))
        self.assertFalse(hasattr(cfg, "ROPE_MAX_DETECTIONS"))
        self.assertFalse((SCRIPTS / "vision_core.py").exists())

    def test_forced_class_parameter_and_branches_removed(self):
        params = inspect.signature(vc.YoloOnnxModel.__init__).parameters
        self.assertEqual(list(params), ["self", "model_path", "display_name", "conf_thresholds", "max_detections", "nms_iou"])
        src = inspect.getsource(vc.YoloOnnxModel.__init__) + inspect.getsource(vc.YoloOnnxModel._decode)
        self.assertNotIn("forced_class", src)
        self.assertNotIn("ledge_edge", src)
        self.assertFalse(hasattr(_bare_model(), "forced_class"))

    def test_metadata_accepts_one_class_model_and_parses_list_or_dict(self):
        self.assertEqual(vc._parse_class_names({"names": "{0: 'monster'}"}), {0: "monster"})
        self.assertEqual(vc._parse_class_names({"names": "['monster']"}), {0: "monster"})


class MonsterOnlyDecodeTests(unittest.TestCase):
    def test_single_class_ordinary_export_and_roi_roundtrip(self):
        raw = np.zeros((1, 5, 12), dtype=np.float32)
        # 每列 [cx, cy, w, h, score_monster]；模型输入=ROI(scale=1)
        raw[0, :, 0] = [100.0, 100.0, 20.0, 20.0, 0.90]
        raw[0, :, 1] = [300.0, 300.0, 20.0, 20.0, 0.39]
        raw[0, :, 2] = [120.0, 120.0, 30.0, 30.0, 0.60]
        raw[0, :, 3] = [400.0, 400.0, 1.0, 1.0, 0.95]
        dets = _bare_model()._decode(raw, roi_w=640, roi_h=480, scale=1.0, pad_left=0.0, pad_top=0.0, roi_x=0, roi_y=0)
        self.assertEqual([(d.cls_name, round(d.conf, 2)) for d in dets], [("monster", 0.90), ("monster", 0.60)])
        self.assertEqual((dets[0].x1, dets[0].y1, dets[0].x2, dets[0].y2), (90.0, 90.0, 110.0, 110.0))

    def test_old_two_class_export_drops_rope_even_when_it_wins_argmax(self):
        raw = np.zeros((1, 6, 12), dtype=np.float32)
        # [cx, cy, w, h, score_monster, residue_score_for_rope]
        raw[0, :, 0] = [100.0, 100.0, 20.0, 20.0, 0.90, 0.05]   # monster
        raw[0, :, 1] = [200.0, 150.0, 10.0, 40.0, 0.10, 0.80]   # rope 胜出 -> 必须丢弃
        raw[0, :, 2] = [50.0, 50.0, 20.0, 20.0, 0.95, 0.99]     # argmax 为残留 rope 列 -> 整列丢弃
        raw[0, :, 3] = [105.0, 100.0, 20.0, 20.0, 0.70, 0.01]    # monster，与 col0 IoU=0.60>0.30 被同类 NMS 抑制
        raw[0, :, 4] = [300.0, 50.0, 20.0, 20.0, 0.45, 0.01]     # 低分 monster 可保留
        model = _bare_model(names={0: "monster", 1: "rope"}, thresholds={"monster": 0.40})
        dets = model._decode(raw, roi_w=640, roi_h=480, scale=1.0, pad_left=0.0, pad_top=0.0, roi_x=0, roi_y=0)
        self.assertEqual([(d.cls_name, round(d.conf, 2)) for d in dets], [("monster", 0.90), ("monster", 0.45)])
        self.assertTrue(all(d.cls_name == "monster" for d in dets))

    def test_old_end2end_export_caps_monsters_and_discards_rope_and_unknown_ids(self):
        raw = np.array([[
            [10.0, 20.0, 50.0, 80.0, 0.92, 0.0],     # monster
            [100.0, 20.0, 108.0, 90.0, 0.80, 1.0],   # rope -> 丢弃
            [200.0, 20.0, 220.0, 40.0, 0.36, 1.0],   # rope -> 丢弃
            [300.0, 20.0, 320.0, 40.0, 0.75, 0.0],   # monster
            [400.0, 20.0, 420.0, 40.0, 0.99, 2.0],   # 未知类别 -> 丢弃
        ]], dtype=np.float32)
        model = _bare_model(names={0: "monster", 1: "rope", 2: "retired"}, max_detections={"monster": 2})
        dets = model._decode(raw, roi_w=640, roi_h=480, scale=1.0, pad_left=0.0, pad_top=0.0, roi_x=0, roi_y=0)
        self.assertEqual([(d.cls_name, round(d.conf, 2)) for d in dets], [("monster", 0.92), ("monster", 0.75)])


class V3sModelGeometryTests(unittest.TestCase):
    def test_default_model_is_v3s_fp16(self):
        self.assertEqual(vc.MODEL_PATH, ROOT / "models" / "mc_vision_v3s_fp16.onnx")
        self.assertTrue(vc.MODEL_PATH.is_file())

    def test_non_square_608x1152_letterbox_and_roundtrip(self):
        # 新模型输入 [1,3,608,1152] = 高608 × 宽1152；ROI 1366×700 等比缩到 1152×590，上下各补 9 行灰边
        raw = np.zeros((1, 5, 16), dtype=np.float32)
        raw[0, :, 0] = [550.0, 325.0, 100.0, 80.0, 0.90]   # [cx, cy, w, h, score]，模型输入坐标

        class FakeSession:
            def __init__(self):
                self.fed = None

            def run(self, output_names, feed):
                self.fed = next(iter(feed.values()))
                return [raw]

        model = _bare_model()
        model.input_name = "images"
        model.output_names = ["output0"]
        model.input_h, model.input_w = 608, 1152
        model.session = FakeSession()
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        dets = model.detect(frame)

        blob = model.session.fed
        self.assertEqual(blob.shape, (1, 3, 608, 1152))
        self.assertEqual(blob.dtype, np.float32)
        np.testing.assert_allclose(blob[0, :, :9, :], 114.0 / 255.0, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(blob[0, :, 599:, :], 114.0 / 255.0, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(blob[0, :, 9:599, :], 0.0)   # 有效区来自 ROI，无拉伸、无左右灰边

        _, _, roi_w, roi_h = vc.INFER_ROI
        scale = min(1152 / roi_w, 608 / roi_h)
        pad_top = (608 - int(round(roi_h * scale))) // 2
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].cls_name, "monster")
        self.assertAlmostEqual(dets[0].conf, 0.90, places=5)
        # 模型内 xyxy=(500,285,600,365) -> 反向 letterbox 回 ROI/客户区
        self.assertAlmostEqual(dets[0].x1, 500.0 / scale, places=3)
        self.assertAlmostEqual(dets[0].y1, (285.0 - pad_top) / scale, places=3)
        self.assertAlmostEqual(dets[0].x2, 600.0 / scale, places=3)
        self.assertAlmostEqual(dets[0].y2, (365.0 - pad_top) / scale, places=3)


class TargetMemoryDiagnosticDecodeTests(unittest.TestCase):
    """遮挡诊断：只额外返回阈值/NMS前的原始 monster 候选；正式 Detection 列表必须与旧行为完全一致。"""

    def test_ordinary_export_raw_candidates_include_low_scores_and_nms_suppressed_without_changing_detections(self):
        raw = np.zeros((1, 5, 12), dtype=np.float32)
        raw[0, :, 0] = [100.0, 100.0, 20.0, 20.0, 0.90]    # 正式保留
        raw[0, :, 1] = [300.0, 300.0, 20.0, 20.0, 0.40]    # 低于0.5，只进诊断
        raw[0, :, 2] = [105.0, 100.0, 20.0, 20.0, 0.70]    # 原始高分，与col0 IoU>.5 被正式NMS压掉
        raw[0, :, 3] = [500.0, 400.0, 20.0, 20.0, 0.15]    # 低分带，只进诊断（须落在ROI 640x480内）
        raw[0, :, 4] = [600.0, 600.0, 20.0, 20.0, 0.005]   # 低于诊断底线0.01，不记录
        model = _bare_model(thresholds={"monster": 0.50}, nms_iou=0.50)
        normal = model._decode(raw, roi_w=640, roi_h=480, scale=1.0, pad_left=0.0, pad_top=0.0, roi_x=0, roi_y=0)
        diagnostics = []
        with_raw = model._decode(raw, roi_w=640, roi_h=480, scale=1.0, pad_left=0.0, pad_top=0.0, roi_x=0, roi_y=0,
                                 raw_candidates=diagnostics)
        self.assertEqual(with_raw, normal, "附加诊断不得改变正式 Detection 的数量/分数/坐标/顺序")
        self.assertEqual([round(d.conf, 2) for d in normal], [0.90])
        self.assertEqual([(round(c.score, 2), round(c.x1, 1), c.source) for c in diagnostics],
                         [(0.90, 90.0, "pre_nms"), (0.70, 95.0, "pre_nms"), (0.40, 290.0, "pre_nms"), (0.15, 490.0, "pre_nms")])
        self.assertTrue(all(c.source == "pre_nms" for c in diagnostics))

    def test_no_formal_detection_still_reports_raw_low_score(self):
        raw = np.zeros((1, 5, 12), dtype=np.float32)
        raw[0, :, 0] = [100.0, 100.0, 20.0, 20.0, 0.40]
        model = _bare_model(thresholds={"monster": 0.50}, nms_iou=0.50)
        diagnostics = []
        dets = model._decode(raw, roi_w=640, roi_h=480, scale=1.0, pad_left=0.0, pad_top=0.0, roi_x=0, roi_y=0,
                             raw_candidates=diagnostics)
        self.assertEqual(dets, [])
        self.assertEqual(len(diagnostics), 1)
        self.assertAlmostEqual(diagnostics[0].score, 0.40, places=6)

    def test_end2end_rows_are_marked_model_rows_and_rope_rows_never_enter_raw_monster_diagnostics(self):
        raw = np.array([[
            [10.0, 20.0, 50.0, 80.0, 0.92, 0.0],     # monster 正式保留
            [100.0, 20.0, 108.0, 90.0, 0.80, 1.0],   # rope：正式/诊断都不要
            [200.0, 20.0, 220.0, 40.0, 0.36, 0.0],   # monster 低分，仅模型行可见
            [300.0, 20.0, 320.0, 40.0, 0.75, 0.0],   # monster 正式保留
            [400.0, 20.0, 420.0, 40.0, 0.20, 0.0],   # monster 低分诊断行
            [500.0, 20.0, 520.0, 40.0, 0.005, 0.0],  # 低于诊断底线
        ]], dtype=np.float32)
        model = _bare_model(names={0: "monster", 1: "rope"}, thresholds={"monster": 0.50}, nms_iou=0.50)
        normal = model._decode(raw, roi_w=640, roi_h=480, scale=1.0, pad_left=0.0, pad_top=0.0, roi_x=0, roi_y=0)
        diagnostics = []
        with_raw = model._decode(raw, roi_w=640, roi_h=480, scale=1.0, pad_left=0.0, pad_top=0.0, roi_x=0, roi_y=0,
                                 raw_candidates=diagnostics)
        self.assertEqual(with_raw, normal)
        self.assertEqual([round(d.conf, 2) for d in normal], [0.92, 0.75])
        self.assertEqual([round(c.score, 2) for c in diagnostics], [0.92, 0.75, 0.36, 0.20])
        self.assertTrue(all(c.source == "model_rows" for c in diagnostics), "端到端只能看模型已输出行，必须标明来源")

    def test_detect_with_raw_shares_one_inference_and_returns_same_detections(self):
        raw = np.zeros((1, 5, 16), dtype=np.float32)
        raw[0, :, 0] = [550.0, 325.0, 100.0, 80.0, 0.90]
        raw[0, :, 1] = [300.0, 300.0, 40.0, 60.0, 0.30]

        class FakeSession:
            def __init__(self):
                self.runs = 0

            def run(self, output_names, feed):
                self.runs += 1
                return [raw]

        model = _bare_model(thresholds={"monster": 0.50}, nms_iou=0.50)
        model.input_name, model.output_names = "images", ["output0"]
        model.input_h, model.input_w = 608, 1152
        model.session = FakeSession()
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        dets, raw_diag = model.detect_with_raw(frame)
        self.assertEqual(model.session.runs, 1)
        self.assertEqual([round(d.conf, 2) for d in dets], [0.90])
        self.assertEqual([round(c.score, 2) for c in raw_diag], [0.90, 0.30])
        self.cfg_flags = (cfg.TARGET_MEMORY_DIAG_ENABLED, cfg.TARGET_MEMORY_DIAG_MIN_CONF)
        self.assertTrue(self.cfg_flags[0])
        self.assertEqual(self.cfg_flags[1], 0.01)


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
