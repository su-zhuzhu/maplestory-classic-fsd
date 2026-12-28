# -*- coding: utf-8 -*-
"""vision.py —— 新栈共享视觉（单模型加载/推理/解码；不抓屏、不叠加、不发键）

被两类入口共同依赖：
  * scripts/main.py  自动化控制器：只用本核心做感知，不加载任何叠加层/框选可视化代码；
  * scripts/debug.py 人工审查调试图：核心 + 透明叠加层框选/巡逻HUD。
模型固定为 models/mc_vision_v3s_fp16.onnx（v3s 内部权重/计算为 fp16，输入输出仍是 float32 [1,3,608,1152]/[1,5,14364]，调用方无需改 dtype；只为 monster 做输出解码，旧模型多出的 rope 类直接忽略）。
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))       # 根目录 config.py
import config as cfg  # noqa: E402  项目根目录唯一配置
MODELS_DIR = cfg.MODELS_DIR
from logger import get_logger  # noqa: E402

log = get_logger("vision")


# 1. 本调试图的配置
# =============================================================================
# 唯一视觉模型：项目根目录 models/ 下的单类模型（v3s fp16，非方形输入：高608×宽1152）
# fp16 只发生在模型图内部；ONNX 对外输入/输出仍声明为 tensor(float)，下面仍按 float32 送 blob。
MODEL_PATH = MODELS_DIR / "mc_vision_v3s_fp16.onnx"

# 只把这块活动带送进模型；坐标是客户区坐标 (x, y, 宽, 高)
INFER_ROI = tuple(int(v) for v in cfg.INFER_ROI)

# monster 置信度门槛
MONSTER_CONF_THRESHOLD = float(cfg.YOLO_CONF_THRESHOLD)          # 0.40

# 同类去重（不同类别互不抑制）
NMS_IOU_THRESHOLD = float(cfg.YOLO_NMS_IOU_THRESHOLD)            # 0.30
# 单帧最多保留多少个 monster 框
MAX_DETECTIONS = {"monster": int(cfg.YOLO_MAX_DETECTIONS)}


# 2. 推理结果
# =============================================================================
# 核心承认的模型类别名（颜色/画框只属于 debug.py，核心不依赖任何显示常量）
OUTPUT_CLASS_NAMES = ("monster",)


@dataclass
class Detection:
    cls_name: str          # 仅 "monster"
    conf: float            # 置信度 0~1，只用于显示数字
    x1: float              # 以下均为游戏客户区像素坐标
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class RawMonsterCandidate:
    """诊断专用：阈值/NMS 之前的原始 monster 候选，只读，绝不进入正式检测/目标记忆/出招。"""
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    source: str            # "pre_nms"=普通导出阈值/NMS前；"model_rows"=端到端模型已输出的行（模型内可能已过滤）


def _parse_class_names(meta_map: dict) -> dict[int, str]:
    """从 ONNX 元数据里解析 ultralytics 导出的 names，如 "{0: 'monster'}"；旧模型可含多余类别。"""
    raw = meta_map.get("names", "") if meta_map else ""
    if not raw:
        return {}
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return {}
    if isinstance(parsed, dict):
        try:
            return {int(k): str(v) for k, v in parsed.items()}
        except (TypeError, ValueError):
            return {}
    if isinstance(parsed, (list, tuple)):
        return {i: str(v) for i, v in enumerate(parsed)}
    return {}


def _cap_per_class(scores: np.ndarray, cls_ids: np.ndarray, max_det: dict[str, int],
                   names: dict[int, str]) -> list[int]:
    """模型已内置 NMS（端到端导出）时只需按类别限制单帧保留数量，返回保留下标（置信度从高到低）。"""
    keep: list[int] = []
    for cid in np.unique(cls_ids):
        idx = np.flatnonzero(cls_ids == cid)
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        limit = int(max_det.get(names.get(int(cid), ""), 1))
        keep.extend(int(i) for i in idx[:limit])
    keep.sort(key=lambda k: (-float(scores[k]), k))
    return keep


def _nms_per_class(boxes_xyxy: np.ndarray, scores: np.ndarray, cls_ids: np.ndarray,
                   iou_threshold: float, max_det: dict[str, int],
                   names: dict[int, str]) -> list[int]:
    """按类别做贪心非极大值抑制：同类框 IoU > 阈值即视为重复，返回保留下标（置信度从高到低）。"""
    kept: list[int] = []
    for cid in np.unique(cls_ids):
        idx = np.flatnonzero(cls_ids == cid)
        order = idx[np.argsort(-scores[idx], kind="stable")]
        limit = int(max_det.get(names.get(int(cid), ""), 1))
        kept_this_class = 0
        while order.size > 0 and kept_this_class < limit:
            best = int(order[0])
            kept.append(best)
            kept_this_class += 1
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes_xyxy[best, 0], boxes_xyxy[rest, 0])
            yy1 = np.maximum(boxes_xyxy[best, 1], boxes_xyxy[rest, 1])
            xx2 = np.minimum(boxes_xyxy[best, 2], boxes_xyxy[rest, 2])
            yy2 = np.minimum(boxes_xyxy[best, 3], boxes_xyxy[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_best = (boxes_xyxy[best, 2] - boxes_xyxy[best, 0]) * (boxes_xyxy[best, 3] - boxes_xyxy[best, 1])
            area_rest = (boxes_xyxy[rest, 2] - boxes_xyxy[rest, 0]) * (boxes_xyxy[rest, 3] - boxes_xyxy[rest, 1])
            iou = inter / np.maximum(area_best + area_rest - inter, 1e-9)
            order = rest[iou <= iou_threshold]   # 与旧 vision._nms 一致：严格大于阈值才压掉
    kept.sort(key=lambda k: (-float(scores[k]), k))
    return kept


# =============================================================================
# 3. 通用 YOLO ONNX 检测器（onnxruntime-directml）
# =============================================================================
class YoloOnnxModel:
    """只负责：letterbox -> DirectML 推理 -> 解码/阈值过滤/NMS -> 客户区坐标的 Detection 列表。

    兼容两类导出：
      * 普通导出 [1, 4+类别数, N]（输出 4 坐标 + 各类别分数，只解码已配置的 monster，需过滤 + NMS）；
      * 端到端导出 [1, M, 6]（[x1,y1,x2,y2,conf,cls]，模型内已做 NMS），只做过滤 + 数量上限。
    输入尺寸从模型本身读取（输入 [1,3,H,W]；mc_vision_v3s(_fp16) 为高608×宽1152，letterbox 按高、宽分别适配）；只有动态维度才回退到 config.YOLO_INPUT_SIZE。
    fp16 模型对外仍是 float32 输入输出，_decode 统一转 float32 再计算，阈值/NMS 不受半精度影响。
    """

    def __init__(self, model_path: Path, display_name: str, conf_thresholds: dict[str, float],
                 max_detections: dict[str, int], nms_iou: float) -> None:
        self.model_path = Path(model_path)
        self.display_name = display_name
        self.conf_thresholds = {str(k): float(v) for k, v in conf_thresholds.items()}
        self.max_detections = {str(k): int(v) for k, v in max_detections.items()}
        self.nms_iou = float(nms_iou)

        if not self.model_path.is_file():
            raise FileNotFoundError(f"找不到模型文件：{self.model_path}")

        available = ort.get_available_providers()
        if "DmlExecutionProvider" not in available:
            raise RuntimeError(
                "当前 onnxruntime 没有 DirectML 后端，只有：" + str(available) + "\n"
                "  请在项目虚拟环境里安装 onnxruntime-directml（不要和 CPU 版混装）。"
            )
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3   # 只显示错误，避免 ORT 提示刷屏
        try:
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=list(cfg.ORT_PROVIDERS)
            )
        except Exception as exc:
            raise RuntimeError(f"{display_name}: ONNX 模型加载失败：{self.model_path}\n  原始错误：{type(exc).__name__}: {exc}") from exc

        self.active_providers = list(self.session.get_providers())
        if "DmlExecutionProvider" not in self.active_providers:
            raise RuntimeError(
                f"{display_name}: DirectML 没有生效！实际加载的 ExecutionProvider = {self.active_providers}"
            )

        inputs = self.session.get_inputs()
        if not inputs:
            raise RuntimeError(f"{display_name}: 模型没有输入。")
        model_input = inputs[0]
        shape = list(model_input.shape)
        if len(shape) != 4:
            raise RuntimeError(f"{display_name}: 不支持的模型输入形状 {shape}；检测模型应为 [1, 3, 高, 宽]。")
        if isinstance(shape[1], int) and shape[1] != 3:
            raise RuntimeError(f"{display_name}: 模型输入通道应为 3 (RGB)，实际 {shape}。")
        self.input_name = model_input.name
        self.input_h = int(shape[2]) if isinstance(shape[2], int) and shape[2] > 0 else int(cfg.YOLO_INPUT_SIZE)
        self.input_w = int(shape[3]) if isinstance(shape[3], int) and shape[3] > 0 else int(cfg.YOLO_INPUT_SIZE)

        outputs = self.session.get_outputs()
        if not outputs:
            raise RuntimeError(f"{display_name}: 模型没有输出张量。")
        self.output_names = [outputs[0].name]
        output_shape = list(outputs[0].shape)

        raw_names = _parse_class_names(self.session.get_modelmeta().custom_metadata_map)
        if not raw_names:
            raise RuntimeError(f"{display_name}: 模型元数据里没有可解析的 names，无法确定类别编号对应关系。")
        missing = [name for name in self.conf_thresholds if name not in raw_names.values()]
        if missing:
            raise RuntimeError(f"{display_name}: 模型元数据类别是 {raw_names}，缺少本脚本需要的类别 {missing}。")
        self.names = raw_names

        # 预热：让 DirectML 首次编译发生在正式循环之前，并顺便确认模型真的能推理
        warm = np.zeros((1, 3, self.input_h, self.input_w), dtype=np.float32)
        t0 = time.perf_counter()
        try:
            self.session.run(self.output_names, {self.input_name: warm})
        except Exception as exc:
            raise RuntimeError(f"{display_name}: 模型已加载但预热推理失败：{type(exc).__name__}: {exc}") from exc
        warm_ms = (time.perf_counter() - t0) * 1000.0

        log.info(f"已加载 {self.model_path.name}（{self.display_name}）")
        log.info(f"ExecutionProvider : {self.active_providers}")
        log.info(f"输入 {self.input_name} {shape} -> 实际推理尺寸（高×宽）{self.input_h}×{self.input_w}")
        log.info(f"输出 {self.output_names[0]} {output_shape}")
        log.info(f"类别：{self.names}")
        log.info(f"DirectML 预热完成，耗时 {warm_ms:.1f} ms")

    # ------------------------------------------------------------------ 推理
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """输入完整客户区 BGR 帧；只把 INFER_ROI 送进模型，返回客户区坐标的正式 Detection 列表。"""
        return self._detect_impl(frame_bgr, None)

    def detect_with_raw(self, frame_bgr: np.ndarray) -> tuple[list[Detection], list[RawMonsterCandidate]]:
        """与 detect 同一次推理：正式 Detection 列表完全不变，另附只供遮挡诊断的原始 monster 候选。"""
        raw_candidates: list[RawMonsterCandidate] = []
        detections = self._detect_impl(frame_bgr, raw_candidates)
        return detections, raw_candidates

    def _detect_impl(self, frame_bgr: np.ndarray, raw_candidates: list[RawMonsterCandidate] | None) -> list[Detection]:
        """输入完整客户区 BGR 帧；只把 INFER_ROI 送进模型，返回客户区坐标的 Detection 列表。"""
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(f"{self.display_name}: 需要 BGR 三通道画面，实际 shape={getattr(frame_bgr, 'shape', None)}")
        rx, ry, rw, rh = INFER_ROI
        frame_h, frame_w = frame_bgr.shape[:2]
        if rx < 0 or ry < 0 or rw <= 1 or rh <= 1 or rx + rw > frame_w or ry + rh > frame_h:
            raise ValueError(f"{self.display_name}: 画面 {frame_w}x{frame_h} 不包含配置的 ROI {INFER_ROI}")
        roi_bgr = np.ascontiguousarray(frame_bgr[ry:ry + rh, rx:rx + rw])
        roi_h, roi_w = roi_bgr.shape[:2]

        # 3.1 等比缩放 + 居中灰边（letterbox），不拉伸目标形状
        scale = min(self.input_w / float(roi_w), self.input_h / float(roi_h))
        new_w = max(1, int(round(roi_w * scale)))
        new_h = max(1, int(round(roi_h * scale)))
        resized = cv2.resize(roi_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (new_w, new_h) != (roi_w, roi_h) else roi_bgr
        pad_left = (self.input_w - new_w) // 2
        pad_top = (self.input_h - new_h) // 2
        pad_right = self.input_w - new_w - pad_left
        pad_bottom = self.input_h - new_h - pad_top
        if pad_top or pad_bottom or pad_left or pad_right:
            canvas = cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right,
                                        cv2.BORDER_CONSTANT, value=(114, 114, 114))
        else:
            canvas = resized

        # 3.2 BGR -> RGB, /255, HWC -> NCHW, float32（YOLO 标准输入）
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None, ...])

        outputs = self.session.run(self.output_names, {self.input_name: blob})
        return self._decode(outputs[0], roi_w, roi_h, scale, pad_left, pad_top, rx, ry,
                            raw_candidates=raw_candidates)

    def _decode(self, raw, roi_w: int, roi_h: int, scale: float, pad_left: int, pad_top: int,
                roi_x: int, roi_y: int, *, raw_candidates: list[RawMonsterCandidate] | None = None) -> list[Detection]:
        raw_shape = np.asarray(raw).shape
        out = np.asarray(raw, dtype=np.float32)
        if out.ndim == 3:
            out = out[0]
        if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] < 5:
            raise RuntimeError(f"{self.display_name}: 无法解析的模型输出形状 {raw_shape}；期望 YOLO 检测头输出。")
        rows, cols = out.shape
        raw_boxes = raw_scores = None
        raw_source = ""
        diag_floor = float(cfg.TARGET_MEMORY_DIAG_MIN_CONF)

        if cols == 6 and rows <= int(cfg.YOLO_END2END_MAX_ROWS):
            # 端到端模型：每行 [x1, y1, x2, y2, 置信度, 类别]，已在导出图里做过 NMS
            boxes = out[:, :4].astype(np.float32)
            scores = np.asarray(out[:, 4], dtype=np.float32).reshape(-1)
            cls_ids = np.rint(out[:, 5]).astype(np.int32)
            if raw_candidates is not None:
                # 端到端只能看到模型已吐出的行；模型内部更低分的框/内部NMS不可见，source 明示。
                raw_mask = np.array(
                    [self.names.get(int(c)) in OUTPUT_CLASS_NAMES and float(s) >= diag_floor for c, s in zip(cls_ids, scores)],
                    dtype=bool,
                )
                if np.any(raw_mask):
                    raw_boxes, raw_scores, raw_source = boxes[raw_mask], scores[raw_mask], "model_rows"
            thresholds = np.array(
                [float(self.conf_thresholds.get(self.names.get(int(c), ""), np.inf)) for c in cls_ids],
                dtype=np.float32,
            )
            keep_mask = np.isfinite(thresholds) & (scores >= thresholds)
            boxes, scores, cls_ids = boxes[keep_mask], scores[keep_mask], cls_ids[keep_mask]
            if len(scores) == 0:
                boxes = np.empty((0, 4), dtype=np.float32)
                keep = np.empty(0, dtype=np.int64)
            else:
                keep = _cap_per_class(scores, cls_ids, self.max_detections, self.names)
            boxes, scores, cls_ids = boxes[keep], scores[keep], cls_ids[keep]
        else:
            # 普通导出：[4+类别数, 候选框数]（如 [6, 18900]）；也兼容已经转置成 [候选框数, 4+类别数] 的情况
            pred = out.T if (rows <= 512 and cols > rows) else out
            if pred.shape[1] < 5:
                raise RuntimeError(f"{self.display_name}: 无法解析的模型输出形状 {raw_shape}：最后一维至少要有 4 个坐标 + 类别分数。")
            num_classes = pred.shape[1] - 4
            xywh = pred[:, :4].astype(np.float32)
            class_scores = pred[:, 4:].astype(np.float32)

            # 每个类别列对应的置信度门槛；未配置门槛的列阈值记为 inf（永不通过）
            col_thresholds = np.full(num_classes, np.inf, dtype=np.float32)
            for col in range(num_classes):
                cname = self.names.get(col)
                if cname is not None and cname in self.conf_thresholds:
                    col_thresholds[col] = float(self.conf_thresholds[cname])

            score_cols = np.argmax(class_scores, axis=1)
            scores_all = class_scores[np.arange(class_scores.shape[0]), score_cols]
            if raw_candidates is not None:
                # 诊断：正式阈值过滤与手写 NMS 之前的原始 monster 候选（含 0.1~0.5 低分与被 NMS 抑制的高分）。
                # 按类别列向量化筛选（普通导出候选约1.9万列，不能每列走 Python 循环拖慢实机帧率）。
                raw_mask = np.zeros(score_cols.shape[0], dtype=bool)
                for col in range(num_classes):
                    if self.names.get(col) in OUTPUT_CLASS_NAMES:
                        raw_mask |= (score_cols == col) & (scores_all >= diag_floor)
                if np.any(raw_mask):
                    rxy = xywh[raw_mask]
                    raw_boxes = np.empty_like(rxy)
                    raw_boxes[:, 0] = rxy[:, 0] - rxy[:, 2] / 2.0
                    raw_boxes[:, 1] = rxy[:, 1] - rxy[:, 3] / 2.0
                    raw_boxes[:, 2] = rxy[:, 0] + rxy[:, 2] / 2.0
                    raw_boxes[:, 3] = rxy[:, 1] + rxy[:, 3] / 2.0
                    raw_scores, raw_source = scores_all[raw_mask], "pre_nms"
            keep_mask = np.isfinite(col_thresholds[score_cols]) & (scores_all >= col_thresholds[score_cols])
            if not np.any(keep_mask):
                boxes = np.empty((0, 4), dtype=np.float32)
                scores = np.empty(0, dtype=np.float32)
                cls_ids = np.empty(0, dtype=np.int32)
                keep = np.empty(0, dtype=np.int64)
            else:
                xywh = xywh[keep_mask]
                scores = scores_all[keep_mask].astype(np.float32)
                cls_ids = score_cols[keep_mask].astype(np.int32)

            # 中心点 xywh -> 左上/右下 xyxy（仍是模型输入坐标）
            boxes = np.empty_like(xywh)
            boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2.0
            boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2.0
            boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2.0
            boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2.0

            keep = _nms_per_class(boxes, scores, cls_ids, self.nms_iou, self.max_detections, self.names)
            boxes, scores, cls_ids = boxes[keep], scores[keep], cls_ids[keep]

        # 诊断原始候选反向 letterbox 到客户区；与正式 detections 分开，绝不混入正式列表。
        if raw_candidates is not None and raw_boxes is not None and len(raw_scores):
            rx1 = np.clip((raw_boxes[:, 0] - pad_left) / scale, 0.0, float(roi_w))
            ry1 = np.clip((raw_boxes[:, 1] - pad_top) / scale, 0.0, float(roi_h))
            rx2 = np.clip((raw_boxes[:, 2] - pad_left) / scale, 0.0, float(roi_w))
            ry2 = np.clip((raw_boxes[:, 3] - pad_top) / scale, 0.0, float(roi_h))
            for i in np.flatnonzero(((rx2 - rx1) > 1.0) & ((ry2 - ry1) > 1.0)):
                raw_candidates.append(RawMonsterCandidate(
                    x1=float(rx1[i] + roi_x), y1=float(ry1[i] + roi_y),
                    x2=float(rx2[i] + roi_x), y2=float(ry2[i] + roi_y),
                    score=float(raw_scores[i]), source=raw_source,
                ))
            raw_candidates.sort(key=lambda c: -c.score)

        if len(scores) == 0:
            return []

        # 3.3 反向 letterbox：模型输入坐标 -> ROI 坐标 -> 客户区坐标
        x1 = (boxes[:, 0] - pad_left) / scale
        y1 = (boxes[:, 1] - pad_top) / scale
        x2 = (boxes[:, 2] - pad_left) / scale
        y2 = (boxes[:, 3] - pad_top) / scale
        x1 = np.clip(x1, 0.0, float(roi_w))
        y1 = np.clip(y1, 0.0, float(roi_h))
        x2 = np.clip(x2, 0.0, float(roi_w))
        y2 = np.clip(y2, 0.0, float(roi_h))
        box_w, box_h = x2 - x1, y2 - y1
        valid = (box_w > 1.0) & (box_h > 1.0)

        detections: list[Detection] = []
        for i in np.flatnonzero(valid):
            cname = self.names.get(int(cls_ids[i]))
            if cname is None or cname not in OUTPUT_CLASS_NAMES:
                continue
            detections.append(Detection(
                cls_name=cname,
                conf=float(scores[i]),
                x1=float(x1[i] + roi_x),
                y1=float(y1[i] + roi_y),
                x2=float(x2[i] + roi_x),
                y2=float(y2[i] + roi_y),
            ))
        detections.sort(key=lambda d: -d.conf)
        return detections
