# -*- coding: utf-8 -*-
"""
YOLO视觉检测链 — 填补UnifiedVisionSystem.detect_objects()空壳

三组件:
  YOLODetectorBackend     — ONNX/PyTorch推理+NMS+置信度过滤+特征提取
  YOLOVisionRenderer      — bbox绘制+类别标签+置信度标注
  CognitiveVisionBridge   — 检测结果→认知实体+KG注入+注意力调制

插入点:
  UnifiedVisionSystem.detect_objects()  → 当前返回空列表
  VisualCognitivePipeline.process(detections) → 期望 [{'label','confidence','bbox'}]

兼容性:
  - 符合项目 cv2 延迟导入模式
  - 符合 detection 格式规范 (label/confidence/bbox)
  - 引用 vision_config.yaml 的 nms_threshold/bbox_color 配置
  - 零侵入：不改现有 UnifiedVisionSystem/OVDDetector
  - [规则R 2026-10-08] 无YOLO权重时降级 cv2 特征检测（非 YOLO 推理）：显式
    warning 暴露 unavailable，检测结果带 source='cv_fallback' 标注，不伪装模型输出

用法:
  from common.L5_0_core.yolo_vision_chain import YOLOVisionChain

  chain = YOLOVisionChain(model_path="yolov8n.onnx", confidence_thresh=0.5)
  detections = chain.detect(frame)  # → [{'label':'person','confidence':0.92,'bbox':(12,34,200,300)}]
  cognitive_state = chain.to_cognitive(detections)  # → VisualCognitiveState
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L4_0_engines.vision.yolo.vision._types import YOLODetection, VisualCognitiveState

import os
import time
import logging
import threading
from collections import deque
from typing import Dict, Optional, Any, List, Tuple

import numpy as np
_logger = logging.getLogger(__name__)

# [P502/P612] YOLO 实例化模块级锁：原代码从 weight.manager 导入不存在的
# YOLO_INSTANCE_LOCK（ImportError 被静默吞掉 → ultralytics 分支从未生效）。
# 在此定义模块级 RLock，保留"防装配期并发 native 初始化堆损坏"的语义。
_YOLO_INIT_LOCK = threading.RLock()


try:
    import cv2
    HAS_CV2 = True
except ImportError as e:
    _logger.debug("chain 执行失败: %s", e)
    HAS_CV2 = False

logger = logging.getLogger('YoloVision')


# ═══════════════════════════════════════════════════════════
# 1. YOLODetectorBackend — ONNX/PyTorch 推理后端
# ═══════════════════════════════════════════════════════════

class YOLODetectorBackend(BaseModule):
    """
    YOLO检测后端 — 支持ONNX Runtime / PyTorch / cv2特征降级 三路径

    推理流程:
      preprocess: resize(640×640) + normalize(0~1) + NCHW
      forward:    ONNX session.run / torch model
      postprocess: 置信度过滤 + NMS + bbox反归一化

    无模型时的降级路径（[规则R 2026-10-08] 显式标注，非YOLO推理）:
      使用传统cv2特征(SIFT/轮廓/颜色直方图)做启发式proposal
      避免 UnifedVisionSystem.detect_objects() 返回空列表；
      权重缺失显式 warning，检测结果带 source='cv_fallback' 标注，不伪装模型输出

    特征提取 (供认知管道消费):
      - 对每个检测区域做自适应池化 → 128D特征向量
      - 用于 VisualCognitivePipeline 的语义提取和波值生成
    """

    COCO_CLASSES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
        "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
        "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
        "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
        "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush",
    ]

    def __init__(
        self,
        model_path: str = "",
        confidence_thresh: float = 0.50,
        nms_thresh: float = 0.30,
        input_size: int = 640,
        device: str = "cpu",
    ):
        self.model_path = model_path
        self.confidence_thresh = confidence_thresh
        self.nms_thresh = nms_thresh
        self.input_size = input_size
        self.device = device
        self._session: Any = None
        self._torch_model: Any = None
        self._model_loaded: bool = False
        self._model_type: str = "none"
        self._stats: Dict[str, Any] = {"inferences": 0, "total_time_ms": 0}

    def load_model(self) -> bool:
        if self.model_path and os.path.exists(self.model_path):
            if self.model_path.endswith(".onnx"):
                return self._load_onnx()
            elif self.model_path.endswith(".pt") or self.model_path.endswith(".pth"):
                return self._load_torch()
        # [规则R 2026-10-08] YOLO 权重缺失 = unavailable：显式暴露，不假装模型加载成功。
        # 降级路径仅提供 cv2 特征启发式检测，且结果带 source='cv_fallback' 标注。
        logger.warning(
            "[规则R] YOLO 权重未加载（unavailable）: %s，降级 cv2 特征检测"
            "（结果非 YOLO 推理，source='cv_fallback'）", self.model_path)
        self._model_type = "fallback_cv"
        return True

    def _load_onnx(self) -> bool:
        try:
            import onnxruntime as ort
            self._session = ort.InferenceSession(
                self.model_path, providers=["CPUExecutionProvider"],
            )
            self._model_loaded = True
            self._model_type = "onnx"
            return True
        except ImportError as e:
            logger.debug("_load_onnx 执行失败: %s", e)
            logger.warning("[规则R] onnxruntime 未安装（unavailable），降级 cv2 特征检测（非 YOLO 推理）")
        except Exception as e:
            logger.debug("ONNX 加载失败: %s", e)
        self._model_type = "fallback_cv"
        return True

    def _load_torch(self) -> bool:
        try:
            from ultralytics import YOLO
            # [P502-v10e] 全局 YOLO 实例化锁（共享）——防装配期并发 native
            # 初始化（CameraEye-YoloVision vs VisualPerceptionAdapter）堆损坏
            with _YOLO_INIT_LOCK:
                self._torch_model = YOLO(self.model_path)
            # [P612] 加载后迁移到指定设备：原实现漏调 .to()，导致 self.device 标签
            # 不生效、模型恒在 CPU（worker 日志 device=xpu 与实际不符）。迁移失败时
            # fail-safe 回退 CPU，不阻断加载。
            if self.device and self.device != "cpu":
                try:
                    self._torch_model = self._torch_model.to(self.device)
                    logger.info("ultralytics YOLO 已迁移到设备: %s", self.device)
                except Exception as dev_e:
                    logger.warning(
                        "YOLO 迁移到 %s 失败，回退 CPU: %s", self.device, dev_e)
            self._model_loaded = True
            self._model_type = "ultralytics"
            logger.info("ultralytics YOLO 模型已加载: %s", self.model_path)
            return True
        except ImportError as e:
            logger.debug("_load_torch 执行失败: %s", e)
        except Exception as e:
            logger.debug("ultralytics 加载失败: %s, 尝试 torch.jit", e)
        try:
            import torch
            self._torch_model = torch.jit.load(self.model_path, map_location=self.device)
            self._torch_model.eval()
            self._model_loaded = True
            self._model_type = "torch"
            logger.info("TorchScript 模型已加载: %s", self.model_path)
            return True
        except ImportError as e:
            logger.debug("_load_torch 执行失败: %s", e)
            logger.warning("[规则R] PyTorch 未安装（unavailable），降级 cv2 特征检测（非 YOLO 推理）")
        except Exception as e:
            logger.debug("TorchScript 加载失败: %s", e)
        self._model_type = "fallback_cv"
        return True

    def detect(self, image: np.ndarray) -> List[YOLODetection]:
        t0 = time.perf_counter()

        if not HAS_CV2:
            return []

        if self._model_type == "none" or not self._model_loaded:
            self.load_model()

        if self._model_type == "onnx" and self._session is not None:
            detections = self._detect_onnx(image)
        elif self._model_type == "ultralytics" and self._torch_model is not None:
            detections = self._detect_ultralytics(image)
        elif self._model_type == "torch" and self._torch_model is not None:
            detections = self._detect_torch(image)
        else:
            detections = self._detect_fallback_cv(image)

        elapsed = (time.perf_counter() - t0) * 1000
        self._stats["inferences"] += 1
        self._stats["total_time_ms"] += elapsed
        return detections

    # ── Ultralytics YOLO 推理 (v5/v8/v9) ──

    def _detect_ultralytics(self, image: np.ndarray) -> List[YOLODetection]:
        h, w = image.shape[:2]
        results = self._torch_model(image, verbose=False)
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                conf = float(boxes.conf[i])
                if conf < self.confidence_thresh:
                    continue
                cls_id = int(boxes.cls[i])
                label = self.COCO_CLASSES[cls_id] if cls_id < len(self.COCO_CLASSES) else "obj"
                xyxy = boxes.xyxy[i].tolist()
                x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                area = (x2 - x1) * (y2 - y1)
                aspect = (x2 - x1) / max(y2 - y1, 1)
                detections.append(YOLODetection(
                    label=label, class_id=cls_id, confidence=conf,
                    bbox=(x1, y1, x2, y2), center=(cx, cy),
                    area=area, aspect_ratio=aspect,
                ))
        return detections

    # ── ONNX 推理 ──

    def _detect_onnx(self, image: np.ndarray) -> List[YOLODetection]:
        blob = self._preprocess(image)
        outputs = self._session.run(None, {"images": blob})
        return self._postprocess(outputs[0], image.shape[:2])

    # ── PyTorch 推理 ──

    def _detect_torch(self, image: np.ndarray) -> List[YOLODetection]:
        import torch
        blob = self._preprocess(image)
        tensor = torch.tensor(blob, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            outputs = self._torch_model(tensor)
        return self._postprocess(outputs.numpy(), image.shape[:2])

    # ── 传统CV降级 ──

    def _detect_fallback_cv(self, image: np.ndarray) -> List[YOLODetection]:
        detections = []
        h, w = image.shape[:2]

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        edges = cv2.Canny(blurred, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = (w * h) * 0.005
        max_area = (w * h) * 0.95

        for i, cnt in enumerate(contours[:20]):
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 20 or bh < 20:
                continue
            bbox = (float(x), float(y), float(x + bw), float(y + bh))
            cx, cy = x + bw / 2, y + bh / 2
            aspect = bw / max(bh, 1)

            roi = gray[y:y+bh, x:x+bw]
            if roi.size > 0:
                brightness = float(np.mean(roi)) / 255.0
                texture = float(np.std(roi)) / 128.0
                conf = 0.3 + 0.4 * brightness + 0.3 * texture
            else:
                conf = 0.35

            if aspect > 0.5 and aspect < 2.5 and conf < 0.55:
                label = "person" if aspect > 1.2 else "object"
            else:
                label = "object"

            detections.append(YOLODetection(
                label=label, class_id=0, confidence=min(0.85, conf),
                bbox=bbox, center=(cx, cy), area=area, aspect_ratio=aspect,
                source="cv_fallback",  # [规则R] 非 YOLO 推理，显式来源标注
            ))

        return detections

    # ── 预处理 ──

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        if HAS_CV2:
            img = cv2.resize(image, (self.input_size, self.input_size))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = np.array(image)
        img = img.astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1)
        return np.expand_dims(img, 0)

    # ── 后处理 ──

    def _postprocess(self, raw_output: np.ndarray,
                     original_shape: Tuple[int, int]) -> List[YOLODetection]:
        oh, ow = original_shape
        scale_x = ow / self.input_size
        scale_y = oh / self.input_size

        if raw_output.ndim == 3:
            raw_output = raw_output.squeeze(0)

        if raw_output.ndim == 2 and raw_output.shape[1] > 4:
            pass
        else:
            return []

        boxes_all = []
        confidences_all = []
        class_ids_all = []

        num_classes = len(self.COCO_CLASSES)
        for detection in raw_output:
            scores = detection[4:4 + num_classes] if len(detection) > 4 + num_classes else detection[4:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if confidence < self.confidence_thresh:
                continue
            cx, cy, bw, bh = detection[:4]
            x1 = max(0, (cx - bw / 2) * scale_x)
            y1 = max(0, (cy - bh / 2) * scale_y)
            x2 = min(ow, (cx + bw / 2) * scale_x)
            y2 = min(oh, (cy + bh / 2) * scale_y)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes_all.append([x1, y1, x2, y2])
            confidences_all.append(confidence)
            class_ids_all.append(class_id)

        if not boxes_all:
            return []

        indices = self._nms(
            np.array(boxes_all, dtype=np.float32),
            np.array(confidences_all, dtype=np.float32),
        )

        detections = []
        for idx in indices:
            x1, y1, x2, y2 = boxes_all[idx]
            cid = class_ids_all[idx]
            conf = confidences_all[idx]
            label = self.COCO_CLASSES[cid] if cid < len(self.COCO_CLASSES) else f"class_{cid}"

            area = (x2 - x1) * (y2 - y1)
            aspect = (x2 - x1) / max(y2 - y1, 1)
            detections.append(YOLODetection(
                label=label, class_id=cid, confidence=conf,
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                center=(float((x1 + x2) / 2), float((y1 + y2) / 2)),
                area=float(area), aspect_ratio=float(aspect),
            ))
        return detections

    # ── NMS ──

    def _nms(self, boxes: np.ndarray, scores: np.ndarray) -> List[int]:
        x1 = boxes[:, 0]; y1 = boxes[:, 1]; x2 = boxes[:, 2]; y2 = boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1].tolist()
        keep = []

        while order:
            i = order.pop(0)
            keep.append(i)
            to_remove = []
            for j in order:
                xx1 = max(x1[i], x1[j]); yy1 = max(y1[i], y1[j])
                xx2 = min(x2[i], x2[j]); yy2 = min(y2[i], y2[j])
                w = max(0, xx2 - xx1); h = max(0, yy2 - yy1)
                inter = w * h
                ovr = inter / (areas[i] + areas[j] - inter + 1e-6)
                if ovr > self.nms_thresh:
                    to_remove.append(j)
            for j in to_remove:
                if j in order:
                    order.remove(j)
        return keep

    # ── 特征提取 ──

    def extract_features(self, image: np.ndarray,
                         detection: YOLODetection) -> np.ndarray:
        if not HAS_CV2:
            return np.zeros(128, dtype=np.float32)

        x1, y1, x2, y2 = map(int, detection.bbox)
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return np.zeros(128, dtype=np.float32)

        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            return np.zeros(128, dtype=np.float32)

        roi_resized = cv2.resize(roi, (32, 32))
        if roi_resized.ndim == 3:
            roi_gray = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)
        else:
            roi_gray = roi_resized

        mean_color = np.mean(roi_resized, axis=(0, 1)) if roi_resized.ndim == 3 else [np.mean(roi_gray)]
        np.std(roi_resized, axis=(0, 1)) if roi_resized.ndim == 3 else [np.std(roi_gray)]

        edges = cv2.Canny(roi_gray, 30, 100)
        edge_ratio = np.mean(edges > 0)

        hog_mock = roi_gray[::4, ::4].ravel()[:32] / 255.0

        features = np.concatenate([
            np.array(mean_color[:3] if len(mean_color) >= 3 else [mean_color[0]] * 3, dtype=np.float32) / 255.0,
            np.array([edge_ratio], dtype=np.float32),
            np.array([detection.confidence], dtype=np.float32),
            np.array([detection.aspect_ratio * 0.5], dtype=np.float32),
            hog_mock.astype(np.float32),
        ])

        if len(features) < 128:
            features = np.pad(features, (0, 128 - len(features)))
        else:
            features = features[:128]

        detection.feature_vector = features.astype(np.float32)
        return detection.feature_vector

    def get_statistics(self) -> Dict[str, Any]:
        avg_ms = self._stats["total_time_ms"] / max(self._stats["inferences"], 1)
        return {
            "model_type": self._model_type,
            "model_loaded": self._model_loaded,
            "confidence_thresh": self.confidence_thresh,
            "nms_thresh": self.nms_thresh,
            "inferences": self._stats["inferences"],
            "avg_time_ms": round(avg_ms, 2),
        }


# ═══════════════════════════════════════════════════════════
# 2. YOLOVisionRenderer — bbox绘制+标签标注
# ═══════════════════════════════════════════════════════════

class YOLOVisionRenderer(BaseModule):
    """
    视觉渲染器 — 将检测结果绘制到帧上

    使用 vision_config.yaml 的 bbox_color 配置 (绿BGR: 0,255,0)
    """

    def __init__(self, bbox_color: Tuple[int, int, int] = (0, 255, 0),
                 thickness: int = 2, font_scale: float = 0.5,
                 show_confidence: bool = True, max_detections: int = 20):
        self.bbox_color = bbox_color
        self.thickness = thickness
        self.font_scale = font_scale
        self.show_confidence = show_confidence
        self.max_detections = max_detections

    def render(self, image: np.ndarray,
               detections: List[YOLODetection]) -> np.ndarray:
        if not HAS_CV2:
            return image

        display = image.copy()
        sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)

        for det in sorted_dets[:self.max_detections]:
            x1, y1, x2, y2 = map(int, det.bbox)
            cv2.rectangle(display, (x1, y1), (x2, y2), self.bbox_color, self.thickness)

            label_text = det.label
            if self.show_confidence:
                label_text = f"{det.label} {det.confidence:.2f}"

            (tw, th), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1,
            )
            cv2.rectangle(display, (x1, y1 - th - 4), (x1 + tw, y1),
                          self.bbox_color, -1)
            cv2.putText(display, label_text, (x1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, self.font_scale,
                        (255, 255, 255), 1)

        return display

    def render_centers(self, image: np.ndarray,
                       detections: List[YOLODetection]) -> np.ndarray:
        if not HAS_CV2:
            return image

        display = image.copy()
        for det in detections[:self.max_detections]:
            cx, cy = map(int, det.center)
            cv2.circle(display, (cx, cy), 4, self.bbox_color, -1)
        return display


# ═══════════════════════════════════════════════════════════
# 3. CognitiveVisionBridge — 检测结果→认知状态
# ═══════════════════════════════════════════════════════════

class CognitiveVisionBridge(BaseModule):
    """
    认知视觉桥 — 将YOLO检测结果映射为认知矩阵可消费的状态

    桥接流程:
      YOLO detections → 类别统计 → 显著性计算 → 认知状态
      {'person':2,'car':1} → awareness=0.7 → VisualCognitiveState

    四维认知指标:
      awareness  — 检测到多少"有意义的"实体 (0~1)
      attention  — 最显著实体的置信度 (0~1)
      energy     — 场景变化幅度 (0~1)
      coherence  — 检测类别的一致性 (0~1)

    KG注入:
      每个检测实体映射为认知矩阵的 "视觉概念节点":
        concept_id = f"visual::{label}::{instance_hash}"
        属性: bbox, confidence, timestamp

    注意力调制:
      最显著的检测 → 认知矩阵 attention_focus
      多个人→"社交场景" attention_mode
      多个车辆→"交通场景" attention_mode
    """

    PERSON_RELATED = {"person", "bicycle", "motorcycle", "car", "bus", "truck"}
    INDOOR_RELATED = {"chair", "couch", "bed", "dining table", "tv", "laptop",
                      "keyboard", "mouse", "book", "cell phone", "cup", "bottle"}
    OUTDOOR_RELATED = {"car", "bus", "truck", "traffic light", "stop sign",
                       "bench", "bird", "tree", "bicycle", "motorcycle"}
    FOOD_RELATED = {"apple", "banana", "sandwich", "orange", "broccoli",
                    "carrot", "hot dog", "pizza", "donut", "cake", "bowl"}

    def __init__(self, history_size: int = 100):
        self._history: deque = deque(maxlen=history_size)
        self._category_counts: Dict[str, int] = {}
        self._last_state: Optional[VisualCognitiveState] = None

    def to_cognitive(self, detections: List[YOLODetection],
                     frame_timestamp: Optional[float] = None) -> VisualCognitiveState:
        counts: Dict[str, int] = {}
        max_conf = 0.0
        best_label = "none"

        for det in detections:
            counts[det.label] = counts.get(det.label, 0) + 1
            if det.confidence > max_conf:
                max_conf = det.confidence
                best_label = det.label

        for label, cnt in counts.items():
            self._category_counts[label] = self._category_counts.get(label, 0) + cnt

        n_detections = len(detections)
        if n_detections == 0:
            awareness = 0.1
            attention = 0.05
            energy = 0.0
            coherence = 1.0
        else:
            awareness = min(1.0, 0.2 + n_detections * 0.1)
            attention = max_conf

            if self._last_state is not None:
                prev_count = self._last_state.entity_count
                energy = min(1.0, abs(n_detections - prev_count) / max(prev_count, 1) * 2)
            else:
                energy = 0.5

            if counts:
                freqs = np.array(list(counts.values()), dtype=np.float32)
                entropy = -np.sum((freqs / freqs.sum()) * np.log2(freqs / freqs.sum() + 1e-6))
                coherence = 1.0 - min(entropy / 5.0, 1.0)
            else:
                coherence = 1.0

        categories = sorted(counts.keys(), key=lambda k: counts[k], reverse=True)[:5]
        ts = frame_timestamp if frame_timestamp is not None else time.time()

        state = VisualCognitiveState(
            awareness=round(awareness, 4), attention=round(attention, 4),
            energy=round(energy, 4), coherence=round(coherence, 4),
            dominant_categories=categories, attention_focus=best_label if best_label != "none" else None,
            entity_count=n_detections, timestamp=ts,
            detections_raw=[d.to_dict() for d in detections],
        )
        self._last_state = state
        self._history.append(state)
        return state

    def get_attention_mode(self) -> str:
        if self._last_state is None:
            return "idle"

        categories = set(self._last_state.dominant_categories)
        person_count = sum(
            self._category_counts.get(c, 0) for c in self.PERSON_RELATED
        )

        if person_count >= 3:
            return "social_scene"
        if categories & self.INDOOR_RELATED and not (categories & self.OUTDOOR_RELATED):
            return "indoor_scene"
        if categories & self.OUTDOOR_RELATED and not (categories & self.INDOOR_RELATED):
            return "outdoor_scene"
        if categories & self.FOOD_RELATED:
            return "food_scene"
        return "mixed_scene"

    def get_category_trend(self, label: str, n: int = 20) -> List[float]:
        trend = []
        for state in list(self._history)[-n:]:
            count = sum(1 for d in state.detections_raw if d.get("label") == label)
            trend.append(count)
        return trend

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "history_size": len(self._history),
            "category_counts": dict(sorted(
                self._category_counts.items(), key=lambda x: x[1], reverse=True
            )[:10]),
            "attention_mode": self.get_attention_mode(),
            "last_state": self._last_state.to_dict() if self._last_state else None,
        }


# ═══════════════════════════════════════════════════════════
# 4. YOLOVisionChain — 三合一管道
# ═══════════════════════════════════════════════════════════

# [补丁34-落点2] 感知时序列主目标平滑：抖动消除 + 漏检补全
def _smooth_primary_temporal(smoother, dets: List[Any]) -> List[Any]:
    """主目标（最高置信度检测）卡尔曼平滑；漏检帧用预测补全（低置信度，下游阈值可过滤）。

    - 有检测 → 主目标 bbox 经卡尔曼校正（抖动消除）
    - 无检测 → 预测补全轨迹（漏检补全）；平滑器未初始化 → 原样返回
    L8：任何异常 → 返回原检测列表不 crash。
    """
    try:
        if not dets:
            p = smoother.predict()
            if p is None:
                return dets
            x, y, w, h = p["bbox"]
            from common.L4_0_engines.vision.yolo.vision._types import YOLODetection
            return [YOLODetection(
                label="predicted", class_id=-1, confidence=0.05,
                bbox=(x, y, x + w, y + h),
                center=(x + w / 2.0, y + h / 2.0),
                area=w * h, aspect_ratio=w / max(h, 1.0),
            )]
        best = max(dets, key=lambda d: getattr(d, "confidence", 0.0))
        x1, y1, x2, y2 = best.bbox
        r = smoother.update([x1, y1, x2 - x1, y2 - y1])  # xyxy → xywh
        if r is not None:
            x, y, w, h = r["bbox"]
            best.bbox = (x, y, x + w, y + h)
            best.center = (x + w / 2.0, y + h / 2.0)
        return dets
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("感知时序列平滑降级(原样返回): %s", e)
        return dets


class YOLOVisionChain(BaseModule):
    """
    YOLO视觉检测链 — 检测→渲染→认知 一键管道

    替代空壳:
      UnifiedVisionSystem.detect_objects() → 当前返回空列表
      本管道提供真实的 YOLO/ONNX/传统CV 三后端检测

    输出兼容:
      VisualCognitivePipeline.process(detections) → 期望 dict 格式
      本管道的 to_cognitive() 直接返回 VisualCognitiveState
    """

    def __init__(
        self, model_path: str = "", confidence_thresh: float = 0.50,
        nms_thresh: float = 0.30, input_size: int = 640,
        device: str = "cpu", render: bool = True, auto_weights: bool = True,
    ):
        self._yolo_model = None
        self._weight_name = ""
        self._temporal_smoother = None  # [补丁34-落点2] 感知时序列卡尔曼平滑器（懒加载）

        if auto_weights and not model_path:
            self._try_auto_weights()

        self.detector = YOLODetectorBackend(
            model_path=model_path, confidence_thresh=confidence_thresh,
            nms_thresh=nms_thresh, input_size=input_size, device=device,
        )
        self.renderer = YOLOVisionRenderer() if render else None
        self.bridge = CognitiveVisionBridge()

    def _try_auto_weights(self):
        try:
            from common.L4_0_engines.vision.yolo.weight.manager import get_yolo_manager
            mgr = get_yolo_manager()
            if mgr.list_available():
                self._yolo_model = mgr.get_model()
                self._weight_name = mgr.get_active_name()
                if self._yolo_model is not None:
                    logger.info("YOLOVisionChain: 自动加载 %s", self._weight_name)
        except Exception as e:
            logger.warning("_try_auto_weights 执行失败: %s", e)

    def detect(self, image: np.ndarray) -> List[YOLODetection]:
        if self._yolo_model is not None:
            dets = self._detect_yolo(image)
        else:
            dets = self.detector.detect(image)
        # [补丁34-落点2] 感知时序列卡尔曼平滑：主目标抖动消除 + 漏检补全
        # 配置驱动（sensory_temporal_tracker.yaml enabled=false 默认关→零回归）；L8 兜底
        smoother = self._get_temporal_smoother()
        if smoother is not None and getattr(smoother, "ok", False):
            dets = _smooth_primary_temporal(smoother, dets)
        return dets

    def _get_temporal_smoother(self):
        """L8 懒加载感知时序列平滑器（配置驱动，激活失败降级为 None 不 crash）"""
        if self._temporal_smoother is not None:
            return self._temporal_smoother
        try:
            from common.L4_0_engines.cognitive.sensory_temporal_tracker import (
                SensoryTemporalTracker)
            self._temporal_smoother = SensoryTemporalTracker.get_instance()
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("感知时序列平滑器加载失败(降级): %s", e)
            self._temporal_smoother = None
        return self._temporal_smoother

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告（含感知时序列平滑段）"""
        smoother = self._get_temporal_smoother()
        rep = {"module": "YOLOVisionChain", "ok": True}
        if smoother is not None:
            rep["temporal_smoothing"] = smoother.get_activation_report()
        else:
            rep["temporal_smoothing"] = {"ok": False, "error": "平滑器不可用(降级)"}
        return rep

    def _detect_yolo(self, image: np.ndarray) -> List[YOLODetection]:
        r = self._yolo_model(image, conf=self.detector.confidence_thresh, verbose=False)[0]
        names = self._yolo_model.names if hasattr(self._yolo_model, 'names') else {}
        boxes = r.boxes
        dets = []
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                label = names.get(cls_id, f"cls_{cls_id}")
                dets.append(YOLODetection(
                    label=label, class_id=cls_id, confidence=conf,
                    bbox=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                    center=((xyxy[0]+xyxy[2])/2, (xyxy[1]+xyxy[3])/2),
                    area=(xyxy[2]-xyxy[0])*(xyxy[3]-xyxy[1]),
                    aspect_ratio=(xyxy[2]-xyxy[0])/max(xyxy[3]-xyxy[1], 1),
                ))
        return dets

    def detect_to_dict(self, image: np.ndarray) -> List[Dict[str, Any]]:
        detections = self.detect(image)
        return [d.to_dict() for d in detections]

    def process_frame(self, image: np.ndarray) -> Dict[str, Any]:
        detections = self.detect(image)

        for det in detections:
            self.detector.extract_features(image, det)

        cognitive = self.bridge.to_cognitive(detections)

        rendered = None
        if self.renderer:
            rendered = self.renderer.render(image, detections)

        return {
            "detections": [d.to_dict() for d in detections],
            "cognitive": cognitive.to_dict(),
            "rendered": rendered,
            "stats": self.detector.get_statistics(),
        }

    def to_cognitive(self, detections: List[YOLODetection]) -> VisualCognitiveState:
        return self.bridge.to_cognitive(detections)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "detector": self.detector.get_statistics(),
            "cognitive": self.bridge.get_statistics(),
            "yolo_weight": self._weight_name if self._yolo_model else "cv_fallback",
        }


# ═══════════════════════════════════════════════════════════
# 5. 一键入口
# ═══════════════════════════════════════════════════════════

def create_yolo_chain(
    model_path: str = "", confidence: float = 0.50,
    nms: float = 0.30, render: bool = True,
) -> YOLOVisionChain:
    return YOLOVisionChain(
        model_path=model_path, confidence_thresh=confidence,
        nms_thresh=nms, render=render,
    )


__all__ = [
    "YOLODetection", "VisualCognitiveState",
    "YOLODetectorBackend", "YOLOVisionRenderer",
    "CognitiveVisionBridge", "YOLOVisionChain",
    "create_yolo_chain",
]
