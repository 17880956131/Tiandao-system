# -*- coding: utf-8 -*-
"""
统一检测格式适配器 — 对标 Supervision sv.Detections
=====================================================

对标 Supervision (Roboflow, 38K Stars, MIT):

  Supervision 核心:
    "sv.Detections 是模型无关的统一检测格式,
     支持 10+ 模型框架的转换器"

  Tiandao 适配:
    将 Tiandao 内部 5 种检测格式统一为一个 NumPy Detections 对象,
    对标 sv.Detections 的核心字段:
      - xyxy:    (N, 4) 边界框
      - confidence: (N,) 置信度
      - class_id:   (N,) 类别 ID
      - tracker_id: (N,) 追踪 ID (ByteTrack 后)
      - mask:       (N, H, W) 分割掩码 (可选)

  支持的格式转换:
    - YOLODetection 列表 → Detections
    - DetectionResult → Detections
    - DetectorOutput → Detections
    - DetectedObject 列表 → Detections
    - Dict 列表 → Detections
    - Ultralytics Results → Detections (精简, 无 torch 依赖)
    - NMS 后处理

用法:

  from systems.tiandao.vision.supervision_adapter import Detections
  dets = Detections.from_yolo_detections(yolo_dets)
  dets = dets[dets.confidence > 0.5]  # 过滤
  dets = dets[dets.area > 100]         # 小框过滤
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from common.L4_0_engines.vision.yolo.vision.chain import YOLODetection

logger = logging.getLogger(__name__)


@dataclass
class Detections:
    """统一检测结果容器 — 对标 sv.Detections

    模型无关的 NumPy 格式, 所有检测管道的单一数据结构。
    """

    xyxy: np.ndarray        # (N, 4) float32 — [x1, y1, x2, y2]
    confidence: np.ndarray  # (N,)  float32 — 置信度 [0, 1]
    class_id: np.ndarray    # (N,)  int32   — 类别 ID
    tracker_id: Optional[np.ndarray] = None   # (N,) int32 — ByteTrack ID
    mask: Optional[np.ndarray] = None         # (N, H, W) float32 — 分割掩码
    class_name: Optional[np.ndarray] = None   # (N,) str — 类别名称 (可选)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.xyxy = np.asarray(self.xyxy, dtype=np.float32)
        self.confidence = np.asarray(self.confidence, dtype=np.float32)
        self.class_id = np.asarray(self.class_id, dtype=np.int32)
        if self.tracker_id is not None:
            self.tracker_id = np.asarray(self.tracker_id, dtype=np.int32)

    def __len__(self) -> int:
        return len(self.xyxy)

    def __getitem__(self, index) -> "Detections":
        """过滤/索引 — 对标 sv.Detections 的切片支持"""
        if isinstance(index, (np.ndarray, list)):
            idx_arr = np.asarray(index)
        elif isinstance(index, slice):
            idx_arr = np.arange(len(self))[index]
        else:
            idx_arr = np.array([index])

        return Detections(
            xyxy=self.xyxy[idx_arr],
            confidence=self.confidence[idx_arr],
            class_id=self.class_id[idx_arr],
            tracker_id=self.tracker_id[idx_arr] if self.tracker_id is not None else None,
            mask=self.mask[idx_arr] if self.mask is not None else None,
            class_name=self.class_name[idx_arr] if self.class_name is not None else None,
            metadata=self.metadata,
        )

    @property
    def area(self) -> np.ndarray:
        w = self.xyxy[:, 2] - self.xyxy[:, 0]
        h = self.xyxy[:, 3] - self.xyxy[:, 1]
        return np.abs(w * h)

    @property
    def center(self) -> np.ndarray:
        """中心点 (N, 2)"""
        cx = (self.xyxy[:, 0] + self.xyxy[:, 2]) / 2.0
        cy = (self.xyxy[:, 1] + self.xyxy[:, 3]) / 2.0
        return np.column_stack([cx, cy])

    @property
    def n_unique_classes(self) -> int:
        return len(np.unique(self.class_id))

    def to_dict_list(self) -> List[Dict]:
        """转换为字典列表 — 兼容 Tiandao 通用约定"""
        results = []
        for i in range(len(self)):
            d = {
                "bbox": tuple(self.xyxy[i].tolist()),
                "confidence": float(self.confidence[i]),
                "class_id": int(self.class_id[i]),
            }
            if self.class_name is not None:
                d["label"] = str(self.class_name[i])
            if self.tracker_id is not None:
                d["tracker_id"] = int(self.tracker_id[i])
            results.append(d)
        return results

    def to_yolo_detections(self) -> List:
        """转换为 YOLODetection 列表"""
        results = []
        for i in range(len(self)):
            x1, y1, x2, y2 = self.xyxy[i]
            d = YOLODetection(
                label=str(self.class_name[i]) if self.class_name is not None else f"cls_{self.class_id[i]}",
                class_id=int(self.class_id[i]),
                confidence=float(self.confidence[i]),
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                center=((x1 + x2) / 2, (y1 + y2) / 2),
                area=float((x2 - x1) * (y2 - y1)),
                aspect_ratio=float((x2 - x1) / max(y2 - y1, 1)),
            )
            results.append(d)
        return results

    # ══════════════════════════════════════════════
    #  工厂方法 — 对标 sv.Detections.from_*
    # ══════════════════════════════════════════════

    @classmethod
    def from_yolo_detections(cls, dets: List) -> "Detections":
        """从 YOLODetection 列表转换"""
        n = len(dets)
        xyxy = np.zeros((n, 4), dtype=np.float32)
        conf = np.zeros(n, dtype=np.float32)
        cid = np.zeros(n, dtype=np.int32)
        names = []

        for i, d in enumerate(dets):
            xyxy[i] = d.bbox
            conf[i] = d.confidence
            cid[i] = d.class_id
            names.append(d.label)

        return cls(xyxy=xyxy, confidence=conf, class_id=cid,
                   class_name=np.array(names))

    @classmethod
    def from_detection_result(cls, result) -> "Detections":
        """从 DetectionResult 转换"""
        return cls(
            xyxy=result.boxes,
            confidence=result.scores,
            class_id=result.class_ids,
        )

    @classmethod
    def from_detector_output(cls, output) -> "Detections":
        """从 DetectorOutput 转换"""
        dets = output.detections
        n = len(dets)
        xyxy = np.zeros((n, 4), dtype=np.float32)
        conf = np.zeros(n, dtype=np.float32)
        cid = np.zeros(n, dtype=np.int32)
        names = []

        for i, d in enumerate(dets):
            bbox = d.get("bbox", (0, 0, 0, 0))
            xyxy[i] = bbox[:4]
            conf[i] = d.get("confidence", 0.0)
            cid[i] = d.get("class_id", -1)
            names.append(d.get("label", "unknown"))

        return cls(xyxy=xyxy, confidence=conf, class_id=cid,
                   class_name=np.array(names),
                   metadata={"time_ms": output.time_ms})

    @classmethod
    def from_detected_objects(cls, objects: List) -> "Detections":
        """从 DetectedObject 列表转换"""
        n = len(objects)
        xyxy = np.zeros((n, 4), dtype=np.float32)
        conf = np.zeros(n, dtype=np.float32)
        cid = np.zeros(n, dtype=np.int32)
        names = []

        for i, obj in enumerate(objects):
            xyxy[i] = [float(v) for v in obj.bbox]
            conf[i] = obj.confidence
            cid[i] = -1
            names.append(obj.class_name)

        return cls(xyxy=xyxy, confidence=conf, class_id=cid,
                   class_name=np.array(names))

    @classmethod
    def from_dict_list(cls, dicts: List[Dict]) -> "Detections":
        """从字典列表转换 — 通用约定格式"""
        n = len(dicts)
        xyxy = np.zeros((n, 4), dtype=np.float32)
        conf = np.zeros(n, dtype=np.float32)
        cid = np.zeros(n, dtype=np.int32)
        names = []

        for i, d in enumerate(dicts):
            bbox = d.get("bbox", d.get("boxes", (0, 0, 0, 0)))
            xyxy[i] = bbox[:4]
            conf[i] = float(d.get("confidence", d.get("score", 0.0)))
            cid[i] = int(d.get("class_id", d.get("class_ids", -1)))
            names.append(str(d.get("label", d.get("class_name", "unknown"))))

        return cls(xyxy=xyxy, confidence=conf, class_id=cid,
                   class_name=np.array(names))

    @classmethod
    def from_numpy_arrays(cls,
                           boxes: np.ndarray,
                           scores: np.ndarray,
                           class_ids: np.ndarray = None) -> "Detections":
        """从 NumPy 数组快速构建"""
        if class_ids is None:
            class_ids = -np.ones(len(boxes), dtype=np.int32)
        return cls(xyxy=boxes, confidence=scores, class_id=class_ids)

    @classmethod
    def empty(cls) -> "Detections":
        return cls(
            xyxy=np.zeros((0, 4), dtype=np.float32),
            confidence=np.zeros(0, dtype=np.float32),
            class_id=np.zeros(0, dtype=np.int32),
        )

    # ══════════════════════════════════════════════
    #  后处理 — 对标 sv.Detections 的过滤
    # ══════════════════════════════════════════════

    def filter_by_confidence(self, threshold: float) -> "Detections":
        mask = self.confidence >= threshold
        return self[mask]

    def filter_by_area(self, min_area: float,
                        max_area: float = float("inf")) -> "Detections":
        a = self.area
        mask = (a >= min_area) & (a <= max_area)
        return self[mask]

    def filter_by_class(self, class_ids: List[int]) -> "Detections":
        mask = np.isin(self.class_id, class_ids)
        return self[mask]

    def apply_nms(self, iou_threshold: float = 0.5) -> "Detections":
        """NMS 去重 — 对标 sv.Detections.with_nms()"""
        keep = self._nms(self.xyxy, self.confidence, iou_threshold)
        return self[keep]

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray,
              iou_threshold: float) -> np.ndarray:
        order = np.argsort(scores)[::-1]
        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            if len(order) == 1:
                break
            ious = Detections._box_iou(boxes[i], boxes[order[1:]])
            order = order[1:][ious < iou_threshold]
        return np.array(keep, dtype=np.int64)

    @staticmethod
    def _box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])
        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        area_a = (box[2] - box[0]) * (box[3] - box[1])
        area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = area_a + area_b - inter + 1e-10
        return inter / union

    def get_class_names(self, class_map: Dict[int, str] = None) -> List[str]:
        if class_map is None:
            class_map = {
                0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
                5: "bus", 7: "truck", 15: "cat", 16: "dog",
            }
        return [class_map.get(int(cid), f"cls_{cid}") for cid in self.class_id]

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "n_detections": len(self),
            "n_classes": self.n_unique_classes,
            "avg_confidence": round(float(np.mean(self.confidence)), 4),
            "avg_area": round(float(np.mean(self.area)), 1),
            "has_tracker": self.tracker_id is not None,
            "has_mask": self.mask is not None,
        }


__all__ = ["Detections"]
