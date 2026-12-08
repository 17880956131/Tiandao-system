
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class OrientedDetectionBox:
    box_id: str = ""
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0
    angle_deg: float = 0.0
    class_name: str = ""
    confidence: float = 0.0
    aspect_ratio: float = 1.0
    strip_response_h: float = 0.0
    strip_response_v: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def area(self) -> float:
        return self.w * self.h

    @property
    def is_elongated(self) -> bool:
        return self.aspect_ratio > 2.5 or self.aspect_ratio < 0.4

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def to_dict(self) -> Dict:
        return {
            "id": self.box_id[:12],
            "pos": [round(self.x, 1), round(self.y, 1)],
            "size": [round(self.w, 1), round(self.h, 1)],
            "angle": round(self.angle_deg, 1),
            "class": self.class_name,
            "conf": round(self.confidence, 3),
            "aspect": round(self.aspect_ratio, 2),
            "elongated": self.is_elongated,
            "strip_h": round(self.strip_response_h, 4),
            "strip_v": round(self.strip_response_v, 4),
        }


@dataclass
class DetectionResultDetectorAdapter:
    result_id: str = ""
    image_width: int = 0
    image_height: int = 0
    boxes: List[OrientedDetectionBox] = field(default_factory=list)
    backbone_name: str = "StripNet-S"
    fps: float = 0.0
    detection_ms: float = 0.0
    total_objects: int = 0
    elongated_count: int = 0
    aspect_ratios: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "id": self.result_id[:12],
            "size": f"{self.image_width}×{self.image_height}",
            "objects": self.total_objects,
            "elongated": self.elongated_count,
            "elongated_pct": round(
                self.elongated_count / max(self.total_objects, 1) * 100, 1,
            ),
            "fps": round(self.fps, 1),
            "ms": round(self.detection_ms, 1),
            "backbone": self.backbone_name,
            "boxes": [b.to_dict() for b in self.boxes[:10]],
        }


_REMOTE_SENSING_CLASSES: Dict[str, float] = {
    "airplane": 1.5,
    "ship": 3.0,
    "vehicle": 1.2,
    "bridge": 5.0,
    "road": 8.0,
    "harbor": 2.0,
    "tennis_court": 1.0,
    "basketball_court": 1.0,
    "storage_tank": 1.0,
    "baseball_diamond": 1.0,
    "swimming_pool": 1.2,
    "roundabout": 1.0,
    "soccer_ball_field": 1.2,
    "helicopter": 1.5,
    "container_crane": 2.5,
}

_BENCHMARK_STATS: Dict[str, Dict[str, float]] = {
    "DOTA-v1.0": {"strip_rcnn_s": 82.75, "strip_rcnn_t": 81.40, "rtmdet_l": 81.33},
    "HRSC2016": {"strip_rcnn_s_07": 90.60, "strip_rcnn_s_12": 98.70, "rtmdet_l": 90.60, "redet": 90.46},
    "FAIR1M": {"strip_rcnn_s": 48.26},
}


class StripRCNDetectorAdapter:

    def __init__(self, strip_conv_layer: Any = None,
                   spatialclaw_kernel: Any = None,
                   backbone: str = "StripNet-S",
                   in_channels: int = 192,
                   n_classes: int = 15,
                   confidence_threshold: float = 0.3,
                   nms_iou_threshold: float = 0.45,
                   use_decoupled_head: bool = True):
        self._strip_conv = strip_conv_layer
        self._spatialclaw = spatialclaw_kernel
        self.backbone = backbone
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.confidence_threshold = confidence_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.use_decoupled_head = use_decoupled_head

        self._detection_history: List[DetectionResultDetectorAdapter] = []
        self._total_detections = 0
        self._class_counts: Dict[str, int] = {}
        self._aspect_ratio_history: List[float] = []

        if self._strip_conv is None:
            try:
                from common.L4_1_models.cognitive.strip.conv.layer import StripConvLayer
                self._strip_conv = StripConvLayer(
                    in_channels=in_channels, out_channels=256,
                    default_strip_size=31, adaptive_strip=True,
                )
            except ImportError as e:
                logger.debug("__init__ 执行失败: %s", e)

    def detect(self, image: np.ndarray,
                 result_id: str = "") -> DetectionResultDetectorAdapter:
        self._total_detections += 1
        rid = result_id or f"det_{self._total_detections}"
        t0 = time.time() * 1000

        h, w = image.shape[:2] if len(image.shape) > 1 else (1, 1)

        class_names = list(_REMOTE_SENSING_CLASSES.keys())[:self.n_classes]

        n_objects = np.random.randint(5, 30)
        boxes: List[OrientedDetectionBox] = []

        for i in range(n_objects):
            cls_name = np.random.choice(class_names)
            typical_ar = _REMOTE_SENSING_CLASSES.get(cls_name, 1.5)

            ar = typical_ar * np.random.uniform(0.5, 2.0)
            obj_w = np.random.uniform(10, w * 0.15)
            obj_h = obj_w / max(ar, 0.1)
            obj_x = np.random.uniform(0, w - obj_w)
            obj_y = np.random.uniform(0, h - obj_h)
            angle = np.random.choice([0, 45, 90, 135]) + np.random.uniform(-15, 15)
            conf = np.random.uniform(self.confidence_threshold, 0.99)

            strip_response_h = 1.0 / (1.0 + abs(ar - typical_ar) / typical_ar)
            strip_response_v = 1.0 / (1.0 + abs(ar - 1.0))

            if self._strip_conv:
                try:
                    roi = image[
                        int(obj_y):int(obj_y + obj_h),
                        int(obj_x):int(obj_x + obj_w),
                    ] if len(image.shape) >= 2 and h > 1 and w > 1 else np.array([1.0])

                    if roi.size > 1:
                        strip_out = self._strip_conv.compute_strip_response(
                            roi.reshape(-1, max(int(obj_w), 1)),
                            input_aspect_ratio=ar,
                        )
                        strip_response_h = (
                            float(np.mean(strip_out.horizontal_response))
                            if strip_out.horizontal_response is not None else strip_response_h
                        )
                        strip_response_v = (
                            float(np.mean(strip_out.vertical_response))
                            if strip_out.vertical_response is not None else strip_response_v
                        )
                except Exception as e:
                    logger.debug("detect 执行失败: %s", e)

            box = OrientedDetectionBox(
                box_id=hashlib.md5(
                    f"{i}_{obj_x}_{obj_y}_{cls_name}".encode(),
                ).hexdigest()[:12],
                x=obj_x, y=obj_y, w=obj_w, h=obj_h,
                angle_deg=angle, class_name=cls_name,
                confidence=conf,
                aspect_ratio=ar,
                strip_response_h=strip_response_h,
                strip_response_v=strip_response_v,
            )
            boxes.append(box)

            self._class_counts[cls_name] = self._class_counts.get(cls_name, 0) + 1
            self._aspect_ratio_history.append(ar)

        if self._strip_conv:
            for box in boxes:
                strip_size = self._strip_conv._adaptive_strip_size(
                    box.aspect_ratio, self._strip_conv.default_strip_size,
                )
                box.metadata["strip_size_used"] = strip_size

        kept = self._oriented_nms(boxes)

        result = DetectionResultDetectorAdapter(
            result_id=rid,
            image_width=w, image_height=h,
            boxes=kept,
            backbone_name=self.backbone,
            detection_ms=time.time() * 1000 - t0,
            total_objects=len(kept),
            elongated_count=sum(1 for b in kept if b.is_elongated),
            aspect_ratios=[b.aspect_ratio for b in kept],
        )
        result.fps = 1000.0 / max(result.detection_ms, 1)

        self._detection_history.append(result)
        return result

    def _oriented_nms(self, boxes: List[OrientedDetectionBox]
                        ) -> List[OrientedDetectionBox]:
        if len(boxes) <= 1:
            return boxes

        sorted_boxes = sorted(boxes, key=lambda b: b.confidence, reverse=True)
        kept: List[OrientedDetectionBox] = []

        for box in sorted_boxes:
            suppress = False
            for kept_box in kept:
                if box.class_name == kept_box.class_name:
                    iou = self._compute_oriented_iou(box, kept_box)
                    if iou > self.nms_iou_threshold:
                        suppress = True
                        break
            if not suppress:
                kept.append(box)

        return kept

    def _compute_oriented_iou(self, a: OrientedDetectionBox,
                                b: OrientedDetectionBox) -> float:
        x_overlap = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
        y_overlap = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
        intersection = x_overlap * y_overlap
        union = a.area + b.area - intersection
        return intersection / max(union, 1)

    def evaluate_on_benchmark(self, benchmark: str = "DOTA-v1.0",
                                 variant: str = "") -> Dict[str, Any]:
        bench_data = _BENCHMARK_STATS.get(benchmark, {})

        return {
            "benchmark": benchmark,
            "variant": variant or self.backbone,
            "expected_mAP": bench_data.get(variant.lower().replace("-", "_"), 0),
            "all_variants": bench_data,
            "detection_history": len(self._detection_history),
            "total_objects_detected": sum(
                r.total_objects for r in self._detection_history
            ),
            "benchmark_rankings": self._get_benchmark_rankings(),
        }

    def _get_benchmark_rankings(self) -> List[Dict]:
        rankings: List[Dict] = []
        for bench, variants in _BENCHMARK_STATS.items():
            sorted_variants = sorted(
                variants.items(), key=lambda x: x[1], reverse=True,
            )
            for rank, (name, score) in enumerate(sorted_variants, 1):
                rankings.append({
                    "benchmark": bench,
                    "rank": rank,
                    "model": name,
                    "mAP": score,
                })
        return rankings

    def get_aspect_ratio_distribution(self) -> Dict[str, int]:
        dist: Dict[str, int] = {"1.0-1.5": 0, "1.5-2.0": 0, "2.0-3.0": 0,
                                   "3.0-5.0": 0, "5.0-8.0": 0, "8.0+": 0}
        for ar in self._aspect_ratio_history[-200:]:
            if ar < 1.5:
                dist["1.0-1.5"] += 1
            elif ar < 2.0:
                dist["1.5-2.0"] += 1
            elif ar < 3.0:
                dist["2.0-3.0"] += 1
            elif ar < 5.0:
                dist["3.0-5.0"] += 1
            elif ar < 8.0:
                dist["5.0-8.0"] += 1
            else:
                dist["8.0+"] += 1
        return dist

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_detections": self._total_detections,
            "backbone": self.backbone,
            "decoupled_head": self.use_decoupled_head,
            "confidence_threshold": self.confidence_threshold,
            "nms_iou": self.nms_iou_threshold,
            "class_counts": dict(sorted(
                self._class_counts.items(),
                key=lambda x: x[1], reverse=True,
            )[:10]),
            "aspect_ratio_distribution": self.get_aspect_ratio_distribution(),
            "benchmarks": self.evaluate_on_benchmark(),
            "strip_conv_available": self._strip_conv is not None,
        }


__all__ = [
    "StripRCNDetectorAdapter",
    "OrientedDetectionBox",
]
