# -*- coding: utf-8 -*-
"""检测结果封装 — DetectionResult + COCO类别 + 渲染"""


from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import logging
_logger = logging.getLogger(__name__)

_COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]


def class_names() -> Dict[int, str]:
    return {i: n for i, n in enumerate(_COCO_CLASSES)}


@dataclass
class DetectionResultL431:
    boxes: np.ndarray = field(default_factory=lambda: np.zeros(
        (0, 4), dtype=np.float32))
    scores: np.ndarray = field(default_factory=lambda: np.zeros(
        0, dtype=np.float32))
    class_ids: np.ndarray = field(default_factory=lambda: np.zeros(
        0, dtype=np.int32))

    def __len__(self) -> int:
        return len(self.boxes)

    def to_dict(self) -> dict:
        return {
            "boxes": self.boxes.tolist(), "scores": self.scores.tolist(),
            "class_ids": self.class_ids.tolist(), "count": len(self)}

    def filter(self, conf: float = 0.5) -> "DetectionResult":
        m = self.scores >= conf
        return DetectionResultL431(
            boxes=self.boxes[m], scores=self.scores[m],
            class_ids=self.class_ids[m])

    def get_class_names(self) -> List[str]:
        cm = class_names()
        return [cm.get(int(cid), f"obj{int(cid)}")
                for cid in self.class_ids]


_DEFAULT_COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255),
    (255, 255, 0), (0, 255, 255), (255, 0, 255),
    (128, 255, 0), (255, 128, 0), (128, 0, 255)]


def render_detections(img: np.ndarray, result: DetectionResultL431,
                       thickness: int = 2,
                       colors: List[Tuple] = None
                       ) -> np.ndarray:
    try:
        import cv2
    except ImportError as e:
        _logger.debug("render_detections 执行失败: %s", e)
        return img
    out = img.copy()
    colors = colors or _DEFAULT_COLORS
    cn = result.get_class_names()
    for i in range(len(result)):
        x1, y1, x2, y2 = [int(v) for v in result.boxes[i]]
        color = colors[int(result.class_ids[i]) % len(colors)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{cn[i]} {result.scores[i]:.2f}"
        cv2.putText(out, label, (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return out
