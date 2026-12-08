# -*- coding: utf-8 -*-
from dataclasses import dataclass, field
from typing import Dict

import numpy as np


@dataclass
class DetectionResultTypes:
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    scores: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    class_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    class_names: Dict[int, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.boxes)

    def to_dict(self) -> dict:
        return {
            "boxes": self.boxes.tolist(),
            "scores": self.scores.tolist(),
            "class_ids": self.class_ids.tolist(),
            "count": len(self),
        }

    def get_high_confidence(self, threshold: float = 0.5) -> "DetectionResult":
        mask = self.scores >= threshold
        return DetectionResultTypes(
            boxes=self.boxes[mask], scores=self.scores[mask],
            class_ids=self.class_ids[mask],
            class_names=self.class_names)


# [修复 2026-08-17 代码内部死引用专项]
# 类 DetectionResultTypes 为 DetectionResult 改名后的实现；引用方
# （vision.pipeline.detection）仍按旧名 DetectionResult 导入，补兼容别名。
DetectionResult = DetectionResultTypes
