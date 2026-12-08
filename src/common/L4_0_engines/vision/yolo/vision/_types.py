# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Any, List, Tuple

import numpy as np


@dataclass
class YOLODetection:
    label: str
    class_id: int
    confidence: float
    bbox: Tuple[float, float, float, float]
    center: Tuple[float, float]
    area: float
    aspect_ratio: float
    feature_vector: Optional[np.ndarray] = None
    # [规则R 2026-10-08] 检测来源显式标注：yolo=模型推理 / cv_fallback=cv2特征
    # 启发式（非YOLO，消费方可见，不伪装模型结果）
    source: str = "yolo"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label, "class_id": self.class_id,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox, "center": self.center,
            "area": round(self.area, 2),
            "source": self.source,
        }


from common.L4_0_engines.cognitive.integrations.variants._types import VisualCognitiveState
