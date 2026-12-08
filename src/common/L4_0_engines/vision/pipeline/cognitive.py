# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
"""视觉认知桥接 — 检测结果转认知状态 + 脉冲编码 + 闭环修正"""

import logging
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger("Vision.Cognitive")


class VisualSpikeFeature(BaseModule):
    def __init__(self, dim: int = 128):
        self.feature_vec = np.zeros(dim, dtype=np.float32)
        self.confidence = 0.0
        self.object_count = 0
        self.dominant_class = -1
        self.attention_mask = np.zeros((8, 8), dtype=np.float32)

    def to_dict(self) -> dict:
        return {
            "feature": self.feature_vec.tolist(),
            "confidence": float(self.confidence),
            "objects": int(self.object_count),
            "dominant": int(self.dominant_class),
        }


class VisualSpikeEncoderCognitive(BaseModule):
    def __init__(self, input_dim: int = 128, time_steps: int = 20,
                  threshold: float = 1.0, decay: float = 0.85):
        self.time_steps = time_steps
        self.threshold = threshold
        self.decay = decay
        self._membrane = np.zeros(input_dim, dtype=np.float32)

    def encode(self, features: np.ndarray) -> np.ndarray:
        spikes = np.zeros((self.time_steps, len(features)), dtype=np.float32)
        for t in range(self.time_steps):
            self._membrane = self._membrane * self.decay + features
            spike_mask = self._membrane >= self.threshold
            spikes[t, spike_mask] = 1.0
            self._membrane[spike_mask] -= self.threshold
        return spikes

    def reset(self):
        self._membrane = np.zeros_like(self._membrane)


def compute_cognitive_state(
    detection_result, feature_vector: np.ndarray
) -> VisualSpikeFeature:
    # [修复 2026-08-17 代码内部死引用专项] 原相对导入 ._detection
    # 指向不存在的模块 → 改为实际类型定义位置
    from ._types import DetectionResult
    state = VisualSpikeFeature(dim=len(feature_vector))
    state.feature_vec = feature_vector.astype(np.float32)

    if isinstance(detection_result, DetectionResult) and len(
            detection_result) > 0:
        state.object_count = len(detection_result)
        state.confidence = float(np.max(detection_result.scores))
        state.dominant_class = int(
            detection_result.class_ids[np.argmax(detection_result.scores)])

        mask = np.zeros((8, 8), dtype=np.float32)
        for i in range(min(len(detection_result), 16)):
            box = detection_result.boxes[i]
            y_center = (box[1] + box[3]) / 2
            x_center = (box[0] + box[2]) / 2
            gy = min(7, max(0, int(y_center * 8 / 640)))
            gx = min(7, max(0, int(x_center * 8 / 640)))
            mask[gy, gx] += detection_result.scores[i]
        state.attention_mask = np.clip(mask, 0, 1)

    return state


def compute_discrepancy(
    vision_state: VisualSpikeFeature,
    kg_state: Optional[np.ndarray] = None,
) -> Tuple[float, str]:
    if kg_state is None:
        return 0.0, "no_kg_reference"

    v_feat = vision_state.feature_vec
    kg_norm = np.linalg.norm(kg_state)
    v_norm = np.linalg.norm(v_feat)
    if kg_norm < 1e-8 or v_norm < 1e-8:
        return 0.5, "zero_vector"

    cosine = float(np.dot(v_feat, kg_state) / (kg_norm * v_norm + 1e-8))
    discrepancy = 1.0 - max(0, cosine)

    level = "aligned"
    if discrepancy > 0.5:
        level = "high_discrepancy"
    elif discrepancy > 0.3:
        level = "moderate_discrepancy"
    return discrepancy, level


def apply_correction(
    vision_state: VisualSpikeFeature,
    correction_vector: np.ndarray,
    alpha: float = 0.1,
) -> VisualSpikeFeature:
    vision_state.feature_vec = (
        vision_state.feature_vec * (1 - alpha) +
        correction_vector[:len(vision_state.feature_vec)] * alpha
    )
    return vision_state
