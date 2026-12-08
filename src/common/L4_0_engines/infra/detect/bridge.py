# -*- coding: utf-8 -*-
"""检测到认知的桥接 — 脉冲编码 + 注意力分配"""

from typing import Optional

import numpy as np


from common.L3_0_base import BaseModule
from common.L4_1_models.sensory.spike_encoding import VisualSpikeTrain


class DetectionBridge(BaseModule):
    def __init__(self, dim: int = 128):
        self.dim = dim
        self._encoder = VisualSpikeTrain(dim=dim)

    def bridge(self, boxes: np.ndarray, scores: np.ndarray,
                class_ids: np.ndarray, img_shape: tuple = (640, 480)
                ) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if len(boxes) == 0:
            return vec
        h, w = img_shape[:2]
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i]
            cx = (x1 + x2) / 2 / max(w, 1)
            cy = (y1 + y2) / 2 / max(h, 1)
            area = max(0, (x2 - x1) * (y2 - y1)) / max(w * h, 1)
            idx = int(cx * (self.dim // 2)) % (self.dim // 2)
            vec[idx] += scores[i] * 0.5
            vec[self.dim // 2 + int(cy * (self.dim // 4))] += scores[i] * 0.3
            vec[-1] += area * scores[i]
        return vec / max(np.linalg.norm(vec) + 1e-8, 1e-8)

    def to_spikes(self, features: np.ndarray) -> np.ndarray:
        return self._encoder.encode(features)

    def bridge_and_encode(self, boxes: np.ndarray, scores: np.ndarray,
                           class_ids: np.ndarray) -> np.ndarray:
        feat = self.bridge(boxes, scores, class_ids)
        return self._encoder.encode(feat)

    # ── 序列化接口（对齐 nn.Module，供全脑 checkpoint 分片保存使用）──
    def state_dict(self):
        """无参逻辑类：仅保存维度配置（张量形式，兼容 checkpoint 的 detach().clone().cpu()）"""
        import torch
        return {"dim": torch.tensor(self.dim)}

    def load_state_dict(self, state, strict: bool = True):
        import torch
        dim = state.get("dim")
        if isinstance(dim, torch.Tensor):
            dim = int(dim.item())
        if dim is not None and dim != self.dim:
            self.dim = dim
            self._encoder = VisualSpikeTrain(dim=dim)
        return {}
