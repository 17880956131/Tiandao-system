# -*- coding: utf-8 -*-
"""动作规划器 — 从认知特征到结构化动作序列

数据流:
  视觉/感知特征 → 认知矩阵梯度 → STDP权重调制 → 动作向量解码 → 可执行动作序列

输出:
  - action_vector: (action_dim,) 连续动作向量
  - action_type: "click"|"move"|"type"|"scroll"|"drag"|"wait"
  - params: 动作参数 (坐标/文本/偏移)
"""


import numpy as np
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


from common.L3_0_base import BaseModule
@dataclass
class PlannedAction:
    action_type: str
    action_vector: np.ndarray
    params: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.5
    energy: float = 0.0
    source: str = "stdp_planner"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "params": self.params,
            "confidence": round(float(self.confidence), 3),
            "energy": round(float(self.energy), 3),
            "source": self.source,
        }


class L4CognitiveActionPlanner(BaseModule):
    """基于认知矩阵+STDP的动作规划器

    规划逻辑:
      1. 输入感知特征 (256D) → 计算认知梯度 (差分向量)
      2. 认知梯度 → STDP权重矩阵 (64×128) 的注意力投影
      3. attention_scores → softmax → 动作类型选择
      4. 动作向量 → 参数解码 (坐标/文本/偏移)
    """

    ACTION_TYPES = ["click", "move", "type", "scroll", "drag", "wait"]
    ACTION_DIM = 128
    COGNITIVE_DIM = 256

    def __init__(self, feature_dim: int = 256, device: str = 'cpu'):
        self.feature_dim = feature_dim
        self.device = device
        self.initialized = False

        self._stdp_weights: Optional[np.ndarray] = None
        self._cognitive_matrix: Optional[np.ndarray] = None
        self._prev_features: Optional[np.ndarray] = None
        self._action_history: List[PlannedAction] = []
        self._plan_count: int = 0

    def initialize(self):
        self._stdp_weights = np.random.randn(64, self.ACTION_DIM).astype(np.float32) * 0.1
        self._stdp_weights = self._stdp_weights / (np.linalg.norm(self._stdp_weights) + 1e-9)
        self.initialized = True

    def _ensure_init(self):
        if not self.initialized:
            self.initialize()

    def update_matrix(self, matrix: np.ndarray):
        self._cognitive_matrix = matrix.astype(np.float32).copy()

    def update_stdp(self, weights: np.ndarray):
        if weights.size > 0:
            self._stdp_weights = weights.astype(np.float32).copy()
            self._stdp_weights = self._stdp_weights.reshape(64, self.ACTION_DIM)[:64, :self.ACTION_DIM]

    def generate_action_sequence(self, features: np.ndarray) -> List[PlannedAction]:
        self._ensure_init()
        action = self._plan_single(features)
        return [action]

    def plan(self, features: Optional[np.ndarray] = None) -> PlannedAction:
        self._ensure_init()
        if features is None:
            features = np.random.randn(self.feature_dim).astype(np.float32)
        return self._plan_single(features)

    def _plan_single(self, features: np.ndarray) -> PlannedAction:
        features = features.ravel()[:self.feature_dim].astype(np.float32)

        cognitive_gradient = np.zeros(self.ACTION_DIM, dtype=np.float32)
        if self._prev_features is not None and self._cognitive_matrix is not None:
            delta = features[:self.ACTION_DIM] - self._prev_features[:self.ACTION_DIM]
            matrix_flat = self._cognitive_matrix.ravel()[:self.ACTION_DIM]
            cognitive_gradient = 0.3 * delta + 0.7 * matrix_flat

        action_vector = features[:self.ACTION_DIM].copy()
        action_vector = action_vector + 0.15 * cognitive_gradient

        scores = self._stdp_weights @ action_vector
        type_idx = int(np.argmax(np.abs(scores)) % len(self.ACTION_TYPES))
        action_type = self.ACTION_TYPES[type_idx]

        confidence = float(np.clip(
            np.abs(scores[type_idx]) / (np.mean(np.abs(scores)) + 1e-9) * 0.5, 0.2, 0.95))

        params = self._decode_params(action_type, action_vector)

        self._prev_features = features.copy()
        self._plan_count += 1

        action = PlannedAction(
            action_type=action_type,
            action_vector=action_vector,
            params=params,
            confidence=confidence,
            energy=float(np.linalg.norm(cognitive_gradient)),
            source="stdp_planner",
        )
        self._action_history.append(action)
        return action

    def _decode_params(self, action_type: str, action_vector: np.ndarray) -> Dict[str, Any]:
        av = action_vector
        if action_type in ("click", "move", "drag"):
            x = int(np.clip(np.abs(av[:64].mean()) * 1920, 100, 1820))
            y = int(np.clip(np.abs(av[64:128].mean()) * 1080, 100, 980))
            return {"x": x, "y": y}
        elif action_type == "type":
            chars = "abcdefghijklmnopqrstuvwxyz0123456789 "
            idx = int(np.abs(av[0]) * 37) % len(chars)
            length = max(3, int(np.abs(av[1:8]).mean() * 15) % 20)
            text = "".join(np.random.choice(list(chars), length))
            return {"text": text}
        elif action_type == "scroll":
            dx = int(np.clip(av[0] * 100, -500, 500))
            dy = int(np.clip(av[1] * 100, -500, 500))
            return {"dx": dx, "dy": dy}
        else:
            duration = float(np.clip(np.abs(av[:16].mean()) * 5.0, 0.5, 5.0))
            return {"duration": round(duration, 1)}

    def get_model_info(self) -> Dict[str, Any]:
        return {
            'type': 'ActionPlanner',
            'feature_dim': self.feature_dim,
            'device': self.device,
            'plan_count': self._plan_count,
            'action_types': self.ACTION_TYPES,
            'initialized': self.initialized,
        }

    def get_last_action(self) -> Optional[PlannedAction]:
        return self._action_history[-1] if self._action_history else None
