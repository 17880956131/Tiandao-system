# -*- coding: utf-8 -*-
"""
认知预测桥接层 — 连续认知矩阵 ↔ 离散预测器之间的转换

整合三套桥接实现的最优逻辑：
- L2/bridge.py 的 CognitivePredictionBridge
- L3/branch_predictor.py 的 CognitiveBranchPredictor
- L4/integration.py 的 CognitiveMarkovIntegration

保留统一接口：update / predict / apply_prior
"""
from __future__ import annotations

import numpy as np
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L3_0_base import BaseModule
from .base import BaseBranchPredictor, BaseStateDiscretizer
from .factory import create_predictor


class CognitivePredictionBridge(BaseModule):
    """认知预测桥接器 — 连接连续认知矩阵与离散预测器

    核心功能：
    1. 状态离散化：连续注意力向量 → 离散状态ID
    2. 预测注入：把预测结果作为先验偏置注入认知矩阵
    3. 反馈更新：用实际结果更新预测器
    4. 置信度融合：结合能量谱增强预测置信度
    """

    def __init__(
        self,
        num_states: int = 256,
        embedding_dim: int = 64,
        predictor: Optional[BaseBranchPredictor] = None,
        discretizer: Optional[BaseStateDiscretizer] = None,
        prior_strength: float = 0.05,
    ):
        super().__init__(name='CognitivePredictionBridge')
        self.num_states = num_states
        self.embedding_dim = embedding_dim
        self.prior_strength = prior_strength
        self.feedback_weight = 0.1
        self.update_count = 0
        self.prediction_count = 0

        # v2.0: 配置驱动工厂，消除硬编码变体接线
        self.discretizer = discretizer or create_predictor(
            "vector_quantized_discretizer", num_states=num_states, embedding_dim=embedding_dim)
        self.predictor = predictor or create_predictor(
            "markov_state_predictor", num_states=num_states)
        self.btb = create_predictor("branch_target_buffer", capacity=num_states)

        # 状态缓存
        self._last_state: Optional[int] = None
        self._last_prediction: Optional[Tuple[int, float]] = None

    def update(
        self,
        cognitive_state: np.ndarray,
        energy_spectrum: Optional[np.ndarray] = None,
        return_signature: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """处理一步认知更新：离散化 → 预测 → 应用先验 → 更新预测器

        Args:
            cognitive_state: 当前认知状态向量 (embedding_dim,)
            energy_spectrum: 能量谱（用于增强离散化和置信度）
            return_signature: 是否返回状态签名

        Returns:
            状态签名字典（如果 return_signature=True）
        """
        self.update_count += 1
        context = {'energy_spectrum': energy_spectrum} if energy_spectrum is not None else None

        # 1. 离散化
        current_state = self.discretizer.discretize(cognitive_state, context)

        # 2. 如果有上一状态，用当前状态更新预测器
        if self._last_state is not None:
            self.predictor.update(
                self._last_state,
                current_state,
                context,
            )
            self.btb.update(self._last_state, current_state,
                           self._last_prediction[1] if self._last_prediction else 0.5)

        # 3. 预测下一状态
        predicted_state, confidence = self.predictor.predict(current_state, context)
        self._last_prediction = (predicted_state, confidence)
        self._last_state = current_state
        self.prediction_count += 1

        if return_signature:
            return {
                'state_id': current_state,
                'predicted_next': predicted_state,
                'confidence': confidence,
                'update_count': self.update_count,
            }
        return None

    def apply_prior(self, matrix: np.ndarray, predicted_state: int,
                    confidence: float) -> np.ndarray:
        """将预测先验注入认知矩阵

        Args:
            matrix: 认知矩阵 (num_states, embedding_dim)
            predicted_state: 预测的下一状态
            confidence: 预测置信度

        Returns:
            注入先验后的矩阵
        """
        strength = self.prior_strength * confidence
        if 0 <= predicted_state < self.num_states:
            matrix = matrix.copy()
            matrix[predicted_state] += strength
        return matrix

    def predict_next_state(self, top_k: int = 1) -> Tuple[Any, Any]:
        """预测下一状态（只读，不更新）。"""
        if self._last_state is None:
            return 0, 0.0
        if hasattr(self.predictor, 'predict_top_k') and top_k > 1:
            return self.predictor.predict_top_k(self._last_state, top_k)
        return self.predictor.predict(self._last_state)

    def execute_with_prediction(
        self,
        handlers: Dict[int, Callable],
        context: Any = None,
    ) -> Any:
        """投机执行：用预测结果选择处理器，错误则回退到默认

        Args:
            handlers: {state_id: handler_func} 状态处理函数映射
            context: 传给 handler 的上下文

        Returns:
            handler 的执行结果
        """
        predicted_state, _ = self.predict_next_state()
        handler = handlers.get(predicted_state)
        if handler is None and handlers:
            handler = next(iter(handlers.values()))
        if handler is None:
            return None
        return handler(context) if context is not None else handler()

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息。"""
        result = {
            'update_count': self.update_count,
            'prediction_count': self.prediction_count,
            'predictor_accuracy': self.predictor.accuracy(),
            'btb_size': self.btb.size(),
            'unique_states': len(set(self.discretizer.state_history))
                if hasattr(self.discretizer, 'state_history') else 0,
        }
        if hasattr(self.predictor, 'get_statistics'):
            result['predictor_stats'] = self.predictor.get_statistics()
        return result

    def reset(self):
        """重置所有状态。"""
        self.update_count = 0
        self.prediction_count = 0
        self._last_state = None
        self._last_prediction = None
        self.predictor.reset()
        self.btb.reset()
        if hasattr(self.discretizer, 'reset'):
            self.discretizer.reset()
