#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
元学习特征包 - 元学习适配器
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import time
import threading

from .types import MetaLearnedState


class MetaLearningAdaptor(ToolBase):
    """元学习适配器"""

    def __init__(self, adaptation_threshold: float = 0.8,
                 confidence_threshold: float = 0.6,
                 max_adaptation_steps: int = 100):
        self.adaptation_threshold = adaptation_threshold
        self.confidence_threshold = confidence_threshold
        self.max_adaptation_steps = max_adaptation_steps

        self.meta_states: Dict[str, MetaLearnedState] = {}
        self.adaptation_history: List[Dict[str, Any]] = []

        self._adaptation_lock = threading.Lock()

    def adapt(self, task_features: np.ndarray,
              task_context: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        """
        执行元学习适应

        Args:
          task_features: 任务特征
          task_context: 任务上下文

        Returns:
          Tuple[adapted_params, adaptation_score]
        """
        timestamp = time.time()

        # 计算适应度
        adaptation_score = self._compute_adaptation_score(
            task_features, task_context)
        confidence = self._compute_confidence(task_features)

        # 生成适应后的参数
        adapted_params = self._generate_adapted_parameters(
            task_features, adaptation_score)

        # 保存状态
        snapshot_id = f"adapt_{int(timestamp * 1e9)}_{id(task_features) % 10000}"
        meta_state = MetaLearnedState(
            snapshot_id=snapshot_id,
            timestamp=timestamp,
            meta_gradient=adapted_params,
            adaptation_score=adaptation_score,
            confidence=confidence,
            metadata=task_context
        )

        with self._adaptation_lock:
            self.meta_states[snapshot_id] = meta_state
            self.adaptation_history.append({
                'timestamp': timestamp,
                'snapshot_id': snapshot_id,
                'adaptation_score': adaptation_score,
                'confidence': confidence,
                'task_type': task_context.get('task_type', 'unknown')
            })

        return adapted_params, adaptation_score

    def _compute_adaptation_score(self, task_features: np.ndarray,
                                  task_context: Dict[str, Any]) -> float:
        """计算适应度分数"""
        # 基于特征相似性和任务上下文计算适应度
        feature_norm = float(np.linalg.norm(task_features))
        task_complexity = task_context.get('complexity', 1.0)

        # 简化的适应度计算
        similarity_score = min(feature_norm / 10.0,
                               1.0) if feature_norm > 0 else 0.5
        context_score = task_context.get('confidence', 0.5)

        return (similarity_score + context_score) / 2.0 * (2.0 - task_complexity)

    def _compute_confidence(self, task_features: np.ndarray) -> float:
        """计算置信度"""
        feature_diversity = float(np.std(task_features))
        return min(feature_diversity * 2.0, 1.0) if feature_diversity > 0 else 0.5

    def _generate_adapted_parameters(self, task_features: np.ndarray,
                                     adaptation_score: float) -> np.ndarray:
        """生成适应后的参数"""
        # 根据适应度调整参数
        scaled_features = task_features * (0.5 + adaptation_score * 0.5)

        # 添加自适应噪声
        noise_scale = (1.0 - adaptation_score) * 0.1
        noise = np.random.normal(0, noise_scale, task_features.shape)

        return scaled_features + noise

    def get_adaptation_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """获取适应历史"""
        with self._adaptation_lock:
            return self.adaptation_history[-limit:]

    def get_meta_state(self, snapshot_id: str) -> Optional[MetaLearnedState]:
        """获取元学习状态"""
        return self.meta_states.get(snapshot_id)

    def clear_history(self):
        """清除历史记录"""
        with self._adaptation_lock:
            self.meta_states.clear()
            self.adaptation_history.clear()

    def export_adaptation_summary(self) -> Dict[str, Any]:
        """导出适应摘要"""
        if not self.adaptation_history:
            return {'total_adaptations': 0}

        scores = [h['adaptation_score'] for h in self.adaptation_history]
        confidences = [h['confidence'] for h in self.adaptation_history]

        return {
            'total_adaptations': len(self.adaptation_history),
            'mean_adaptation_score': float(np.mean(scores)),
            'mean_confidence': float(np.mean(confidences)),
            'std_adaptation_score': float(np.std(scores)),
            'recent_adaptations': self.adaptation_history[-10:]
        }
