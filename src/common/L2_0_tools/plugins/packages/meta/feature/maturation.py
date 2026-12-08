#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
元学习特征包 - 概念成熟度追踪器
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import numpy as np
from typing import Dict, List, Optional, Any
import uuid
import time

from .types import ConceptMaturationState


class ConceptMaturationTracker(ToolBase):
    """概念成熟度追踪器"""

    def __init__(self, maturation_threshold: float = 0.8,
                 stability_threshold: float = 0.9):
        self.maturation_threshold = maturation_threshold
        self.stability_threshold = stability_threshold

        self.concepts: Dict[str, ConceptMaturationState] = {}
        self.maturation_history: List[Dict[str, Any]] = []

    def track_concept(self, concept_name: str, feature_vector: np.ndarray,
                      dependencies: Optional[List[str]] = None):
        """
        追踪概念成熟度

        Args:
          concept_name: 概念名称
          feature_vector: 特征向量
          dependencies: 依赖概念列表
        """
        timestamp = time.time()

        # 计算成熟度
        maturation_level = self._compute_maturation(feature_vector)
        stability_score = self._compute_stability(concept_name, feature_vector)

        # 更新或创建概念状态
        concept_id = f"concept_{concept_name.replace(' ', '_')}_{uuid.uuid4().hex[:4]}"

        if concept_name in self.concepts:
            existing = self.concepts[concept_name]
            # 平滑更新成熟度
            maturation_level = 0.7 * maturation_level + 0.3 * existing.maturation_level
            stability_score = 0.7 * stability_score + 0.3 * existing.stability_score

            concept_id = existing.concept_id

        state = ConceptMaturationState(
            concept_id=concept_id,
            name=concept_name,
            maturation_level=maturation_level,
            stability_score=stability_score,
            last_updated=timestamp,
            dependencies=dependencies or []
        )

        self.concepts[concept_name] = state

        # 记录历史
        self.maturation_history.append({
            'timestamp': timestamp,
            'concept_name': concept_name,
            'maturation_level': maturation_level,
            'stability_score': stability_score
        })

    def _compute_maturation(self, feature_vector: np.ndarray) -> float:
        """计算成熟度"""
        # 基于特征向量的信息熵和方差计算
        norm = np.linalg.norm(feature_vector)
        entropy = -np.sum((feature_vector / norm) *
                          np.log((feature_vector / norm) + 1e-8)) if norm > 0 else 0
        return min(entropy / 5.0 + 0.5, 1.0)

    def _compute_stability(self, concept_name: str, feature_vector: np.ndarray) -> float:
        """计算稳定性"""
        if concept_name not in self.concepts:
            return 0.5

        history = [
            h for h in self.maturation_history if h['concept_name'] == concept_name]
        if len(history) < 2:
            return 0.5

        recent_scores = [h['maturation_level'] for h in history[-5:]]
        variance = np.var(recent_scores)
        return max(1.0 - variance * 10, 0.0)

    def is_mature(self, concept_name: str) -> bool:
        """检查概念是否成熟"""
        if concept_name not in self.concepts:
            return False

        state = self.concepts[concept_name]
        return state.maturation_level >= self.maturation_threshold and \
            state.stability_score >= self.stability_threshold

    def get_concept_state(self, concept_name: str) -> Optional[ConceptMaturationState]:
        """获取概念状态"""
        return self.concepts.get(concept_name)

    def get_all_concepts(self) -> Dict[str, ConceptMaturationState]:
        """获取所有概念"""
        return self.concepts.copy()

    def get_mature_concepts(self) -> List[ConceptMaturationState]:
        """获取成熟的概念"""
        return [state for state in self.concepts.values() if self.is_mature(state.name)]
