#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
元学习特征包 - 动态维度扩展器
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import numpy as np
from typing import Dict, List, Optional
import uuid
import time

from .types import DimensionExpansionEvent


class DynamicDimensionExpander(ToolBase):
    """动态维度扩展器"""

    def __init__(self, expansion_threshold: float = 0.9,
                 max_dimensions: int = 1000, min_confidence: float = 0.7):
        self.expansion_threshold = expansion_threshold
        self.max_dimensions = max_dimensions
        self.min_confidence = min_confidence

        self.dimensions: Dict[str, List[str]] = {}
        self.expansion_events: List[DimensionExpansionEvent] = []
        self.concept_dimension_map: Dict[str, str] = {}

    def check_expansion_needed(self, feature_name: str,
                               feature_vector: np.ndarray) -> bool:
        """
        检查是否需要维度扩展

        Args:
          feature_name: 特征名称
          feature_vector: 特征向量

        Returns:
          是否需要扩展
        """
        variance = np.var(feature_vector)
        return variance > self.expansion_threshold

    def expand_dimension(self, parent_feature: str,
                         new_dimensions: List[str], reason: str = "") -> DimensionExpansionEvent:
        """
        扩展维度

        Args:
          parent_feature: 父特征名称
          new_dimensions: 新维度列表
          reason: 扩展原因

        Returns:
          扩展事件
        """
        if parent_feature not in self.dimensions:
            self.dimensions[parent_feature] = []

        # 检查总维度限制
        total_dimensions = sum(len(dims) for dims in self.dimensions.values())
        if total_dimensions + len(new_dimensions) > self.max_dimensions:
            raise ValueError("Max dimensions exceeded")

        # 添加新维度
        self.dimensions[parent_feature].extend(new_dimensions)

        # 创建扩展事件
        event = DimensionExpansionEvent(
            event_id=f"exp_{int(time.time() * 1e9)}_{uuid.uuid4().hex[:8]}",
            timestamp=time.time(),
            parent_feature=parent_feature,
            new_dimensions=new_dimensions,
            expansion_reason=reason,
            confidence=self.min_confidence
        )

        self.expansion_events.append(event)

        # 更新概念-维度映射
        for dim in new_dimensions:
            self.concept_dimension_map[dim] = parent_feature

        return event

    def get_dimensions(self, feature_name: str) -> List[str]:
        """获取特征的维度列表"""
        return self.dimensions.get(feature_name, [])

    def get_expansion_history(self) -> List[DimensionExpansionEvent]:
        """获取扩展历史"""
        return self.expansion_events.copy()

    def get_concept_parent(self, concept_name: str) -> Optional[str]:
        """获取概念的父特征"""
        return self.concept_dimension_map.get(concept_name)
