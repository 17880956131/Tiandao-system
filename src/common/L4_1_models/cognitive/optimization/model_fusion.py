#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型融合架构 - Model Fusion Architecture"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional
import time

from common.L1_0_definitions.types.cognitive.model_fusion_types import (
    FusionResult,
    ModelInfo,
    FusionStrategy,
)


class ModelFusion(nn.Module):

    def __init__(self, fusion_strategy: FusionStrategy = FusionStrategy.ATTENTION_FUSION, output_dim: int = 512):
        super().__init__()
        self.fusion_strategy = fusion_strategy
        self.output_dim = output_dim
        self.models = {}
        self.model_info = {}
        # [DeviceRole-P1 2026-08-18] 硬编码设备收口
        from common.L2_0_tools.hardware.device_role import resolve_device_default
        self.device = torch.device(resolve_device_default(None, "training"))

    def add_model(self, model_name: str, model: nn.Module, model_type: str, feature_dim: int):
        self.models[model_name] = model.to(self.device)
        self.model_info[model_name] = ModelInfo(
            model_name=model_name,
            model_type=model_type,
            feature_dim=feature_dim,
            is_active=True,
            weight=1.0,
        )

    def set_model_weight(self, model_name: str, weight: float):
        if model_name in self.model_info:
            self.model_info[model_name].weight = weight

    def activate_model(self, model_name: str):
        if model_name in self.model_info:
            self.model_info[model_name].is_active = True

    def deactivate_model(self, model_name: str):
        if model_name in self.model_info:
            self.model_info[model_name].is_active = False

    def forward(self, inputs: Dict[str, Any]) -> FusionResult:
        start_time = time.time()
        active_features = {}
        active_model_info = {}
        for model_name, model in self.models.items():
            info = self.model_info[model_name]
            if info.is_active:
                model_input = self._get_model_input(model_name, inputs)
                if model_input is not None:
                    with torch.no_grad():
                        features = model(model_input)
                        active_features[model_name] = features
                        active_model_info[model_name] = info
        if not active_features:
            return FusionResult(
                fused_features=torch.zeros(
                    1, self.output_dim, device=self.device),
                confidence_scores={},
                fusion_weights={},
                processing_time=time.time() - start_time,
            )
        fused_features, fusion_weights = self._fuse_features(
            active_features, active_model_info)
        confidence_scores = self._calculate_confidence(
            active_features, fused_features)
        return FusionResult(
            fused_features=fused_features,
            confidence_scores=confidence_scores,
            fusion_weights=fusion_weights,
            processing_time=time.time() - start_time,
        )

    def _get_model_input(self, model_name: str, inputs: Dict[str, Any]) -> Optional[torch.Tensor]:
        """通用输入路由：按模型名称从输入字典中提取对应张量

        匹配优先级:
          1. inputs[model_name] 精确匹配
          2. inputs['default'] / inputs['input'] 通用输入
          3. inputs 中首个 torch.Tensor 值
          4. 返回 None (模型跳过)
        """
        if model_name in inputs:
            candidate = inputs[model_name]
            if isinstance(candidate, torch.Tensor):
                return candidate
        for fallback_key in ('default', 'input', 'x', 'features'):
            if fallback_key in inputs:
                candidate = inputs[fallback_key]
                if isinstance(candidate, torch.Tensor):
                    return candidate
        for v in inputs.values():
            if isinstance(v, torch.Tensor):
                return v
        return None

    def _fuse_features(self, features, model_info):
        if self.fusion_strategy == FusionStrategy.WEIGHTED_SUM:
            return self._weighted_sum_fusion(features, model_info)
        elif self.fusion_strategy == FusionStrategy.CONCATENATION:
            return self._concatenation_fusion(features, model_info)
        elif self.fusion_strategy == FusionStrategy.DYNAMIC_WEIGHTING:
            return self._dynamic_weighting_fusion(features, model_info)
        else:
            return self._weighted_sum_fusion(features, model_info)

    def _weighted_sum_fusion(self, features, model_info):
        fused = torch.zeros_like(list(features.values())[0])
        total_weight = 0.0
        fusion_weights = {}
        for model_name, feature in features.items():
            weight = model_info[model_name].weight
            fused += feature * weight
            total_weight += weight
            fusion_weights[model_name] = weight
        if total_weight > 0:
            fused = fused / total_weight
        return fused, fusion_weights

    def _concatenation_fusion(self, features, model_info):
        feature_list = list(features.values())
        concatenated = torch.cat(feature_list, dim=-1)
        projection = nn.Linear(concatenated.size(-1),
                               self.output_dim, device=self.device)
        fused = projection(concatenated)
        fusion_weights = {name: 1.0 / len(features)
                          for name in features.keys()}
        return fused, fusion_weights

    def _dynamic_weighting_fusion(self, features, model_info):
        feature_vars = {}
        for model_name, feature in features.items():
            feature_vars[model_name] = feature.var().item()
        total_var = sum(feature_vars.values())
        fusion_weights = {}
        fused = torch.zeros_like(list(features.values())[0])
        for model_name, feature in features.items():
            weight = feature_vars[model_name] / \
                total_var if total_var > 0 else 1.0 / len(features)
            fused += feature * weight
            fusion_weights[model_name] = weight
        return fused, fusion_weights

    def _calculate_confidence(self, features, fused_features):
        confidence_scores = {}
        for model_name, feature in features.items():
            similarity = F.cosine_similarity(
                feature, fused_features, dim=-1).mean().item()
            confidence_scores[model_name] = similarity
        return confidence_scores

    def get_model_summary(self) -> str:
        summary = []
        summary.append("=== Model Fusion Architecture ===")
        summary.append(f"Fusion Strategy: {self.fusion_strategy.value}")
        summary.append(f"Output Dimension: {self.output_dim}")
        summary.append(f"Device: {self.device}")
        summary.append("Models:")
        for model_name, info in self.model_info.items():
            status = "Active" if info.is_active else "Inactive"
            summary.append(
                f"  - {model_name} ({info.model_type}): {status}, Weight: {info.weight}")
        return "\n".join(summary)
