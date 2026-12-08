# -*- coding: utf-8 -*-
"""
多模态模型模块 - Multimodal Models

统一的多模态数据融合系统，整合来自不同感知器的数据
"""

import numpy as np
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from enum import Enum
import time

from common.L3_0_base.base.module.module import BaseModule
from common.L1_0_definitions.types.multimodal.fusion_types import (
    ModalityType,
    ModalityData,
    FusionResult,
    FusionStrategy,
)

logger = logging.getLogger(__name__)


class MultimodalFusionMultimodalL4:
    """多模态融合器"""

    def __init__(self, strategy: FusionStrategy = FusionStrategy.ATTENTION):
        self.strategy = strategy
        self.modality_dimensions = {
            ModalityType.VISUAL: 256,
            ModalityType.AUDIO: 128,
            ModalityType.TOUCH: 64,
            ModalityType.IMU: 32,
            ModalityType.TEXT: 512
        }
        self.attention_weights = {}
        self.fusion_history = []

    def _extract_features(self, modality_data: ModalityData) -> np.ndarray:
        """从模态数据中提取特征"""
        data = modality_data.data

        if isinstance(data, np.ndarray):
            return self._normalize(data.flatten())

        elif isinstance(data, dict):
            features = []
            for key in sorted(data.keys()):
                value = data[key]
                if isinstance(value, np.ndarray):
                    features.extend(value.flatten())
                elif isinstance(value, (int, float)):
                    features.append(value)
            return self._normalize(np.array(features))

        elif isinstance(data, (int, float)):
            return self._normalize(np.array([data]))

        else:
            return self._normalize(np.array([0.0]))

    def _normalize(self, features: np.ndarray) -> np.ndarray:
        """标准化特征向量"""
        if len(features) == 0:
            return np.array([0.0])

        mean = np.mean(features)
        std = np.std(features) + 1e-8

        normalized = (features - mean) / std

        target_dim = self.modality_dimensions.get(self._current_modality, 128)
        if len(normalized) < target_dim:
            padding = np.zeros(target_dim - len(normalized))
            return np.concatenate([normalized, padding])
        elif len(normalized) > target_dim:
            return normalized[:target_dim]

        return normalized

    def _compute_attention(self, modalities: List[ModalityData]) -> Dict[ModalityType, float]:
        """计算注意力权重"""
        weights = {}
        total_confidence = sum(m.confidence for m in modalities)

        if total_confidence == 0:
            equal_weight = 1.0 / len(modalities) if modalities else 0.0
            for m in modalities:
                weights[m.modality_type] = equal_weight
            return weights

        for m in modalities:
            weights[m.modality_type] = m.confidence / total_confidence

        return weights

    def fuse(self, modalities: List[ModalityData]) -> FusionResult:
        """融合多模态数据"""
        if not modalities:
            return FusionResult(
                fused_features=np.array([0.0]),
                modality_weights={},
                confidence=0.0,
                timestamp=time.time(),
                metadata={'error': 'No modalities provided'}
            )

        features = {}
        for m in modalities:
            self._current_modality = m.modality_type
            features[m.modality_type] = self._extract_features(m)

        weights = self._compute_attention(modalities)

        if self.strategy == FusionStrategy.CONCATENATION:
            fused = np.concatenate(list(features.values()))

        elif self.strategy == FusionStrategy.WEIGHTED_SUM:
            max_dim = max(len(f) for f in features.values())
            fused = np.zeros(max_dim)
            for modality_type, feature in features.items():
                weight = weights[modality_type]
                padded = np.zeros(max_dim)
                padded[:len(feature)] = feature
                fused += weight * padded

        elif self.strategy == FusionStrategy.ATTENTION:
            max_dim = max(len(f) for f in features.values())
            fused = np.zeros(max_dim)

            for modality_type, feature in features.items():
                weight = weights[modality_type]
                attention = self._compute_modality_attention(
                    feature, weights[modality_type])
                padded = np.zeros(max_dim)
                padded[:len(feature)] = feature * attention
                fused += weight * padded

        else:
            fused = np.concatenate(list(features.values()))

        overall_confidence = sum(m.confidence * weights.get(m.modality_type, 0)
                                 for m in modalities)

        result = FusionResult(
            fused_features=fused,
            modality_weights=weights,
            confidence=overall_confidence,
            timestamp=time.time(),
            metadata={
                'modalities': [m.modality_type.value for m in modalities],
                'strategy': self.strategy.value,
                'num_modalities': len(modalities)
            }
        )

        self.fusion_history.append(result)
        if len(self.fusion_history) > 1000:
            self.fusion_history.pop(0)

        return result

    def _compute_modality_attention(self, feature: np.ndarray, weight: float) -> np.ndarray:
        """计算单个模态的注意力"""
        attention = np.ones_like(feature) * weight

        if len(feature) > 0:
            variance = np.var(feature)
            attention = attention * (1 + variance * 0.1)

        return attention


class UnifiedMultimodalSystem(BaseModule):
    """统一多模态融合系统"""

    def __init__(self):
        super().__init__(name="unified_multimodal_system", config=None)

        self.fusion_strategy = FusionStrategy.ATTENTION
        self.fusion_engine = MultimodalFusionMultimodalL4(self.fusion_strategy)
        self._registered_perceptors = {}
        self._latest_data: Dict[ModalityType, ModalityData] = {}

        logger.info("统一多模态融合系统初始化完成")

    def register_perceptor(self, modality_type: ModalityType, name: str, callback: callable):
        """注册感知器"""
        self._registered_perceptors[modality_type] = {
            'name': name,
            'callback': callback
        }
        logger.info("注册感知器: %s (%s)", name, modality_type.value)

    def update_modality_data(self, modality_type: ModalityType, data: Any,
                             confidence: float = 1.0, metadata: Optional[Dict] = None):
        """更新模态数据"""
        self._latest_data[modality_type] = ModalityData(
            modality_type=modality_type,
            data=data,
            confidence=confidence,
            timestamp=time.time(),
            metadata=metadata
        )

    def get_latest_data(self) -> Dict[ModalityType, ModalityData]:
        """获取最新数据"""
        return self._latest_data.copy()

    def fuse_all(self) -> FusionResult:
        """融合所有已注册模态的数据"""
        modalities = list(self._latest_data.values())
        return self.fusion_engine.fuse(modalities)

    def fuse_selected(self, modality_types: List[ModalityType]) -> FusionResult:
        """融合指定模态的数据"""
        modalities = [m for m in self._latest_data.values()
                      if m.modality_type in modality_types]
        return self.fusion_engine.fuse(modalities)

    def get_fusion_history(self, max_count: int = 10) -> List[FusionResult]:
        """获取融合历史"""
        return self.fusion_engine.fusion_history[-max_count:]

    def set_fusion_strategy(self, strategy: FusionStrategy):
        """设置融合策略"""
        self.fusion_strategy = strategy
        self.fusion_engine = MultimodalFusionMultimodalL4(strategy)
        logger.info("融合策略更新为: %s", strategy.value)

    def get_status(self) -> Dict[str, Any]:
        """获取状态"""
        return {
            'fusion_strategy': self.fusion_strategy.value,
            'registered_perceptors': {
                k.value: v['name'] for k, v in self._registered_perceptors.items()
            },
            'available_modalities': [k.value for k in self._latest_data.keys()],
            'fusion_history_length': len(self.fusion_engine.fusion_history)
        }


_um_instance = None


def get_multimodal_system() -> UnifiedMultimodalSystem:
    """获取全局多模态融合系统"""
    global _um_instance
    if _um_instance is None:
        _um_instance = UnifiedMultimodalSystem()
    return _um_instance


from common.L3_0_base.base.singleton.singleton import LazyModuleLoader


def __getattr__(name):
    """延迟加载子模块"""
    return LazyModuleLoader.submodule_getattr(__name__, name)


from common.L1_0_definitions.types.multimodal_types import MultimodalConceptNode

from .fusion import (
    MultimodalFusion, UnifiedMultimodalSystem,
    FusionStrategy, FusionResult, ModalityData, ModalityType,
    get_multimodal_fusion, get_multimodal_system,
)

from .bridges import (
    ControlType, ControlSignal,
    VCtrlConditionEncoder, CogVideoXTransformer3D,
    VideoControlPipeline, PPVCtrlTiandaoBridge,
    load_ppvctrl_weights, get_model_info,
)


__all__ = [
    "ModalityType",
    "ModalityData",
    "FusionResult",
    "FusionStrategy",
    "MultimodalFusion",
    "UnifiedMultimodalSystem",
    "get_multimodal_system",
    "MultimodalConceptNode",
    "ControlType",
    "ControlSignal",
    "VCtrlConditionEncoder",
    "CogVideoXTransformer3D",
    "VideoControlPipeline",
    "PPVCtrlTiandaoBridge",
    "load_ppvctrl_weights",
    "get_model_info",
    "get_multimodal_fusion",
]
