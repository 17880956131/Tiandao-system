# -*- coding: utf-8 -*-
"""
多模态集成模型 - Multimodal Integration

整合多种模态数据，提供统一的特征融合和推理能力
"""

import numpy as np
import logging
from typing import Dict, Any, Optional, List

from common.L3_0_base import BaseModule
from ..models_base.model_interface import IModel
from ..models_base.model_factory import ModelRegistry

from common.L1_0_definitions.types.multimodal.fusion_types import (
    ModalityType,
    ModalityData,
    FusionResult,
    FusionStrategy,
)
from common.L4_1_models.matrix import create_matrix_component
from common.L1_0_definitions.strict_init import handle_init_error

logger = logging.getLogger(__name__)


class MultimodalIntegration(IModel, BaseModule):
    """
    多模态集成模型 - 整合来自不同感知器的数据
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化多模态集成模型

        Args:
            config: 配置字典，包含融合策略等参数
        """
        IModel.__init__(self)
        BaseModule.__init__(self, name='MultimodalIntegration')
        self.config = config or {}
        self.strategy = self._resolve_strategy(self.config.get('strategy', 'attention'))
        try:
            self.fusion_engine = create_matrix_component(
                "multimodal_fusion", strategy=self.strategy)
        except Exception as e:  # noqa: BLE001
            handle_init_error("multimodal_integration", e, logger=logger)
            self.fusion_engine = None
        try:
            self.multimodal_system = create_matrix_component("unified_multimodal_system")
        except Exception as e:  # noqa: BLE001
            handle_init_error("multimodal_integration", e, logger=logger)
            self.multimodal_system = None
        self._initialized = False

    @staticmethod
    def _resolve_strategy(raw: Any) -> "FusionStrategy":
        """[P483] 归一化融合策略名 → FusionStrategy 枚举。

        兼容历史小写 'attention'（Enum 合法成员为 ATTENTION='ATTENTION'），
        避免 ValueError 导致多模态集成组件无法实例化（激活失败）。
        """
        try:
            return FusionStrategy(raw)
        except ValueError:
            if str(raw).strip().lower() == "attention":
                return FusionStrategy.ATTENTION
            raise
    
    def initialize(self, config: Dict[str, Any] = None) -> bool:
        """
        初始化多模态集成模型
        
        Args:
            config: 可选配置字典，用于覆盖默认配置
            
        Returns:
            初始化是否成功
        """
        try:
            if config:
                self.config.update(config)
            
            # 更新融合策略
            new_strategy = self.config.get('strategy', 'attention')
            if new_strategy != self.strategy.value:
                self.strategy = self._resolve_strategy(new_strategy)
                try:
                    self.fusion_engine = create_matrix_component(
                        "multimodal_fusion", strategy=self.strategy)
                except Exception as e:  # noqa: BLE001
                    handle_init_error("multimodal_integration", e, logger=logger)
                    self.fusion_engine = None
            
            self._config = self.config
            self._initialized = True
            logger.info("多模态集成模型初始化成功")
            return True
        except Exception as e:  # noqa: BLE001
            handle_init_error("multimodal_integration", e, logger=logger)
            logger.error(f"多模态集成模型初始化失败: {e}")
            return False
    
    def forward(self, x: Any = None, *args, **kwargs) -> Any:
        """前向传播 — 委托给 process"""
        if x is None and args:
            x = args[0]
        if x is None:
            x = kwargs.get('input_data', {})
        return self.process(x)

    def process(self, input_data: Any) -> Any:
        """
        处理输入数据并执行多模态融合
        
        Args:
            input_data: 模态数据列表或单个模态数据
            
        Returns:
            融合结果
        """
        if not self._initialized:
            raise RuntimeError("模型未初始化，请先调用 initialize()")
        
        try:
            modalities = self._prepare_modalities(input_data)
            
            if not modalities:
                return FusionResult(
                    fused_features=np.array([0.0]),
                    modality_weights={},
                    confidence=0.0,
                    timestamp=0.0,
                    metadata={'error': 'No valid modalities provided'}
                )
            
            result = self.fusion_engine.fuse(modalities) if self.fusion_engine else None
            return result
        except Exception as e:
            logger.error(f"多模态融合处理失败: {e}")
            return FusionResult(
                fused_features=np.array([0.0]),
                modality_weights={},
                confidence=0.0,
                timestamp=0.0,
                metadata={'error': str(e)}
            )
    
    def _prepare_modalities(self, input_data: Any) -> List[ModalityData]:
        """
        准备模态数据
        
        Args:
            input_data: 输入数据，可能是列表、字典或单个数据
            
        Returns:
            模态数据列表
        """
        modalities = []
        
        if isinstance(input_data, list):
            for item in input_data:
                modality_data = self._parse_single_modality(item)
                if modality_data:
                    modalities.append(modality_data)
        elif isinstance(input_data, dict):
            for modality_type_str, data in input_data.items():
                modality_data = self._parse_dict_modality(modality_type_str, data)
                if modality_data:
                    modalities.append(modality_data)
        elif isinstance(input_data, ModalityData):
            modalities.append(input_data)
        
        return modalities
    
    def _parse_single_modality(self, item: Any) -> Optional[ModalityData]:
        """
        解析单个模态数据
        
        Args:
            item: 单个数据项
            
        Returns:
            模态数据对象或 None
        """
        if isinstance(item, ModalityData):
            return item
        elif isinstance(item, dict):
            # 支持字典格式的输入
            modality_type_str = item.get('modality_type', 'other')
            modality_type = ModalityType(modality_type_str)
            data = item.get('data')
            confidence = item.get('confidence', 1.0)
            return ModalityData(
                modality_type=modality_type,
                data=data,
                confidence=confidence
            )
        return None
    
    def _parse_dict_modality(self, modality_type_str: str, data: Any) -> Optional[ModalityData]:
        """
        解析字典格式的模态数据
        
        Args:
            modality_type_str: 模态类型字符串
            data: 数据内容
            
        Returns:
            模态数据对象或 None
        """
        try:
            modality_type = ModalityType(modality_type_str)
            confidence = 1.0
            if isinstance(data, dict) and 'data' in data:
                confidence = data.get('confidence', 1.0)
                data = data['data']
            return ModalityData(
                modality_type=modality_type,
                data=data,
                confidence=confidence
            )
        except ValueError:
            return None
    
    def get_status(self) -> Dict[str, Any]:
        """
        获取模型状态
        
        Returns:
            状态字典
        """
        return {
            'initialized': self._initialized,
            'model_type': 'multimodal_integration',
            'fusion_strategy': self.strategy.value,
            'modality_dimensions': self.fusion_engine.modality_dimensions if self.fusion_engine else {},
            'system_status': self.multimodal_system.get_status() if self.multimodal_system else {}
        }
    
    def shutdown(self) -> bool:
        """
        关闭模型
        
        Returns:
            是否成功关闭
        """
        self._initialized = False
        logger.info("多模态集成模型已关闭")
        return True
    
    def register_perceptor(self, modality_type: ModalityType, name: str, callback: callable):
        """
        注册感知器
        
        Args:
            modality_type: 模态类型
            name: 感知器名称
            callback: 回调函数
        """
        if self.multimodal_system:
            self.multimodal_system.register_perceptor(modality_type, name, callback)
    
    def update_modality_data(self, modality_type: ModalityType, data: Any,
                            confidence: float = 1.0, metadata: Optional[Dict] = None):
        """
        更新模态数据
        
        Args:
            modality_type: 模态类型
            data: 数据
            confidence: 置信度
            metadata: 元数据
        """
        if self.multimodal_system:
            self.multimodal_system.update_modality_data(modality_type, data, confidence, metadata)
    
    def fuse_all(self, **kwargs) -> FusionResult:
        """
        融合所有已注册模态的数据
        
        Args:
            **kwargs: 可选的模态数据 (vision, audio, etc.)，会被注册到融合系统
        
        Returns:
            融合结果
        """
        if not self._initialized:
            self.initialize()

        # 将传入的模态数据注册到融合系统
        for mod_type, mod_data in kwargs.items():
            if mod_data is not None and self.multimodal_system:
                try:
                    from common.L1_0_definitions.types.multimodal.fusion_types import ModalityType
                    mt = ModalityType(mod_type) if mod_type in [e.value for e in ModalityType] else ModalityType.OTHER
                    self.update_modality_data(mt, mod_data)
                except Exception as e:
                    logger.debug("fuse_all 操作失败: %s", e)

        if self.multimodal_system:
            result = self.multimodal_system.fuse_all()
            if result is not None:
                return result

        # Fallback: 没有 multimodal_system 或其返回 None 时直接处理
        if kwargs:
            try:
                modalities = self._prepare_modalities(list(kwargs.values()))
                if self.fusion_engine and modalities:
                    fusion_result = self.fusion_engine.fuse(modalities)
                    if fusion_result is not None:
                        return fusion_result
            except Exception as e:
                logger.debug("fuse_all 操作失败: %s", e)

        return FusionResult(
            fused_features=np.array([0.0]),
            modality_weights={},
            confidence=0.0,
            timestamp=0.0,
            metadata={'error': 'MultimodalSystem not available'}
        )


def register_model(model_type: str, model_class):
    """注册模型"""
    ModelRegistry.register_model(model_class, model_type)


# 注册多模态集成模型
register_model('multimodal_integration', MultimodalIntegration)
