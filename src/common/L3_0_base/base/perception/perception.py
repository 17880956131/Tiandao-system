# -*- coding: utf-8 -*-
"""
基础感知类 - 所有感知模块的基类

提供统一的感知接口，支持多模态输入处理。
"""

from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass
import numpy as np

from ..module.module import BaseModule


@dataclass
class PerceptionOutput:
    """感知输出"""
    features: Any = None
    confidence: float = 0.0
    modality: str = ""
    metadata: Dict[str, Any] = None


class L3BasePerception(BaseModule):
    """感知模块基类

    所有感知编码器（视觉、听觉、文本等）都继承此类，
    提供统一的 encode() 接口。

    用法:
        class VisionEncoder(BasePerception):
            def _encode(self, input_data) -> PerceptionOutput:
                features = self.model(input_data)
                return PerceptionOutput(
                    features=features,
                    confidence=0.95,
                    modality="vision"
                )
    """

    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self.output_dim: int = config.get("output_dim", 256) if config else 256
        self._modality: str = "unknown"

    @property
    def modality(self) -> str:
        return self._modality

    def encode(self, input_data: Any) -> PerceptionOutput:
        """编码输入数据

        Args:
            input_data: 原始输入数据

        Returns:
            PerceptionOutput 编码结果
        """
        if not self._initialized:
            self.initialize()
        return self._encode(input_data)

    def _encode(self, input_data: Any) -> PerceptionOutput:
        """子类重写此方法实现具体的编码逻辑"""
        raise NotImplementedError("子类必须实现 _encode 方法")

    def __call__(self, input_data: Any) -> PerceptionOutput:
        return self.encode(input_data)

    def get_output_dim(self) -> int:
        return self.output_dim
