# -*- coding: utf-8 -*-
"""多模态融合子模块"""

from .fusion import (
    MultimodalFusion, UnifiedMultimodalSystem,
    FusionStrategy, FusionResult, ModalityData, ModalityType,
    get_multimodal_fusion, get_multimodal_system,
)

__all__ = [
    "MultimodalFusion", "UnifiedMultimodalSystem",
    "FusionStrategy", "FusionResult", "ModalityData", "ModalityType",
    "get_multimodal_fusion", "get_multimodal_system",
]
