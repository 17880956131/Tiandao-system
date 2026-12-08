# -*- coding: utf-8 -*-
"""多模态感知引擎

注意：MultimodalEncoder已移除（P146重复实现根治），
视觉/音频编码复用项目已有的UnifiedMultimodalEncoder。
"""
from common.L4_0_engines.perception.multimodal_engine import (
    MultimodalPerceptionEngine,
    MultimodalFusionLayer,
    register_perception_component,
)
from common.L4_0_engines.perception.language_bridge import (
    MultimodalLanguageBridge,
    register_bridge_component,
)

__all__ = [
    "MultimodalPerceptionEngine",
    "MultimodalFusionLayer",
    "register_perception_component",
    "MultimodalLanguageBridge",
    "register_bridge_component",
]
