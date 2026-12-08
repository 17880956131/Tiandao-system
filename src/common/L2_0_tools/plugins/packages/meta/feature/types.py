# -*- coding: utf-8 -*-
"""薄壳重导出: meta.feature.types — re-export 桥接
类型已下沉到 L1_0_definitions.types.meta.feature_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.meta.feature_types import (
    FeatureSlice,
    FeatureState,
    DimensionExpansionEvent,
    ConceptMaturationState,
    WeightSlice,
    FeatureGradientTrajectory,
    MetaLearnedState,
)

__all__ = ["MetaLearnedState", "FeatureSlice", "FeatureState", 
           "DimensionExpansionEvent", "ConceptMaturationState",
           "WeightSlice", "FeatureGradientTrajectory"]