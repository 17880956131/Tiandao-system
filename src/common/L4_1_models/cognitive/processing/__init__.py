# -*- coding: utf-8 -*-
"""处理层 — 特征提取、全局预处理、反幻觉"""

from common.L4_1_models.cognitive.processing.feature_extraction import get_time_of_day, extract_features
from common.L4_1_models.cognitive.processing.global_preprocessor import (
    LanguagePreprocessResult, VisualPreprocessResult, GlobalPreprocessor,
)
from common.L4_1_models.cognitive.processing.hallucination_suppressor import (
    FactNode, EventRecord, EventConsistencyStack, SpatiotemporalAttentionBias,
    HallucinationSuppressor,
)

__all__ = [
    "get_time_of_day", "extract_features",
    "LanguagePreprocessResult", "VisualPreprocessResult", "GlobalPreprocessor",
    "FactNode", "EventRecord", "EventConsistencyStack", "SpatiotemporalAttentionBias",
    "HallucinationSuppressor",
]
