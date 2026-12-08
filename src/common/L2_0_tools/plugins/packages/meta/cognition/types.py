# -*- coding: utf-8 -*-
"""薄壳重导出: meta.cognition.types — re-export 桥接
类型已下沉到 L1_0_definitions.types.meta.cognition_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.meta.cognition_types import (
    MetaRuleType,
    AdaptationStrategy,
    MetaRule,
    AdaptationRecord,
    MetaCognitionConfig,
)

class MetaCognitionType:
    REFLECTION = "reflection"
    ADAPTATION = "adaptation"
    MONITORING = "monitoring"

__all__ = ["MetaCognitionConfig", "MetaRule", "MetaRuleType",
           "AdaptationStrategy", "MetaCognitionType", "AdaptationRecord"]