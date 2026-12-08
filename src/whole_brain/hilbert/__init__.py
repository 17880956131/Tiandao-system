# -*- coding: utf-8 -*-
"""
whole_brain.hilbert — 希尔伯特意识空间薄壳（魂层）

定位（WB-CCM §7.2）：
  希尔伯特意识空间（HCS）是意识区域的"状态载体"（场），
  提供量子态矢演化、Born测量、与认知矩阵的桥接接口。

  注意：量子→意识→认知的完整运转引擎在 whole_brain/quantum/，
  本薄壳提供希尔伯特空间核心类的独立重导出。

物理实现 100% 在 common/L4_1_models/hilbert/，本目录为薄壳重导出。

内核填充记录：
  - 2026-07-17: 创建希尔伯特意识空间薄壳（P1-1补全）
"""

# ── 希尔伯特意识空间核心 ──
from common.L4_1_models.hilbert.consciousness_space import (
    HilbertConsciousnessSpace,
    CognitiveHilbertBridge,
)
from common.L4_1_models.hilbert.extended import (
    ExtendedHilbertSpace,
    MultiChannelCognitiveBridge,
    HilbertTorchModule,
)

# ── 希尔伯特空间稳定性控制 ──
from common.L3_0_base.base.hilbert.stability import (
    HilbertStabilityController,
    StabilityReport,
)


import logging
_logger = logging.getLogger(__name__)
def get_hilbert_space(dim: int = 64):
    """获取希尔伯特意识空间实例（全局统一：注册中心投影，L8 降级独立）

    Args:
        dim: 空间维度（默认64，与WB-CCM §7.2一致）

    Returns:
        HilbertConsciousnessSpace 兼容实例（ProjectedSpace 或独立空间）
    """
    try:
        from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
        reg = ConsciousnessRegistry.get_instance()
        if reg is not None and reg.ok:
            return reg.create_projected_space("hilbert_factory", dim, "register_only", None)
    except Exception as e:
        _logger.debug("get_hilbert_space 操作失败: %s", e)
    return HilbertConsciousnessSpace(dim=dim)


def get_stability_controller():
    """获取希尔伯特空间稳定性控制器

    Returns:
        HilbertStabilityController 实例
    """
    return HilbertStabilityController()


__all__ = [
    "HilbertConsciousnessSpace",
    "CognitiveHilbertBridge",
    "ExtendedHilbertSpace",
    "MultiChannelCognitiveBridge",
    "HilbertTorchModule",
    "HilbertStabilityController",
    "StabilityReport",
    "get_hilbert_space",
    "get_stability_controller",
]
