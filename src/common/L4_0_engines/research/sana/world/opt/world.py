# -*- coding: utf-8 -*-
r"""天道光流体世界模型 Sana 优化引擎 - 核心组件 (canonical 聚合导出层)

五大优化组件的真实实现已下沉至 common.L4_1_models.diffusion.sana_optimizer。
本模块聚合导出以兼容历史引用路径, 不再持有类实现。

1. FlowMatchingPredictor — 流匹配状态预测器
2. FlowStateAttention — LiteLA 线性注意力状态预测
3. AdaptiveFusionModulator — adaLN-Single 自适应融合调制器
4. GLUMBConvStateEncoder — 空间感知状态编码器
5. FlowConditionEnhancer — 世界模型条件增强

参考: Sana (NVlabs/MIT, ICLR 2025 Oral)
"""
from __future__ import annotations

from common.L4_1_models.diffusion.sana_optimizer import (
    FlowMatchingPredictor,
    FlowStateAttention,
    AdaptiveFusionModulator,
    GLUMBConvStateEncoder,
    FlowConditionEnhancer,
)

__all__ = [
    "FlowMatchingPredictor",
    "FlowStateAttention",
    "AdaptiveFusionModulator",
    "GLUMBConvStateEncoder",
    "FlowConditionEnhancer",
]
