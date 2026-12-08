# -*- coding: utf-8 -*-
"""Diffusion 状态优化器 — Sana世界模型优化器 5大核心组件 (canonical)

迁移自: common.L4_1_models.world_model.sana_optimizer
参考: Sana (NVlabs/MIT, ICLR 2025 Oral)

本模块是 Sana 世界模型优化器组件的唯一真实实现源(canonical)。
旧路径 common.L4_1_models.world_model.sana_optimizer 保留下层 re-export 别名。

包含5个组件:
  1. FlowMatchingPredictor — 流匹配状态预测器
  2. FlowStateAttention — LiteLA线性注意力
  3. AdaptiveFusionModulator — adaLN-Single自适应融合
  4. GLUMBConvStateEncoder — 空间感知编码器
  5. FlowConditionEnhancer — 条件增强器

配置化: configs/model/sana_optimizer.yaml 提供参数化配置
"""
from .flow_matching import FlowMatchingPredictor
from .attention import FlowStateAttention
from .fusion import AdaptiveFusionModulator
from .spatial_encoder import GLUMBConvStateEncoder
from .condition_enhancer import FlowConditionEnhancer

__all__ = [
    "FlowMatchingPredictor",
    "FlowStateAttention",
    "AdaptiveFusionModulator",
    "GLUMBConvStateEncoder",
    "FlowConditionEnhancer",
]
