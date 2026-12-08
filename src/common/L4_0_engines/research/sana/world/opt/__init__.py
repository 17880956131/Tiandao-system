# -*- coding: utf-8 -*-
from __future__ import annotations
r"""天道光流体世界模型 Sana 优化引擎

基于当前世界模型五大瓶颈做针对性优化:

瓶颈1 — DiffusionPredictor 使用传统DDPM (线性beta噪声→无预测头):
  替代: FlowMatchingPredictor — predict_flow_v + flow_shift + Euler采样
  效果: 收敛速度减少为原来的1/3步数 (20步 vs 10步 DDPM=等效质量)

瓶颈2 — UnifiedWorldModel 固定权重融合 (物理40%+扩散30%+记忆30%):
  替代: AdaptiveFusionModulator — adaLN-Single时间调制, 自适应融合权重
  效果: 早期→高物理权重, 中期→平衡, 晚期→高扩散/记忆权重

瓶颈3 — 无真正的状态注意力机制:
  替代: FlowStateAttention — LiteLA线性注意力O(Nd²)+先ReLU后RoPE
  效果: 长序列状态预测复杂度从O(N²)→O(Nd²)

瓶颈4 — 无空间结构的状态编码:
  替代: GLUMBConvStateEncoder — Gated+DepthwiseConv空间感知
  效果: 状态→空间布局编码→更好的空间预测

瓶颈5 — 条件输入无增强:
  替代: FlowConditionEnhancer — CHI多级条件优化
  效果: 简单条件→丰富细节, 复杂条件→去噪精炼

=================================================================
参考: Sana (NVlabs/MIT, ICLR 2025 Oral)
对接: src/common/L4_1_models/world_model/
=================================================================

拆分结构:
  - sana_world_opt_world.py: 核心组件 (FlowMatchingPredictor, FlowStateAttention,
                               AdaptiveFusionModulator, GLUMBConvStateEncoder,
                               FlowConditionEnhancer)
  - sana_world_opt_optimizer.py: 优化器 (SanaWorldModelOptimizer, get_world_optimizer)
  - sana_world_opt.py: 本文件 (re-export 壳)
"""

# 从世界模型组件模块导出
from common.L4_0_engines.research.sana.world.opt.world import (
    FlowMatchingPredictor,
    FlowStateAttention,
    AdaptiveFusionModulator,
    GLUMBConvStateEncoder,
    FlowConditionEnhancer,
)

# 从优化器模块导出
from common.L4_0_engines.research.sana.world.opt.optimizer import (
    SanaWorldModelOptimizer,
    get_world_optimizer,
)


# ═══════════════════════════════════════════════════════
# 模块导出
# ═══════════════════════════════════════════════════════
__all__ = [
    # 核心组件
    "FlowMatchingPredictor",
    "FlowStateAttention",
    "AdaptiveFusionModulator",
    "GLUMBConvStateEncoder",
    "FlowConditionEnhancer",
    # 优化器
    "SanaWorldModelOptimizer",
    "get_world_optimizer",
]
