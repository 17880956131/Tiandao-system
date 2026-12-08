# -*- coding: utf-8 -*-
"""自我递增优化框架（SIOF）— 脑区独立基因组类型定义（L1 定义层）

P1 交付：纯数据类型，供元编排器（SelfIncrementalOrchestrator，P4）与
动态边界推导（derive_bounds，P2）复用。本文件不含任何训练/进化逻辑。

包含：
  - Gene: 结构基因位点（单维度可调参数）
  - BrainRegionGenome: 脑区独立基因组（每脑区一个，独立变异/选择/世代快照）

设计来源：docs/design/自我递增优化框架设计专项.md §六。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class Gene:
    """结构基因位点。

    对应 whole_brain_auto_scaling.RegionSpec.tunable_params 中的单个可调参数：
      key   = 参数名（num_layers / d_model / channels / latent_dim / neurons ...）
      value = 当前值
      step  = 变异步长（来自 tunable_params 的 step 字段）

    min/max 不在本类型中硬编码——由 derive_bounds（P2）从
    「当前规模 × growth_coef」与「硬件预算池」动态推导，
    避免逐脑区人工核定上下限。
    """
    key: str
    value: int
    step: int = 1


@dataclass
class BrainRegionGenome:
    """脑区独立基因组。

    每个脑区一个独立基因组：独立变异 / 选择 / 世代快照，脑区之间基因隔离；
    全局元编排器仅做预算调度与冲突裁决。parent_id 溯源上一代，
    配合 CognitiveWeightStack 世代快照保留逐代梯度（不合并成静态平均）。
    """
    region_id: str
    gene_loci: Dict[str, Gene]
    generation: int = 0
    fitness: float = 0.0
    parent_id: Optional[str] = None


__all__ = ["Gene", "BrainRegionGenome"]
