# -*- coding: utf-8 -*-
"""
特征适配器注册表 — 薄壳

正本: common/L4_0_engines/agents/strategy/core_engine.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 97.3% 重复 L4 版本，改为重导出
  - 2026-10-08: P516 治理 — 正本路径扁平化（去 core/strategy/ 双层）
  - 2026-10-08: P516 修正 — 文件名 ≥3 词违规，core_strategy_engine → core_engine（AGENT_RULES v5.0）
"""
from __future__ import annotations

from common.L4_0_engines.agents.strategy.core_engine import (
    PadTruncateAdapter,
    LinearProjectionAdapter,
    FeatureAdapterRegistry,
    StrategyRegistry,
    DynamicPipelineExecutor,
    IFusionStrategy,
    StaticWeightedFusion,
    GatedAttentionFusion,
    IStateUpdateStrategy,
    EMAStateUpdate,
    MomentumStateUpdate,
    IFeatureAdapter,
    PipelineStep,
    PipelineConfig,
)

__all__ = [
    "PadTruncateAdapter",
    "LinearProjectionAdapter",
    "FeatureAdapterRegistry",
    "StrategyRegistry",
    "DynamicPipelineExecutor",
    "IFusionStrategy",
    "StaticWeightedFusion",
    "GatedAttentionFusion",
    "IStateUpdateStrategy",
    "EMAStateUpdate",
    "MomentumStateUpdate",
    "IFeatureAdapter",
    "PipelineStep",
    "PipelineConfig",
]
