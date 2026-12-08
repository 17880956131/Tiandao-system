# -*- coding: utf-8 -*-
"""训练核心类型定义 — L1 定义层版本

本模块是训练相关类型的最底层定义源：
  - TrainingMetrics: 训练指标（已下沉到 L1，L2/L3 应从本模块导入）
  - TrainingConfig: 训练配置（保留从 L2 反向引用以兼容现有代码，待后续治理）
  - EpochResult: 单轮训练结果

架构原则：所有训练相关纯数据类型应在 L1 定义，L2/L3 不应反向定义这些类型。

导入顺序说明（重要）：
  TrainingMetrics 必须在 `from common.L2_0_tools... import TrainingConfig` 之前定义。
  原因：L2 trainer.py 顶部会反向导入本模块的 TrainingMetrics；若 TrainingMetrics
  尚未定义，会触发 ImportError。先定义 TrainingMetrics 再导入 L2，可打破循环。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# TrainingMetrics 必须在 L2 反向导入之前定义（见模块 docstring 说明）
@dataclass
class TrainingMetrics:
    """训练指标 — 统一输出格式（L1 定义层 canonical 源）

    历史位置：原位于 common.L3_0_base.unified.training.loop.TrainingMetrics
    下沉原因：纯 dataclass 无 L3 业务依赖，下沉到 L1 后 L2/L3 都从 L1 引用，
             彻底消除 L1→L3、L2→L3 的反向依赖（2026-08-01 治理）。
    兼容性：L3_0_base.unified.training.loop 仍 re-export 本类，外部代码无需改动。
    """

    step: int = 0
    loss: float = 0.0

    learning_rate: float = 0.0
    grad_norm: float = 0.0
    elapsed: float = 0.0

    eval_loss: Optional[float] = None
    eval_accuracy: Optional[float] = None

    modality_losses: Dict[str, float] = field(default_factory=dict)
    accuracy: 'Any' = None
    epoch: 'Any' = None
    extra: 'Any' = None
    lr: 'Any' = None
    epoch_time: 'Any' = None
    train_accuracy: 'Any' = None
    train_loss: 'Any' = None
    val_accuracy: 'Any' = None
    val_loss: 'Any' = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "loss": self.loss,
            "lr": self.learning_rate,
            "grad_norm": self.grad_norm,
            "elapsed": self.elapsed,
            "eval_loss": self.eval_loss,
            "eval_accuracy": self.eval_accuracy,
        }


# TrainingConfig 反向引用 L2 — 放在 TrainingMetrics 之后，避免循环导入
from common.L2_0_tools.plugins.packages.trainer import TrainingConfig


from common.L1_0_definitions.config.trainer_config import EpochResult


@dataclass
class HistoricalEvent:
    event_id: str
    name: str
    year: int
    month: int
    day: int
    keyword: str
    description: str
    significance: float
    coordinate: Optional[Any] = None


@dataclass
class EventRelationship:
    source_id: str
    target_id: str
    relationship_type: str
    strength: float


@dataclass
class HistoricalPeriod:
    name: str
    start_year: int
    end_year: int
    description: str


@dataclass
class SpatialTemporalFactCoordinate:
    space_region: str = ""
    time_point: int = 0
    time_range: Optional[tuple] = None


@dataclass
class SpatialTemporalFactIndex:
    temporal_index: Dict[int, List[str]] = field(default_factory=dict)
    spatial_index: Dict[str, List[str]] = field(default_factory=dict)
    keyword_index: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class Fact:
    fact_id: str
    content: str
    source: str
    timestamp: float


@dataclass
class CognitiveStateSnapshot:
    timestamp: float = 0.0
    period: str = ""
    active_events: List[str] = field(default_factory=list)
    cognitive_load: float = 0.0
    attention_focus: str = ""


@dataclass
class AxisConfig:
    time_range: Optional[tuple] = None
    event_capacity: int = 1000
    enable_spatial_index: bool = True


__all__ = [
    "TrainingConfig",
    "TrainingMetrics",
    "EpochResult",
    "HistoricalEvent",
    "EventRelationship",
    "HistoricalPeriod",
    "SpatialTemporalFactCoordinate",
    "SpatialTemporalFactIndex",
    "Fact",
    "CognitiveStateSnapshot",
    "AxisConfig",
]


# 域前缀别名 — 消除与 config/trainer_config 的命名歧义
TrainingEpochResult = EpochResult