# -*- coding: utf-8 -*-
"""
训练特征配置 — 配置驱动，禁止硬编码

从 unified_training.yaml 的 training_features 段读取所有 P0/P1/P2 参数。
v4.0: 替代 orchestrator.__init__ 中的 ~85 个硬编码值。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import yaml
import os


from common.L1_0_definitions.types.strategy.pipeline_types import PipelineStep


@dataclass
class QualityGateConfig:
    enabled: bool = True
    warmup_steps: int = 5
    window_size: int = 10
    threshold_ratio: float = 1.5
    consecutive_limit: int = 3


@dataclass
class CheckpointRollbackConfig:
    enabled: bool = True
    max_checkpoints: int = 5
    auto_interval: int = 50
    rollback_patience: int = 5
    first_checkpoint_at_step: int = 10


@dataclass
class TrainingMetricsConfig:
    enabled: bool = True
    window: int = 50
    improving_ratio: float = 0.95
    degrading_ratio: float = 1.05


@dataclass
class FastAdaptConfig:
    enabled: bool = True
    lr_multiplier: float = 3.0
    steps: int = 20
    trigger_loss_ratio: float = 1.3
    trigger_min_steps: int = 20
    trigger_window: int = 15


@dataclass
class TrainingLockConfig:
    enabled: bool = True
    max_wait_s: float = 0.5


@dataclass
class AdaptiveLearningConfig:
    enabled: bool = True
    lr_boost_factor: float = 2.0
    lr_reduce_factor: float = 0.5
    boost_threshold: float = 0.95
    degrade_threshold: float = 1.1
    skip_threshold: float = 0.01
    skip_max: int = 5
    scheduler_T0_min: int = 50
    scheduler_T0_max: int = 800
    scheduler_T0_step: int = 10
    scheduler_T0_recover: int = 20


@dataclass
class EWCConfig:
    enabled: bool = True
    lambda_: float = 0.1  # YAML key is "lambda"
    sample_interval: int = 10
    fisher_clamp_min: float = 1e-8


@dataclass
class ReplayConfig:
    enabled: bool = True
    capacity: int = 200
    batch_size: int = 4
    interval: int = 5
    weight: float = 0.05
    high_loss_ratio: float = 0.7


@dataclass
class IncrementalLearningConfig:
    enabled: bool = True
    task_boundary_threshold: float = 2.0
    distribution_window: int = 100


from common.L1_0_definitions.types.multimodal.transformer_types import MultimodalConfig


@dataclass
class AuxiliaryLossConfig:
    weight: float = 0.01
    components_to_skip: List[str] = field(default_factory=lambda: [
        "model", "knowledge_graph", "consciousness_bridge",
        "cognitive_system", "cog_matrix", "spiking_cnn", "spiking_rnn"
    ])
    component_input_dims: Dict[str, List[int]] = field(default_factory=dict)


@dataclass
class LossWeightsConfig:
    consciousness: float = 0.1
    brain_fluid: float = 0.1
    coherence_delta: float = 0.1


@dataclass
class GeneralConfig:
    loss_history_max_size: int = 500
    grad_clip_max_norm: float = 1.0
    best_loss_initial: float = 1e10
    # [P1-5] 训练链路选择：legacy=旧引擎占位；orchestrator=coordinator→orchestrator 真训练链。
    train_route: str = "legacy"


@dataclass
class TrainingFeatureConfig:
    """统一训练特征配置 — 配置驱动的唯一权威来源

    从 unified_training.yaml 的 training_features 段加载。
    orchestrator.__init__ 读取此配置而非硬编码值。
    """
    # ── 管道步骤 ──
    pipeline_steps: List[PipelineStep] = field(default_factory=list)

    # ── 各特征配置 ──
    quality_gate: QualityGateConfig = field(default_factory=QualityGateConfig)
    checkpoint_rollback: CheckpointRollbackConfig = field(default_factory=CheckpointRollbackConfig)
    training_metrics: TrainingMetricsConfig = field(default_factory=TrainingMetricsConfig)
    fast_adapt: FastAdaptConfig = field(default_factory=FastAdaptConfig)
    training_lock: TrainingLockConfig = field(default_factory=TrainingLockConfig)
    adaptive_learning: AdaptiveLearningConfig = field(default_factory=AdaptiveLearningConfig)
    ewc: EWCConfig = field(default_factory=EWCConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    incremental_learning: IncrementalLearningConfig = field(default_factory=IncrementalLearningConfig)
    multimodal: MultimodalConfig = field(default_factory=MultimodalConfig)
    auxiliary_loss: AuxiliaryLossConfig = field(default_factory=AuxiliaryLossConfig)
    loss_weights: LossWeightsConfig = field(default_factory=LossWeightsConfig)
    general: GeneralConfig = field(default_factory=GeneralConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "TrainingFeatureConfig":
        """从 YAML 文件加载训练特征配置

        如果文件不存在或没有 training_features 段，返回默认配置。
        """
        if not yaml_path or not os.path.exists(yaml_path):
            return cls()

        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}

        tf = data.get("training_features", {})
        if not tf:
            return cls()

        return cls._from_dict(tf)

    @classmethod
    def _from_dict(cls, d: dict) -> "TrainingFeatureConfig":
        """从字典构建配置"""
        return cls(
            pipeline_steps=[PipelineStep(**s) for s in d.get("pipeline_steps", [])],

            quality_gate=QualityGateConfig(**d.get("quality_gate", {})),
            checkpoint_rollback=CheckpointRollbackConfig(**d.get("checkpoint_rollback", {})),
            training_metrics=TrainingMetricsConfig(**d.get("training_metrics", {})),
            fast_adapt=FastAdaptConfig(**d.get("fast_adapt", {})),
            training_lock=TrainingLockConfig(**d.get("training_lock", {})),
            adaptive_learning=AdaptiveLearningConfig(**d.get("adaptive_learning", {})),
            ewc=EWCConfig(**cls._fix_ewc_keys(d.get("ewc", {}))),
            replay=ReplayConfig(**d.get("replay", {})),
            incremental_learning=IncrementalLearningConfig(**d.get("incremental_learning", {})),
            multimodal=MultimodalConfig(**d.get("multimodal", {})),
            auxiliary_loss=AuxiliaryLossConfig(**d.get("auxiliary_loss", {})),
            loss_weights=LossWeightsConfig(**d.get("loss_weights", {})),
            general=GeneralConfig(**d.get("general", {})),
        )

    @staticmethod
    def _fix_ewc_keys(d: dict) -> dict:
        """将 YAML 中的 'lambda' 转为 Python 中的 'lambda_' """
        if "lambda" in d:
            d = dict(d)
            d["lambda_"] = d.pop("lambda")
        return d
