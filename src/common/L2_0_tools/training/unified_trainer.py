"""
统一训练器 — Re-export Shell

DEPRECATED (2026-07-15): 组件注册已迁移到
  configs/model/wiring/wiring_integrations.yaml 的 tool_integrations.unified_trainer
执行逻辑委托: common.L2_0_tools.connectors.ToolIntegrationLoader

拆分历史:
  - trainer_config.py          → BatchItem, DataSplit, EpochResult, TrainingHistory
  - trainer_data_pipeline.py   → DataPipeline (数据加载/分词/批次划分)
  - trainer_forward_mixin.py   → ForwardModelMixin (前向传播/认知状态同步)
  - trainer_loop_mixin.py      → TrainingLoopMixin (训练循环编排)
  - trainer_core.py            → UnifiedSingularTrainer + evaluate_model
"""
from common.L1_0_definitions.config.trainer_config import (
    BatchItem, DataSplit, EpochResult, TrainingHistory,
    TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT,
)
from common.L2_0_tools.training.trainer.data_pipeline import DataPipeline
from common.L2_0_tools.training.trainer_forward_mixin import ForwardModelMixin
from common.L3_0_base.mixins.trainer.loop.mixin import TrainingLoopMixin
from common.L2_0_tools.training.trainer_core import (
    UnifiedSingularTrainer, evaluate_model,
)

__all__ = [
    "BatchItem",
    "DataSplit",
    "EpochResult",
    "TrainingHistory",
    "TRAIN_SPLIT",
    "VAL_SPLIT",
    "TEST_SPLIT",
    "DataPipeline",
    "ForwardModelMixin",
    "TrainingLoopMixin",
    "UnifiedSingularTrainer",
    "evaluate_model",
]
