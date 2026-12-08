# -*- coding: utf-8 -*-
"""
PhysicalDataTrainer — 物理环境同步数据集双向验证训练编排器

定位：
  - 从物理环境(摄像头/音频/感知桥)实时采集感官数据
  - 从本地数据集(data/目录下的parquet/jsonl等)加载标注数据
  - 两者同步输入主模型，通过 BidirectionalValidator 做双向循环一致性验证
  - 最终触发 CompleteTrainer / 主模型参数更新

子模块结构（v4.3 语义拆分）：
  - physical_data_trainer_types.py   : 类型定义（TrainStepMetrics / TrainerReport / text_to_feature）
  - physical_data_trainer_physics.py : 物理数据捕获（capture_sensoryImpl）
  - physical_data_trainer_core.py    : 核心逻辑（DatasetSource / PhysicalDataTrainer 主类）
  - physical_data_trainer.py         : 本文件 → re-export 壳（≤200行）

设计原则（项目强制规范）：
  - 单个文件 <= 500 行
  - 不硬编码跨模块导入（延迟导入）
  - 扁平化结构、不嵌套子包
"""
from __future__ import annotations

from common.L1_0_definitions.types.physical.data_storage.trainer.types import (
    TrainerReport,
    TrainStepMetrics,
    text_to_feature,
)

_PHYSICAL_TRAINER_CACHE: dict = {}

def __getattr__(name: str):
    if name in ("DatasetSource", "PhysicalDataTrainer", "get_physical_trainer"):
        if name not in _PHYSICAL_TRAINER_CACHE:
            try:
                _mod = __import__(
                    "common.L4_0_engines.infra.training.physical.data_trainer",
                    fromlist=[name])
                _PHYSICAL_TRAINER_CACHE[name] = getattr(_mod, name)
            except ImportError:
                raise AttributeError(
                    f"无法加载 physical data_trainer 类型 '{name}'，"
                    f"请确保 common.L4_0_engines.infra.training.physical.data_trainer 可用"
                ) from None
        return _PHYSICAL_TRAINER_CACHE[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    # 主类
    "PhysicalDataTrainer",
    "DatasetSource",
    # 数据结构
    "TrainStepMetrics",
    "TrainerReport",
    # 函数
    "text_to_feature",
    "get_physical_trainer",
]
