# -*- coding: utf-8 -*-
"""
JEPA 世界模型 — 基于李昆联合嵌入预测架构（重导出真实实现）

从 common.L4_1_models.cognitive.jepa.world_model 重新导出完整模块。

配置驱动 (_system_mount.yaml):
  init_method: get_jepa_world_model
  sub: jepa_config
"""

from common.L4_1_models.cognitive.jepa.world_model import (
    JEPAEncoder, LightweightJEPAEncoder,
    JEPAPredictor, HierarchicalJEPAPredictor,
    EnergyBasedModel, PhysicsEnergyModel, SimplePhysicsEngine,
    HierarchicalJEPAWorldModel, create_world_model,
    JEPAConfig, get_default_jepa_config, get_jepa_config_by_task,
    SimpleSequenceDataset, train_jepa_world_model,
)


from common.L4_1_models.components.cognitive.self.supervised.trainer import JEPATrainer

from types import SimpleNamespace


def get_jepa_world_model(**kwargs):
    """
    工厂函数 — _system_mount.yaml 的 init_method 入口。

    返回命名空间包含 jepa_config 子组件。
    """
    return SimpleNamespace(
        jepa_config=get_default_jepa_config(),
        create_model=create_world_model,
    )


__all__ = [
    "JEPAEncoder", "LightweightJEPAEncoder",
    "JEPAPredictor", "HierarchicalJEPAPredictor",
    "EnergyBasedModel", "PhysicsEnergyModel", "SimplePhysicsEngine",
    "HierarchicalJEPAWorldModel", "create_world_model",
    "JEPAConfig", "get_default_jepa_config", "get_jepa_config_by_task",
    "SimpleSequenceDataset", "JEPATrainer", "train_jepa_world_model",
    "get_jepa_world_model",
]
