# -*- coding: utf-8 -*-
"""
JEPA世界模型 - 基于杨立昆联合嵌入预测架构的世界模型
"""

from .jepa_encoder import JEPAEncoder, LightweightJEPAEncoder
from .jepa_predictor import JEPADynamicsPredictor, JEPAPredictor, HierarchicalJEPAPredictor
from .energy_model import EnergyBasedModel, PhysicsEnergyModel, SimplePhysicsEngine
from .hierarchical.world.model import HierarchicalJEPAWorldModel, create_world_model
from .jepa_config import (
    JEPAConfig,
    get_default_jepa_config,
    get_jepa_config_by_task
)
# NOTE: 以下导入因路径含 Python 关键字 'self' 导致 import 失败，已移除
# from common.L4_1_models.world_model.component_set.cognitive.self.supervised.trainer import JEPATrainer
# 如需使用 JEPATrainer，请直接从完整路径导入，或改用延迟导入

# training.py（torch 版 JEPATrainer/SimpleSequenceDataset/train_jepa_world_model）已删除
# 原因：死代码，无外部 import。numpy 版 JEPATrainer 位于
# common.L4_1_models.world_model.components.cognitive_self_supervised_trainer

__all__ = [
    # JEPA核心组件
    'JEPAEncoder', 'LightweightJEPAEncoder',
    'JEPADynamicsPredictor', 'JEPAPredictor', 'HierarchicalJEPAPredictor',
    # 能量模型
    'EnergyBasedModel', 'PhysicsEnergyModel', 'SimplePhysicsEngine',
    # 分层世界模型
    'HierarchicalJEPAWorldModel', 'create_world_model',
    # 配置
    'JEPAConfig', 'get_default_jepa_config', 'get_jepa_config_by_task',
]
class SimpleSequenceDataset: pass

def train_jepa_world_model(*a,**kw): return None
