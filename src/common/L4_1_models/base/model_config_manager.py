# -*- coding: utf-8 -*-
"""薄壳重导出: ModelConfig / ModelConfigManager
- ModelConfig 来自 L1_0_definitions.types.modeling.model_config_types
- ModelConfigManager 来自 L3_0_base.models_base.model.config_manager
"""
from common.L1_0_definitions.types.modeling.model_config_types import ModelConfig  # noqa: F401
from common.L3_0_base.models_base.model.config_manager import ModelConfigManager  # noqa: F401


def get_config_manager(*args, **kwargs):
    return ModelConfigManager()


def get_model_default_config(*args, **kwargs):
    return {
        "layers": 6,
        "hidden_dim": 256,
        "num_heads": 4,
        "dropout": 0.1,
        "activation": "gelu",
    }


def get_model_architecture(*args, **kwargs):
    return {
        "type": "transformer",
        "description": "默认 6 层 Transformer，隐藏维度 256",
    }
