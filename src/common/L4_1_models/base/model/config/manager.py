"""模型配置管理器 — 已降解为薄壳（兼容占位）

正本已下沉到 common.L3_0_base.models_base.model.config_manager。
本文件保留兼容入口，添加降解标记。

整改记录：
  - 2026-07-XX: 标记为薄壳兼容层
"""
from common.L1_0_definitions.types.modeling.model_config_types import ModelConfig  # noqa: F401
from common.L3_0_base.models_base.model.config_manager import ModelConfigManager  # noqa: F401

def get_config_manager(): return ModelConfigManager()
def get_model_default_config(): return {}
def get_model_architecture(name="default"): return None
