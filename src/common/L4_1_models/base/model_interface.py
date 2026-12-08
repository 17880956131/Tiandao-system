# DEPRECATED: 本文件为 ISpikingNeuralNetwork 等 L4 空类占位（0 方法），
# 已由 common.L3_0_base.base.model.interface 统一接口定义取代（3 抽象方法）。
# 优化决策：SNN 接线图优化（ISpikingNeuralNetwork 接口 L3/L4 双份）
# 保留原因：向后兼容；新代码请使用 `from common.L3_0_base import ISpikingNeuralNetwork`。
# 计划删除时间：v5.0.0 之后评估移除
# DEPRECATED: 本文件中的 IWorldModel / ICognitiveModel / INeuralModel 等接口均为空壳占位，
# 已在 common.L3_0_base.base.model.interface 统一定义（含完整抽象方法签名）。
# 请使用 from common.L3_0_base.base.model.interface import IWorldModel
# 保留此文件仅为向后兼容，禁止新增使用。遵守规则B(单向依赖): L4 不应重复定义 L3 已有的接口。
"""模型接口 - 注册、查询、获取模型（兼容占位）"""
from __future__ import annotations
from typing import Any, Dict, Optional, List
import logging

_log = logging.getLogger(__name__)

_model_registry: Dict[str, Any] = {}
_default_model: Any = None


def get_model(name: Optional[str] = None) -> Any:
    if name and name in _model_registry:
        return _model_registry[name]
    return _default_model


def register_model(name: str, model: Any):
    _model_registry[name] = model
    global _default_model
    if _default_model is None:
        _default_model = model


def create_model(arch: str = "default", **kwargs) -> Any:
    return None


def get_model_manager():
    return _model_registry


def is_model_registered(name: str) -> bool:
    return name in _model_registry


def get_model_info(name: str) -> Dict[str, Any]:
    return {"name": name, "registered": name in _model_registry}


def get_all_model_info() -> List[Dict[str, Any]]:
    return [get_model_info(n) for n in _model_registry]


def load_model_config(path: str) -> Dict[str, Any]:
    return {}


def get_model_config(name: str) -> Dict[str, Any]:
    return {}


def get_routing_config() -> Dict[str, Any]:
    return {}


def get_integration_config() -> Dict[str, Any]:
    return {}


def get_models_by_type(model_type: str) -> List[Any]:
    return list(_model_registry.values())


def get_model_default_config() -> Dict[str, Any]:
    return {}


def get_model_architecture(name: str = "default") -> Any:
    return None


from common.L1_0_definitions.constants.path_constants import CHECKPOINTS_DIR as CHECKPOINT_PATH


# 所有接口已下沉到 L3，此处为薄壳重导出（遵守规则B/C: L4 不应重复定义 L3 已有的接口）
from common.L3_0_base.base.model.interface import (  # noqa: E402,F811
    IModel,
    IWorldModel,
    ICognitiveModel,
    INeuralModel,
    ISpikingNeuralNetwork,
    ITransformerModel,
    IVisionModel,
    IAudioModel,
    IMemoryModel,
    IKnowledgeGraph,
)


class IModelRegistry(IModel):
    pass


class IModelCache(IModel):
    pass


class IModelBuilder(IModel):
    pass


class IModelArchitectureBuilder(IModel):
    pass


class BaseModel: pass
