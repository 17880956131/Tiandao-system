"""模型工厂 - 兼容占位"""

from .model_interface import get_model, register_model, create_model, get_model_manager

class ModelRegistryBM:
    _models = {}
    @classmethod
    def register_model(cls, model_class, name=None):
        if name is None:
            name = model_class.__name__
        cls._models[name] = model_class
        # ── 同步到统一注册中心 ──
        try:
            from common.L3_0_base.base.registry.central_registry import get_central_registry
            get_central_registry().register_model(model_class, name)
        except Exception as e:
            import logging
            logging.getLogger("model_factory").warning(
                "同步到统一注册中心失败: %s", e
            )
    def register(self, name, cls): self._models[name] = cls
    def get(self, name): return self._models.get(name)
    @classmethod
    def get_registered_models(cls):
        return list(cls._models.keys())

class ModelFactoryModelFactoryL4:
    def create(self, name, **kw): return get_model(name)

from common.L3_0_base.models_base.model_factory import (
    ModelManager, L3BaseModelRegistry, ModelFactoryL3100,
)

# [2026-08-01 P0-fix] ModelRegistry / ModelFactory 别名
# 历史代码（model_registry.py、model_router.py、base/__init__.py）引用
#   from ..model_factory import ModelRegistry, ModelFactory
# 但本文件实际类名是 ModelRegistryBM / ModelFactoryModelFactoryL4。
# 别名指向 L3 基础实现，保持向后兼容（与 L3 model_factory.py 第 387-390 行一致）。
# 遵守硬约束 L37：历史类重命名后必须保留旧名别名。
ModelRegistry = L3BaseModelRegistry
ModelFactory = ModelFactoryL3100
