# -*- coding: utf-8 -*-
"""
世界模型工厂 — 消除 _v2/_simplified/_abstract 碎片

统一入口，通过配置选择不同世界模型变体：

用法:
    from common.L4_0_engines.vision.factory import (
        WorldModelFactory, WorldModelVariant
    )
    factory = WorldModelFactory()
    wm = factory.create(WorldModelVariant.JEPA, config={"latent_dim": 128})
"""

from typing import Any, Callable, Dict, Optional, Type

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.world.model.variant import WorldModelVariant
from common.L3_0_base.base.world.model import BaseWorldModel
from common.L3_0_base.models_cognitive.world_model.simplified import (
    SimplifiedWorldModel, LightweightWorldModel,
)
from common.L3_0_base.models_cognitive.world_model.unified import (
    UnifiedWorldModelEnhanced,
)
import logging
_logger = logging.getLogger(__name__)


DEFAULT_CONFIG: Dict[str, Any] = {
    "latent_dim": 128,
    "hidden_dim": 256,
    "device": "auto",
    "learning_rate": 1e-4,
    "dynamics_hidden_layers": 2,
    "state_dim": 256,
    "action_dim": 64,
}


class VisionFactory(BaseModule):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__()
        self._config = {**DEFAULT_CONFIG, **(config or {})}
        self._registry: Dict[WorldModelVariant, Callable[..., Any]] = {}
        self._instances: Dict[WorldModelVariant, Any] = {}
        self._imports_done: Dict[str, bool] = {}
        self._register_builtins()

    def create(
        self,
        variant: WorldModelVariant,
        config: Optional[Dict[str, Any]] = None,
    ) -> Any:
        merged = {**self._config, **(config or {})}
        if variant in self._instances and config is None:
            return self._instances[variant]

        if variant in self._registry:
            factory_fn = self._registry[variant]
            instance = factory_fn(merged)
            if config is None:
                self._instances[variant] = instance
            return instance

        instance = self._create_builtin(variant, merged)
        if config is None:
            self._instances[variant] = instance
        return instance

    def register_variant(
        self,
        name: str,
        factory_fn: Callable[..., Any],
    ) -> None:
        variant = WorldModelVariant(name)
        self._registry[variant] = factory_fn

    def list_variants(self) -> list:
        return [
            {
                "name": v.value,
                "registered": v in self._registry,
                "has_instance": v in self._instances,
            }
            for v in WorldModelVariant
        ]

    def _register_builtins(self) -> None:
        self._registry[WorldModelVariant.BASE] = self._make_base
        self._registry[WorldModelVariant.SIMPLIFIED] = self._make_simplified
        self._registry[WorldModelVariant.FAST] = self._make_fast
        self._registry[WorldModelVariant.UNIFIED] = self._make_unified

    def _lazy_import(self, module_path: str) -> bool:
        if module_path in self._imports_done:
            return self._imports_done[module_path]
        try:
            __import__(module_path, fromlist=["*"])
            self._imports_done[module_path] = True
            return True
        except ImportError as e:
            _logger.debug("_lazy_import 执行失败: %s", e)
            self._imports_done[module_path] = False
            return False

    def _make_base(self, config: Dict[str, Any]) -> Any:
        return BaseWorldModel(
            latent_dim=config.get("latent_dim", 128),
            hidden_dim=config.get("hidden_dim", 256),
            device=config.get("device", "auto"),
            learning_rate=config.get("learning_rate", 1e-4),
            dynamics_hidden_layers=config.get("dynamics_hidden_layers", 2),
        )

    def _make_simplified(self, config: Dict[str, Any]) -> Any:
        return SimplifiedWorldModel(
            latent_dim=config.get("latent_dim", 128),
            hidden_dim=config.get("hidden_dim", 256),
            device=config.get("device", "auto"),
        )

    def _make_fast(self, config: Dict[str, Any]) -> Any:
        return LightweightWorldModel(
            latent_dim=config.get("latent_dim", 128),
            hidden_dim=config.get("hidden_dim", 256),
            device=config.get("device", "auto"),
        )

    def _make_unified(self, config: Dict[str, Any]) -> Any:
        return UnifiedWorldModelEnhanced(
            state_dim=config.get("state_dim", 256),
            action_dim=config.get("action_dim", 64),
            hidden_dim=config.get("hidden_dim", 512),
        )

    def _create_builtin(
        self,
        variant: WorldModelVariant,
        config: Dict[str, Any],
    ) -> Any:
        if variant == WorldModelVariant.PE_FIELD:
            return self._create_stub("PE_FIELD", config)
        if variant == WorldModelVariant.JEPA:
            return self._create_stub("JEPA", config)
        if variant == WorldModelVariant.OSCILLATOR:
            return self._create_stub("OSCILLATOR", config)
        if variant == WorldModelVariant.DIFFUSION:
            return self._create_stub("DIFFUSION", config)

        return BaseWorldModel(
            latent_dim=config.get("latent_dim", 128),
            hidden_dim=config.get("hidden_dim", 256),
            device=config.get("device", "auto"),
            learning_rate=config.get("learning_rate", 1e-4),
        )

    def _create_stub(
        self,
        name: str,
        config: Dict[str, Any],
    ) -> "StubWorldModel":
        return StubWorldModelWorld(name=name, config=config)


class StubWorldModelWorld(BaseModule):
    def __init__(self, name: str, config: Dict[str, Any]):
        super().__init__()
        self._name = name
        self._config = config

    def predict(self, current_state, action):
        return current_state

    def learn(self, data):
        return {"loss": 0.0}

    def get_state(self) -> Dict[str, Any]:
        return {"name": self._name, "config": self._config}

    def set_state(self, state: Dict[str, Any]):
        self._config.update(state)

    def get_status(self) -> Dict[str, Any]:
        return {"name": self._name, "ready": True, "variant": "stub"}

    def encode(self, observation):
        import numpy as np

        return np.zeros(self._config.get("latent_dim", 128))

    def step(self, observation, **kwargs) -> Dict:
        import time

        return {
            "latent_state": None,
            "next_latent_prediction": None,
            "processing_time": time.time(),
            "confidence": 1.0,
            "variant": self._name,
        }

    def train_step(self, observation_sequence) -> float:
        return 0.0

    def extra_repr(self) -> str:
        return f"variant={self._name}"


def create_world_model(
    variant: str = "base",
    config: Optional[Dict[str, Any]] = None,
) -> Any:
    factory = VisionFactory(config=config)
    v = WorldModelVariant(variant)
    return factory.create(v)


# 兼容旧名 WorldModelFactoryWorld
WorldModelFactoryWorld = VisionFactory

if __name__ == "__main__":
    print("=" * 70)
    print("WorldModelFactory — 统一世界模型工厂")
    print("=" * 70)

    factory = VisionFactory()

    print("\n已注册变体:")
    for info in factory.list_variants():
        tag = "✓" if info["registered"] else "○"
        print(f"  [{tag}] {info['name']}")

    print("\n创建实例:")
    for variant in (
        WorldModelVariant.BASE,
        WorldModelVariant.SIMPLIFIED,
        WorldModelVariant.FAST,
        WorldModelVariant.PE_FIELD,
    ):
        try:
            wm = factory.create(variant)
            print(f"  {variant.value}: {type(wm).__name__} ✓")
        except Exception as e:
            print(f"  {variant.value}: FAIL - {e}")

    print("\n直接创建:")
    wm = create_world_model("base", {"latent_dim": 64})
    print(f"  base: {type(wm).__name__}")

    print("\n" + "=" * 70)
    print("测试完成")
