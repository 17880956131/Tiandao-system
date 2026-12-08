# -*- coding: utf-8 -*-
"""
P145 TrainableComponent 统一训练接口

所有可训练组件必须实现此接口，由WholeBrainTrainingEngine统一调度。
禁止组件自带独立Trainer，训练逻辑必须通过此接口接入核心训练引擎。

设计原则：
1. 组件只提供train_step，不负责优化器、调度器、梯度裁剪
2. 训练配置统一在unified_training.yaml
3. 训练结果自动回流到全脑模型权重
4. 支持组件级别的学习率、冻结、梯度裁剪

注：纯接口和数据结构已下沉到L1层：
    common.L1_0_definitions.trainer_types
    本文件只保留具体实现（BaseTrainableComponent基类 + ComponentRegistry）
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

# 从L1层导入纯接口和数据结构
from common.L1_0_definitions.trainer_types import (
    TrainStepResult,
    ComponentTrainConfig,
    TrainableComponent,
)


import logging
_logger = logging.getLogger(__name__)
class BaseTrainableComponent(ABC, nn.Module):
    """
    可训练组件基类（推荐继承）

    提供默认实现，子类只需实现train_step和get_component_name。

    用法：
        class LanguageArea(BaseTrainableComponent):
            def get_component_name(self) -> str:
                return "language_area"

            def train_step(self, batch, global_step) -> TrainStepResult:
                logits = self.forward(batch["input_ids"])
                loss = self.criterion(logits, batch["labels"])
                return TrainStepResult(loss=loss, metrics={"loss": loss.item()})
    """

    def __init__(self):
        super().__init__()
        self._train_config: Optional[ComponentTrainConfig] = None

    @abstractmethod
    def get_component_name(self) -> str:
        """获取组件名称"""
        ...

    @abstractmethod
    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """执行单步训练"""
        ...

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取可训练参数（默认返回所有requires_grad=True的参数）"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_default_train_config(self) -> ComponentTrainConfig:
        """获取默认训练配置"""
        return ComponentTrainConfig(name=self.get_component_name())

    def set_train_config(self, config: ComponentTrainConfig):
        """设置训练配置"""
        self._train_config = config

    def get_train_config(self) -> ComponentTrainConfig:
        """获取训练配置"""
        if self._train_config is None:
            self._train_config = self.get_default_train_config()
        return self._train_config

    def is_trainable(self) -> bool:
        """检查组件是否可训练"""
        config = self.get_train_config()
        return config.enabled and not config.freeze and len(self.get_trainable_params()) > 0

    def freeze(self):
        """冻结组件参数"""
        for p in self.parameters():
            p.requires_grad = False
        if self._train_config:
            self._train_config.freeze = True

    def unfreeze(self):
        """解冻组件参数"""
        for p in self.parameters():
            p.requires_grad = True
        if self._train_config:
            self._train_config.freeze = False

    # ── 统一状态协议（save_state / load_state / restore）默认实现 ──
    # 供全脑各脑区 checkpoint 统一格式 + 架构签名校验；子类可覆盖。
    # 校验失败一律返回结构化结果（L8 降级），不抛异常。

    def save_state(self) -> Dict[str, Any]:
        """保存统一状态：state_dict(cpu) + 元信息(组件名/训练配置/参数统计)"""
        try:
            sd = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        except Exception as _e:  # noqa: BLE001 — L8
            return {"ok": False, "component": self.get_component_name(),
                    "error": str(_e)[:120]}
        cfg = self.get_train_config()
        return {
            "ok": True,
            "component": self.get_component_name(),
            "state": sd,
            "meta": {
                "component": self.get_component_name(),
                "train_config": None if cfg is None else {
                    f: getattr(cfg, f, None)
                    for f in ("name", "enabled", "learning_rate", "weight_decay",
                              "freeze", "grad_clip", "loss_weight")},
                "param_count": int(sum(p.numel() for p in self.parameters())),
                "trainable_params": len(self.get_trainable_params()),
                "saved_by": "BaseTrainableComponent.save_state",
            },
        }

    def load_state(self, payload: Dict[str, Any],
                   strict: bool = False) -> Dict[str, Any]:
        """统一加载状态：组件名/键/形状校验后 load_state_dict；失败 L8 降级

        Args:
            payload: save_state 产物（含 state/meta）或裸 state_dict
            strict: 是否严格加载（默认 False：允许缺省键由当前初始化补齐）

        Returns:
            {ok, component, loaded, missing[], unexpected[], error?, shape_mismatch[]}
        """
        name = self.get_component_name()
        if not isinstance(payload, dict):
            return {"ok": False, "component": name, "loaded": 0,
                    "error": "payload 非 dict"}
        meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else None
        if meta is not None and meta.get("component") and meta["component"] != name:
            return {"ok": False, "component": name, "loaded": 0,
                    "error": f"组件名不符: {meta.get('component')} != {name}"}
        sd = payload.get("state", payload)
        if not isinstance(sd, dict):
            return {"ok": False, "component": name, "loaded": 0, "error": "state 非 dict"}
        try:
            own = self.state_dict()
            loaded = {k: v for k, v in sd.items() if k in own}
            missing = [k for k in own if k not in sd]
            unexpected = [k for k in sd if k not in own]
            if not loaded:
                return {"ok": False, "component": name, "loaded": 0,
                        "error": "无匹配键(需先清洗/映射到当前架构)",
                        "missing": missing[:20], "unexpected": unexpected[:20]}
            shape_bad = [k for k, v in loaded.items()
                         if tuple(v.shape) != tuple(own[k].shape)]
            if shape_bad:
                return {"ok": False, "component": name, "loaded": 0,
                        "error": "形状不匹配(需提纯/映射)",
                        "shape_mismatch": shape_bad[:20]}
            self.load_state_dict({k: v for k, v in loaded.items()}, strict=strict)
            return {"ok": True, "component": name, "loaded": len(loaded),
                    "missing": missing[:20], "unexpected": unexpected[:20]}
        except Exception as _e:  # noqa: BLE001 — L8
            return {"ok": False, "component": name, "loaded": 0,
                    "error": str(_e)[:160]}

    def restore(self, payload: Dict[str, Any],
                strict: bool = False) -> Dict[str, Any]:
        """restore = load_state（统一协议别名）"""
        return self.load_state(payload, strict=strict)


class ComponentRegistry:
    """
    可训练组件注册表

    所有可训练组件必须在此注册，由WholeBrainTrainingEngine统一调度。
    禁止组件自带独立Trainer。
    """

    _instance: Optional["ComponentRegistry"] = None
    _components: Dict[str, BaseTrainableComponent] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def get_instance(cls) -> "ComponentRegistry":
        """获取单例"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def register(self, component: BaseTrainableComponent):
        """注册可训练组件

        [P297] 已注册时跳过而非抛异常：组件可能在初始化时自动注册，
        配置驱动加载器再次注册不应视为错误。
        """
        name = component.get_component_name()
        if name in self._components:
            import logging as _logging_p297
            _logging_p297.getLogger(__name__).debug("组件已注册，跳过: %s", name)
            return
        self._components[name] = component

    def unregister(self, name: str):
        """注销组件"""
        if name in self._components:
            del self._components[name]

    def get(self, name: str) -> Optional[BaseTrainableComponent]:
        """获取组件"""
        return self._components.get(name)

    def get_all(self) -> Dict[str, BaseTrainableComponent]:
        """获取所有组件"""
        return dict(self._components)

    def get_trainable(self) -> Dict[str, BaseTrainableComponent]:
        """获取所有可训练组件"""
        return {
            name: comp for name, comp in self._components.items()
            if comp.is_trainable()
        }

    def get_all_params(self) -> List[nn.Parameter]:
        """获取所有可训练组件的参数"""
        params = []
        for comp in self._components.values():
            if comp.is_trainable():
                params.extend(comp.get_trainable_params())
        return params

    def clear(self):
        """清空注册表（用于测试）"""
        self._components.clear()

    def load_from_yaml(self, yaml_path: str, orchestrator: Any = None) -> int:
        """[P145] 从brain_trainable_components.yaml加载可训练组件

        将静态配置中的可训练组件注册到运行时注册表。
        与brain_trainable_components.yaml对齐：静态声明 → 运行时注册。

        Args:
            yaml_path: 配置文件路径
            orchestrator: 系统编排器（用于获取已实例化的组件）

        Returns:
            成功注册的组件数量
        """
        try:
            import yaml
            with open(yaml_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
        except Exception as e:
            print(f"[P145] 加载可训练组件配置失败: {e}")
            return 0

        registered = 0
        components_cfg = config.get("components", [])
        for comp_cfg in components_cfg:
            name = comp_cfg.get("name")
            trainable = comp_cfg.get("trainable", False)
            if not name or not trainable:
                continue

            # 尝试从orchestrator获取已实例化的组件
            component = None
            if orchestrator is not None:
                component = getattr(orchestrator, name, None)

            # 如果组件实现了TrainableComponent协议，则注册
            if component is not None and is_trainable_component(component):
                try:
                    self.register(component)
                    registered += 1
                except ValueError as e:
                    _logger.debug("load_from_yaml 操作失败: %s", e)  # 已注册

        return registered


def is_trainable_component(obj: Any) -> bool:
    """检查对象是否实现了TrainableComponent协议（完整6方法接口）"""
    return (
        hasattr(obj, "get_trainable_params")
        and hasattr(obj, "get_component_name")
        and hasattr(obj, "train_step")
        and hasattr(obj, "get_default_train_config")
        and hasattr(obj, "get_train_config")
        and hasattr(obj, "is_trainable")
        and callable(obj.train_step)
        and callable(obj.is_trainable)
    )


def assert_no_standalone_trainer(module: nn.Module, module_name: str = ""):
    """
    断言模块中没有独立Trainer（架构审查辅助函数）

    在组件初始化时调用，确保组件不自带独立Trainer。

    Args:
        module: 要检查的模块
        module_name: 模块名称（用于错误信息）

    Raises:
        AssertionError: 如果发现独立Trainer
    """
    for name, child in module.named_children():
        child_class = type(child).__name__
        if "Trainer" in child_class or "TrainingEngine" in child_class:
            raise AssertionError(
                f"禁止独立Trainer: {module_name}.{name} = {child_class}. "
                f"请使用TrainableComponent接口，由WholeBrainTrainingEngine统一调度。"
            )
        assert_no_standalone_trainer(child, f"{module_name}.{name}")
