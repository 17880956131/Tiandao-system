# -*- coding: utf-8 -*-
"""
损失组件基类 — P345 train_step 损失组件化改造

每个辅助损失实现 LossComponent 接口，从 train_step 硬编码中独立出来。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("LossComponents")


@dataclass
class LossContext:
    """损失计算上下文：封装所有损失组件共享的输入"""
    # 主链输出
    hidden: Optional[torch.Tensor] = None          # 语言模型 hidden state
    # 多模态输入
    sensory_context: Optional[torch.Tensor] = None  # 视觉输入
    audio_context: Optional[torch.Tensor] = None     # 音频输入
    # 模型引用
    model: Any = None                               # 主模型（含 layers 字典）
    # 阶段信息
    current_phase: str = ""                        # 当前训练阶段
    should_compute_aux: bool = True                 # 是否计算辅助损失
    # 扩展模块
    extension_modules: Dict[str, Any] = field(default_factory=dict)
    trainable_parts: list = field(default_factory=list)
    # [P608B] 训练侧桥接字段（trainer_step.py 构造 LossContext 时传入）
    # dataclass 新增带默认值字段，向后兼容；缺省 None
    touch_context: Optional[torch.Tensor] = None       # 触觉输入
    consciousness_mod_loss: Any = None                 # 意识模态损失引用
    input_text: Optional[Any] = None                   # 当前输入文本


class LossComponent:
    """损失组件基类：每个辅助损失实现 compute() 接口"""

    name: str = "base"
    description: str = ""

    def __init__(self, weight: float = 0.0, enabled: bool = True, **kwargs):
        self.weight = weight
        self.enabled = enabled
        self._extra_kwargs = kwargs

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        """计算损失，返回 None 表示本组件本步不参与"""
        raise NotImplementedError

    def get_weight(self, phase: str = "") -> float:
        """获取当前阶段的损失权重（支持阶段覆盖，子类可重写）"""
        return self.weight

    def is_available(self, ctx: LossContext) -> bool:
        """检查组件是否可用（输入是否齐全），子类可重写"""
        return self.enabled and ctx.should_compute_aux and self.weight > 0

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, weight={self.weight}, enabled={self.enabled})"


class LossComponentRegistry:
    """损失组件注册表：按配置批量创建组件实例"""

    _registry: Dict[str, type] = {}

    @classmethod
    def register(cls, name: str, component_cls: type):
        cls._registry[name] = component_cls

    @classmethod
    def create(cls, name: str, **kwargs) -> LossComponent:
        if name not in cls._registry:
            raise KeyError(f"损失组件未注册: {name}，已注册: {list(cls._registry.keys())}")
        return cls._registry[name](**kwargs)

    @classmethod
    def list_registered(cls) -> list:
        return list(cls._registry.keys())



