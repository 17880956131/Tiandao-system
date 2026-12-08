# -*- coding: utf-8 -*-
"""Transformer 基类 — 所有 Transformer 变体的抽象骨架

所有 Transformer 变体应继承 BaseTransformer，而非各自独立继承 nn.Module。
工具组件（RMSNorm/HermesRoPE/SwiGLU）已移至 components.py。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any

from common.L3_0_base import BaseModule


class BaseTransformer(BaseModule, nn.Module, ABC):
    """Transformer 变体统一基类。

    提供统一接口：
      - forward() 模板方法：编排 _embed → _transform → _output
      - 子类实现 _transform()（核心变换逻辑）
      - 统一的参数计数 / 冻结 / 设备管理
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, **kwargs):
        BaseModule.__init__(self)
        nn.Module.__init__(self)
        self._config = config or {}

    @abstractmethod
    def _transform(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """核心变换逻辑 — 子类必须实现"""
        ...

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """模板方法 — 编排嵌入→变换→输出"""
        return self._transform(x, **kwargs)

    def count_parameters(self) -> int:
        """可训练参数总数"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze(self):
        """冻结所有参数"""
        for p in self.parameters():
            p.requires_grad = False
        return self

    def unfreeze(self):
        """解冻所有参数"""
        for p in self.parameters():
            p.requires_grad = True
        return self
