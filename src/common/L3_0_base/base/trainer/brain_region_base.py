# -*- coding: utf-8 -*-
"""
P204 脑区可训练基类 — 消除重复实现 + 打破训练孤岛

所有脑区组件继承此类，获得：
  1. 统一 train_step 模板（字段提取 → 维度适配 → no_input 兜底 → _compute_loss）
  2. 共享潜空间接口（SharedLatentSpace），实现跨脑区计算图连接
  3. 通用工具方法（维度适配、MSE 重建、策略熵等）

设计原则：
  - 子类只需实现 _compute_loss 和声明 expected_input_dim / _input_field_candidates
  - 禁止子类在 train_step 内调用 backward（由统一引擎负责）
  - 共享潜空间可选：不接入时退化为独立训练（优雅降级）
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .trainable_component import (
    BaseTrainableComponent,
    ComponentTrainConfig,
    TrainStepResult,
)

logger = logging.getLogger("BaseBrainRegionTrainable")


class SharedLatentSpace:
    """共享潜空间数据总线 — 打破训练孤岛

    维护一个类级 Dict[str, Tensor] buffer，各脑区可读写。
    当脑区 A 写入 latent、脑区 B 读取时，B 的 loss 依赖 A 的输出，
    从而形成跨脑区计算图连接，梯度沿张量自身计算图跨脑区流动。

    [P1055/P1057] 本类是张量数据总线，不是可训练共享权重组件：0 个 nn.Parameter，
    跨实例不共享任何权重；缓冲为类级字典，clear() 后即释放。示例中的
    requires_grad=True 仅表示张量自身携带计算图，不代表总线持有注册参数。

    使用方式：
        # 训练前注入共享 latent（张量由调用方持有，总线仅存引用）
        shared_latent = torch.randn(B, latent_dim, requires_grad=True)
        SharedLatentSpace.set_latent("uls", shared_latent)

        # 脑区 A: 写入共享 latent
        latent = self.forward(x)
        self.write_shared_latent("uls", latent)

        # 脑区 B: 读取共享 latent 作为输入
        shared = self.read_shared_latent("uls")
        output = self.forward(shared)
    """

    _latents: Dict[str, torch.Tensor] = {}

    @classmethod
    def set_latent(cls, key: str, tensor: torch.Tensor) -> None:
        """设置共享 latent（保留计算图，不 detach）"""
        cls._latents[key] = tensor

    @classmethod
    def get_latent(cls, key: str) -> Optional[torch.Tensor]:
        """获取共享 latent（返回原图上的 tensor，梯度可流动）"""
        return cls._latents.get(key)

    @classmethod
    def clear(cls) -> None:
        """清空所有共享 latent"""
        cls._latents.clear()

    @classmethod
    def keys(cls) -> List[str]:
        """获取所有共享 latent 的 key"""
        return list(cls._latents.keys())


class BaseBrainRegionTrainable(BaseTrainableComponent):
    """脑区可训练基类

    子类只需：
      1. 设置 component_name / expected_input_dim
      2. 覆盖 _input_field_candidates（可选）
      3. 实现 _compute_loss(x, batch, global_step) -> (loss_tensor, metrics_dict)
    """

    # 子类声明：组件名称
    component_name: str = ""

    # 子类声明：期望输入维度（用于自动维度适配）
    expected_input_dim: Optional[int] = None

    # 子类声明：从 batch 提取输入的字段候选列表（按优先级）
    _input_field_candidates: List[str] = [
        "brain_state", "hidden_state", "cognitive_input",
        "latent_state", "state", "input", "sensory", "perception",
    ]

    # 是否启用共享潜空间连接（默认 False，优雅降级）
    _use_shared_latent: bool = False

    def __init__(self, **kwargs):
        super().__init__()
        self._train_config = ComponentTrainConfig(name=self.component_name)
        self._shared_latent_key: Optional[str] = None

    # ════════════════════════════════════════════════════════════
    # 统一 train_step 模板方法
    # ════════════════════════════════════════════════════════════
    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """统一训练步模板

        流程：提取输入 → 维度适配 → _compute_loss → 共享潜空间写入
        子类不应覆盖此方法，应实现 _compute_loss。
        """
        # 1. 从 batch 提取输入
        x = self._extract_input(batch)
        if x is None:
            return self._no_input_result()

        # 2. 维度自适应
        x = self._adapt_input_dim(x)

        # 3. 子类计算 loss
        loss, metrics = self._compute_loss(x, batch, global_step)

        # 4. 写入共享潜空间（如果启用）
        if self._use_shared_latent and self._shared_latent_key:
            try:
                shared = self._compute_shared_latent(x, batch)
                if shared is not None:
                    SharedLatentSpace.set_latent(self._shared_latent_key, shared)
            except Exception as e:
                logger.debug("脑区 %s 共享潜空间写入失败: %s", self.component_name, e)

        return TrainStepResult(loss=loss, metrics=metrics)

    # ════════════════════════════════════════════════════════════
    # 子类钩子
    # ════════════════════════════════════════════════════════════
    def _compute_loss(
        self, x: torch.Tensor, batch: Dict[str, Any], global_step: int
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """子类实现：计算损失

        Args:
            x: 已维度适配的输入张量 (B, expected_input_dim)
            batch: 原始 batch dict（用于取 target 等辅助字段）
            global_step: 全局步数

        Returns:
            (loss_tensor, metrics_dict): loss 必须带梯度，不调用 backward
        """
        raise NotImplementedError(
            f"{type(self).__name__} 必须实现 _compute_loss"
        )

    def _compute_shared_latent(
        self, x: torch.Tensor, batch: Dict[str, Any]
    ) -> Optional[torch.Tensor]:
        """子类可选实现：计算写入共享潜空间的向量

        默认返回 None（不写入）。
        返回的 tensor 应保留梯度，使其他脑区可通过它回传梯度。
        """
        return None

    # ════════════════════════════════════════════════════════════
    # 通用工具方法
    # ════════════════════════════════════════════════════════════
    def _extract_input(self, batch: Dict[str, Any]) -> Optional[torch.Tensor]:
        """从 batch 按候选字段优先级提取输入张量"""
        for field in self._input_field_candidates:
            val = batch.get(field)
            if isinstance(val, torch.Tensor) and val.dim() >= 2:
                return val
        # 回退：取第一个 2D+ tensor
        for v in batch.values():
            if isinstance(v, torch.Tensor) and v.dim() >= 2:
                return v
        return None

    def _adapt_input_dim(self, x: torch.Tensor) -> torch.Tensor:
        """维度自适应：pad/slice 到 expected_input_dim

        仅对 2D (B, dim) 状态向量生效，3D+ 张量原样返回。
        """
        if self.expected_input_dim is None:
            return x
        if x.dim() != 2:
            return x
        last_dim = x.size(-1)
        if last_dim == self.expected_input_dim:
            return x
        if last_dim < self.expected_input_dim:
            pad_size = self.expected_input_dim - last_dim
            pad = torch.zeros(x.size(0), pad_size, dtype=x.dtype, device=x.device)
            return torch.cat([x, pad], dim=-1)
        else:
            return x[:, :self.expected_input_dim]

    def _no_input_result(self) -> TrainStepResult:
        """统一 no_input 兜底返回"""
        return TrainStepResult(
            loss=torch.tensor(0.0, requires_grad=True),
            metrics={"status": "no_input"},
        )

    # ════════════════════════════════════════════════════════════
    # 共享损失工具（消除 16/20 脑区的 MSE 重建重复）
    # ════════════════════════════════════════════════════════════
    @staticmethod
    def reconstruction_loss(
        output: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """MSE 重建损失（target detach 阻断梯度回传到 target）"""
        return F.mse_loss(output, target.detach())

    @staticmethod
    def policy_entropy(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """策略熵（basal_ganglia / unified_rl / decision 共用）"""
        return -(probs * torch.log(probs + eps)).sum(dim=-1).mean()

    @staticmethod
    def sparsity_loss(weights: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """稀疏性正则（鼓励少数激活）"""
        return torch.mean(weights * torch.log(weights + eps))

    # ════════════════════════════════════════════════════════════
    # 共享潜空间读写接口
    # ════════════════════════════════════════════════════════════
    def read_shared_latent(self, key: str) -> Optional[torch.Tensor]:
        """读取共享潜空间（梯度可流动）"""
        return SharedLatentSpace.get_latent(key)

    def write_shared_latent(self, key: str, tensor: torch.Tensor) -> None:
        """写入共享潜空间（保留计算图）"""
        SharedLatentSpace.set_latent(key, tensor)

    def enable_shared_latent(self, key: str) -> None:
        """启用共享潜空间写入，指定 key"""
        self._use_shared_latent = True
        self._shared_latent_key = key

    # ════════════════════════════════════════════════════════════
    # TrainableComponent 接口（统一实现，消除 boilerplate）
    # ════════════════════════════════════════════════════════════
    def get_component_name(self) -> str:
        return self.component_name

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(name=self.component_name)

    def get_trainable_params(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置（Mixin安全实现）"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception:
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config


    def is_trainable(self) -> bool:
        return len(self.get_trainable_params()) > 0
