# -*- coding: utf-8 -*-
"""基底节脑区训练 Mixin（P254）

为 BasalGanglia 提供 TrainableComponent 接口（P145 统一训练图契约）。

自监督任务：**策略价值自举**——状态 → policy logits（8 动作），
伪标签 = 状态 8 段均值 argmax（CE）；value 回归状态方差（MSE）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("BasalGangliaTrainableMixin")


class BasalGangliaTrainableMixin:
    """基底节 TrainableComponent 接口 Mixin（P254）"""

    def _init_basal_ganglia_trainable(self, proj_dim: Optional[int] = None) -> None:
        """初始化训练组件（主类 __init__ 末尾调用）"""
        self._bg_proj_dim = proj_dim or 64
        self._bg_input_proj = nn.Linear(self._bg_proj_dim, self.state_dim)
        logger.info("基底节训练组件就绪（proj %d→state_dim %d）",
                    self._bg_proj_dim, self.state_dim)

    def get_component_name(self) -> str:
        return "basal_ganglia"

    def get_trainable_params(self) -> List[nn.Parameter]:
        return list(self.parameters())

    def get_default_train_config(self):
        from common.L3_0_base.base.trainer.trainable_component import (
            ComponentTrainConfig)
        return ComponentTrainConfig(
            name="basal_ganglia", enabled=True, learning_rate=1e-3,
            weight_decay=0.01, freeze=False, grad_clip=1.0,
            loss_weight=0.5, train_every_n_steps=1)

    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置（Mixin安全实现）"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception as e:
                logger.warning("get_train_config 执行失败: %s", e)
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config


    def is_trainable(self) -> bool:
        cfg = self.get_default_train_config()
        return cfg.enabled and not cfg.freeze and len(self.get_trainable_params()) > 0

    def freeze(self) -> None:
        for p in self.get_trainable_params():
            p.requires_grad = False

    def unfreeze(self) -> None:
        for p in self.get_trainable_params():
            p.requires_grad = True

    def register_as_trainable_component(self) -> bool:
        from common.L3_0_base.base.trainer.trainable_component import (
            ComponentRegistry)
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True

    def train_step_unified(self, batch: Dict[str, Any], global_step: int):
        """统一训练单步（TrainStepResult 契约）：策略价值自举"""
        from common.L3_0_base.base.trainer.trainable_component import (
            TrainStepResult)
        x = batch.get("state")
        if x is None:
            x = batch.get("action")
        if x is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"bg_policy": 0.0, "bg_value": 0.0, "skipped": 1.0})
        if not torch.is_tensor(x):
            x = torch.as_tensor(x, dtype=torch.float32)
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.size(-1) != self._bg_proj_dim:
            x = F.adaptive_avg_pool1d(
                x.unsqueeze(1), self._bg_proj_dim).squeeze(1)
        bs = self._bg_input_proj(x)                          # (B, state_dim)

        feat = self.state_encoder(bs)                        # (B, 64)
        logits = self.policy_net(feat)                       # (B, num_actions)
        value = self.value_net(feat).squeeze(-1)             # (B,)

        # 伪标签：状态 8 段均值 argmax（可预测、可验证收敛）
        seg = bs.reshape(bs.size(0), self.num_actions, -1).mean(dim=-1)
        labels = seg.argmax(dim=-1)
        policy_loss = F.cross_entropy(logits, labels)

        # 价值回归：状态方差（能量/显著性）
        value_tgt = bs.std(dim=-1)
        value_loss = F.mse_loss(value, value_tgt)

        loss = policy_loss + 0.1 * value_loss

        return TrainStepResult(
            loss=loss,
            metrics={
                "bg_policy": float(policy_loss.item()),
                "bg_value": float(value_loss.item()),
                "step": float(global_step)})

    def decide(self, state: torch.Tensor, candidates: List[str] = None) -> Dict[str, float]:
        """[P396] Jev式打分决策：输入状态，给候选选项打分，返回概率分布。

        和传统生成式决策不同：不生成文本，直接从policy logits读分，快！
        对应Jev的"/v1/score"接口，但用我们自己的状态向量。

        Args:
            state: 状态向量 (B, state_dim) 或 (state_dim,)
            candidates: 候选选项名称列表，长度必须等于num_actions
                       不传就用默认的action_0..action_N

        Returns:
            {candidate_name: probability} 字典
            例：{"billing": 0.91, "technical_support": 0.06, "account": 0.03}
        """
        import torch.nn.functional as F

        if not torch.is_tensor(state):
            state = torch.as_tensor(state, dtype=torch.float32)
        if state.dim() == 1:
            state = state.unsqueeze(0)

        # 前向：拿policy logits
        with torch.no_grad():
            feat = self.state_encoder(self._bg_input_proj(state.float()))
            logits = self.policy_net(feat)  # (B, num_actions)
            probs = F.softmax(logits, dim=-1)  # (B, num_actions)

        # 取第一个batch的结果
        probs = probs[0]  # (num_actions,)

        # 如果没给候选名称，就用默认的
        if candidates is None:
            candidates = [f"action_{i}" for i in range(self.num_actions)]

        # 长度对齐
        n = min(len(candidates), probs.size(0))
        result = {}
        for i in range(n):
            result[candidates[i]] = float(probs[i].item())

        return result
