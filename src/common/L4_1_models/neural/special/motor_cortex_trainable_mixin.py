# -*- coding: utf-8 -*-
"""运动皮层脑区训练 Mixin（P254）

为 MotorCortex 提供 TrainableComponent 接口（P145 统一训练图契约）。

背景：MotorCortex 原有 train_step 返回 (tensor, dict) 元组（旧契约），
被 train_joint_step 的 L8 静默跳过（total_loss() 缺失）。本 Mixin 提供
train_step_unified（返回 TrainStepResult），主类 train_step 转发调用。

自监督任务：**运动规划重建**——状态 → planner 重建（回归自身）+ 置信度
（趋向 1）+ 语音参数平滑/居中（复用原逻辑，返回统一契约）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("MotorCortexTrainableMixin")


class MotorCortexTrainableMixin:
    """运动皮层 TrainableComponent 接口 Mixin（P254）"""

    def get_component_name(self) -> str:
        return "motor_cortex"

    def get_trainable_params(self) -> List[nn.Parameter]:
        return list(self.parameters())

    def get_default_train_config(self):
        from common.L3_0_base.base.trainer.trainable_component import (
            ComponentTrainConfig)
        return ComponentTrainConfig(
            name="motor_cortex", enabled=True, learning_rate=1e-3,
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
        """统一训练单步：运动规划重建（TrainStepResult 契约）"""
        from common.L3_0_base.base.trainer.trainable_component import (
            TrainStepResult)
        x = batch.get("state")
        if x is None:
            x = batch.get("cognitive_input")
        if x is None:
            # [批次D] P0-2 标准键回退：缺 state/cognitive_input 时退化到 brain_state/latent_state
            # （下游已 slice/pad 到 state_dim），使默认冒烟跑真实前向+梯度
            x = batch.get("brain_state")
        if x is None:
            x = batch.get("latent_state")
        if x is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"motor_recon": 0.0, "skipped": 1.0})
        if not torch.is_tensor(x):
            x = torch.as_tensor(x, dtype=torch.float32)
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        target_device = next(self.parameters()).device
        if x.device != target_device:
            x = x.to(target_device)
        bs = x.size(0)

        state_part = x[:, :self.state_dim] if x.size(-1) >= self.state_dim else \
            nn.functional.pad(x, (0, self.state_dim - x.size(-1)))
        plan_in = nn.functional.pad(state_part, (0, 8))
        out = self.planner(plan_in)                          # (B, output_dim)
        conf = self.confidence_net(state_part)

        recon_loss = F.mse_loss(out, state_part[:, :self.output_dim])
        conf_loss = F.mse_loss(conf, torch.ones_like(conf))
        loss = recon_loss + 0.1 * conf_loss

        return TrainStepResult(
            loss=loss,
            metrics={
                "motor_recon": float(recon_loss.item()),
                "motor_conf": float(conf_loss.item()),
                "step": float(global_step)})
