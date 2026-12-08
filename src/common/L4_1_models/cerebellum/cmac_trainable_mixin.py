# -*- coding: utf-8 -*-
"""
[P240] CmacTrainableComponentMixin — 小脑 CMAC 全脑训练接入

CerebellumCMACController（P179）已有 `train_step_standard(batch, global_step)`
但返回 `(loss_tensor, metrics_dict)`，且方法名不符合 P145 协议
（引擎调用 `component.train_step`），导致 train_joint_step 中该组件
AttributeError → L8 跳过。

本 Mixin 只做**协议对齐**（P168 扩展，不改动主类既有逻辑）：
  - 提供 `train_step` 标准协议方法，包装 train_step_standard 的返回
    为 TrainStepResult，使小脑进入统一联合训练图。

batch 契约（复用 train_step_standard）：
    {"state"/"input": [B,D] 或 [D], "target"/"output": [B,D] 或 [D]}
"""


from __future__ import annotations

from typing import Any, Dict

from common.L3_0_base.base.trainer.trainable_component import TrainStepResult


class CmacTrainableComponentMixin:
    """CerebellumCMACController 的 P145 train_step 协议适配"""

    def train_step(self, batch: Dict[str, Any],
                   global_step: int) -> TrainStepResult:
        """标准协议入口：包装 train_step_standard（不自 backward，引擎统一）"""
        result = self.train_step_standard(batch, global_step)
        if isinstance(result, TrainStepResult):
            return result
        loss, metrics = result  # (loss_tensor, metrics_dict)
        if not isinstance(metrics, dict):
            metrics = {"cerebellum_loss": float(loss.detach())}
        return TrainStepResult(
            loss=loss,
            metrics=metrics,
            auxiliary_losses={},
        )

    def register_as_trainable_component(self) -> bool:
        """[P240] 幂等注册进 ComponentRegistry（P239 视觉 Mixin 同契约）"""
        from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True
