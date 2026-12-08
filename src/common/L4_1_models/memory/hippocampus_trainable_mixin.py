# -*- coding: utf-8 -*-
"""海马记忆脑区训练 Mixin（P254）

为 HippocampusModule 提供 TrainableComponent 接口（P145 统一训练图契约）。

自监督任务：**记忆重构**——CA3 模式补全 + 解码重建应恢复输入状态：
loss = MSE(reconstructed, brain_state) + MSE(completed, brain_state)。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("HippocampusTrainableMixin")


class HippocampusTrainableMixin:
    """海马 TrainableComponent 接口 Mixin（P254）"""

    def _init_hippocampus_trainable(self, proj_dim: Optional[int] = None) -> None:
        """初始化训练组件（主类 __init__ 末尾调用）"""
        self._hp_proj_dim = proj_dim or 64
        self._hp_input_proj = nn.Linear(self._hp_proj_dim, self.input_dim)
        logger.info("海马训练组件就绪（proj %d→input_dim %d）",
                    self._hp_proj_dim, self.input_dim)

    def get_component_name(self) -> str:
        return "hippocampus_memory"

    def get_trainable_params(self) -> List[nn.Parameter]:
        return list(self.parameters())

    def get_default_train_config(self):
        from common.L3_0_base.base.trainer.trainable_component import (
            ComponentTrainConfig)
        return ComponentTrainConfig(
            name="hippocampus_memory", enabled=True, learning_rate=1e-3,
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
        """统一训练单步（TrainStepResult 契约）：记忆重构（模式补全 + 解码重建）"""
        from common.L3_0_base.base.trainer.trainable_component import (
            TrainStepResult)
        x = batch.get("state")
        if x is None:
            x = batch.get("cognitive_input")
        if x is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"hp_recon": 0.0, "skipped": 1.0})
        if not torch.is_tensor(x):
            x = torch.as_tensor(x, dtype=torch.float32)
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.size(-1) != self._hp_proj_dim:
            x = F.adaptive_avg_pool1d(
                x.unsqueeze(1), self._hp_proj_dim).squeeze(1)
        bs = self._hp_input_proj(x)                          # (B, input_dim)

        # [P262] 双速学习·快速层：经验写入情景缓冲（概念+state 快照）
        try:
            self.store(bs.detach())
        except Exception as e:  # noqa: BLE001 — L8 降级不影响训练
            logger.error("train_step_unified 执行失败: %s", e)
        # [P262] 双速学习·慢速层：consolidate 自带 consolidate_every
        #   节流——稳定共现概念 EMA 固化为长期记忆（白天积累/睡眠巩固）
        _novel = 0
        _status = "skipped"
        try:
            _c = self.consolidate()
            _novel = int(_c.get("novel_patterns", 0))
            _status = str(_c.get("status", _status))
        except Exception as e:  # noqa: BLE001 — L8 降级不影响训练
            logger.error("train_step_unified 执行失败: %s", e)

        # 自编码重建（encoder→decoder，不依赖 consolidated 空态恒等退化）
        concept = self.encoder(bs)                           # (B, 32)
        reconstructed = self.decoder(concept)                # (B, input_dim)
        out = self.forward(bs)                               # dict（含 CA3 补全）
        completed = out["completed_state"]
        if completed.dim() == 1:
            completed = completed.unsqueeze(0)
        recon_loss = F.mse_loss(reconstructed, bs) + 0.1 * F.mse_loss(completed, bs)

        return TrainStepResult(
            loss=recon_loss,
            metrics={"hp_recon": float(recon_loss.item()), "step": float(global_step),
                     "memory_episodes": float(len(self.episodic_buffer)),
                     "consolidated_concepts": float(len(self.consolidated)),
                     "novel_patterns": float(_novel),
                     "consolidate_status": _status})
