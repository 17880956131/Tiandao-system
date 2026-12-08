# -*- coding: utf-8 -*-
"""
海马巩固器可训练 Mixin（P255）

功能：把 HippocampusConsolidator（brain_core）接入统一训练图，
消除训练孤岛。原 forward 的 novel_patterns loss 为常数（无梯度），
本 Mixin 以 CA3 递归网络做真实自监督：
    x(64) → 投影 → CA3 递归重建 → MSE（含二次递归一致性项）

依赖：
- 主类 HippocampusConsolidator 提供 ca3_recurrent（Linear 16×16）
- 装配层 joint_batch 提供 state(64)
- 训练契约 TrainStepResult（auxiliary_losses 不传防双计）

创建时间：2026-09-12（P255）
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import (
    ComponentRegistry,
    TrainableComponent,
    TrainStepResult,
)

logger = logging.getLogger(__name__)


class HippocampusConsolidatorTrainableMixin(nn.Module):
    """海马巩固器统一图训练组件（注册名 hippocampus_consolidator）。"""

    def _init_hippocampus_consolidator_trainable(self, proj_dim: int = 64):
        """初始化统一图投影头（装配层 state 64 → CA3 16 维）。"""
        self._hc_proj = nn.Linear(proj_dim, 16)
        self._hc_eps = 1e-6

    # -- TrainableComponent 协议 -------------------------------------------------
    def get_trainable_params(self):
        params = [p for p in self.ca3_recurrent.parameters() if p.requires_grad]
        if getattr(self, "_hc_proj", None) is not None:
            params += [p for p in self._hc_proj.parameters() if p.requires_grad]
        return params

    def get_component_name(self) -> str:
        return "hippocampus_consolidator"

    def is_trainable(self) -> bool:
        return True

    def register_as_trainable_component(self) -> bool:
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True

    # -- 统一图训练步 --------------------------------------------------------------
    def train_step_unified(self, batch: dict, global_step: int) -> TrainStepResult:
        """CA3 递归重建：x → proj → ca3(x) ≈ x（含二次递归一致性）。

        [P262] 经验回放优先：从 hippocampus_memory 的 episodic_states
        采样真实经验做 CA3 固化（慢速循环消费快速层记录），无缓冲时
        回退装配层实时 state——双速学习闭环（快速写 → 慢速固化）。
        """
        x = None
        try:
            registry = ComponentRegistry.get_instance()
            mem = registry.get("hippocampus_memory")
            if mem is not None and getattr(mem, "episodic_states", None):
                _states = list(mem.episodic_states)
                if _states:
                    import random as _rnd
                    _k = min(len(_states), 2)
                    _picks = _rnd.sample(_states, _k)
                    _stack = torch.stack([s.float() for s in _picks])
                    if _stack.size(-1) != 64:
                        _stack = F.adaptive_avg_pool1d(
                            _stack.unsqueeze(1), 64).squeeze(1)
                    x = _stack
        except Exception as e:  # noqa: BLE001 — L8 回退实时状态
            logger.error("train_step_unified 执行失败: %s", e)
            x = None
        if x is None:
            bs = batch.get("state")
            if bs is None:
                bs = batch.get("cognitive_input")
            if bs is None:
                raise ValueError("HippocampusConsolidator 需要装配层 state/cognitive_input")
            if bs.dim() == 1:
                bs = bs.unsqueeze(0)
            x = bs.float()
            if x.size(-1) != 64:
                x = F.adaptive_avg_pool1d(x.unsqueeze(1), 64).squeeze(1)
        x = self._hc_proj(x)                                   # (B, 16)
        # 衰减补全（确定性）：输入 0.9x，CA3 补全到 x（模式补全语义）
        x_dec = x * 0.9
        recon = self.ca3_recurrent(x_dec)                  # (B, 16)
        recon2 = self.ca3_recurrent(recon)                 # 二次递归
        loss = (F.mse_loss(recon, x) + 0.1 * F.mse_loss(recon2, x)
                + self._hc_eps)
        return TrainStepResult(
            loss=loss,
            metrics={"hp_cons_recon": float(loss.item()), "step": int(global_step),
                     "replay_from_buffer": float(1.0 if x is not None and
                                                 x.numel() > 0 else 0.0)},
        )
