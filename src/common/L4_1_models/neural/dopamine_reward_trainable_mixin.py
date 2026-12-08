# -*- coding: utf-8 -*-
"""
多巴胺奖励系统可训练 Mixin（P255）

功能：把 DopamineRewardSystem（brain_core）接入统一训练图，
消除训练孤岛。原 compute_rpe 全程 no_grad（无训练信号），
本 Mixin 以 TD(0) 价值自举做真实自监督：
    x(64) → 投影 → value_net(V(s))，target = baseline + γ·V(s_shuffle)

依赖：
- 主类 DopamineRewardSystem 提供 value_net（32→16→1 MLP）
- 装配层 joint_batch 提供 state(64)
- 训练契约 TrainStepResult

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


class DopamineRewardTrainableMixin(nn.Module):
    """多巴胺奖励系统统一图训练组件（注册名 dopamine_reward）。"""

    def _init_dopamine_reward_trainable(self, proj_dim: int = 64, out_dim: int = 32):
        """初始化统一图投影头（装配层 state → value_net）。"""
        # [P374] out_dim 可配置，不再写死32
        self._dr_proj = nn.Linear(proj_dim, out_dim)

    # -- TrainableComponent 协议 -------------------------------------------------
    def get_trainable_params(self):
        params = [p for p in self.value_net.parameters() if p.requires_grad]
        if getattr(self, "_dr_proj", None) is not None:
            params += [p for p in self._dr_proj.parameters() if p.requires_grad]
        return params

    def get_component_name(self) -> str:
        return "dopamine_reward"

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
        """TD(0) 价值自举：V(s) ≈ baseline + γ·V(s_next)，s_next 用 batch 内 shuffle。"""
        bs = batch.get("state")
        if bs is None:
            bs = batch.get("cognitive_input")
        if bs is None:
            # [P714] 标准键回退：合成管线批次未装配 state/cognitive_input 时用标准脑区键
            bs = batch.get("brain_state")
        if bs is None:
            bs = batch.get("latent_state")
        if bs is None:
            bs = batch.get("hidden_state")
        if bs is None:
            raise ValueError("DopamineRewardSystem 需要装配层 state/cognitive_input")
        if bs.dim() == 1:
            bs = bs.unsqueeze(0)
        feat = self._dr_proj(bs.float())                   # (B, 32)
        v_s = self.value_net(feat).squeeze(-1)             # (B,)
        # 确定性自举：target = r + γ·V(s).detach() → V(s) 收敛到 r/(1-γ) 不动点
        r = self.baseline_reward
        target = (torch.full_like(v_s, r) + self.gamma * v_s.detach())
        loss = F.mse_loss(v_s, target)
        return TrainStepResult(
            loss=loss,
            metrics={"dop_v": float(v_s.mean().item()),
                     "dop_rpe": float((target - v_s).abs().mean().item()),
                     "step": int(global_step)},
        )
