# -*- coding: utf-8 -*-
"""
小脑预测器可训练 Mixin（P255）

功能：把 Cerebellum（brain_core，Marr-Albus 时序预测）接入统一训练图，
消除训练孤岛。原 forward 用 numpy + no_grad（无训练信号），
本 Mixin 以时序一致性自监督做真实训练：
    输入 = 状态衰减副本序列（state, 0.95s, 0.90s, 0.85s）模拟过去 memory_depth 帧，
    目标 = 0.95s（下一帧近似）→ predictor 学"状态演化规律"

与 cerebellum_cmac（运动控制器）互补，非重复实现：
- cerebellum_cmac：CMAC 运动控制器（已接入）
- cerebellum_predictor：内部预测模型（本 Mixin）

依赖：
- 主类 Cerebellum 提供 predictor（state_dim*memory_depth → 128 → state_dim）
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


class CerebellumPredictorTrainableMixin(nn.Module):
    """小脑时序预测统一图训练组件（注册名 cerebellum_predictor）。"""

    # -- 初始化 ----------------------------------------------------------------
    def _init_cerebellum_predictor_trainable(self):
        """无投影头：predictor 直接消费装配层 state(64)×memory_depth。"""
        pass

    # -- TrainableComponent 协议 -------------------------------------------------
    def get_trainable_params(self):
        return [p for p in self.predictor.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        return "cerebellum_predictor"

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
        """时序一致性预测：衰减副本序列 → 下一状态（0.95s）。"""
        bs = batch.get("state")
        if bs is None:
            bs = batch.get("cognitive_input")
        if bs is None:
            # [批次D] P0-2 标准键回退：装配层缺 state/cognitive_input 时退化到 brain_state/latent_state
            bs = batch.get("brain_state")
        if bs is None:
            bs = batch.get("latent_state")
        if bs is None:
            raise ValueError("Cerebellum 需要装配层 state/cognitive_input（或标准键 brain_state/latent_state）")
        if bs.dim() == 1:
            bs = bs.unsqueeze(0)
        x = bs.float()                                     # (B, state_dim)
        # [批次D] 回退键维度对齐：brain_state/latent_state 末维可能 != state_dim，切片对齐预测头输入
        # [P714] 维度不足时补齐（slice 对短向量无效曾致 expansion 层 1x20 撞 256x2048）
        if x.shape[-1] != self.state_dim:
            if x.shape[-1] < self.state_dim:
                _pad = torch.zeros(
                    x.shape[0], self.state_dim - x.shape[-1],
                    device=x.device, dtype=x.dtype,
                )
                x = torch.cat([x, _pad], dim=-1)
            else:
                x = x[..., :self.state_dim]
        s = x
        seq = [s]
        decay = 0.95
        for _ in range(self.memory_depth - 1):
            s = s * decay
            seq.append(s)
        stacked = torch.cat(seq, dim=-1)                   # (B, 64*4)
        target = x * decay                                 # 下一帧近似
        pred = self.predictor(stacked)                     # (B, 64)
        loss = F.mse_loss(pred, target) + 0.05 * F.mse_loss(pred, x)
        return TrainStepResult(
            loss=loss,
            metrics={"cb_pred": float(loss.item()),
                     "cb_timing": float(1.0 / (1.0 + loss.item() * 10.0)),
                     "step": int(global_step)},
        )
