# -*- coding: utf-8 -*-
"""丘脑感觉中继脑区训练 Mixin（P254）

为 Thalamus 提供 TrainableComponent 接口（P145 统一训练图契约）。

自监督任务：**门控中继重构**——arousal/novelty 由状态统计派生，
relay 输出应恢复输入（中继恒等）+ 门控激活正则：
loss = MSE(relay_out, x) + 0.05 * gate_norm。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger("ThalamusTrainableMixin")


class ThalamusTrainableMixin(BaseTrainableComponent):
    """丘脑 TrainableComponent 接口 Mixin（P254 / P1043 批次八 B1 第二批）

    规则 Y 判定（景观）：gate_mlp / relay / 输入投影为可学映射，可回滚；
    arousal/novelty 标量派生与门控阈值为机械残留（在 detach 标量上计算，
    不进入训练图）。
    """

    def _init_thalamus_trainable(self, proj_dim: Optional[int] = None) -> None:
        """初始化训练组件（主类 __init__ 末尾调用）"""
        self._th_proj_dim = proj_dim or 64
        self._th_input_proj = nn.Linear(self._th_proj_dim, self.input_dim)
        logger.info("丘脑训练组件就绪（proj %d→input_dim %d）",
                    self._th_proj_dim, self.input_dim)

    def get_component_name(self) -> str:
        """标准自报名；与 orchestrator 路径 A 注册名 ``thalamus`` 同源对齐。"""
        return "thalamus"

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """统一训练标准接口（P145 TrainableComponent 契约）。

        委托 ``train_step_unified`` 返回带 grad_fn 的 TrainStepResult；本方法
        不执行内部 backward、不创建优化器、不把带计算图的张量写入跨步状态
        （P0-2 计算图安全）。旧感官孤岛步 ``train_sensory_step`` 保留为
        kill-switch 回退路径（B2 现场 Adam 拆除另批）。
        """
        return self.train_step_unified(batch, global_step)

    def get_trainable_params(self) -> List[nn.Parameter]:
        return list(self.parameters())

    def get_default_train_config(self):
        from common.L3_0_base.base.trainer.trainable_component import (
            ComponentTrainConfig)
        return ComponentTrainConfig(
            name="thalamus", enabled=True, learning_rate=1e-3,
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
        """统一训练单步（TrainStepResult 契约）：门控中继重构"""
        x = batch.get("state")
        if x is None:
            x = batch.get("audio_flat")
        if x is None:
            # [批次D] P0-2 标准键回退：装配层缺 state/audio_flat 时退化到 brain_state/latent_state，
            # 使默认训练图冒烟也能跑真实前向+梯度（下游已有 adaptive_avg_pool 到 th_proj_dim）
            x = batch.get("brain_state")
        if x is None:
            x = batch.get("latent_state")
        if x is None:
            # [P1043 批次八] 缺键跳过：零 loss 不带 requires_grad / grad_fn，
            # 由编排器 grad_fn 守卫判定不并入统一图（防假梯度，同桥批次六口径）。
            return TrainStepResult(
                loss=torch.tensor(0.0),
                metrics={"thal_recon": 0.0, "status": "skipped",
                         "reason": "no_sensory_input"})
        if not torch.is_tensor(x):
            x = torch.as_tensor(x, dtype=torch.float32)
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.size(-1) != self._th_proj_dim:
            x = F.adaptive_avg_pool1d(
                x.unsqueeze(1), self._th_proj_dim).squeeze(1)
        inp = self._th_input_proj(x)                         # (B, input_dim)

        # 标量唤醒/新颖度（Thalamus.forward 内部 float() 要求单元素）；
        # detach 后取标量，不把统计标量挂进计算图（P0-2 图安全 / 规则 Y 机械残留）。
        arousal = float(torch.sigmoid(inp.mean()).detach())
        novelty = float(torch.sigmoid(inp.std()).detach())
        out = self.forward(inp, arousal=arousal, novelty=novelty)
        relay_out = out["relay"] if isinstance(out, dict) else out
        if relay_out.dim() == 1:
            relay_out = relay_out.unsqueeze(0)

        recon_loss = F.mse_loss(relay_out, inp)
        gate_norm = relay_out.norm(dim=-1).mean()
        loss = recon_loss + 0.05 * gate_norm

        return TrainStepResult(
            loss=loss,
            metrics={
                "thal_recon": float(recon_loss.item()),
                "step": float(global_step)})
