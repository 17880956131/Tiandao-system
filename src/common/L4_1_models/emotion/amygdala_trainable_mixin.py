# -*- coding: utf-8 -*-
"""杏仁核情感脑区训练 Mixin（P254）

为 AmygdalaEmotionModule 提供 TrainableComponent 接口（P145 统一训练图契约）。

自监督任务：**状态情绪评估**——输入状态统计派生的 VAD 目标
（valence=tanh(均值)、arousal=sigmoid(标准差)、dominance=tanh(范围)），
快慢通路融合前向（forward → VAD 3 维）回归该目标。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("AmygdalaTrainableMixin")


class AmygdalaTrainableMixin:
    """杏仁核 TrainableComponent 接口 Mixin（P254）"""

    def _init_amygdala_trainable(self, proj_dim: Optional[int] = None) -> None:
        """初始化训练组件（主类 __init__ 末尾调用）

        Args:
            proj_dim: 输入投影维（None → 自动 128 = 装配层 cognitive_input 维）
        """
        self._amyg_proj_dim = proj_dim or 128
        self._amyg_emotion_dim = getattr(self, "emotion_dim", None) or \
            getattr(self, "_emotion_dim", 64)
        self._amyg_input_proj = nn.Linear(
            self._amyg_proj_dim, self._amyg_emotion_dim)
        logger.info("杏仁核训练组件就绪（proj %d→emotion %d）",
                    self._amyg_proj_dim, self._amyg_emotion_dim)

    def get_component_name(self) -> str:
        return "amygdala_emotion"

    def get_trainable_params(self) -> List[nn.Parameter]:
        return list(self.parameters())

    def get_default_train_config(self):
        from common.L3_0_base.base.trainer.trainable_component import (
            ComponentTrainConfig)
        return ComponentTrainConfig(
            name="amygdala_emotion", enabled=True, learning_rate=1e-3,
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
        """统一训练单步（TrainStepResult 契约）：状态情绪评估（VAD 自监督）"""
        from common.L3_0_base.base.trainer.trainable_component import (
            TrainStepResult)
        x = batch.get("cognitive_input")
        if x is None:
            x = batch.get("state")
        # [P296] 兼容统一训练batch中的脑状态key
        if x is None:
            for _k in ("brain_state", "hidden_state", "latent_state", "uls_representation"):
                x = batch.get(_k)
                if x is not None:
                    break
        if x is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"amyg_vad": 0.0, "skipped": 1.0})
        if not torch.is_tensor(x):
            x = torch.as_tensor(x, dtype=torch.float32)
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.size(-1) != self._amyg_proj_dim:
            x = F.adaptive_avg_pool1d(
                x.unsqueeze(1), self._amyg_proj_dim).squeeze(1)
        feat = self._amyg_input_proj(x)                       # (B, emotion_dim)
        vad_pred = self.forward(feat)                         # (B, 3)

        # [P707优化] 目标源两级优先：①batch 外部情感信号（emotion_target/emotion，装配器
        #   state.emotion 对齐）→ ②现状自监督统计派生（无外部信号时保持原语义）。
        #   防御性增强：当前 batch 合成（joint_batch_assembler_mixin）未填情感键，
        #   ①分支暂不触发，待 P705 值级管线将装配器情感状态带入 batch 后自动生效；
        #   不破坏现有行为（无键时与旧实现完全等价）。不用 labels 键——语言标签非 VAD 语义。
        tgt_src = "selfsup"
        tgt = None
        _ext = batch.get("emotion_target")
        if _ext is None:
            _ext = batch.get("emotion")
        if _ext is not None and torch.is_tensor(_ext):
            _e = _ext.float()
            if _e.dim() == 1:
                _e = _e.unsqueeze(0)
            if _e.size(-1) >= 3:
                tgt = _e[..., :3]
                tgt_src = "external"
        if tgt is None:
            # 状态统计派生 VAD 目标（可预测、可验证收敛）
            s = x
            tgt = torch.stack([
                torch.tanh(s.mean(dim=-1)),
                torch.sigmoid(s.std(dim=-1)),
                torch.tanh(s.max(dim=-1).values - s.min(dim=-1).values),
            ], dim=-1)
        vad_loss = F.mse_loss(vad_pred, tgt)

        return TrainStepResult(
            loss=vad_loss,
            metrics={"amyg_vad": float(vad_loss.item()), "step": float(global_step),
                     "amyg_tgt_src": tgt_src},
            hidden_states=feat.detach())  # [P671] 暴露真实 forward 表示（谱熵复测用），loss 路径不变
