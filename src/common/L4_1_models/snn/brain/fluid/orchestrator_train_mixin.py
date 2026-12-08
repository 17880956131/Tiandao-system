# -*- coding: utf-8 -*-
"""
BrainFluidTrainMixin — 液态突触统一训练接口（P373 TrainableComponent）

功能：把 BrainFluidOrchestrator 接入统一训练组件表（trainable_components.yaml
      id: brain_fluid，brain_region: brain_fluid）。train_step 挂 forward：
      特征 → SNN 编码 → 液态(detach) → SNN 解码 → 认知增量。
可反传参数：SNNEncoder.input_proj + SNNDecoder（经 enc_sum/dec_fr/cog_delta）；
液态桥保持局部 STDP（P444：detach + numpy，不进全局 autograd）。
loss 三项全带 grad_fn（0.01·编码脉冲稀疏 + 0.01·解码发放率稀疏 +
0.5·认知增量幅度约束），防 P883 世代假进步（loss 无 grad_fn 则训练无效）。
缺特征键时构造零特征而非静默跳过（静默跳过=世代复制红线）。

依赖：主类持有 entity_dim / forward / snn_encoder / snn_decoder / liquid_bridge。
创建：2026-10-28（P373/P883 治理线）
"""

from __future__ import annotations

import torch

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent


class BrainFluidTrainMixin(BaseTrainableComponent):
    """液态突触统一训练接口（挂 forward 到 train_step）"""

    def get_component_name(self) -> str:
        """统一训练组件名（trainable_components.yaml id: brain_fluid）"""
        return "brain_fluid"

    def get_trainable_params(self):
        """可训练参数：SNN 编解码器 + 液态 MLP（requires_grad 过滤，绑定冻结权重不入训练）"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_default_train_config(self):
        """默认训练配置（ComponentTrainConfig 对象，引擎按属性访问）"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig

        return ComponentTrainConfig(
            name=self.get_component_name(),
            learning_rate=0.0001,
            weight_decay=1e-5,
        )

    def get_train_config(self):
        """训练配置（惰性兜底：主类显式 nn.Module.__init__ 跳过 super 链，_train_config 可能未初始化）"""
        if getattr(self, "_train_config", None) is None:
            self._train_config = self.get_default_train_config()
        return self._train_config

    def train_step(self, batch: dict, global_step: int):
        """统一训练一步：特征 → SNN 编解码 → 液态(detach) → 认知增量。

        loss 三项均带 grad_fn：0.01·编码脉冲稀疏 + 0.01·解码发放率稀疏
        + 0.5·认知增量幅度约束（防 P883 世代假进步）。
        """
        from common.L1_0_definitions.trainer_types import TrainStepResult

        # 特征源候选键（对齐 unified_training bridge 候选链）
        feat = None
        for key in (
            "brain_state",
            "visual_features",
            "world_state",
            "audio_features",
            "perception_feature",
        ):
            v = batch.get(key)
            if v is not None:
                feat = v
                break
        if feat is None:
            feat = torch.zeros(1, self.entity_dim, dtype=torch.float32)

        out = self.forward(feat.float(), touch_input=batch.get("touch_flat"))
        _, _, enc_sum, _, dec_fr, cog_delta, V_mean_batch, lateral_batch = out

        loss = (
            0.01 * enc_sum.mean() + 0.01 * dec_fr.mean() + 0.5 * cog_delta.pow(2).mean()
        )
        metrics = {
            "spike_sum_mean": float(enc_sum.mean().item()),
            "firing_rate_mean": float(dec_fr.mean().item()),
            "cog_delta_mean": float(cog_delta.mean().item()),
            "liquid_v_mean": float(V_mean_batch.mean().item()),
            "lateral_mean": float(lateral_batch.mean().item()),
        }
        return TrainStepResult(loss=loss, metrics=metrics, auxiliary_losses={})
