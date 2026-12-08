# -*- coding: utf-8 -*-
"""
[P338 2026-09-17] AudioEncoder TrainableComponent Mixin
功能：给AudioEncoder加上TrainableComponent接口，让它成为配置驱动组件

这是P338架构对齐的一部分：
- 不直接改audio_models.py（避免大文件改动风险）
- 通过Mixin扩展，打补丁式优化
- 符合P168 Mixin扩展模式规范
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

from common.L3_0_base.base.trainer.trainable_component import TrainStepResult

logger = logging.getLogger(__name__)


class AudioEncoderTrainableMixin:
    """AudioEncoder TrainableComponent Mixin

    给AudioEncoder加上TrainableComponent接口：
    - get_component_name()
    - train_step()
    - get_trainable_params()

    用法：
        # 在audio_models.py里，AudioEncoder继承这个Mixin
        class AudioEncoder(nn.Module, AudioEncoderTrainableMixin):
            ...
    """

    def get_component_name(self) -> str:
        """组件名称"""
        return "audio_encoder"

    def get_trainable_params(self):
        """返回可训练参数"""
        return self.parameters()

    def is_trainable(self) -> bool:
        """是否可训练（有可训练参数）"""
        return len(list(self.parameters())) > 0

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def get_train_config(self):
        """获取训练配置（引擎调用，用于梯度裁剪等）"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(),
            loss_weight=1.0,
            max_grad_norm=1.0,
        )

    def train_step(self, batch: Dict[str, Any], global_step: int):
        """单步训练（TrainableComponent接口要求）

        Args:
            batch: 训练数据批次
                {
                    "audio": torch.Tensor,  # 音频mel特征
                    "audio_labels": torch.Tensor,  # 音频标签（可选）
                }
            global_step: 全局步数

        Returns:
            训练结果
                {
                    "loss": torch.Tensor,  # 损失（有梯度）
                    "metrics": dict,  # 指标
                }
        """
        # 获取音频特征
        audio = batch.get("audio")
        if audio is None:
            return {"loss": torch.tensor(0.0), "metrics": {"skip": True}}

        # 前向计算
        features = self(audio)

        # 简单的自监督损失（重构损失）
        # 如果有解码器，用重构损失；否则用特征正则化
        if hasattr(self, 'decoder') and self.decoder is not None:
            # 重构损失：预测音频 vs 真实音频
            reconstructed = self.decoder(features)
            # [P366修复] 展平输入音频，匹配解码器输出形状（decoder输出是展平的）
            audio_flat = audio.reshape(audio.shape[0], -1)
            # [P714] 长度对齐：批次波形长度(8000)≠解码器输出长度(3200)时截断/填充到解码器输出长
            _dec_len = reconstructed.shape[-1]
            if audio_flat.shape[-1] != _dec_len:
                if audio_flat.shape[-1] > _dec_len:
                    audio_flat = audio_flat[:, :_dec_len]
                else:
                    _pad = torch.zeros(
                        audio_flat.shape[0], _dec_len - audio_flat.shape[-1],
                        device=audio_flat.device, dtype=audio_flat.dtype)
                    audio_flat = torch.cat([audio_flat, _pad], dim=-1)
            # 简单MSE损失
            loss = torch.nn.functional.mse_loss(reconstructed, audio_flat)
        else:
            # 没有解码器，用特征正则化（L2正则）
            loss = features.pow(2).mean() * 0.001

        metrics = {
            "loss": loss.item(),
            "feature_norm": features.norm().item(),
        }

        # [P366修复] 返回 TrainStepResult 对象（引擎调用 result.total_loss()）
        return TrainStepResult(
            loss=loss,
            metrics=metrics,
            auxiliary_losses={},
        )
