# -*- coding: utf-8 -*-
"""
听觉编码器 (Auditory Encoder) — 听觉脑区

解剖学对应：听觉皮层 (A1) + 颞上回 (STG)
功能：
  - 原始波形 → mel频谱图
  - 1D卷积编码：80维mel → 256维听觉特征
  - SER头：情感识别(6类) + 语气识别(4类) + 韵律统计(6维)
  - 说话人嵌入提取

复用已有实现：
  - sensory/variants/audio_models.py 中的 AudioEncoder
  - sensory 中的 AuditoryAttentionGate, SpeakerEmbeddingExtractor

P145规范：实现TrainableComponent接口，接入WholeBrainTrainingEngine
P147阶段2.1：听觉脑区接入全脑训练引擎
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import (
    ComponentTrainConfig,
    TrainStepResult,
)

logger = logging.getLogger(__name__)


class AuditoryEncoder(nn.Module):
    """
    听觉编码器 — 全脑模型的听觉脑区

    包装sensory中的AudioEncoder，添加TrainableComponent接口。
    支持原始波形输入和mel频谱输入两种模式。
    """

    def __init__(
        self,
        input_dim: int = 80,
        hidden_dim: int = 512,
        output_dim: int = 256,
        sample_rate: int = 16000,
        enable_ser: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.sample_rate = sample_rate
        self.enable_ser = enable_ser

        # ─── 复用sensory中的AudioEncoder ───
        from common.L4_1_models.sensory.variants.audio_models import AudioEncoder
        self.audio_encoder = AudioEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            sample_rate=sample_rate,
            enable_ser=enable_ser,
        )

        # ─── 听觉注意力门控（复用sensory） ───
        try:
            from common.L4_1_models.sensory.auditory_attention_gate import AuditoryAttentionGate
            self.attention_gate = AuditoryAttentionGate(feature_dim=output_dim, cond_dim=128)
        except Exception as e:
            logger.debug("AuditoryAttentionGate加载失败: %s", e)
            self.attention_gate = None

        # ─── 说话人嵌入提取（复用sensory，复用已有audio_encoder） ───
        try:
            from common.L4_1_models.sensory.speaker_embedding import SpeakerEmbeddingExtractor
            self.speaker_embedder = SpeakerEmbeddingExtractor(
                embedding_dim=128,
                audio_encoder=self.audio_encoder,  # 复用已有编码器，避免重复
            )
        except Exception as e:
            logger.debug("SpeakerEmbeddingExtractor加载失败: %s", e)
            self.speaker_embedder = None

        # ─── 时序融合层 ───
        # 将可变长度的时序特征融合为固定长度的上下文向量
        self.temporal_fusion = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

        # ─── 训练配置 (P145 TrainableComponent) ───
        self._train_config = ComponentTrainConfig(
            name="auditory_encoder",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=0.2,
            train_every_n_steps=1,
        )

    # ==================================================================
    # 前向传播
    # ==================================================================

    def forward(self, mel_spectrogram: torch.Tensor) -> torch.Tensor:
        """
        前向传播：mel频谱 → 听觉特征

        Args:
            mel_spectrogram: (B, 80, T) mel频谱图

        Returns:
            (B, output_dim) 听觉特征
        """
        return self.audio_encoder.forward(mel_spectrogram)

    def encode_waveform(self, waveform) -> Dict[str, Any]:
        """
        编码原始波形（全脑pipeline接口）

        Args:
            waveform: np.ndarray 原始波形(float32 [-1,1])

        Returns:
            包含audio_features, emotion, tone, prosody的字典
        """
        return self.audio_encoder.encode(waveform)

    def forward_with_ser(self, mel_spectrogram: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播 + SER（情感/语气/韵律识别）

        Args:
            mel_spectrogram: (B, 80, T) mel频谱图

        Returns:
            包含features, emotion_logits, tone_logits, prosody的字典
        """
        return self.audio_encoder.forward_with_ser(mel_spectrogram)

    # ==================================================================
    # P145 TrainableComponent 接口
    # ==================================================================

    def get_trainable_params(self):
        """获取可训练参数列表"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """获取组件名称"""
        return "auditory_encoder"

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def get_train_config(self) -> ComponentTrainConfig:
        """获取训练配置"""
        return self._train_config

    def is_trainable(self) -> bool:
        """是否可训练"""
        return self._train_config.enabled and not self._train_config.freeze

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """
        单步训练：听觉自监督重建损失 + SER一致性损失 + 时序稳定性

        Args:
            batch: 包含mel_spectrogram或waveform
            global_step: 全局步数

        Returns:
            TrainStepResult
        """
        mel = batch.get("mel_spectrogram")
        if mel is None:
            waveform = batch.get("waveform")
            if waveform is not None:
                # 波形转mel
                mel = self.audio_encoder._waveform_to_mel(waveform)
                # 自适应长度到100帧
                target_len = 100
                if mel.size(1) < target_len:
                    mel = nn.functional.pad(mel, (0, target_len - mel.size(1)))
                else:
                    mel = mel[:, :target_len]
                mel = mel.unsqueeze(0)  # (1, 80, 100)

        if mel is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"status": "no_input"},
                auxiliary_losses={},
            )

        if mel.dim() == 2:
            mel = mel.unsqueeze(0)

        # 1. 前向传播：mel → 听觉特征
        features = self.forward(mel)  # (B, output_dim)

        # 2. 自监督重建损失：通过时序融合层重构特征
        reconstructed = self.temporal_fusion(features)
        reconstruction_loss = nn.functional.mse_loss(
            reconstructed, features.detach()
        )

        # 3. SER一致性损失（如果启用）
        ser_loss = torch.tensor(0.0)
        if self.enable_ser and hasattr(self.audio_encoder, 'forward_with_ser'):
            try:
                ser_result = self.forward_with_ser(mel)
                # 情感分布熵正则：鼓励有明确的情感倾向
                if 'emotion_logits' in ser_result:
                    emotion_probs = nn.functional.softmax(ser_result['emotion_logits'], dim=-1)
                    emotion_entropy = -(emotion_probs * torch.log(emotion_probs + 1e-8)).sum(dim=-1).mean()
                    ser_loss = emotion_entropy * 0.1  # 低熵奖励（负损失方向）
            except Exception as e:
                logger.debug("SER损失计算失败: %s", e)

        # 4. 时序稳定性损失：相邻帧特征应平滑
        if mel.size(-1) > 1:
            # 对卷积中间特征做时序平滑
            with torch.no_grad():
                x = self.audio_encoder.conv_layers[:3](mel)  # 前两层卷积
            temporal_diff = (x[:, :, 1:] - x[:, :, :-1]).pow(2).mean()
            temporal_loss = temporal_diff * 0.01
        else:
            temporal_loss = torch.tensor(0.0)

        # 5. 权重正则
        weight_reg = 0.0
        for layer in self.audio_encoder.conv_layers:
            if isinstance(layer, nn.Conv1d):
                weight_reg += float(layer.weight.norm().item()) * 0.0001

        # 6. 辅助头自监督：确保 tone_head/prosody_head/speaker_embedder/attention_gate 在计算图中
        aux_loss = torch.tensor(0.0)
        if hasattr(self.audio_encoder, 'tone_head'):
            try:
                tone_out = self.audio_encoder.tone_head(features)
                aux_loss = aux_loss + tone_out.pow(2).mean() * 0.01
            except Exception as e:
                logger.error("train_step 执行失败: %s", e)
        if hasattr(self.audio_encoder, 'prosody_head'):
            try:
                prosody_out = self.audio_encoder.prosody_head(features)
                aux_loss = aux_loss + prosody_out.pow(2).mean() * 0.01
            except Exception as e:
                logger.error("train_step 执行失败: %s", e)
        if hasattr(self, 'speaker_embedder') and self.speaker_embedder is not None:
            try:
                # speaker_embedder 期望 279 维输入，用零填充扩展
                spk_input = torch.nn.functional.pad(features, (0, max(0, 279 - features.size(-1))))
                spk_out = self.speaker_embedder(spk_input[:, :279] if spk_input.size(-1) > 279 else spk_input)
                aux_loss = aux_loss + spk_out.pow(2).mean() * 0.01
            except Exception as e:
                logger.error("train_step 执行失败: %s", e)
        if hasattr(self, 'attention_gate') and self.attention_gate is not None:
            try:
                gate_out = self.attention_gate(features.unsqueeze(1))  # (B, 1, D)
                aux_loss = aux_loss + gate_out.pow(2).mean() * 0.01
            except Exception as e:
                logger.error("train_step 执行失败: %s", e)

        # 总损失
        total_loss = reconstruction_loss + ser_loss + temporal_loss + weight_reg + aux_loss

        metrics = {
            "reconstruction_loss": float(reconstruction_loss.item()),
            "ser_loss": float(ser_loss.item()),
            "temporal_loss": float(temporal_loss.item()),
            "weight_reg": float(weight_reg),
            "feature_norm": float(features.norm().item()),
            "feature_dim": float(features.size(-1)),
            "status": "trained",
        }

        return TrainStepResult(
            loss=total_loss,
            metrics=metrics,
            auxiliary_losses={
                "audio_reconstruction": reconstruction_loss,
                "ser_consistency": ser_loss,
                "temporal_stability": temporal_loss,
            },
        )

    # ==================================================================
    # 状态查询
    # ==================================================================

    def get_encoder_summary(self) -> Dict[str, Any]:
        """获取编码器状态摘要"""
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "sample_rate": self.sample_rate,
            "enable_ser": self.enable_ser,
            "has_attention_gate": self.attention_gate is not None,
            "has_speaker_embedder": self.speaker_embedder is not None,
            "emotion_labels": self.audio_encoder.EMOTION_LABELS if self.enable_ser else [],
            "tone_labels": self.audio_encoder.TONE_LABELS if self.enable_ser else [],
        }

    def register_as_trainable_component(self) -> bool:
        """[P240] 幂等注册进 ComponentRegistry（P239 视觉 Mixin 同契约）"""
        from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry
        registry = ComponentRegistry.get_instance()
        cur = registry.get(self.get_component_name())
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True

    def get_state(self, batch_size: int = 2) -> "torch.Tensor":
        """[P177] 返回脑区状态嵌入（用于认知意识矩阵多源输入/全局工作空间）"""
        import torch
        if not hasattr(self, "_state_embedding") or self._state_embedding is None:
            device = next(self.parameters()).device if any(True for _ in self.parameters()) else "cpu"
            self._state_embedding = torch.nn.Parameter(
                torch.randn(1, 256, device=device) * 0.02
            )
        return self._state_embedding.expand(batch_size, -1)


# ==================================================================
# 组件注册函数
# ==================================================================

def register_auditory_encoder(
    input_dim: int = 80,
    hidden_dim: int = 512,
    output_dim: int = 256,
    sample_rate: int = 16000,
) -> AuditoryEncoder:
    """创建并注册听觉编码器到全脑训练引擎"""
    from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry

    component = AuditoryEncoder(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        sample_rate=sample_rate,
    )

    registry = ComponentRegistry.get_instance()
    try:
        registry.register(component)
        logger.info(
            "听觉编码器已注册: input_dim=%d, output_dim=%d, sample_rate=%d",
            input_dim, output_dim, sample_rate,
        )
    except ValueError as e:
        logger.warning("register_auditory_encoder 执行失败: %s", e)
        logger.debug("听觉编码器已注册，跳过")

    return component

