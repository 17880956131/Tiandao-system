# -*- coding: utf-8 -*-
"""
感知编解码 Mixin — 为 nn.Module 提供统一的感知特征编码/解码能力。

提取自 TiandaoCoreModel，供 SelfAssemblingModel 等模型共用。
要求宿主类有 self.sensory_encoder 和 self.sensory_decoder 属性。
"""
import logging
from common.L1_0_definitions.brand import get_logger
from typing import Dict

import torch

_logger = get_logger("sensory_codec")


class SensoryCodecMixin:
    """感知特征编码/解码 Mixin。

    宿主类必须实现:
      - self.sensory_encoder: nn.Module (编码器)
      - self.sensory_decoder: nn.Module (解码器)
    """

    def encode_sensory(self, sensory: torch.Tensor) -> torch.Tensor:
        """将原始感知特征编码到潜空间。"""
        return self.sensory_encoder(sensory)

    def decode_sensory(self, latent: torch.Tensor) -> torch.Tensor:
        """将潜空间特征解码回感知空间。"""
        return self.sensory_decoder(latent)

    def _full_sensory_pass(self, sensory: torch.Tensor):
        """完整的感知编码-解码前向通路。"""
        latent = self.encode_sensory(sensory)
        recon = self.decode_sensory(latent)
        return recon, latent

    def get_sensory_encoder_state(self) -> Dict[str, torch.Tensor]:
        """获取感知编码器的权重快照。"""
        return {k: v.clone() for k, v in self.sensory_encoder.state_dict().items()}

    def get_sensory_decoder_state(self) -> Dict[str, torch.Tensor]:
        """获取感知解码器的权重快照。"""
        return {k: v.clone() for k, v in self.sensory_decoder.state_dict().items()}
