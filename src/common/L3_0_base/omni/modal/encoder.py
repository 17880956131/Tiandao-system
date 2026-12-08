# -*- coding: utf-8 -*-
"""
全模态编码器 — OmniModalEncoder

核心思想：
  继承 UnifiedModalEncoder（Wan-Streamer 风格），
  从"视觉/音频/文本"三模态扩展到 18 种全模态。

  塔珀公式隐喻：一个编码器 + 18 个配置标志 = 覆盖全模态宇宙。
  每种模态是一个轻量编码器钩子（~1M 参数），按需激活。

用法:
  from common.L3_0_base import OmniModalEncoder, OmniConfig

  config = OmniConfig(vision=True, audio=True, haptic=True, thermal=True)
  encoder = OmniModalEncoder(config)
  tokens = encoder(sensor_packet)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from common.L3_0_base.unified.modal.encoder import (
    UnifiedModalEncoder,
    ModalTokenConfig,
    ModalTokens,
    ModalTokenType as OldModalTokenType,
)
from common.L3_0_base.omni.config import (
    OmniConfig,
    ModalType,
    SensorPacket,
    OmniTokenBatch,
)
from common.L3_0_base.base.module.module import BaseModule

logger = logging.getLogger("OmniModalEncoder")


class OmniModalEncoder(UnifiedModalEncoder):
    """全模态编码器 — 18 种模态统一编码入口

    继承 UnifiedModalEncoder（视觉/音频/文本三模态），扩展为 18 种。
    每种新增模态通过配置驱动，按需编译对应的轻量编码器。

    API 兼容：完全兼容原有的 encode_audio/encode_vision/encode_text 接口。
             新增 encode_haptic/encode_thermal/encode_chemo/... 等 15 种钩子。
    """

    def __init__(self, config: Optional[OmniConfig] = None):
        token_config = ModalTokenConfig(
            dim=config.shared_token_dim if config else 512,
        )
        active = [m.value for m in (config or OmniConfig()).active_modals]
        super().__init__(config=token_config, active_modalities=active)
        self.omni_config = config or OmniConfig()
        self._encoders: Dict[str, Any] = {}
        self._system_encoders: Dict[str, Any] = {}

    def build(self) -> None:
        super().build()
        if self._built:
            return
        try:
            import torch.nn as nn

            encoder_factories = {
                "haptic": lambda: nn.Linear(self._dim, self._dim),
                "thermal": lambda: nn.Linear(self._dim, self._dim),
                "proprioception": lambda: nn.Sequential(
                    nn.Linear(32, self._dim), nn.ReLU(), nn.Linear(self._dim, self._dim)
                ),
                "interoception": lambda: nn.Sequential(
                    nn.Linear(16, self._dim), nn.ReLU(), nn.Linear(self._dim, self._dim)
                ),
                "olfactory": lambda: nn.Linear(self._dim, self._dim),
                "gustatory": lambda: nn.Linear(self._dim, self._dim),
                "em_field": lambda: nn.Sequential(
                    nn.Linear(64, self._dim), nn.ReLU(), nn.Linear(self._dim, self._dim)
                ),
                "radar_lidar": lambda: nn.Linear(self._dim, self._dim),
                "emotion": lambda: nn.Sequential(
                    nn.Linear(8, self._dim), nn.ReLU(), nn.Linear(self._dim, self._dim)
                ),
                "social_context": lambda: nn.Linear(self._dim, self._dim),
            }

            for modal_name, factory in encoder_factories.items():
                if modal_name in self._active:
                    self._encoders[modal_name] = factory()

            logger.info(
                "OmniModalEncoder built: %d modalities, dim=%d heads=%d",
                len(self._active),
                self._dim,
                self.config.num_heads,
            )
        except ImportError:
            logger.warning("torch not available")

    def bind_system_encoder(self, name: str, encoder: Any) -> None:
        """[P558] 绑定已训练的系统编码器（vision_encoder/audio_encoder）。

        统一编码器入口优先走真实已训编码器前向，投影层仅作回退。
        注入法（低层不拉高层系统，由装配方绑定）。
        """
        self._system_encoders[name] = encoder

    def encode_vision(self, frames: Any) -> Any:
        _enc = self._system_encoders.get("vision_encoder")
        if _enc is not None:
            return _enc.encode(frames)  # 已训视觉编码器真实前向
        if isinstance(frames, np.ndarray):
            frames = torch.from_numpy(frames).float()
        return super().encode_vision(frames)

    def encode_audio(self, audio_signal: Any) -> Any:
        _enc = self._system_encoders.get("audio_encoder")
        if _enc is not None:
            mel = _enc._waveform_to_mel(audio_signal)  # (80,T)
            return _enc(mel.unsqueeze(0)[..., :100])  # 已训听觉编码器真实前向
        if isinstance(audio_signal, np.ndarray):
            audio_signal = torch.from_numpy(audio_signal).float()
        return super().encode_audio(audio_signal)

    def encode_haptic(self, force_data: Any) -> Any:
        if "haptic" not in self._encoders:
            return None
        return self._encoders["haptic"](force_data)

    def encode_thermal(self, thermal_grid: Any) -> Any:
        if "thermal" not in self._encoders:
            return None
        return self._encoders["thermal"](thermal_grid)

    def encode_proprioception(self, imu_vector: Any) -> Any:
        if "proprioception" not in self._encoders:
            return None
        return self._encoders["proprioception"](imu_vector)

    def encode_interoception(self, bio_signals: Any) -> Any:
        if "interoception" not in self._encoders:
            return None
        return self._encoders["interoception"](bio_signals)

    def encode_olfactory(self, chemo_spectrum: Any) -> Any:
        if "olfactory" not in self._encoders:
            return None
        return self._encoders["olfactory"](chemo_spectrum)

    def encode_gustatory(self, taste_vector: Any) -> Any:
        if "gustatory" not in self._encoders:
            return None
        return self._encoders["gustatory"](taste_vector)

    def encode_em_field(self, rf_data: Any) -> Any:
        if "em_field" not in self._encoders:
            return None
        return self._encoders["em_field"](rf_data)

    def encode_radar_lidar(self, point_cloud: Any) -> Any:
        if "radar_lidar" not in self._encoders:
            return None
        return self._encoders["radar_lidar"](point_cloud)

    def encode_emotion(self, valence_arousal: Any) -> Any:
        if "emotion" not in self._encoders:
            return None
        return self._encoders["emotion"](valence_arousal)

    def encode_social_context(self, social_signals: Any) -> Any:
        if "social_context" not in self._encoders:
            return None
        return self._encoders["social_context"](social_signals)

    def encode_packet(self, packet: SensorPacket) -> Optional[Any]:
        if not self._built:
            self.build()

        encoder_map = {
            "vision": self.encode_vision,
            "audio": self.encode_audio,
            "text": self.encode_text,
            "haptic": self.encode_haptic,
            "thermal": self.encode_thermal,
            "proprioception": self.encode_proprioception,
            "interoception": self.encode_interoception,
            "olfactory": self.encode_olfactory,
            "gustatory": self.encode_gustatory,
            "em_field": self.encode_em_field,
            "radar_lidar": self.encode_radar_lidar,
            "emotion": self.encode_emotion,
            "social_context": self.encode_social_context,
        }

        encoder = encoder_map.get(packet.modality)
        if encoder is None:
            logger.warning("No encoder for modality: %s", packet.modality)
            return None

        try:
            return encoder(packet.data)
        except Exception as exc:
            logger.error("Encode failed for %s: %s", packet.modality, exc)
            return None

    def encode_batch(self, packets: List[SensorPacket]) -> OmniTokenBatch:
        tokens: Dict[str, Any] = {}
        masks: Dict[str, Any] = {}
        modal_types: List[ModalType] = []
        seq_lens: Dict[str, int] = {}

        for packet in packets:
            encoded = self.encode_packet(packet)
            if encoded is None:
                continue

            if packet.modality not in tokens:
                tokens[packet.modality] = []
            tokens[packet.modality].append(encoded)
            seq_lens[packet.modality] = seq_lens.get(packet.modality, 0) + 1

        for modal_name in list(tokens.keys()):
            try:
                import torch
                tokens[modal_name] = torch.stack(tokens[modal_name])
            except ImportError as e:
                logger.debug("encode_batch 操作失败: %s", e)

            mt = packet.modal_type if hasattr(packet, 'modal_type') else None
            if mt:
                modal_types.append(mt)

        return OmniTokenBatch(
            tokens=tokens,
            masks=masks,
            modal_types=modal_types,
            batch_size=len(packets),
            sequence_lengths=seq_lens,
        )

    def forward(self, **modal_inputs: Any) -> ModalTokens:
        if self.omni_config:
            encoded = {}
            for modal_type in self.omni_config.active_modals:
                name = modal_type.value
                if name in modal_inputs and modal_inputs[name] is not None:
                    encoder_map = self._omni_encoder_map()
                    encoder = encoder_map.get(name)
                    if encoder:
                        encoded[name] = encoder(modal_inputs[name])
            if encoded:
                return self.fuse(encoded)
        return super().forward(**modal_inputs)

    def _omni_encoder_map(self) -> Dict[str, Any]:
        return {
            "vision": self.encode_vision,
            "audio": self.encode_audio,
            "text": self.encode_text,
            "haptic": self.encode_haptic,
            "thermal": self.encode_thermal,
            "proprioception": self.encode_proprioception,
            "interoception": self.encode_interoception,
            "olfactory": self.encode_olfactory,
            "gustatory": self.encode_gustatory,
            "em_field": self.encode_em_field,
            "radar_lidar": self.encode_radar_lidar,
            "emotion": self.encode_emotion,
            "social_context": self.encode_social_context,
        }
