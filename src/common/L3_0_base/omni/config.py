# -*- coding: utf-8 -*-
"""
全模态配置 — 18 种感知模态的统一参数化配置

核心思想（源于塔珀自指公式 + Wan-Streamer 端到端架构）：
  一个配置 + 18 个布尔标志 = 覆盖所有人类+机器感知模态
  每种模态是一个配置位，组合起来就是全模态宇宙。

模态分类学:
  外感受 (Exteroceptive):  视觉 听觉 触觉 温度
  内感受 (Interoceptive):  本体感 内脏感
  化学感 (Chemosensory):   嗅觉 味觉
  电磁感 (Electromagnetic): 电磁场 雷达/LiDAR
  时间感 (Temporal):       节律 因果
  社会感 (Social):         情感 社会语境
  符号感 (Symbolic):       语言 知识
  元感知 (Meta):           自指 注意力

用法:
  from common.L3_0_base import OmniConfig, ModalType, SensorPacket

  config = OmniConfig(vision=True, audio=True, haptic=True)
  packet = SensorPacket(modality="vision", data=frame, shape=(3,224,224), sample_rate=30.0)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union


class ModalType(Enum):
    """18 种全模态类型枚举"""

    # 外感受（5种）
    VISION = "vision"
    AUDIO = "audio"
    HAPTIC = "haptic"
    THERMAL = "thermal"

    # 内感受（2种）
    PROPRIOCEPTION = "proprioception"
    INTEROCEPTION = "interoception"

    # 化学感（2种）
    OLFACTORY = "olfactory"
    GUSTATORY = "gustatory"

    # 电磁感（2种）
    EM_FIELD = "em_field"
    RADAR_LIDAR = "radar_lidar"

    # 时间感（1种）
    TEMPORAL = "temporal"

    # 社会感（2种）
    EMOTION = "emotion"
    SOCIAL_CONTEXT = "social_context"

    # 符号感（1种）
    SYMBOLIC = "symbolic"

    # 元感知（1种）
    META_SELF = "meta_self"

    # 聚合类型（2种，非独立模态）
    TEXT = "text"
    FUSION = "fusion"

    @property
    def category(self) -> str:
        _map = {
            ModalType.VISION: "外感受(exteroceptive)",
            ModalType.AUDIO: "外感受(exteroceptive)",
            ModalType.HAPTIC: "外感受(exteroceptive)",
            ModalType.THERMAL: "外感受(exteroceptive)",
            ModalType.PROPRIOCEPTION: "内感受(interoceptive)",
            ModalType.INTEROCEPTION: "内感受(interoceptive)",
            ModalType.OLFACTORY: "化学感(chemosensory)",
            ModalType.GUSTATORY: "化学感(chemosensory)",
            ModalType.EM_FIELD: "电磁感(electromagnetic)",
            ModalType.RADAR_LIDAR: "电磁感(electromagnetic)",
            ModalType.TEMPORAL: "时间感(temporal)",
            ModalType.EMOTION: "社会感(social)",
            ModalType.SOCIAL_CONTEXT: "社会感(social)",
            ModalType.SYMBOLIC: "符号感(symbolic)",
            ModalType.META_SELF: "元感知(meta)",
            ModalType.TEXT: "聚合(aggregate)",
            ModalType.FUSION: "聚合(aggregate)",
        }
        return _map.get(self, "未知")

    @property
    def is_exteroceptive(self) -> bool:
        return self in {
            ModalType.VISION, ModalType.AUDIO,
            ModalType.HAPTIC, ModalType.THERMAL,
        }

    @property
    def is_interoceptive(self) -> bool:
        return self in {ModalType.PROPRIOCEPTION, ModalType.INTEROCEPTION}

    @property
    def is_chemosensory(self) -> bool:
        return self in {ModalType.OLFACTORY, ModalType.GUSTATORY}


@dataclass
class OmniConfig:
    """全模态配置 — 塔珀式参数化的 k 值集合

    每个布尔标志控制一种模态是否激活。
    18 个开关 = 262,144 种模态组合。
    """

    # 外感受（5种）
    vision: bool = True
    audio: bool = True
    haptic: bool = False
    thermal: bool = False

    # 内感受（2种）
    proprioception: bool = False
    interoception: bool = False

    # 化学感（2种）
    olfactory: bool = False
    gustatory: bool = False

    # 电磁感（2种）
    em_field: bool = False
    radar_lidar: bool = False

    # 时间感（1种）
    temporal: bool = True

    # 社会感（2种）
    emotion: bool = False
    social_context: bool = False

    # 符号感（1种）
    symbolic: bool = True

    # 文本（聚合）
    text: bool = True

    # 元感知（1种）
    meta_self: bool = True

    # 跨模态配置
    shared_token_dim: int = 512
    cross_modal_fusion: str = "transformer"
    modality_specific_heads: int = 2
    fusion_num_layers: int = 4

    # 流式配置
    streaming: bool = False
    window_size: int = 64
    stride: int = 16

    @property
    def active_modals(self) -> List[ModalType]:
        modals: List[ModalType] = []
        _mapping = [
            (self.vision, ModalType.VISION),
            (self.audio, ModalType.AUDIO),
            (self.haptic, ModalType.HAPTIC),
            (self.thermal, ModalType.THERMAL),
            (self.proprioception, ModalType.PROPRIOCEPTION),
            (self.interoception, ModalType.INTEROCEPTION),
            (self.olfactory, ModalType.OLFACTORY),
            (self.gustatory, ModalType.GUSTATORY),
            (self.em_field, ModalType.EM_FIELD),
            (self.radar_lidar, ModalType.RADAR_LIDAR),
            (self.temporal, ModalType.TEMPORAL),
            (self.emotion, ModalType.EMOTION),
            (self.social_context, ModalType.SOCIAL_CONTEXT),
            (self.symbolic, ModalType.SYMBOLIC),
            (self.meta_self, ModalType.META_SELF),
            (self.text, ModalType.TEXT),
        ]
        for enabled, modal_type in _mapping:
            if enabled:
                modals.append(modal_type)
        return modals

    @property
    def active_count(self) -> int:
        return len(self.active_modals)

    @property
    def is_omni(self) -> bool:
        return self.active_count >= 10

    @property
    def exteroceptive_modals(self) -> List[ModalType]:
        return [m for m in self.active_modals if m.is_exteroceptive]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "modals": [m.value for m in self.active_modals],
            "count": self.active_count,
            "dim": self.shared_token_dim,
            "fusion": self.cross_modal_fusion,
            "streaming": self.streaming,
        }


@dataclass
class SensorPacket:
    """标准化传感器数据包 — 所有硬件输出的统一格式

    无论什么传感器（摄像头、麦克风、IMU、气体传感器），
    输出都包装为同一个 SensorPacket 格式。
    """

    modality: str
    data: Any
    shape: Optional[Tuple[int, ...]] = None
    sample_rate: float = 0.0
    timestamp: float = 0.0
    sensor_id: str = ""
    calibration: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def modal_type(self) -> Optional[ModalType]:
        try:
            return ModalType(self.modality)
        except ValueError:
            return None

    def validate(self) -> bool:
        if not self.modality:
            return False
        if self.sample_rate <= 0:
            return False
        return True


@dataclass
class OmniTokenBatch:
    """全模态 Token 批次 — 跨模态融合的输入格式"""

    tokens: Dict[str, Any] = field(default_factory=dict)
    masks: Dict[str, Any] = field(default_factory=dict)
    modal_types: List[ModalType] = field(default_factory=list)
    batch_size: int = 1
    sequence_lengths: Dict[str, int] = field(default_factory=dict)

    @property
    def active_modalities(self) -> List[str]:
        return list(self.tokens.keys())

    @property
    def is_empty(self) -> bool:
        return len(self.tokens) == 0
