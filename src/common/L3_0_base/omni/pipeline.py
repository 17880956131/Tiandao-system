# -*- coding: utf-8 -*-
"""
全模态集成管道 — OmniModalPipeline

端到端集成演示：
  传感器数据 → 标准化 SensorPacket → OmniModalEncoder → OmniCrossModalFusion → 下游认知

这是"一个公式+参数化=万物"的全模态版现实：
  1个 Pipeline + 18个配置标志 = 覆盖所有传感器输入

用法:
  from common.L3_0_base import OmniModalPipeline, OmniConfig

  pipeline = OmniModalPipeline(OmniConfig(vision=True, audio=True, haptic=True))
  result = pipeline.process(sensor_packets)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule
from common.L3_0_base.omni.config import (
    OmniConfig,
    OmniTokenBatch,
    SensorPacket,
)
from common.L3_0_base.omni.modal.encoder import OmniModalEncoder
from common.L3_0_base.omni.cross.modal import OmniCrossModalFusion

logger = logging.getLogger("OmniModalPipeline")


@dataclass
class OmniPipelineResult:
    """全模态管道输出"""

    fused_tokens: Any = None
    latency_ms: float = 0.0
    active_modalities: List[str] = field(default_factory=list)
    token_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class OmniModalPipeline(BaseModule):
    """全模态集成管道

    将传感器数据转换为统一认知表征的完整管线。
    管道包含三个标准阶段：
      1. 标准化 — 传感器原始数据 → SensorPacket
      2. 编码   — SensorPacket → 模态特定 Token
      3. 融合   — 多模态 Token → 统一认知表征

    配置驱动：通过 OmniConfig 控制激活哪些模态、使用什么融合模式。
    """

    def __init__(
        self,
        config: Optional[OmniConfig] = None,
        encoder: Optional[OmniModalEncoder] = None,
        fusion: Optional[OmniCrossModalFusion] = None,
    ):
        super().__init__()
        self.config = config or OmniConfig()

        self.encoder = encoder or OmniModalEncoder(config=self.config)
        self.fusion = fusion or OmniCrossModalFusion(
            dim=self.config.shared_token_dim,
            num_layers=self.config.fusion_num_layers,
            mode=self.config.cross_modal_fusion,
        )

        self._total_packets = 0
        self._total_latency = 0.0

    def process(
        self, packets: List[SensorPacket]
    ) -> OmniPipelineResult:
        """端到端处理传感器数据包

        Args:
            packets: 传感器数据包列表（每个包一种模态）

        Returns:
            OmniPipelineResult: 融合后的统一认知表征
        """
        t0 = time.time()

        valid_packets = [p for p in packets if p.validate()]
        self._total_packets += len(valid_packets)

        token_batch = self.encoder.encode_batch(valid_packets)

        fused = self.fusion(token_batch) if not token_batch.is_empty else None

        elapsed = (time.time() - t0) * 1000
        self._total_latency += elapsed

        return OmniPipelineResult(
            fused_tokens=fused,
            latency_ms=elapsed,
            active_modalities=token_batch.active_modalities,
            token_count=sum(token_batch.sequence_lengths.values()),
            metadata={
                "config": self.config.to_dict(),
                "total_packets_processed": self._total_packets,
                "avg_latency_ms": self.avg_latency,
            },
        )

    def process_single(self, packet: SensorPacket) -> OmniPipelineResult:
        return self.process([packet])

    @property
    def avg_latency(self) -> float:
        if self._total_packets == 0:
            return 0.0
        return self._total_latency / max(self._total_packets, 1)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_packets": self._total_packets,
            "avg_latency_ms": self.avg_latency,
            "active_modals": self.config.active_modals,
            "config": self.config.to_dict(),
        }
