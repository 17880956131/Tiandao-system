# -*- coding: utf-8 -*-
"""
系统自指模型 — 塔珀公式"画出自己"的架构体现

核心思想（源于塔珀自指公式）：
  系统需要一个能建模自身的可微分模型。
  SelfModel 是系统的"镜像"——外部输入 + 内部状态 → 统一表征。
  
对比 Wan-Streamer：
  Wan-Streamer 是"外部多模态输入 → 单一 Transformer"。
  SelfModel 在此基础上加入"内部自指回路"：系统状态也是输入的一部分。

用法:
  from common.L3_0_base import SelfModel

  self_model = SelfModel(dim=512)
  external_tokens = encoder(audio, vision, text)
  internal_state = monitor.get_current_state()
  output = self_model(external_tokens, internal_state)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule

logger = logging.getLogger("SelfModel")


from common.L1_0_definitions.types.cognitive.self_model_types import SelfState


@dataclass
class SelfOutput:
    """自指输出 — 外部响应 + 内部调整"""

    external_output: Any = None
    self_adjustment: Optional[SelfState] = None
    attention_shift: Optional[Dict[str, float]] = None
    confidence: float = 1.0


class L3BaseSelfModel(BaseModule):
    """自指模型 — 系统的可微分镜像

    塔珀公式隐喻：一个能画出自已的公式。
    SelfModel 接收外部输入和内部状态，产生：
      1. 对外输出（正常的下游响应）
      2. 自指调整（系统参数的微调信号）
      3. 注意力重分配（资源调度建议）

    子类实现:
      encode_self()      — 将系统状态编码为向量
      fuse()             — 外部输入 + 自指表征 → 统一认知
      project()          — 统一认知 → 外部输出 + 内部调整
    """

    def __init__(self, dim: int = 512):
        super().__init__()
        self._dim = dim
        self._state_encoder = None
        self._cross_attention = None
        self._output_head = None
        self._self_head = None
        self._attention_head = None

    def build(self) -> None:
        try:
            import torch.nn as nn
            self._state_encoder = nn.Sequential(
                nn.Linear(32, self._dim),
                nn.ReLU(),
                nn.Linear(self._dim, self._dim),
            )
            self._cross_attention = nn.MultiheadAttention(
                embed_dim=self._dim, num_heads=8, batch_first=True
            )
            self._output_head = nn.Linear(self._dim, self._dim)
            self._self_head = nn.Linear(self._dim, 16)
            self._attention_head = nn.Linear(self._dim, self._dim)
            logger.info("SelfModel built: dim=%d", self._dim)
        except ImportError:
            logger.warning("torch not available")

    def encode_self(self, state: SelfState) -> Any:
        if self._state_encoder is None:
            self.build()
        try:
            import torch
            vec = torch.tensor([
                state.module_count,
                state.parameter_count,
                state.memory_usage_mb,
                state.gpu_utilization,
                state.error_rate,
                state.avg_latency_ms,
                state.confidence,
                1.0 if state.attention_focus else 0.0,
            ] + [0.0] * 24, dtype=torch.float32)
            return self._state_encoder(vec).unsqueeze(0)
        except ImportError:
            return None

    def fuse(self, external_tokens: Any, self_representation: Any) -> Any:
        if self._cross_attention is None:
            self.build()
        if external_tokens is not None and self_representation is not None:
            fused, _ = self._cross_attention(
                query=external_tokens,
                key=self_representation,
                value=self_representation,
            )
            return fused
        return external_tokens or self_representation

    def forward(self, external_tokens: Any, self_state: Optional[SelfState] = None) -> SelfOutput:
        self_repr = self.encode_self(self_state or SelfState())
        fused = self.fuse(external_tokens, self_repr)

        external = self._output_head(fused) if self._output_head is not None else fused
        self_adjust_vec = self._self_head(fused) if self._self_head is not None else None

        return SelfOutput(
            external_output=external,
            confidence=self_state.confidence if self_state else 1.0,
        )
