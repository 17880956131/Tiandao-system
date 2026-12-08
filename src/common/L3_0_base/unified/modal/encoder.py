# -*- coding: utf-8 -*-
"""
统一模态编码器 — Wan-Streamer 风格端到端多模态编码

核心思想（源于 Wan-Streamer 单 Transformer 架构）：
  音频/视觉/文本 → 同一个小型 Transformer → 共享 Token 空间
  基础类内部按模态各建独立投影；外部已训编码器由子类
  OmniModalEncoder.bind_system_encoder 注入（非基础类自带）。

与现有 universal_subspace 的关系：
  universal_subspace 是抽象空间定义，UnifiedModalEncoder 是具体编码实现。
  后者可使用前者的空间作为 token 嵌入表。

[P1057] 本组件为路线一实验探索线（experimental）：未进主干装配清单、无下游真实消费；
已核实缺陷见 docs/validation/P1057。主干多模态入口为 integrations 层 UnifiedMultimodalEncoder。

用法:
  from common.L3_0_base import UnifiedModalEncoder, ModalTokenConfig

  encoder = UnifiedModalEncoder(ModalTokenConfig(dim=512), active_modalities=["vision", "text"])
  tokens = encoder(audio_signal, video_frames, text_input)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base.base.module.module import BaseModule

logger = logging.getLogger("UnifiedModalEncoder")


class ModalTokenType(Enum):
    TEXT = "text"
    AUDIO = "audio"
    VISION = "vision"
    VIDEO = "video"
    FUSION = "fusion"


@dataclass
class ModalTokenConfig:
    dim: int = 512
    vocab_size: int = 32000
    max_length: int = 8192
    num_heads: int = 8
    num_layers: int = 6
    dropout: float = 0.1
    use_causal_mask: bool = True
    use_rotary: bool = True


@dataclass
class ModalTokens:
    tokens: Any = None
    attention_mask: Any = None
    modal_type: ModalTokenType = ModalTokenType.FUSION
    modality_weights: Dict[str, float] = field(default_factory=dict)


class UnifiedModalEncoder(BaseModule):
    """统一模态编码器

    Wan-Streamer 思想：一个 Transformer 同时处理音视频文本。
    基础类按模态各建独立投影（当前三套投影参数互不共享）；
    外部已训编码器由子类注入。[P1057] experimental，未入主干装配。

    三个钩子（子类按需覆盖）:
      encode_audio()   — 音频 → tokens
      encode_vision()  — 视觉 → tokens
      encode_text()    — 文本 → tokens
      fuse()           — 多模态 token 融合

    如果某个模态未激活，对应钩子不会被调用。
    """

    def __init__(
        self,
        config: Optional[ModalTokenConfig] = None,
        active_modalities: Optional[List[str]] = None,
    ):
        super().__init__()
        self.config = config or ModalTokenConfig()
        self._active = active_modalities or ["text"]
        self._tokenizer = None
        self._audio_processor = None
        self._vision_processor = None
        self._built = False

    @property
    def active_modalities(self) -> List[str]:
        return self._active

    def build(self) -> None:
        if self._built:
            return
        try:
            import torch
            import torch.nn as nn

            self._dim = self.config.dim
            self._proj_text = nn.Linear(self.config.dim, self.config.dim)
            self._proj_audio = nn.Linear(self.config.dim, self.config.dim)
            self._proj_vision = nn.Linear(self.config.dim, self.config.dim)

            self._fusion_layer = nn.TransformerEncoderLayer(
                d_model=self.config.dim,
                nhead=self.config.num_heads,
                dropout=self.config.dropout,
                batch_first=True,
            )
            self._fusion = nn.TransformerEncoder(
                self._fusion_layer,
                num_layers=self.config.num_layers,
            )

            self._output_proj = nn.Linear(self.config.dim, self.config.dim)
            self._built = True
            logger.info(
                "UnifiedModalEncoder built: dim=%d heads=%d layers=%d modalities=%s",
                self.config.dim,
                self.config.num_heads,
                self.config.num_layers,
                self._active,
            )
        except ImportError:
            logger.warning("torch not available, encoder not built")

    def encode_audio(self, audio_signal: Any) -> Any:
        if not self._built:
            self.build()
        return self._proj_audio(audio_signal)

    def encode_vision(self, frames: Any) -> Any:
        if not self._built:
            self.build()
        return self._proj_vision(frames)

    def encode_text(self, text_input: Any) -> Any:
        if not self._built:
            self.build()
        return self._proj_text(text_input)

    def fuse(self, modal_tokens: Dict[str, Any]) -> ModalTokens:
        if not self._built:
            self.build()

        tokens_list = []
        weights = {}
        total = 0.0

        for mod in self._active:
            if mod in modal_tokens and modal_tokens[mod] is not None:
                t = self._normalize(modal_tokens[mod])
                tokens_list.append(t)
                weights[mod] = 1.0
                total += 1.0

        if not tokens_list:
            return ModalTokens()

        for k in weights:
            weights[k] /= max(total, 1.0)

        stacked = tokens_list[0] if len(tokens_list) == 1 else self._stack_tokens(tokens_list)
        fused = self._fusion(stacked)
        output = self._output_proj(fused.mean(dim=1))

        return ModalTokens(
            tokens=output,
            modal_type=ModalTokenType.FUSION,
            modality_weights=weights,
        )

    def forward(self, **modal_inputs: Any) -> ModalTokens:
        encoded = {}
        if "audio" in self._active and "audio" in modal_inputs:
            encoded["audio"] = self.encode_audio(modal_inputs["audio"])
        if "vision" in self._active and "vision" in modal_inputs:
            encoded["vision"] = self.encode_vision(modal_inputs["vision"])
        if "video" in self._active and "video" in modal_inputs:
            encoded["vision"] = self.encode_vision(modal_inputs["video"])
        if "text" in self._active and "text" in modal_inputs:
            encoded["text"] = self.encode_text(modal_inputs["text"])
        return self.fuse(encoded)

    def _normalize(self, x: Any) -> Any:
        try:
            import torch
            return torch.nn.functional.normalize(x, dim=-1)
        except ImportError:
            return x

    def _stack_tokens(self, token_list: List[Any]) -> Any:
        try:
            import torch
            shapes = {t.shape[-1] for t in token_list}
            if len(shapes) > 1:
                max_dim = max(shapes)
                padded = []
                for t in token_list:
                    if t.shape[-1] < max_dim:
                        pad = torch.zeros(*t.shape[:-1], max_dim - t.shape[-1], device=t.device)
                        t = torch.cat([t, pad], dim=-1)
                    padded.append(t)
                token_list = padded
            return torch.stack(token_list, dim=1)
        except ImportError:
            return token_list[0]
