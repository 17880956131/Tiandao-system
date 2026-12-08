# -*- coding: utf-8 -*-
"""多模态 Transformer 类型定义 — L1 定义层版本"""

from __future__ import annotations
from typing import Any  # p1-cleanup auto

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional


@dataclass
class MultimodalConfig:
    dim: int = 256
    embed_dim: int = 128
    n_heads: int = 4
    n_layers: int = 2
    history_len: int = 8
    n_fft: int = 512
    balance_target: 'Any' = None
    consistency_weight: 'Any' = None
    enabled: 'Any' = None
    modality_weights: 'Any' = None
    weight_window: 'Any' = None


@dataclass
class MultimodalOutput:
    visual_loss: float
    audio_loss: float
    world_loss: float
    surprise: float
    self_p: float
    entropy: float
    born: Dict[str, float]
    narrative: str
    tick: int
    action: 'Any' = None
    confidence: 'Any' = None
    control_signal: 'Any' = None
    metadata: 'Any' = None
    speech: 'Any' = None
    text: 'Any' = None
    timestamp: 'Any' = None


@dataclass
class EncoderOutput:
    audio_emb: Any
    visual_emb: Any
    lang_emb: Any


@dataclass
class WorldModelOutput:
    predicted_visual: Any
    predicted_audio: Any
    fused_state: Any
    surprise: Any


__all__ = [
    "MultimodalConfig",
    "MultimodalInput",
    "MultimodalOutput",
    "EncoderOutput",
    "WorldModelOutput",
]


# [P872] 循环导入修复：本导入原位于模块顶部 L26（MultimodalOutput 定义前），
# 与 loop_components.L64（import MultimodalOutput）形成部分初始化循环——
# unified_training_bridge 懒加载编排器时 ImportError → 真实数据集进不了训练。
# 移至 __all__ 后（MultimodalOutput 已定义）→ 两个加载方向时序均通。
from common.L1_0_definitions.types.cognitive.loop_components import MultimodalInput


# 域前缀别名 — 消除与 cognitive/loop_components 等同名类的命名歧义
TransformerMultimodalInput = MultimodalInput
TransformerMultimodalOutput = MultimodalOutput