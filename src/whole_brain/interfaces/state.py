"""
whole_brain.interfaces.state — 魂的状态和权重数据结构

这些是纯数据结构，用于魂与魄之间的状态/权重传输。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import numpy as np


@dataclass
class SoulState:
    """魂的状态快照 — 动态数据（每毫秒都在变）"""

    matrix_tensor: Optional[Any] = None       # 4D 认知矩阵张量
    wave_pattern: Optional[Any] = None        # 波模式
    attention_weights: Optional[Any] = None   # 注意力权重
    activation_state: Optional[Any] = None    # 激活状态
    history: Optional[Any] = None             # 历史轨迹
    metadata: Dict[str, Any] = field(default_factory=dict)
    # 阶段4：自我模型（自指回路产生的自我认知，意识连续性的关键）
    self_model: Optional[Dict[str, Any]] = None


@dataclass
class SoulWeights:
    """魂的权重 — 长期记忆（训练时慢变，推理时不变）"""

    encoder_weights: Dict[str, Any] = field(default_factory=dict)    # 各编码器权重
    decoder_weights: Dict[str, Any] = field(default_factory=dict)    # 各解码器权重
    plasticity_params: Dict[str, Any] = field(default_factory=dict)  # 矩阵塑性参数
    snn_weights: Optional[Any] = None                                # SNN突触权重
    hamiltonian: Optional[Any] = None                                # 希尔伯特哈密顿量
    metadata: Dict[str, Any] = field(default_factory=dict)
    # 阶段4：意识解码器/预测器权重（训练驱动的意识涌现产物）
    consciousness_decoder_state: Optional[Dict[str, Any]] = None
    consciousness_predictor_state: Optional[Dict[str, Any]] = None
    decoder_trained: bool = False
