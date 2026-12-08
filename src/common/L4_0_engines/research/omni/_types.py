# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum


@dataclass
class BridgeConfig:
    """miniMind-O 桥接配置

    Thinker → 文本/视觉理解
    Talker → 接收 thinker 中间层 hidden + 特殊token → 多输出生成
    bridge_layer = num_layers // 2 - 1 (中层特征最佳)

    Tiandao:
      Thinker → 认知矩阵 (cognitive matrix)
      Talker → 动作生成器 (action generator)
    """
    thinker_layers: int = 24
    talker_layers: int = 4
    bridge_layer: int = 11
    thinker_hidden: int = 512
    talker_hidden: int = 384
    num_output_heads: int = 8
    adapter_rank: int = 128


class VADState(Enum):
    LISTENING = "listening"
    SPEAKING = "speaking"
    SPEECH_END = "speech_end"
    INTERRUPT = "interrupt"
