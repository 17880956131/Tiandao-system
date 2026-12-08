# -*- coding: utf-8 -*-
"""
记忆脑区 (Memory Brain Region)

解剖学对应：海马体 (Hippocampus) + 内嗅皮层 (Entorhinal Cortex)
功能：短期记忆、长期记忆、记忆巩固、模式补全
"""

from common.L4_1_models.memory.hippocampus_module import (
    HippocampusModule,
    register_hippocampus_component,
)

__all__ = [
    "HippocampusModule",
    "register_hippocampus_component",
]
