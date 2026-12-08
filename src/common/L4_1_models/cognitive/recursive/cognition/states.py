# -*- coding: utf-8 -*-
"""
递归认知状态模块 - Recursive Cognition States

包含：状态枚举、数据类定义
"""

import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from enum import Enum


from common.L1_0_definitions.types.cognitive.recursive_cognition_types import (
    CognitiveProcessState,
    RecursiveCognitiveState
)

from common.L3_0_base import BaseModule


class MemoryItemStates(BaseModule):
    """记忆项数据类"""
    def __init__(self, memory_id: str, memory_type: str, content: str, context: Dict[str, Any]):
        self.memory_id = memory_id
        self.memory_type = memory_type
        self.content = content
        self.context = context
        self.timestamp = context.get('timestamp', time.time())
        self.access_count = 0
        self.last_access_time = self.timestamp


__all__ = ['CognitiveProcessState', 'RecursiveCognitiveState', 'MemoryItem']

# 历史别名（L37）：类实为 MemoryItemStates，外部引用 MemoryItem 保留兼容
MemoryItem = MemoryItemStates
